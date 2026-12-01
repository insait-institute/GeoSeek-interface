"""Shared cache store: a SQLite index + key-addressed blob files.

One SQLite database (WAL mode, multi-process safe via busy-timeout) holds the
index; blob payloads live as files under ``<blob_root>/blobs/<ab>/<hash>`` so
large rasters never bloat the DB. The path is derived from a hash of
``(namespace, key)``, **not** of the content — so identical payloads under
different keys are stored twice. Content addressing would dedup them, but
nothing in this package produces enough duplicate payloads to pay for the extra
read-before-write. Entries are namespaced (``block`` / ``tile`` /
``meta``) and support optional TTL and size-based LRU garbage
collection keyed on last access.

Sharing across processes/nodes: WAL-mode SQLite over NFS is not safe under
concurrent writers -- it can corrupt the index
outright ("file is not a database"), not merely lock-contend (NFS doesn't
implement the byte-range locking WAL needs). That's why every concurrent
caller keeps its OWN private ``root``/index. But the blob files are just
plain files at a deterministic, key-hash-derived path, written atomically
(temp file + ``os.replace``) -- safe to write concurrently even on NFS, and
safe to point multiple processes' ``blob_root`` at the SAME shared directory.
``get()`` falls back to checking that shared path directly on a local index
miss, so a blob another process already fetched is reused instead of being
re-downloaded, even though each process's SQLite index stays private. This is
genuinely a cache (lossy, rebuildable) either way: pass a distinct blob_root
per instance for fully-isolated behavior.

**Expiry travels with the blob.** Each blob file starts with a small header
carrying the writer's ``expires`` (``null`` = never) and ``meta``, so a process
that only finds the blob -- never wrote its index row -- applies the writer's
lifetime rather than guessing one. The blob header, not any one index, is the
source of truth: an index row whose ``expires`` passed only drops the blob if
the blob itself says it expired (another process may have refreshed it since).
Expired entries are purged when a store opens and on every ``gc()``, so a
short-TTL entry does not linger on disk until someone reads it.

**Size limits with a shared blob root.** A process's index knows only the
entries it wrote or read, so its LRU ``gc()`` cannot tell whether another
process still uses a blob. In shared mode it therefore drops index rows only
and never unlinks. The shared directory is bounded by :func:`gc_shared`, an
mtime-ordered sweep run by one *owner* process (``shared_max_bytes``). Cache
hits bump a blob's mtime at most once a day, so the sweep sees day-resolution
recency without a write per hit. The sweep runs on a background thread
(:meth:`CacheStore._gc_shared_async`), so a ``put`` -- possibly made while the
block cache holds cell claims -- never waits for it; a short-lived owner may
exit before a sweep it started finishes.

**A hit is cheap.** It reads the header and the payload (no copy of the
payload), and writes the index only when the row is missing or disagrees with
the blob header (another process rewrote the blob), else at most a
``last_access`` bump every ``_ACCESS_INTERVAL``.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import contextlib
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from loguru import logger

_now = time.time

# Blob header: magic, big-endian u32 length, then JSON {"expires", "meta"}.
# Payloads here are .npy (b"\x93NUMPY"), compressed .npy (b"EOBLZ1\n\x00",
# block_cache._BLOSC_MAGIC), JPEG/PNG or JSON, none of which can
# start with this magic, so a blob without the header is
# recognised (as "legacy") and read as-is.
_MAGIC = b"EODFC1\n"
_LEN = struct.Struct(">I")

# A *legacy* blob (no header) carries no lifetime of its own, and the store never
# invents one: its writer's TTL is unknown, and what such blobs hold (block
# cells, GIBS tiles and discovery results of historical dates) cannot go stale.
# So a legacy blob is live until gc_shared's size sweep takes it, a row's lapsed
# lifetime over it drops the row only, and the blob is never unlinked for being
# "expired". Namespaces in _IMMUTABLE_NAMESPACES never expire even over a row.
_IMMUTABLE_NAMESPACES = frozenset({"block"})

# A shared-mode hit bumps the blob's mtime only if it is older than this, so
# gc_shared's recency signal costs at most one utime per blob per day.
_TOUCH_INTERVAL = 24 * 3600.0

# A hit updates its row's ``last_access`` (``gc()``'s LRU order) at most this often.
_ACCESS_INTERVAL = 60.0     # the bump is best-effort (_best_effort): it never blocks or fails a read

_NO_ROW = object()      # _effective_expires: this process has no index row for the entry


def _hash_key(namespace: str, key: str) -> str:
    h = hashlib.sha256(f"{namespace}\x00{key}".encode()).hexdigest()
    return h


def _pack(data: bytes, expires: Optional[float], meta: Optional[Dict]) -> bytes:
    head = json.dumps({"expires": expires, "meta": meta}).encode()
    return _MAGIC + _LEN.pack(len(head)) + head + data


def _unpack(raw: bytes) -> Tuple[bytes, Optional[dict]]:
    """``(payload, header)``; ``header`` is ``None`` for a legacy blob."""
    if not raw.startswith(_MAGIC):
        return raw, None
    off = len(_MAGIC)
    (n,) = _LEN.unpack_from(raw, off)
    off += _LEN.size
    return raw[off + n:], json.loads(raw[off: off + n])


class CorruptBlob(ValueError):
    """A blob with the header magic but an unparseable header (truncated, or damaged on disk)."""


def _read_header_from(f) -> Optional[dict]:
    """The header of the blob open as ``f``, leaving ``f`` at the payload; ``None`` if legacy.

    Raises :class:`CorruptBlob` if the header cannot be parsed.
    """
    if f.read(len(_MAGIC)) != _MAGIC:
        f.seek(0)
        return None
    try:
        (n,) = _LEN.unpack(f.read(_LEN.size))
        header = json.loads(f.read(n))
    except (struct.error, ValueError) as e:
        raise CorruptBlob(str(e)) from e
    if not isinstance(header, dict):
        raise CorruptBlob(f"header is a {type(header).__name__}, not an object")
    return header


def _read_header(path: Path) -> Optional[dict]:
    """The blob's header without reading its payload; ``None`` if legacy.

    Raises ``FileNotFoundError`` if the blob is gone, :class:`CorruptBlob` if
    its header is damaged.
    """
    with open(path, "rb") as f:
        return _read_header_from(f)


def _effective_expires(namespace: Optional[str], header: Optional[dict], row_expires,
                       mtime_fn: Callable[[], float]) -> Optional[float]:
    """When an entry lapses (epoch seconds, ``None`` = never): the one expiry rule.

    In order: the blob header (the writer's word), an immutable namespace, this
    process's index row (``row_expires``, or ``_NO_ROW``); a legacy blob nobody
    indexed never expires (see _IMMUTABLE_NAMESPACES). ``mtime_fn`` is accepted for
    callers that stat lazily; it is not consulted.
    """
    if header is not None:
        return header.get("expires")
    if namespace in _IMMUTABLE_NAMESPACES:
        # Even over our own row.
        return None
    if row_expires is not _NO_ROW:
        return row_expires
    return None


def _expired(expires: Optional[float]) -> bool:
    return expires is not None and _now() > expires


@contextlib.contextmanager
def _fallback_slot():
    """At most $EODATA_FALLBACK_SLOTS (default 32) reads from the fallback blob dir at once across ALL processes on this
    node (lock files in $EODATA_FALLBACK_SLOT_DIR, default /dev/shm/<user>/eodata_fallback_slots): under
    many concurrent opens a network filesystem's metadata servers answer each one slower, until calls pass the fetch
    server's cut-off. Bounded, they stay fast; other calls are not limited."""
    import fcntl
    n = int(os.environ.get("EODATA_FALLBACK_SLOTS", "32"))
    d = Path(os.environ.get("EODATA_FALLBACK_SLOT_DIR", f"/dev/shm/{os.environ.get('USER', 'user')}/eodata_fallback_slots"))
    d.mkdir(parents=True, exist_ok=True)
    fd = None
    while fd is None:
        for i in range(n):
            f = os.open(d / f"slot{i}", os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fd = f
                break
            except OSError:
                os.close(f)
        if fd is None:
            time.sleep(0.05)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


class CacheStore:
    def __init__(self, root: os.PathLike | str, max_bytes: Optional[int] = None,
                 blob_root: Optional[os.PathLike | str] = None,
                 shared_max_bytes: Optional[int] = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # blob_root defaults to root (index and blobs together,
        # fully private) -- pass a shared path to enable cross-process reuse.
        blob_base = Path(blob_root) if blob_root else self.root
        blob_base.mkdir(parents=True, exist_ok=True)
        self.shared = blob_base.resolve() != self.root.resolve()
        self.blob_dir = blob_base / "blobs"
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        # A READ-ONLY fallback blob dir ($EODATA_BLOB_FALLBACK, same <ab>/<hash> layout): the cache's
        # blob dir can be on node-local disk (millions of small files overload a network filesystem's metadata servers:
        # every put is a create + rename) while blobs already on the network filesystem stay readable. A blob missing
        # here is looked up there and copied here on first use; nothing is ever written, touched or deleted in the
        # fallback dir.
        fb = os.environ.get("EODATA_BLOB_FALLBACK")
        self.fallback_dir = Path(fb) if fb and Path(fb).resolve() != self.blob_dir.resolve() else None
        # $EODATA_BLOB_FALLBACK_SET: a SQLite file with table names(name TEXT PRIMARY KEY) listing every blob file of
        # the fallback dir (it is read-only, so the list stays complete). With it, the fallback dir is opened only for
        # a blob it is known to hold: a lookup of new data never reaches the fallback filesystem's (slow) metadata servers.
        fs = os.environ.get("EODATA_BLOB_FALLBACK_SET")
        self.fallback_set = fs if fs and self.fallback_dir is not None and Path(fs).is_file() else None
        if shared_max_bytes is not None and not self.shared:
            logger.warning("shared_max_bytes ignored: blob root is not shared")
            shared_max_bytes = None
        # Set in exactly one process (the owner): it alone sweeps the shared dir.
        self.shared_max_bytes = shared_max_bytes
        if self.shared and max_bytes is not None and shared_max_bytes is None:
            logger.warning(
                f"max_bytes={max_bytes} trims only this process's index; the shared blob "
                f"dir {self.blob_dir} is bounded only by an owner process that sets "
                "shared_max_bytes ($EODATA_SHARED_MAX_BYTES)")
        self._since_shared_gc = 0
        self._shared_gc_lock = threading.Lock()       # held while a sweep runs
        self._shared_gc_thread: Optional[threading.Thread] = None
        self.db_path = self.root / "index.sqlite"
        self.max_bytes = max_bytes
        self._local = threading.local()
        self._write_lock = threading.Lock()
        # Bytes written since the last GC. Checking the real total on every put
        # would mean a full SUM(size) scan per write; this defers that to the point
        # where eviction could plausibly be needed.
        self._since_gc = 0
        self._init_db()
        self.purge_expired()
        self._gc_shared_async()

    # -- connection management (thread-local) ----------------------------- #
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
            self._local.conn = conn
        return conn

    @contextlib.contextmanager
    def _writing(self, conn: sqlite3.Connection):
        """The write lock for one index write; if the write fails, roll back.

        Python's sqlite3 opens a transaction implicitly before an INSERT/UPDATE/DELETE. When that statement fails
        (``database is locked`` after busy_timeout), the transaction stays OPEN, and every later SELECT on this
        thread-local connection reads inside it: it holds a WAL read snapshot for the life of the process, so no
        checkpoint can pass it, the WAL grows without bound, writes slow down, more of them time out and leak the same
        way.
        """
        with self._write_lock:
            try:
                yield
            except BaseException:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                raise

    def _init_db(self) -> None:
        conn = self._conn()
        with self._writing(conn):
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS entries (
                    hkey        TEXT PRIMARY KEY,
                    namespace   TEXT NOT NULL,
                    key         TEXT NOT NULL,
                    blob        TEXT NOT NULL,   -- relative blob path
                    size        INTEGER NOT NULL, -- payload bytes (header excluded)
                    created     REAL NOT NULL,
                    last_access REAL NOT NULL,
                    expires     REAL,            -- NULL = never
                    meta        TEXT             -- JSON string, optional
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ns ON entries(namespace);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_access ON entries(last_access);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expires ON entries(expires);"
            )
            conn.commit()

    def _blob_path(self, hkey: str) -> Path:
        return self.blob_dir / hkey[:2] / hkey

    def _fallback_path(self, path: Path) -> Optional[Path]:
        """The fallback dir's copy of the blob ``path`` (in our blob dir) names, if there is a fallback dir."""
        if self.fallback_dir is None:
            return None
        try:
            rel = path.relative_to(self.blob_dir)
        except ValueError:
            return None
        if self.fallback_set is not None:
            conn = getattr(self._local, "fallback_set_conn", None)
            if conn is None:
                conn = self._local.fallback_set_conn = sqlite3.connect(
                    f"file:{self.fallback_set}?mode=ro", uri=True, check_same_thread=False)
            if conn.execute("SELECT 1 FROM names WHERE name=?", (path.name,)).fetchone() is None:
                return None                           # not in the fallback dir: no lookup there at all
        return self.fallback_dir / rel

    def _promote(self, path: Path) -> None:
        """Copy the fallback dir's blob for ``path`` into our blob dir (atomically) if ours is missing."""
        src = self._fallback_path(path)
        if src is None or path.exists():
            return
        try:
            with _fallback_slot():
                raw = src.read_bytes()
        except OSError:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    # -- API --------------------------------------------------------------- #
    def has(self, namespace: str, key: str) -> bool:
        return self.get(namespace, key) is not None

    def contains(self, namespace: str, key: str) -> bool:
        """Whether a live entry exists, without reading its payload.

        Checks our row, else the blob's header (another process may have
        written it). Unlike :meth:`get` it does not index or touch the blob.
        """
        hkey = _hash_key(namespace, key)
        row = self._conn().execute(
            "SELECT blob, expires FROM entries WHERE hkey=?", (hkey,)
        ).fetchone()
        path = self.blob_dir / row[0] if row is not None else self._blob_path(hkey)
        in_fallback = False
        if self.fallback_dir is not None and not path.exists():
            fb = self._fallback_path(path)
            if fb is not None:
                path, in_fallback = fb, True               # read-only look at the fallback copy
        try:
            # a fallback read takes one of the node's _fallback_slot()s, as _promote's
            with (_fallback_slot() if in_fallback else contextlib.nullcontext()):
                header = _read_header(path)
                expires = _effective_expires(namespace, header, row[1] if row is not None else _NO_ROW,
                                             lambda: path.stat().st_mtime)
        except (FileNotFoundError, CorruptBlob):
            return False
        return not _expired(expires)

    def get(self, namespace: str, key: str) -> Optional[bytes]:
        hit = self._load(namespace, key)
        return hit[0] if hit is not None else None

    def get_with_expiry(self, namespace: str, key: str) -> Optional[Tuple[bytes, Optional[float]]]:
        """``(payload, expires)`` for a live entry (``expires``: epoch seconds, ``None`` = never)."""
        hit = self._load(namespace, key)
        return (hit[0], hit[2]) if hit is not None else None

    def get_meta(self, namespace: str, key: str) -> Optional[Dict]:
        hkey = _hash_key(namespace, key)
        row = self._conn().execute(
            "SELECT meta, expires FROM entries WHERE hkey=?", (hkey,)
        ).fetchone()
        if row is not None and not _expired(row[1]):
            return json.loads(row[0]) if row[0] else {}
        # No live row of ours: the blob header carries the writer's meta.
        hit = self._load(namespace, key)
        if hit is None:
            return None
        return hit[1] or {}

    def _load(self, namespace: str, key: str) -> Optional[Tuple[bytes, Optional[dict], Optional[float]]]:
        """``(payload, meta, expires)`` for a live entry, indexing it locally; else ``None``.

        Blob filenames are a deterministic hash of (namespace, key) -- not of
        who wrote them -- so another process sharing this blob_dir may already
        have fetched this exact entry even though it never went through THIS
        process's own index. The blob is therefore always the thing consulted,
        and its header decides whether it is still live.
        """
        hkey = _hash_key(namespace, key)
        conn = self._conn()
        row = conn.execute(
            "SELECT blob, size, expires, meta, last_access FROM entries WHERE hkey=?", (hkey,)
        ).fetchone()
        path = self.blob_dir / row[0] if row is not None else self._blob_path(hkey)
        if self.fallback_dir is not None:
            self._promote(path)                       # a fallback-only blob is copied here first
        try:
            with open(path, "rb") as f:
                header = _read_header_from(f)
                data = f.read()
            expires = _effective_expires(namespace, header, row[2] if row is not None else _NO_ROW,
                                         lambda: path.stat().st_mtime)
        except (FileNotFoundError, CorruptBlob) as e:
            # A damaged blob is a miss: the re-fetch's put() replaces it atomically.
            if isinstance(e, CorruptBlob):
                logger.warning(f"cache blob {path} unreadable, treated as a miss: {e}")
            if row is not None:
                self._drop_rows([hkey])
            return None
        if header is not None:
            meta = header.get("meta")
        else:
            meta = json.loads(row[3]) if row is not None and row[3] else None
        if _expired(expires):
            if header is None:
                # Only our own old row says so, and a legacy blob has no word of its own:
                # forget the row (re-indexed below with no lifetime) and keep serving the blob.
                expires = None
            else:
                self._drop_rows([hkey])
                path.unlink(missing_ok=True)
                return None
        # A legacy non-immutable blob's lifetime is its mtime, so touching it
        # would extend that; only header-bearing and immutable blobs are touched.
        if self.shared and (header is not None or namespace in _IMMUTABLE_NAMESPACES):
            self._touch(path)
        blob_rel = str(path.relative_to(self.blob_dir))
        meta_json = json.dumps(meta) if meta is not None else None
        now = _now()
        if row is None or tuple(row[:4]) != (blob_rel, len(data), expires, meta_json):
            # Missing, or the blob changed under our row (another process
            # rewrote it): re-sync, which keeps ``get_meta``'s row shortcut right.
            self._best_effort(conn, """
                    INSERT INTO entries
                      (hkey, namespace, key, blob, size, created, last_access, expires, meta)
                    VALUES (?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(hkey) DO UPDATE SET
                      blob=excluded.blob, size=excluded.size, last_access=excluded.last_access,
                      expires=excluded.expires, meta=excluded.meta;
                    """, (hkey, namespace, key, blob_rel, len(data), now, now, expires, meta_json))
        elif now - row[4] >= _ACCESS_INTERVAL:
            self._best_effort(conn, "UPDATE entries SET last_access=? WHERE hkey=?", (now, hkey))
        return data, meta, expires

    def _best_effort(self, conn: sqlite3.Connection, sql: str, params, busy_ms: int = 500) -> None:
        """An index write on the READ path (the LRU bump, a re-sync): waits at most ``busy_ms`` for the write lock
        and is skipped if it is taken, so a read never fails, or stalls for busy_timeout, over bookkeeping. The data
        was already read; a skipped bump only makes this entry look older to gc."""
        try:
            conn.execute(f"PRAGMA busy_timeout={int(busy_ms)};")
            with self._writing(conn):
                conn.execute(sql, params)
                conn.commit()
        except sqlite3.OperationalError as e:
            logger.debug(f"cache index bookkeeping skipped: {e}")
        finally:
            try:
                conn.execute("PRAGMA busy_timeout=30000;")
            except sqlite3.Error:
                pass

    @staticmethod
    def _touch(path: Path) -> None:
        """Bump ``path``'s mtime if older than ``_TOUCH_INTERVAL`` (gc_shared's LRU signal)."""
        try:
            now = _now()
            if path.stat().st_mtime < now - _TOUCH_INTERVAL:
                os.utime(path, (now, now))
        except OSError:          # vanished, or a read-only shared dir
            pass

    def put(
        self,
        namespace: str,
        key: str,
        data: bytes,
        meta: Optional[Dict] = None,
        ttl: Optional[float] = None,
    ) -> None:
        """Store ``data``; ``ttl=None`` means it never expires (LRU GC aside)."""
        hkey = _hash_key(namespace, key)
        path = self._blob_path(hkey)
        path.parent.mkdir(parents=True, exist_ok=True)
        expires = _now() + ttl if ttl is not None else None
        raw = _pack(data, expires, meta)
        # Atomic write. The temp name carries pid+tid because two processes (or
        # threads) writing the *same* key would otherwise share one temp file and
        # interleave their bytes before the rename.
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        blob_rel = str(path.relative_to(self.blob_dir))
        conn = self._conn()
        with self._writing(conn):
            conn.execute(
                """
                INSERT INTO entries
                  (hkey, namespace, key, blob, size, created, last_access, expires, meta)
                VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(hkey) DO UPDATE SET
                  blob=excluded.blob, size=excluded.size,
                  last_access=excluded.last_access, expires=excluded.expires,
                  meta=excluded.meta;
                """,
                (
                    hkey, namespace, key, blob_rel, len(data),
                    _now(), _now(), expires,
                    json.dumps(meta) if meta is not None else None,
                ),
            )
            conn.commit()
        if self.max_bytes is not None:
            self._since_gc += len(data)
            # Only look at the real total once enough has accumulated to matter.
            if self._since_gc >= max(1, self.max_bytes // 10):
                self.gc()
        if self.shared_max_bytes is not None:
            self._since_shared_gc += len(data)
            if self._since_shared_gc >= max(1, self.shared_max_bytes // 10):
                self._gc_shared_async()

    def delete(self, namespace: str, key: str) -> None:
        hkey = _hash_key(namespace, key)
        conn = self._conn()
        row = conn.execute(
            "SELECT blob FROM entries WHERE hkey=?", (hkey,)
        ).fetchone()
        self._drop_rows([hkey])
        if row is not None:
            try:
                (self.blob_dir / row[0]).unlink()
            except FileNotFoundError:
                pass

    def purge_expired(self) -> int:
        """Drop index rows past their ``expires``; returns rows dropped.

        A row's blob is removed only if the blob itself says it is expired
        (its header): with a shared blob_root, another process may have
        rewritten it with a fresh TTL since, and a legacy blob (no header) has
        no lifetime of its own, so the row's lapse never removes it.
        """
        rows = self._conn().execute(
            "SELECT hkey, namespace, blob, expires FROM entries "
            "WHERE expires IS NOT NULL AND expires < ?",
            (_now(),),
        ).fetchall()
        if not rows:
            return 0
        self._drop_rows([r[0] for r in rows])
        for _, namespace, blob_rel, _ in rows:
            path = self.blob_dir / blob_rel
            try:
                header = _read_header(path)
            except FileNotFoundError:
                continue
            except CorruptBlob:
                path.unlink(missing_ok=True)    # unreadable by anyone: nothing to keep
                continue
            if header is not None and _expired(header.get("expires")):
                path.unlink(missing_ok=True)
        return len(rows)

    def _drop_rows(self, hkeys) -> None:
        conn = self._conn()
        with self._writing(conn):
            conn.executemany("DELETE FROM entries WHERE hkey=?", [(h,) for h in hkeys])
            conn.commit()

    def total_bytes(self) -> int:
        return self._conn().execute(
            "SELECT COALESCE(SUM(size), 0) FROM entries"
        ).fetchone()[0]

    def gc(self, batch: int = 256) -> int:
        """Purge expired entries, then evict least-recently-accessed ones
        until under ``max_bytes``.

        Pulls candidates in batches rather than materializing the whole table,
        and commits each batch in one transaction. Returns entries evicted.

        With a shared blob root only the index rows are dropped: another
        process may be using the blob, and :func:`gc_shared` bounds the
        directory itself.
        """
        self.purge_expired()
        if self.max_bytes is None:
            return 0
        conn = self._conn()
        self._since_gc = 0
        total = self.total_bytes()
        if total <= self.max_bytes:
            return 0
        evicted = 0
        while total > self.max_bytes:
            rows = conn.execute(
                "SELECT hkey, blob, size FROM entries "
                "ORDER BY last_access ASC LIMIT ?", (batch,)
            ).fetchall()
            if not rows:
                break
            doomed = []
            for hkey, blob_rel, size in rows:
                doomed.append((hkey, blob_rel))
                total -= size
                evicted += 1
                if total <= self.max_bytes:
                    break
            with self._writing(conn):
                conn.executemany(
                    "DELETE FROM entries WHERE hkey=?", [(h,) for h, _ in doomed]
                )
                conn.commit()
            if self.shared:
                continue
            for _, blob_rel in doomed:
                try:
                    (self.blob_dir / blob_rel).unlink()
                except FileNotFoundError:
                    pass
        return evicted

    def gc_shared(self) -> Optional[dict]:
        """Owner-only sweep of the shared blob dir down to ``shared_max_bytes``, now.

        Returns the sweep's stats, or ``None`` if not the owner or a sweep is
        already running in this process. Opening the store and ``put`` start
        the sweep in the background instead (:meth:`_gc_shared_async`).
        """
        if self.shared_max_bytes is None:
            return None
        if not self._shared_gc_lock.acquire(blocking=False):
            return None
        return self._sweep_and_release()

    def _gc_shared_async(self) -> None:
        """Start an owner sweep on a daemon thread, unless one is running."""
        if self.shared_max_bytes is None:
            return
        if not self._shared_gc_lock.acquire(blocking=False):
            return
        self._since_shared_gc = 0

        def run():
            try:
                self._sweep_and_release()
            except Exception as e:  # noqa: BLE001 - a sweep must never take the process down
                logger.warning(f"gc_shared {self.blob_dir} failed: {e!r}")

        t = threading.Thread(target=run, name="eodata-gc-shared", daemon=True)
        self._shared_gc_thread = t
        t.start()

    def wait_shared_gc(self, timeout: Optional[float] = None) -> bool:
        """Wait for a background sweep; True when none is running any more."""
        t = self._shared_gc_thread
        if t is None:
            return True
        t.join(timeout)
        return not t.is_alive()

    def _sweep_and_release(self) -> dict:
        """Run the sweep; the caller holds ``_shared_gc_lock``, released here."""
        try:
            self._since_shared_gc = 0
            stats = gc_shared(self.blob_dir.parent, self.shared_max_bytes)
        finally:
            self._shared_gc_lock.release()
        logger.info(
            f"gc_shared {self.blob_dir}: {stats['bytes_before']} -> "
            f"{stats['bytes_after']} B (expired {stats['expired']}, evicted "
            f"{stats['evicted']}, tmp {stats['tmp_removed']})"
        )
        return stats


def gc_shared(blob_root: os.PathLike | str, max_bytes: int, *,
              tmp_grace_s: float = 3600.0,
              recent_grace_s: float = 3600.0) -> dict:
    """Bound a shared blob directory by file mtime; safe while others use it.

    1. Temp files of writers that crashed (older than ``tmp_grace_s``) go.
    2. Blobs whose header says they expired go. Legacy blobs carry no
       namespace, so they are left to step 3.
    3. If still over ``max_bytes``, the oldest-mtime blobs go until under,
       sparing anything modified in the last ``recent_grace_s``.

    Blobs modified within ``recent_grace_s`` cannot be evicted, so their
    headers are not read: one that already expired goes on a later sweep.

    A process whose blob vanishes just misses and re-fetches it (``_load``
    drops its index row). ``blob_root`` is the directory holding ``blobs/``.
    """
    blob_dir = Path(blob_root) / "blobs"
    now = _now()
    stats = dict(scanned=0, bytes_before=0, bytes_after=0,
                 expired=0, evicted=0, tmp_removed=0)
    live = []                                   # (mtime, size, path)
    try:
        shards = [e for e in os.scandir(blob_dir) if e.is_dir()]
    except FileNotFoundError:
        return stats
    for shard in shards:
        try:
            entries = list(os.scandir(shard.path))
        except FileNotFoundError:
            continue
        for e in entries:
            try:
                st = e.stat()
            except FileNotFoundError:
                continue
            stats["scanned"] += 1
            stats["bytes_before"] += st.st_size
            path = Path(e.path)
            if e.name.endswith(".tmp"):
                if st.st_mtime < now - tmp_grace_s:
                    path.unlink(missing_ok=True)
                    stats["tmp_removed"] += 1
                else:
                    live.append((st.st_mtime, st.st_size, None))   # counted, never evicted
                continue
            if st.st_mtime >= now - recent_grace_s:
                live.append((st.st_mtime, st.st_size, path))
                continue
            try:
                header = _read_header(path)
            except FileNotFoundError:
                continue
            except (OSError, CorruptBlob):
                header = None                   # unreadable header: treat as legacy
            # Legacy blobs carry no namespace and are left to step 3.
            if header is not None and _expired(header.get("expires")):
                path.unlink(missing_ok=True)
                stats["expired"] += 1
                continue
            live.append((st.st_mtime, st.st_size, path))
    total = sum(size for _, size, _ in live)
    if total > max_bytes:
        live.sort(key=lambda t: t[0])
        for mtime, size, path in live:
            if total <= max_bytes:
                break
            if path is None or mtime >= now - recent_grace_s:
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            total -= size
            stats["evicted"] += 1
    stats["bytes_after"] = total
    return stats

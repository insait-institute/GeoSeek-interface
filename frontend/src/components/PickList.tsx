import { useEffect, useState } from "react";
import { api, isPartly, isSolved, type AttemptRow, type BestAttempt, type Overall, type SessionState, describeBest, timeOk, timeText, windowText, normAnswer, type Score } from "../api";
import { useStore } from "../store";
import Info from "./Info";
import GuideButton from "./GuideButton";
import Scoreboard from "./Scoreboard";

const Sel = ({ label, value, options, onChange }: { label: string; value: string; options: string[]; onChange: (v: string) => void }) => (
  <label className="flex flex-col gap-1 text-[10px] uppercase tracking-[.12em] font-semibold" style={{ color: "var(--fg-faint)" }}>{label}
    <select className="field normal-case tracking-normal font-normal text-[13px] min-w-[7rem]" value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="">any</option>{options.map((o) => <option key={o} value={o}>{o.replace(/_/g, " ")}</option>)}</select></label>);

export default function PickList() {
  const { list, filters, setFilters, loadList, openPair, openRandom, session_id, newSession, config, importLog, name, setName, resumeByName, setShowWelcome } = useStore();
  const [nameDraft, setNameDraft] = useState("");
  useEffect(() => { setNameDraft(name ?? ""); }, [name]);
  const [note, setNote] = useState<string | null>(null);
  const [overall, setOverall] = useState<Overall | null>(null);
  const [mine, setMine] = useState<SessionState | null>(null);
  const [bestByName, setBestByName] = useState<Record<string, BestAttempt & { solved: boolean }> | null>(null);
  useEffect(() => { if (name) api.bestByName(name).then((r) => setBestByName(r.best)).catch(() => setBestByName(null)); else setBestByName(null); }, [name, list]);
  const [history, setHistory] = useState<AttemptRow[] | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  useEffect(() => { if (showHistory && session_id) api.attempts(session_id).then((r) => setHistory(r.attempts)).catch(() => undefined); }, [showHistory, session_id, list]);
  useEffect(() => { if (!list) void loadList(); }, [list, loadList]);
  useEffect(() => { api.stats().then((s) => setOverall(s.overall)).catch(() => undefined); }, [list]);
  useEffect(() => { if (session_id) api.session(session_id).then(setMine).catch(() => undefined); }, [session_id, list]);
  // no automatic refresh: the numbers reload when you come back from a case, change a filter, or press ↻
  const myResult = (eid: string) => {
    const p = mine?.played?.[eid];
    const bn = bestByName?.[eid];                    // best across all sessions under this name
    if (!p && !bn) return null;
    if (p && p.action === "skip" && !p.best && !bn) return <span className="chip">skipped</span>;
    const b = bn ?? p?.best; if (!b) return <span className="chip">played</span>;
    const sc = b.score; const solved = isSolved(sc); const partly = isPartly(sc);
    const tip = `your best${p ? ` of ${p.attempts} attempt${p.attempts === 1 ? "" : "s"}` : ""}${bn ? " across all your sessions" : ""} (attempt ${b.attempt}): cause "${b.answer?.cause_class?.replace(/_/g, " ") ?? "none"}"` +
      (sc.pin_km == null ? ", no pin" : sc.pin_km === 0 ? ", pin inside" : `, pin ${sc.pin_km} km off`) +
      `, ${timeText(sc)}` +
      `, ${sc.n_requests} requests. Ranking: right cause, then how close in date and place (weighted equally), then requests.`;
    return <span className="flex gap-1" title={tip} data-testid="you-cell">
      <span className={`chip ${solved ? "chip-ok" : partly ? "chip-warn" : sc.class_correct ? "chip-warn" : "chip-bad"}`}>{solved ? "solved" : partly ? "cause ✓ only" : sc.class_correct ? "guessed" : "not solved"}</span>
      <span className={`chip ${sc.day_error_days == null ? "" : timeOk(sc) ? "chip-ok" : "chip-warn"}`}>{timeText(sc)}</span>
      <span className={`chip ${sc.pin_km == null ? "" : sc.pin_km === 0 ? "chip-ok" : "chip-warn"}`}>{sc.pin_km == null ? "no pin" : sc.pin_km === 0 ? "place ✓" : `${sc.pin_km} km off`}</span>
      <span className="chip mono">{sc.n_requests} req</span>
      {p && p.attempts > 1 && <span className="chip" title={`best of ${p.attempts} attempts`}>best of {p.attempts}</span>}</span>;
  };
  const f = list?.filters;
  return (
    <div className="flex flex-col h-full">
      <div className="flex items-end gap-4 px-4 pt-3 pb-3 flex-wrap" style={{ background: "var(--bg-1)" }}>
        <div className="flex items-center gap-2 mr-2 self-center">
          <div className="w-7 h-7 rounded-lg" style={{ background: "radial-gradient(circle at 35% 35%, #8cc0ff, #2563eb 60%, #0b1e4a)", boxShadow: "0 0 0 1px rgba(94,162,255,.5), 0 6px 18px rgba(37,99,235,.4)" }} />
          <div><div className="text-[15px] font-semibold leading-tight">GeoSeek Explorer</div><div className="text-[10.5px]" style={{ color: "var(--fg-faint)" }}>find the cause from orbit</div></div>
          <GuideButton className="ml-1" title="search guide" />
          <button className="btn btn-ghost ml-0.5" onClick={() => setShowWelcome(true)} title="the introduction: goal, steps, sensors, scoring" data-testid="intro-btn">how to play</button>
        </div>
        <Sel label="effect class" value={filters.effect_class} options={f?.effect_classes ?? []} onChange={(v) => setFilters({ effect_class: v, cause_class: "" })} />
        <Sel label="played" value={filters.played} options={["played", "unplayed"]} onChange={(v) => setFilters({ played: v })} />
        <button className="btn btn-primary ml-auto whitespace-nowrap px-4 py-2" onClick={() => void openRandom()} disabled={!name} title={name ? "a case nobody has tried yet, then unsolved ones with the fewest tries; never a solved one or one you gave a verdict on (skipped ones come back); the same rule drives next pair" : "type your name first"} data-testid="random">▶ random unplayed</button>
      </div>
      {!name && (
        <div className="mx-4 mb-2 px-3 py-2 rounded-lg text-[12.5px] flex items-center gap-2" style={{ background: "var(--effect-bg, rgba(96,165,250,.12))", border: "1px solid var(--effect)", color: "var(--fg)" }} data-testid="name-gate">
          <span>👋 <b>Type your name below and press Enter to start.</b> Every answer you confirm is saved under it, and it lets you resume from any browser.</span>
        </div>
      )}
      <div className="px-4 pb-2 text-[11px] leading-5 flex flex-wrap items-center gap-x-2 gap-y-1" style={{ background: "var(--bg-1)", color: "var(--fg-faint)" }} data-testid="session-box">
        <span className="flex items-center gap-1.5">
          <span style={{ color: "var(--fg-dim)" }}>you are</span>
          <input className="field w-40 py-0.5 text-[12px]" placeholder="your name (required)" value={nameDraft} onChange={(e) => setNameDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && nameDraft.trim()) void setName(nameDraft).then(() => setNote(`votes go to ${nameDraft.trim()}'s file`)).catch((err) => setNote(String(err))); }} data-testid="name-input" />
          {nameDraft.trim() && nameDraft.trim() !== (name ?? "") && <button className="btn py-0.5" onClick={() => void setName(nameDraft).then(() => setNote(`votes go to ${nameDraft.trim()}'s file`)).catch((err) => setNote(String(err)))} data-testid="name-save">save</button>}
          {nameDraft.trim() && <button className="underline decoration-dotted hover:text-zinc-200 whitespace-nowrap" title="switch to this name's latest session (another browser, another day)" onClick={() => void resumeByName(nameDraft).then(setNote).catch(() => setNote(`no session named ${nameDraft.trim()} yet`))} data-testid="name-resume">resume by name</button>}
        </span>
        <span>· session <span className="mono" style={{ color: "var(--fg-dim)" }}>{session_id}</span>{name ? "" : ", kept in this browser"} · provider {config?.provider} ·</span>
        <a className="underline decoration-dotted hover:text-zinc-200" href={`/api/session/${session_id}/export`} title="download your progress as one JSONL file">export progress</a>
        <label className="underline decoration-dotted cursor-pointer hover:text-zinc-200" title="load a progress file exported earlier, on this or another browser">import progress
          <input type="file" accept=".jsonl,.txt,application/x-ndjson" className="hidden" data-testid="import-file"
            onChange={async (e) => { const fl = e.target.files?.[0]; if (!fl) return; try { setNote(await importLog(await fl.text())); } catch (err) { setNote(String(err)); } e.target.value = ""; }} /></label>
        <button className="underline decoration-dotted hover:text-zinc-200" onClick={() => void newSession()} title="start over with an empty session">new session</button>
        {note && <span style={{ color: "var(--ok)" }} data-testid="import-note">{note}</span>}
      </div>
      <Scoreboard mine={mine} overall={overall} config={config} />
      <div className="text-[11px] px-4 py-1.5 flex items-center gap-4" style={{ color: "var(--fg-faint)" }}>
        <span>{list ? `${list.rows.length} records` : "…"}</span>
        <button className="underline decoration-dotted hover:text-zinc-200" onClick={() => void loadList()} title="reload the numbers (they never refresh on their own)" data-testid="refresh">↻ refresh</button>
        <button className="underline decoration-dotted hover:text-zinc-200" onClick={() => setShowHistory((v) => !v)} data-testid="history-toggle">{showHistory ? "hide my attempts" : "my attempts"}</button>
        {showHistory && <a className="underline decoration-dotted hover:text-zinc-200" href={`/api/session/${session_id}/attempts`} target="_blank" rel="noreferrer">as JSON</a>}
      </div>
      {showHistory && (
        <div className="px-4 pb-3" data-testid="history">
          {!history || history.length === 0 ? <div className="text-xs" style={{ color: "var(--fg-faint)" }}>no finished attempts yet</div> : (
            <table className="w-full text-[12px] card overflow-hidden">
              <thead className="text-left text-[10px] uppercase tracking-[.12em] font-semibold [&_th]:px-2 [&_th]:py-1.5" style={{ color: "var(--fg-faint)", background: "var(--bg-1)" }}>
                <tr><th>when</th><th>case</th><th>attempt</th><th>result</th><th>requests</th><th>pin</th><th>time</th><th>your answer</th></tr></thead>
              <tbody>{history.map((h, i) => (
                <tr key={i} className="[&_td]:px-2 [&_td]:py-1" style={{ borderTop: "1px solid var(--line)" }}>
                  <td className="mono text-[11px]" style={{ color: "var(--fg-dim)" }}>{new Date(h.finished_at ?? h.opened_at).toLocaleString()}</td>
                  <td className="mono text-[11px]"><button className="underline decoration-dotted" onClick={() => void openPair(h.code)}>{h.code}</button></td>
                  <td>{h.attempt}{h.attempt > 1 && <span className="chip chip-warn ml-1">retry</span>}{h.best && <span className="chip chip-ok ml-1" title="your best attempt on this case">best</span>}</td>
                  <td>{h.outcome === "skip" ? <span className="chip">skipped</span> : h.class_correct ? <span className={`chip ${h.n_requests > 0 && timeOk(h as unknown as Score) && h.pin_km === 0 ? "chip-ok" : "chip-warn"}`}>{h.n_requests === 0 ? "guessed" : timeOk(h as unknown as Score) && h.pin_km === 0 ? "solved" : "cause ✓ only"}</span> : <span className="chip chip-bad">not solved</span>}</td>
                  <td className="mono">{h.n_requests}</td>
                  <td>{h.pin_km == null ? "—" : h.pin_km === 0 ? "inside" : `${h.pin_km} km`}</td>
                  <td>{h.day_error_days == null ? "—" : timeText(h as unknown as Score)}</td>
                  <td style={{ color: "var(--fg-dim)" }}>{h.answer?.cause_class?.replace(/_/g, " ") ?? "—"}{h.answer ? ` · ${windowText(normAnswer(h.answer))}` : ""}</td>
                </tr>))}</tbody>
            </table>)}
        </div>)}
      <div className="overflow-auto flex-1">
        <table className="w-full text-[13px]">
          <thead className="sticky top-0 text-left text-[10px] uppercase tracking-[.12em] font-semibold [&_th]:px-2 [&_th]:py-2 [&_th]:whitespace-nowrap" style={{ background: "var(--bg)", color: "var(--fg-faint)", boxShadow: "inset 0 -1px 0 var(--line)" }}>
            <tr><th className="pl-4">case</th><th>effect class</th>
              <th style={{ color: "var(--effect)" }} title="your best attempt on this case: right cause first, then how close in date and place (weighted equally: a week off counts like 10 km off), then fewest requests">you (best)</th>
              <th style={{ color: "var(--act)" }} title="all players: tries so far · solved">everyone: tries · solved</th><th style={{ color: "var(--act)" }} title="best first attempt by anyone so far: right cause first, then how close in date and place (weighted equally), then fewest requests">best first try</th><th style={{ color: "var(--act)" }} title="average requests over solved tries">avg to solve</th><th style={{ color: "var(--act)" }} title="average requests over all tries">avg per try</th><th></th></tr></thead>
          <tbody>{list?.rows.map((r) => (
            <tr key={r.code} className="row-hover [&_td]:px-2 [&_td]:py-1.5" style={{ borderTop: "1px solid var(--line)" }} data-testid="row">
              <td className="pl-4 mono text-xs" style={{ color: "var(--fg-dim)" }} title="case code (the real id is shown after your verdict)">{r.code}</td><td><span className="chip chip-effect">{r.effect_class.replace(/_/g, " ")}</span></td>
              <td className="whitespace-nowrap">{myResult(r.code)}</td>
              <td className="mono text-xs">{r.opened && <span className="chip chip-warn mr-1" title="another player has this case open right now">open now</span>}{r.stats ? <span style={{ color: r.stats.ever_solved ? "var(--ok)" : "var(--fg-dim)" }}>{r.stats.tries} · {r.stats.solved}{r.stats.ever_solved ? " ✓" : ""}</span> : <span style={{ color: "var(--fg-faint)" }}>—</span>}</td>
              <td className="mono text-xs whitespace-nowrap" title={r.stats?.best?.reviewer ? `by ${r.stats.best.reviewer}` : undefined} style={{ color: r.stats?.best?.solved ? "var(--ok)" : undefined }}>{describeBest(r.stats?.best)}</td><td className="mono text-xs">{r.stats?.avg_requests_solved ?? ""}</td><td className="mono text-xs">{r.stats?.avg_requests_per_try ?? ""}</td>
              <td className="pr-4 text-right"><button className="btn py-1" onClick={() => void openPair(r.code)} disabled={!name} title={name ? "" : "type your name first"}>open</button></td></tr>))}</tbody>
        </table>
      </div>
      <Info />
    </div>
  );
}

import { isPartly, isSolved, type AppConfig, type Overall, type SessionState } from "../api";

const Tile = ({ k, v, hint }: { k: string; v: string | number; hint?: string }) => (
  <div className="stat" title={hint}><div className="k">{k}</div><div className="v">{v}</div></div>);

/** Personal and global numbers, side by side. A try = one confirmed answer; solved = cause, date and place all right after ≥ 1 image. */
export default function Scoreboard({ mine, overall, config }: { mine: SessionState | null; overall: Overall | null; config: AppConfig | null }) {
  const server = config?.mode === "server";
  const all = Object.values(mine?.attempts ?? {}).flat().filter((a) => a.finished);
  const tries = all.filter((a) => a.finished === "reveal" && a.score).map((a) => ({ score: a.score!, n: a.n }));
  const solved = tries.filter((p) => isSolved(p.score));
  const partly = tries.filter((p) => isPartly(p.score)).length;
  const guessed = tries.filter((p) => p.score.class_correct && (p.score.n_requests ?? 0) === 0).length;
  const retries = tries.filter((p) => p.n > 1).length;
  const skipped = all.filter((a) => a.finished === "skip").length;
  const avg = (xs: number[]) => (xs.length ? (xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1) : "—");
  const best = solved.length ? Math.min(...solved.map((p) => p.score.n_requests ?? 0)) : "—";
  return (
    <div className="flex flex-wrap gap-x-10 gap-y-3 px-4 py-3" style={{ borderBottom: "1px solid var(--line)", background: "var(--bg-1)" }} data-testid="scoreboard">
      <div>
        <div className="text-[10.5px] uppercase tracking-[.12em] font-semibold mb-1.5" style={{ color: "var(--effect)" }}>You <span className="normal-case tracking-normal font-normal" style={{ color: "var(--fg-faint)" }}>· this session</span></div>
        <div className="flex gap-1.5" data-testid="mine">
          <Tile k="tries" v={tries.length} hint="confirmed answers, all attempts" />
          <Tile k="solved" v={solved.length} hint="all three right: cause, date inside the window, pin inside the footprint (after at least one image)" />
          <Tile k="partly" v={partly} hint="right cause, but the date or the place was off" />
          <Tile k="guessed" v={guessed} hint="right cause without requesting any image" />
          <Tile k="retries" v={retries} hint="attempts after the first on a case: practice, not in the global benchmark" />
          <Tile k="skipped" v={skipped} />
          <Tile k="best" v={best} hint="fewest requests in a solved attempt" />
          <Tile k="avg to solve" v={avg(solved.map((p) => p.score.n_requests ?? 0))} hint="average requests over your solved attempts" />
          <Tile k="avg per try" v={avg(tries.map((p) => p.score.n_requests ?? 0))} hint="average requests over all your attempts" />
        </div>
      </div>
      <div>
        <div className="text-[10.5px] uppercase tracking-[.12em] font-semibold mb-1.5" style={{ color: "var(--act)" }}>{server ? "Everyone" : "This machine"}</div>
        <div className="flex gap-1.5" data-testid="overall">
          <Tile k="cases tried" v={overall?.cases_tried ?? 0} />
          <Tile k="cases solved" v={overall?.cases_solved ?? 0} hint="solved by anyone at least once" />
          <Tile k="tries" v={overall?.tries ?? 0} />
          <Tile k="solved" v={overall?.solved ?? 0} hint="tries with all three right" />
          <Tile k="success" v={overall?.solve_rate != null ? Math.round(overall.solve_rate * 100) + "%" : "—"} hint="solved tries / all tries" />
          <Tile k="avg to solve" v={overall?.avg_requests_solved ?? "—"} hint="average requests over all solved tries" />
        </div>
      </div>
    </div>
  );
}

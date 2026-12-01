import { useStore } from "../store";
import { describeBest, isSolved, timeOk, windowText } from "../api";

export default function RevealPanel() {
  const { reveal, score, next, answer, pairStats, attempt, counted, retry, personalBest } = useStore();
  if (!reveal) return null;
  const c = reveal.cause;
  return (
    <div className="panel" data-testid="reveal-panel">
      <h2 className="flex justify-between"><span>Verdict · attempt {attempt}</span>{!counted && <span className="chip chip-warn normal-case tracking-normal">retry · practice only</span>}</h2>
      {score && (
        <div className="flex flex-col gap-1 mb-3 text-xs" data-testid="score">
          <div className={`verdict ${score.class_correct == null ? "verdict-mute" : score.class_correct ? "verdict-ok" : "verdict-bad"}`}>
            <b>Cause:</b> {score.class_correct == null ? "not answered" : score.class_correct ? "✓ correct" : "✗ wrong"} — it was <b>{reveal.cause_class.replace(/_/g, " ")}</b>
            {answer.cause_class && answer.cause_class !== reveal.cause_class && <span> (you said {answer.cause_class.replace(/_/g, " ")})</span>}
          </div>
          <div className={`verdict ${score.pin_km == null ? "verdict-mute" : score.pin_km === 0 ? "verdict-ok" : score.pin_km <= 10 ? "verdict-warn" : "verdict-bad"}`}>
            <b>Place:</b> {score.pin_km == null ? "no pin placed" : score.pin_km === 0 ? "✓ your pin is inside the cause footprint" : `✗ your pin is ${score.pin_km} km from the cause footprint`} — the red outline shows where it was
          </div>
          <div className={`verdict ${score.day_error_days == null ? "verdict-mute" : timeOk(score) ? "verdict-ok" : score.day_error_days <= 3 && (score.window_excess_days ?? 0) <= 30 ? "verdict-warn" : "verdict-bad"}`} data-testid="verdict-time">
            <b>Time:</b> {score.day_error_days == null ? "no window given"
              : score.day_error_days > 0 ? `✗ your window ${windowText(answer)} misses the cause window by ${score.day_error_days} day${score.day_error_days === 1 ? "" : "s"}`
              : (score.window_excess_days ?? 0) === 0 ? `✓ your window ${windowText(answer)} is inside the cause window`
              : timeOk(score) ? `✓ your window ${windowText(answer)} covers the cause window (${score.window_excess_days} day${score.window_excess_days === 1 ? "" : "s"} wider than it)`
              : `~ your window ${windowText(answer)} covers the cause window but is ${score.window_excess_days} days wider than it — too loose to count as solved`}
            {" "}— it happened {c.time_start === c.time_end ? `on ${c.time_start}` : `${c.time_start} → ${c.time_end}`}
          </div>
          <div className="verdict verdict-mute">
            {answer.confidence != null && <span data-testid="verdict-confidence"><b>Your confidence:</b> {answer.confidence}/10 · </span>}<b>Requests:</b> {score.n_requests}{score.area_km2 != null ? ` · ${score.area_km2 >= 100 ? Math.round(score.area_km2).toLocaleString() : score.area_km2} km² asked` : ""}{pairStats?.min_requests != null ? ` · best by anyone ${pairStats.min_requests} · average to solve ${pairStats.avg_requests_solved}` : ""}
          </div>
        </div>)}
      {pairStats && score && <div className="card text-[11px] mb-3 p-2.5" style={{ color: "var(--fg-dim)" }} data-testid="pair-stats">
        <div><span style={{ color: "var(--effect)" }} className="font-semibold">you:</span> {isSolved(score) ? `solved in ${score.n_requests} request${score.n_requests === 1 ? "" : "s"}: cause, time and place all right` : score.class_correct && score.n_requests > 0 ? `cause right, but ${!timeOk(score) ? "the time" : ""}${score.day_error_days !== 0 && score.pin_km !== 0 ? " and " : ""}${score.pin_km !== 0 ? "the place" : ""} off: partly right, not solved` : score.class_correct ? "right class, but no image requested (counts as a guess)" : "not solved"}
          {personalBest && <span className="chip chip-ok ml-1" title="ranked by right cause, then how close in date and place (weighted equally), then fewest requests">your best on this case</span>}
          {pairStats.min_requests != null && score.class_correct && score.n_requests > 0 && (score.n_requests <= pairStats.min_requests ? <span style={{ color: "var(--act)" }}> · that is the best so far</span> : <span> · best so far is {pairStats.min_requests}</span>)}</div>
        <div><span style={{ color: "var(--act)" }} className="font-semibold">this case, all players:</span> {pairStats.tries} tr{pairStats.tries === 1 ? "y" : "ies"}, {pairStats.solved} solved{pairStats.min_requests != null ? ` · ${pairStats.avg_requests_solved} requests on average to solve` : ""} · {pairStats.avg_requests_per_try} requests per try{pairStats.best ? <> · best first try so far: <span style={{ color: pairStats.best.solved ? "var(--ok)" : "var(--fg)" }}>{describeBest(pairStats.best)}</span>{pairStats.best.reviewer ? ` (${pairStats.best.reviewer})` : ""}</> : null}</div></div>}
      <div className="card p-2.5 mb-3 text-xs flex flex-col gap-1.5">
        <div><span className="chip chip-cause mr-1.5">cause</span>{c.description}</div>
        <div className="mono text-[11px]" style={{ color: "var(--fg-faint)" }}>{c.time_start} → {c.time_end}{c.anchor_place ? ` · ${c.anchor_place}` : ""}{c.anchor_context ? `, ${c.anchor_context}` : ""}</div>
        <div><span className="chip chip-effect mr-1.5">effect</span>{reveal.effect.description}</div>
        <div className="text-[11px]" style={{ color: "var(--fg-dim)" }}><span style={{ color: "#a0522d" }}>●</span> brown dot = your start point (the effect point and day you were given) · <span style={{ color: "var(--effect)" }}>●</span> blue = the effect's recorded locations per observed day</div>
        <div><b>{reveal.title}</b> <span className="mono text-[10.5px]" style={{ color: "var(--fg-faint)" }}>{reveal.event_id}</span> · <a className="underline decoration-dotted" style={{ color: "var(--effect)" }} href={reveal.source_url} target="_blank" rel="noreferrer">source</a> · human verdict <span className={`chip ${reveal.data_type === "agreed" ? "chip-ok" : ""}`}>{reveal.data_type ?? "none"}</span></div>
      </div>
      <div className="flex items-center gap-2 flex-wrap">
        <button className="btn btn-primary px-4 py-2" onClick={() => void next()} data-testid="next" title="next case, any class">next <span className="kbd" style={{ color: "#fff", borderColor: "rgba(255,255,255,.4)", background: "transparent" }}>N</span></button>
        <button className="btn px-4 py-2" onClick={() => void next(true)} data-testid="next-same-verdict" title="next case of the same effect class">next same class <span className="kbd">M</span></button>
        <button className="btn" onClick={() => void retry()} data-testid="retry" title="play this case again: a new attempt in your history; retries are never counted in the global benchmark">↻ retry this case</button>
      </div>
    </div>
  );
}

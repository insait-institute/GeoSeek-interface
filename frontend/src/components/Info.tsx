import { useEffect } from "react";
import { SENSORS } from "../sensors";
import { useStore } from "../store";

const Row = ({ k, children }: { k: string; children: React.ReactNode }) => (
  <div className="grid grid-cols-[9rem_1fr] gap-3 py-1.5" style={{ borderBottom: "1px solid var(--line)" }}><div style={{ color: "var(--fg-dim)" }}>{k}</div><div>{children}</div></div>);

/** What a player wants to know, in one place. Opened from the (i) button; Esc or the backdrop closes it. */
export default function Info() {
  const show = useStore((s) => s.showInfo);
  const setShow = useStore((s) => s.setShowInfo);
  const config = useStore((s) => s.config);
  const setShowWelcome = useStore((s) => s.setShowWelcome);
  useEffect(() => {
    if (!show) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setShow(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [show, setShow]);
  if (!show) return null;
  return (
    <div className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center" onClick={() => setShow(false)} data-testid="info">
      <div className="fade-in rounded-2xl w-[780px] max-h-[85vh] overflow-auto p-6 text-sm" style={{ background: "var(--bg-1)", border: "1px solid var(--line-strong)", boxShadow: "0 30px 80px rgba(0,0,0,.6)" }} onClick={(e) => e.stopPropagation()}>
        <div className="flex justify-between items-start mb-3">
          <h2 className="text-lg font-semibold">Reference: what everything on screen means <button className="btn btn-ghost text-sm ml-2" onClick={() => { setShow(false); setShowWelcome(true); }}>show the introduction instead</button></h2>
          <button className="btn" onClick={() => setShow(false)}>close (Esc)</button>
        </div>
        <p className="mb-3 leading-relaxed" style={{ color: "var(--fg-dim)" }}>You are shown an <span className="text-blue-300">effect</span> seen from orbit: a one-line description with every name, date and
          direction removed, the point where it was seen and the day it was seen. That is all; nothing else about the effect is given. Find the <span className="text-red-300">cause</span>: request satellite pictures by
          sensor, area and day, move through space and time, then answer. Every request is logged in the same schema a model uses, so human and model searches compare.</p>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-1" style={{ color: "var(--fg-faint)" }}>The map</h3>
        <Row k="blue dot">where the effect was seen. Its footprint, and where it was on other days, are revealed only after your verdict, so nothing on the map hints at the cause.</Row>
        <Row k="blue mark (timeline)">the day the effect was seen, "day 0"; "● effect day" jumps back to it. Only that one day is given, never the effect's whole duration.</Row>
        <Row k="no dates, no coordinates">before your verdict every day is shown as a count from the effect day (day -3, effect day, day +12) and no latitude, longitude or date appears anywhere. A real date or place would let anyone who remembers the event, a person or a model, answer from memory instead of from the pictures. After the verdict the real dates show. Your actions are still logged with the real dates and places.</Row>
        <Row k="amber area">your request area. Right-click and drag anywhere on the map to draw it (or hold <span className="kbd">⇧ Shift</span> and drag with the left button), any rectangle; draw again to replace it. The map never rotates. (Under the hood a request is a square, the shape the model asks for: the server fetches the square around your rectangle and shows you only the rectangle.)</Row>
        <Row k="day badge (top)">the day whose pictures are on the map, counted from the effect day. ◀ ▶ or ← → step one day. You can travel anywhere in time: the timeline starts around the effect day and grows whenever you go past an end (◀◀ earlier / later ▶▶, or type any day number), back to the first satellite pictures.</Row>
        <Row k="sensor bar (bottom)">tick the sensors you want: <b>request</b> fetches each ticked sensor for the square on the day shown (sensors already fetched that day are skipped), and the map shows the pictures of the ticked sensors. Under each sensor: <span className="text-sky-300">scene</span> = the catalogue has a picture that day · <span className="text-red-300">no scene</span> · <span className="text-emerald-300">fetched</span> = already on the map · "not yet in orbit" = the sensor did not exist yet. Click a ticked sensor's name to bring its pictures to the front (amber ring = on top). Count = on this day / fetched in all.</Row>
        <Row k="blank map">there is no basemap on purpose: terrain, coastlines or rivers would give the place away. Only the pictures you request, the blue effect point, your area and your pin are drawn. The scale bar is always on, bottom-left.</Row>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-1" style={{ color: "var(--fg-faint)" }}>Requests</h3>
        <Row k="one request">one sensor × one area × one day, and only a picture received counts. A sensor the bar marks "no scene" for that day is not asked at all, and a request that comes back empty is logged but costs nothing. Cloudy scenes are served with their cloud %.</Row>
        <Row k="after the verdict">the case is locked, but you can keep fetching pictures to review it, with the same bar: they show on the map like any other and are logged, but never counted. To try the case again, use retry.</Row>
        <Row k="tick rows">under the timeline, one row per ticked sensor: a <b>red</b> tick is a day that sensor has a scene over your current box (it refreshes every time you draw or move the box), <b>green</b> a day you already fetched with this box, and a faint <b>white</b> tick (Sentinel-2, Landsat, radar) a day with a scene listed near the starting area but not known over your box. A day fetched with <b>another</b> box is <b>half green</b>: its lower half says what your current box has that day (red = a scene, white = listed near the starting area, empty = none). Right after you draw a box, a request waits a moment for these ticks before it is sent. <b>Click a row</b> to jump to that sensor's nearest scene; you can never land on a day it has nothing. <b>◀ scene / scene ▶</b> step to the previous / next scene over the ticked sensors, anywhere in the catalogue window already listed, and ask further out when nothing is known that way ("fetched only" restricts to green ticks). The strip is a <b>view</b> of fixed width: <b>＋ / －</b> or the mouse wheel zoom it around the day shown, <b>◀◀ / ▶▶</b> slide it, and jumping to a day outside it slides it there.</Row>
        <Row k="resolution">native until the square needs more than {config?.max_px ?? 1000} px on a side, then coarser (hover a sensor in the bar to see it for your square). Smaller square = sharper picture.</Row>
        <Row k="tick rows">under the timeline, one row per ticked sensor: a tick on every day with a scene over your square, for the whole timeline. Hover a tick for date, cloud, coverage.</Row>
        <Row k="progress">live fetches appear top-right with elapsed seconds; the first fetch of a scene downloads it (3–40 s), repeats come from the cache.</Row>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-1" style={{ color: "var(--fg-faint)" }}>Modalities</h3>
        {config && config.modalities.map((m) => { const s = SENSORS[m]; return <Row key={m} k={`${s.name} (${s.tech})`}>{s.what}. {s.sharpness}. Passes {s.revisit}. Works {s.where}. Ruined by {s.blockedBy}. Good for {s.goodFor}. <span style={{ color: "var(--fg-faint)" }}>(technical: {config.labels[m]}, first date {config.cutoffs[m]})</span></Row>; })}
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-1" style={{ color: "var(--fg-faint)" }}>Answer and score</h3>
        <Row k="class">the effect class's possible causes, with definitions from the taxonomy. "cannot tell" is allowed.</Row>
        <Row k="pin">click <i>pin the cause</i>, then the map. Required before you can confirm, unless you chose "cannot tell". Scored as distance to the cause footprint in km, 0 if inside.</Row>
        <Row k="when">when the cause happened: one day or a window of days (the pin stays a single point). It is the day shown on the map until you set days: step the map to the day you see the cause start and press <i>start = this day</i>, step on and press <i>end = this day</i>; or type the day numbers; or double-click the timeline where it starts, slide to where it ends, click to finish. Scored in days: how far your days are from the cause window (0 when they overlap) plus how many days wider than the cause window they are. "Days 1–3" when you saw the cause appear between day 1 and day 3 scores well; a year-wide window does not. Up to a week wider than the cause window still counts as solved.</Row>
        <Row k="reveal">shows the cause, its track in red, the source and the human verdict. Then <b>next pair</b> (N).</Row>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-1" style={{ color: "var(--fg-faint)" }}>Benchmark</h3>
        <Row k="local vs server">a checkout on your own machine runs in <b>local</b> mode: your attempts, votes and a benchmark of your own, all in the checkout folder. The shared app runs in <b>server</b> mode: everyone's first attempts form the global benchmark, votes land in the shared votes folder, and your name finds your progress from any browser. Only plays made on the server count globally; local plays never merge into it (importing a local file keeps your progress but adds nothing to the benchmark).</Row>
        <Row k="players">no accounts: each browser gets its own session automatically, and all sessions count. The list page shows two scoreboards, <b>You</b> and <b>Everyone</b>, and per case: tries so far · solved, the best first try by anyone so far (same ranking as your best), the average requests to solve, and the average over all tries. A try is one confirmed answer; solved = cause, date and place all right after at least one request; "partly" = cause right but date or place off.</Row>
        <Row k="random unplayed / next pair">both give you a case that <b>nobody has solved yet</b> (within your filters), preferring the ones with the fewest tries, so players spread over the corpus. Only when every matching case has been solved by someone do they fall back to the least-covered ones, and a note says so.</Row>
        <Row k="attempts and retries">every confirmed answer is an attempt. After the verdict you may <i>retry</i> a case as often as you like: each retry is a new attempt in your history with its own requests and verdict. Only a case's <b>first</b> attempt counts in the global benchmark, since from the second on you know the answer. "my attempts" on the list page lists every attempt per question: when, result, requests, pin, date, what you answered. The <b>you (best)</b> column shows your best attempt on each question, ranked by: right cause first, then how close in date and place (weighted equally: a week off counts like 10 km off), then fewest requests.</Row>
        <Row k="your name">required, no account. Type it on the list page and press Enter before playing: every answer you confirm is saved to a file under your name (the review record), your best per case is kept under it, and "resume by name" finds your latest session on any browser. Pick one spelling and keep it.</Row>
        <Row k="refresh">the list never refreshes on its own. The numbers reload when you return from a case, change a filter, or press ↻ refresh.</Row>
        <Row k="your progress">lives in your session (the id shown top-right of the list), kept by this browser. The list shows your result per pair and your totals. <i>export progress</i> downloads it as one file; <i>import progress</i> on any browser loads that file and continues from it. No account needed.</Row>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-1" style={{ color: "var(--fg-faint)" }}>Keys</h3>
        <Row k="right-drag">draw the request area on the map (any rectangle); ⇧ Shift + left-drag does the same</Row>
        <Row k="1–5">tick/untick a sensor (requested and shown)</Row>
        <Row k="← →">previous / next day</Row>
        <Row k="Enter">request</Row>
        <Row k="N">next pair</Row>
        <Row k="Esc">close this</Row>
      </div>
    </div>
  );
}

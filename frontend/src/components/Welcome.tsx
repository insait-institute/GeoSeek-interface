import { useEffect } from "react";
import { MODALITIES } from "../api";
import { SENSORS, STEPS } from "../sensors";
import { useStore } from "../store";

export const WELCOME_KEY = "geoseek_welcomed";

/** First-visit introduction for people who have never looked at a satellite image: the goal, the four steps, the
 * sensors in plain words, how scoring works. Re-openable from the list page and the help panel. */
export default function Welcome() {
  const show = useStore((s) => s.showWelcome);
  const setShow = useStore((s) => s.setShowWelcome);
  useEffect(() => {
    if (!show) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setShow(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [show, setShow]);
  if (!show) return null;
  const close = () => { try { localStorage.setItem(WELCOME_KEY, "1"); } catch { /* fine */ } setShow(false); };
  return (
    <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-6" onClick={close} data-testid="welcome">
      <div className="fade-in rounded-2xl w-[940px] max-w-[95vw] max-h-[90vh] overflow-auto p-7 text-[13.5px] leading-relaxed" style={{ background: "var(--bg-1)", border: "1px solid var(--line-strong)", boxShadow: "0 30px 80px rgba(0,0,0,.6)" }} onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 mb-2">
          <div className="w-9 h-9 rounded-xl" style={{ background: "radial-gradient(circle at 35% 35%, #8cc0ff, #2563eb 60%, #0b1e4a)", boxShadow: "0 0 0 1px rgba(94,162,255,.5), 0 6px 18px rgba(37,99,235,.4)" }} />
          <div><div className="text-xl font-semibold">Welcome to GeoSeek Explorer</div><div style={{ color: "var(--fg-dim)" }}>A detective game played with satellite pictures. No expertise needed.</div></div>
        </div>
        <p className="mt-3" style={{ color: "var(--fg-dim)" }}>
          Something was noticed from space: a smoke plume, a flooded valley, an oil streak on the sea, a drifting iceberg, a
          road with no traffic. <b style={{ color: "var(--fg)" }}>Your job is to find what caused it, where, and when</b>, by
          asking for satellite pictures and reading them. An AI model plays the same game with the same rules; your moves
          are recorded the same way so the two can be compared.
        </p>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-2" style={{ color: "var(--fg-faint)" }}>How a round goes</h3>
        <ol className="flex flex-col gap-2">
          {STEPS.map(([t, d], i) => <li key={t} className="flex gap-3"><span className="kbd mt-0.5">{i + 1}</span><span><b>{t}.</b> <span style={{ color: "var(--fg-dim)" }}>{d}</span></span></li>)}
        </ol>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-2" style={{ color: "var(--fg-faint)" }}>The five "cameras" you can ask for</h3>
        <table className="w-full text-[12.5px]">
          <thead><tr className="text-left text-[10px] uppercase tracking-[.12em]" style={{ color: "var(--fg-faint)" }}><th className="py-1 pr-3">sensor</th><th className="pr-3">what you get</th><th className="pr-3">how often</th><th className="pr-3">where it works</th><th>what ruins it</th></tr></thead>
          <tbody>{MODALITIES.map((m, i) => { const s = SENSORS[m]; return (
            <tr key={m} style={{ borderTop: "1px solid var(--line)" }}>
              <td className="py-1.5 pr-3 whitespace-nowrap"><span className="kbd mr-1.5">{i + 1}</span><b>{s.name}</b> <span style={{ color: "var(--fg-faint)" }}>{s.tech}</span></td>
              <td className="pr-3" style={{ color: "var(--fg-dim)" }}>{s.what}. {s.sharpness}.</td>
              <td className="pr-3 whitespace-nowrap" style={{ color: "var(--fg-dim)" }}>{s.revisit}</td>
              <td className="pr-3" style={{ color: "var(--fg-dim)" }}>{s.where}</td>
              <td style={{ color: "var(--fg-dim)" }}>{s.blockedBy}</td>
            </tr>); })}</tbody>
        </table>
        <p className="mt-2 text-[12.5px]" style={{ color: "var(--fg-dim)" }}>
          A satellite only photographs a place when it flies over it, so most days have no picture for a given sensor. The app tells
          you before you ask: under each sensor in the bar at the bottom it says <span style={{ color: "var(--effect)" }}>scene</span> (a picture exists
          that day) or <span style={{ color: "var(--bad)" }}>no scene</span>, and the green ticks under the timeline mark every day that
          has one in red; a tick turns green once you have fetched that picture. Asking on a day with no scene costs nothing and is not even sent.
        </p>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-2" style={{ color: "var(--fg-faint)" }}>How you are scored</h3>
        <ul className="flex flex-col gap-1" style={{ color: "var(--fg-dim)" }}>
          <li><b style={{ color: "var(--fg)" }}>Cause</b>: right or wrong. A case counts as <b style={{ color: "var(--fg)" }}>solved</b> only when cause, time <i>and</i> place are all right after looking at at least one picture; a right cause with the time or place off is "partly right"; a right cause with no picture is a guess.</li>
          <li><b style={{ color: "var(--fg)" }}>Place</b>: how many km your pin is from where the cause really was (0 if inside it).</li>
          <li><b style={{ color: "var(--fg)" }}>Time</b>: your answer is one day or a window of days (the day shown on the map, "start / end = this day", typed dates, or double-click the timeline and slide). Scored as how many days it misses the real cause window by, plus how many days wider than it you made it. Narrow and right is best.</li>
          <li><b style={{ color: "var(--fg)" }}>Requests</b>: how many pictures you needed. Fewer is better; the best anyone needed is shown next to yours.</li>
        </ul>
        <h3 className="text-[10.5px] uppercase tracking-[.12em] font-semibold mt-5 mb-2" style={{ color: "var(--fg-faint)" }}>Three tips</h3>
        <ul className="flex flex-col gap-1" style={{ color: "var(--fg-dim)" }}>
          <li>Start with the daily low-res photo over a wide square (50–100 km) to see the whole scene, then go to the high-res photo over a small square (5–10 km) where it matters. A smaller square gives a sharper picture.</li>
          <li>Over the sea, only the radar sees anything useful. Under cloud, only the radar sees at all.</li>
          <li>Causes come before effects. Step back in time from the effect's day; the cause is often a few days earlier and a little way away.</li>
        </ul>
        <div className="flex items-center justify-between mt-6">
          <span className="text-[12px]" style={{ color: "var(--fg-faint)" }}>You can reopen this any time from the (i) button. Next: type your name on the list page (required) — your results are kept under it.</span>
          <button className="btn btn-primary px-5 py-2 font-semibold" onClick={close} data-testid="welcome-start">Start playing</button>
        </div>
      </div>
    </div>
  );
}

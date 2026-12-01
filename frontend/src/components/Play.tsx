import { useEffect } from "react";
import { MODALITIES, addDays, nCounted } from "../api";
import { useStore } from "../store";
import MapView from "./MapView";
import RequestBar from "./RequestBar";
import DayBadge from "./DayBadge";
import Progress from "./Progress";
import Info from "./Info";
import GuideButton from "./GuideButton";
import TimeScrubber from "./TimeScrubber";
import AnswerPanel from "./AnswerPanel";
import RevealPanel from "./RevealPanel";

export default function Play() {
  const { brief, requests, reveal, busy, backToList, skip, next, toggleSelected, setDay, day, request, setShowInfo, showInfo, showGuide, setShowGuide } = useStore();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.key === "Escape") { setShowInfo(false); setShowGuide(false); return; }
      if (showInfo || showGuide) return;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
      if (e.key >= "1" && e.key <= "5") toggleSelected(MODALITIES[Number(e.key) - 1]);
      else if (e.key === "ArrowLeft") setDay(addDays(day, -1));
      else if (e.key === "ArrowRight") setDay(addDays(day, 1));
      else if (e.key === "Enter") void request();
      else if (e.key === "n" || e.key === "N") void next();
      else if (e.key === "m" || e.key === "M") void next(true);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleSelected, setDay, day, request, next, setShowInfo, showInfo, showGuide, setShowGuide]);
  if (!brief) return null;
  const e = brief.effect;
  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-3 px-4 py-2" style={{ background: "var(--bg-1)", borderBottom: "1px solid var(--line)" }}>
        <button className="btn btn-ghost" onClick={backToList}>← list</button>
        <div className="mono text-[11px]" style={{ color: "var(--fg-faint)" }} title="case code">{brief.code}</div>
        {brief.status && <div className="flex gap-1 shrink-0" data-testid="case-status" title="this case across all players: counts only, nothing about the answer">
          {brief.status.opened && <span className="chip chip-warn">opened by another player</span>}
          {!brief.status.attempted && <span className="chip">not attempted yet</span>}
          {brief.status.attempted && <span className="chip">attempted · {brief.status.tries}</span>}
          {brief.status.solved && <span className="chip chip-ok">solved</span>}
          {brief.status.unsolved && <span className="chip chip-bad">unsolved</span>}
        </div>}
        <div className="flex-1 min-w-0 text-[13.5px] leading-snug" data-testid="brief">
          <span className="font-semibold mr-1.5" style={{ color: "var(--effect)" }}>effect</span>{e.description_no_context}
          <span className="ml-2 whitespace-nowrap text-[11.5px]" style={{ color: "var(--fg-dim)" }}>seen at the blue dot on <span className="mono" style={{ color: "#bcd6ff" }}>{reveal ? e.day : "the effect day"}</span></span></div>
        <div className="stat py-1 px-3 min-w-0" data-testid="counter" title="pictures received while solving; asking on a day with no scene costs nothing, and fetches after the verdict are for review only"><div className="k">requests</div><div className="v text-[15px]">{nCounted(requests)}</div></div>
        {busy > 0 && <span className="flex items-center gap-1.5 text-xs" style={{ color: "var(--act)" }}><span className="spin" />working</span>}
        {!reveal && <button className="btn" onClick={() => void skip()} title="give up on this case; it counts as skipped">skip</button>}
        <button className="btn" onClick={() => void next()} title="next case, any class (N)" data-testid="next-any">next <span className="kbd">N</span></button>
        <button className="btn" onClick={() => void next(true)} title={`next case of the same effect class, ${brief.effect_class.replace(/_/g, " ")} (M)`} data-testid="next-same">next same class <span className="kbd">M</span></button>
        <GuideButton title="search guide" />
      </div>
      <Info />
      <div className="flex flex-1 min-h-0">
        <div className="flex-1 flex flex-col min-w-0">
          <div className="relative flex-1 min-h-0"><MapView /><DayBadge /><Progress /><RequestBar /></div>
          <TimeScrubber />
        </div>
        <div className="w-[400px] overflow-auto flex flex-col" style={{ background: "var(--bg-1)", borderLeft: "1px solid var(--line)" }}>
          {reveal ? <RevealPanel /> : <AnswerPanel />}
        </div>
      </div>
    </div>
  );
}

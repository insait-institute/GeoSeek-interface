import { useEffect } from "react";
import { useStore } from "./store";
import PickList from "./components/PickList";
import Play from "./components/Play";
import Welcome from "./components/Welcome";

export default function App() {
  const { config, view, init, error } = useStore();
  useEffect(() => { void init(); }, [init]);
  useEffect(() => {
    const onHash = () => {
      const h = location.hash.replace(/^#\/?/, "");
      const st = useStore.getState();
      if (h.startsWith("play/")) { const eid = decodeURIComponent(h.slice(5)); if (eid !== st.eventId || st.view !== "play") void st.openPair(eid); }
      else if (st.view !== "pick") st.backToList();
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  if (!config) return <div className="p-6 text-zinc-500">loading…</div>;
  return (
    <div className="h-full min-w-[1280px] flex flex-col">
      {error && <div className="fade-in flex items-center justify-between gap-4 px-4 py-2 text-xs" style={{ background: "rgba(255,107,107,.14)", borderBottom: "1px solid rgba(255,107,107,.4)", color: "#ffd2d2" }} data-testid="error">
        <span>{error}</span><button className="btn btn-ghost py-0.5" onClick={() => useStore.setState({ error: null })}>dismiss</button></div>}
      {view === "pick" ? <PickList /> : <Play />}
      <Welcome />
    </div>
  );
}

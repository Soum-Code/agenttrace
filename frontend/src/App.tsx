import { useEffect, useRef, useState } from "react";
import * as api from "./api";
import Hero from "./components/Hero";
import History from "./components/History";
import RunSummary from "./components/RunSummary";
import StepCard from "./components/StepCard";
import TaskForm from "./components/TaskForm";
import { saveRun } from "./history";
import { Icon, Logo } from "./icons";
import { isScenario, taskTitle } from "./summary";
import type { Health, Trajectory } from "./types";

function downloadJson(run: Trajectory) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(run, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `agenttrace_${run.trajectory_id.slice(0, 8)}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [view, setView] = useState<"analyze" | "history">("analyze");
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [task, setTask] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<api.ApiError | null>(null);
  const [run, setRun] = useState<Trajectory | null>(null);

  const resultsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setOffline(true));
  }, []);

  // In the single-column layout the form sits above the results, so bring a new result into view.
  useEffect(() => {
    if (run && window.matchMedia("(max-width: 900px)").matches) {
      resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [run]);

  async function analyze(requested: string) {
    setBusy(true);
    setError(null);
    setRun(null); // never show the previous run under a new submission or its error
    try {
      const result = await api.analyze(requested.trim());
      saveRun(result);
      setRun(result);
    } catch (e) {
      setError(e instanceof api.ApiError ? e : new api.ApiError("Could not reach the API"));
    } finally {
      setBusy(false);
    }
  }

  function open(saved: Trajectory) {
    setRun(saved);
    setTask(isScenario(saved.task) ? "" : saved.task);
    setError(null);
    setView("analyze");
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <Logo />
          <div>
            <h1>AgentTrace</h1>
            <p>Step-level hallucination monitor</p>
          </div>
        </div>
        <nav aria-label="Views">
          {(["analyze", "history"] as const).map((v) => (
            <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>
              {v === "analyze" ? "Analyze" : "History"}
            </button>
          ))}
        </nav>
        <p className="status" data-state={offline ? "offline" : health ? "online" : "pending"}>
          <i />
          {offline
            ? "API offline"
            : health
              ? `API online · v${health.version} · judge key ${health.openrouter_key_set ? "set" : "not set"}`
              : "Connecting…"}
        </p>
      </header>

      {view === "history" ? (
        <main className="single">
          <h2>History</h2>
          <History onOpen={open} />
        </main>
      ) : (
        <main className="layout">
          <TaskForm task={task} setTask={setTask} busy={busy} active={run?.task} onRun={analyze} />

          <div className="results" ref={resultsRef}>
            {health && !health.models_loaded && (
              <p className="banner" role="alert">
                The detection models did not load on this server, so every step will show as not flagged.
                Check the server log.
              </p>
            )}

            {busy && (
              <div className="skeleton" role="status" aria-label="Analyzing">
                <i />
                <i />
                <i />
              </div>
            )}

            {error && (
              <div className="panel error" role="alert">
                <p>{error.message}</p>
                {error.suggestions.length > 0 && (
                  <ul>
                    {error.suggestions.map((s) => (
                      <li key={s}>
                        <button type="button" onClick={() => setTask(s)}>
                          {s}
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {!run && !error && !busy && <Hero />}

            {run && (
              <>
                <div className="results-head">
                  <div>
                    <h2>{taskTitle(run.task)}</h2>
                    <p className="meta">
                      {new Date(run.created_at).toLocaleString()} · {run.num_steps} steps · run{" "}
                      {run.trajectory_id.slice(0, 8)}
                    </p>
                  </div>
                  <button type="button" className="ghost" onClick={() => downloadJson(run)}>
                    <Icon name="download" size={15} />
                    JSON
                  </button>
                </div>
                <p className="banner">
                  {isScenario(run.task)
                    ? "Stored scenario from the synthetic dataset; labels come from the dataset."
                    : "Template trajectory built from your text; this is not a trace of a live agent."}
                </p>
                <RunSummary run={run} />
                <ol className="timeline">
                  {run.steps.map((step) => (
                    <StepCard key={step.step_index} step={step} trajectoryId={run.trajectory_id} />
                  ))}
                </ol>
              </>
            )}
          </div>
        </main>
      )}
    </div>
  );
}

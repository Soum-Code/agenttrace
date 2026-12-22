import type { CSSProperties, FormEvent, KeyboardEvent } from "react";

const SCENARIOS = [
  { value: "SCENARIO: clean", label: "Clean trajectory", dot: "var(--ok)" },
  { value: "SCENARIO: reasoning", label: "Reasoning", dot: "#a78bfa" },
  { value: "SCENARIO: tool", label: "Tool use", dot: "#2dd4bf" },
  { value: "SCENARIO: retrieval", label: "Retrieval", dot: "var(--acc)" },
  { value: "SCENARIO: human", label: "Human interaction", dot: "#f472b6" },
  { value: "SCENARIO: planning", label: "Planning", dot: "var(--warn)" },
];

interface Props {
  task: string;
  setTask: (task: string) => void;
  busy: boolean;
  /** The task of the run currently on screen, used to highlight its scenario. */
  active?: string;
  onRun: (task: string) => void;
}

export default function TaskForm({ task, setTask, busy, active, onRun }: Props) {
  function submit(e: FormEvent) {
    e.preventDefault();
    if (task.trim() && !busy) onRun(task);
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") submit(e);
  }

  return (
    <form className="panel form" onSubmit={submit}>
      <h2>Stored scenarios</h2>
      <p className="hint">One click replays a labelled trajectory from the synthetic dataset.</p>
      <div className="chips">
        {SCENARIOS.map((s) => (
          <button
            key={s.value}
            type="button"
            className="chip-btn"
            aria-pressed={active === s.value}
            disabled={busy}
            style={{ "--dot": s.dot } as CSSProperties}
            onClick={() => onRun(s.value)}
          >
            <i />
            {s.label}
          </button>
        ))}
      </div>

      <div className="divider">
        <span>or</span>
      </div>

      <label htmlFor="task">Custom task</label>
      <textarea
        id="task"
        rows={4}
        value={task}
        onChange={(e) => setTask(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder="Find the population of Tokyo and compare it with Delhi"
      />
      <button className="primary" type="submit" disabled={busy || !task.trim()}>
        {busy ? "Analyzing…" : "Analyze custom task"}
      </button>
      <p className="hint">
        A custom task is replayed against a template; no live agent is run. Ctrl+Enter submits.
      </p>
    </form>
  );
}

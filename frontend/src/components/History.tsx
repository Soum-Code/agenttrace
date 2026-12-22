import { useState } from "react";
import { loadRuns } from "../history";
import { taskTitle } from "../summary";
import type { Trajectory } from "../types";
import TraceStrip from "./TraceStrip";

export default function History({ onOpen }: { onOpen: (run: Trajectory) => void }) {
  const [runs] = useState(loadRuns);

  if (!runs.length) return <p className="hint">No analyses yet in this browser. Run one from the Analyze tab.</p>;

  return (
    <>
      <p className="hint">Saved in this browser only.</p>
      <ul className="history">
        {runs.map((run) => (
          <li key={run.trajectory_id}>
            <button type="button" onClick={() => onOpen(run)}>
              <span className="task">{taskTitle(run.task)}</span>
              <span className="meta">
                {new Date(run.created_at).toLocaleString()} · {run.num_steps} steps · {run.num_hallucinated}{" "}
                flagged
              </span>
              <TraceStrip steps={run.steps} compact />
            </button>
          </li>
        ))}
      </ul>
    </>
  );
}

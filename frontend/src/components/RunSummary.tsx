import type { CSSProperties } from "react";
import { VERDICT_LABEL, summarize, type Verdict } from "../summary";
import type { Trajectory } from "../types";
import TraceStrip from "./TraceStrip";

const fmt = (x: number | null) => (x === null ? "n/a" : x.toFixed(2));

export default function RunSummary({ run }: { run: Trajectory }) {
  const s = summarize(run.steps);
  const stats: { label: string; value: string; fill?: number | null }[] = [
    { label: "Steps", value: String(s.steps) },
    { label: "Flagged", value: String(s.flagged) },
    { label: "Labelled hallucinated", value: String(s.labelled) },
    { label: "Precision", value: fmt(s.precision), fill: s.precision },
    { label: "Recall", value: fmt(s.recall), fill: s.recall },
  ];
  const counts: [Verdict, number][] = [
    ["TP", s.tp],
    ["FP", s.fp],
    ["FN", s.fn],
    ["TN", s.tn],
  ];

  return (
    <section aria-label="Run summary" className="summary">
      <dl className="stats">
        {stats.map(({ label, value, fill }) => (
          <div className="stat" key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
            {fill != null && (
              <span className="fillbar" aria-hidden="true">
                <i style={{ "--w": `${fill * 100}%` } as CSSProperties} />
              </span>
            )}
          </div>
        ))}
      </dl>

      <div className="panel overview">
        <TraceStrip steps={run.steps} />
        <ul className="legend">
          {counts.map(([v, n]) => (
            <li key={v} data-verdict={v}>
              <i />
              {VERDICT_LABEL[v]} <b>{n}</b>
            </li>
          ))}
          <li className="legend-note">
            <i className="diamond" />
            labelled hallucinated
          </li>
        </ul>
        <p className="hint">
          Bar height is the score. Precision and recall are for this run only, scored against the
          trajectory's own labels.
        </p>
      </div>
    </section>
  );
}

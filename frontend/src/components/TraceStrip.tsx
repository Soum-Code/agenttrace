import type { CSSProperties } from "react";
import { VERDICT_LABEL, verdict } from "../summary";
import type { StepResult } from "../types";

/** One bar per step: height is the score, colour is the outcome, a diamond marks a labelled hallucination. */
export default function TraceStrip({ steps, compact = false }: { steps: StepResult[]; compact?: boolean }) {
  return (
    <ol className="strip" data-compact={compact || undefined} aria-label="Trace overview">
      {steps.map((s) => {
        const v = verdict(s);
        const score = Math.round(s.hallucination_score * 100);
        const label = `Step ${s.step_index + 1}: ${VERDICT_LABEL[v]}, score ${score}%`;
        const track = (
          <span className="track" data-labelled={s.expected_is_hallucinated || undefined}>
            <span className="bar" style={{ "--h": `${Math.max(score, 6)}%` } as CSSProperties} />
          </span>
        );
        return (
          <li key={s.step_index} data-verdict={v}>
            {compact ? (
              <span title={label}>{track}</span>
            ) : (
              <a href={`#step-${s.step_index}`} aria-label={label} title={label}>
                {track}
                <span className="n">{s.step_index + 1}</span>
              </a>
            )}
          </li>
        );
      })}
    </ol>
  );
}

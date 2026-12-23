import { useState, type CSSProperties } from "react";
import * as api from "../api";
import { Icon } from "../icons";
import { VERDICT_LABEL, verdict } from "../summary";
import type { Correction, StepResult } from "../types";

const typeOf = (flag: boolean, type: string | null) => (flag ? (type ?? "unspecified") : "none");

export default function StepCard({ step, trajectoryId }: { step: StepResult; trajectoryId: string }) {
  const [fix, setFix] = useState<Correction | null>(null);
  const [fixing, setFixing] = useState(false);
  const [fixError, setFixError] = useState<string | null>(null);

  const v = verdict(step);
  const score = Math.round(step.hallucination_score * 100);

  async function propose() {
    setFixing(true);
    setFixError(null);
    try {
      setFix(await api.correct(trajectoryId, step.step_index));
    } catch (e) {
      setFixError(e instanceof Error ? e.message : "Correction failed");
    } finally {
      setFixing(false);
    }
  }

  return (
    <li
      className="step-row"
      id={`step-${step.step_index}`}
      data-verdict={v}
      style={{ "--i": step.step_index } as CSSProperties}
    >
      <span className="node">
        <Icon name={v} size={15} />
      </span>
      <article className="step">
        <header>
          <h3>Step {step.step_index + 1}</h3>
          <span className="chip mono">{step.tool_name}</span>
          <span className="badge">
            <Icon name={v} size={13} />
            {VERDICT_LABEL[v]}
          </span>
        </header>

        <div className="step-body">
          <div
            className="ring"
            role="meter"
            aria-label="Hallucination score"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={score}
            style={{ "--p": score } as CSSProperties}
          >
            <b>
              {score}
              <small>%</small>
            </b>
          </div>
          <div className="step-text">
            <p className="reasoning">{step.reasoning}</p>
            <p className="tags">
              <span className="tag">
                <i>Detected</i>
                {typeOf(step.is_hallucinated, step.hallucination_type)}
              </span>
              <span className="tag">
                <i>Labelled</i>
                {typeOf(step.expected_is_hallucinated, step.expected_hallucination_type)}
              </span>
            </p>
          </div>
        </div>

        <details>
          <summary>Tool input and output</summary>
          <p className="io-label">Input</p>
          <pre>{step.tool_input}</pre>
          <p className="io-label">Output</p>
          <pre>{step.tool_output}</pre>
        </details>

        {step.is_hallucinated && !fix && (
          <button type="button" className="ghost" onClick={propose} disabled={fixing}>
            {fixing ? "Proposing…" : "Propose correction"}
          </button>
        )}
        {fixError && (
          <p className="error" role="alert">
            {fixError}
          </p>
        )}
        {fix && (
          <div className="fix">
            <strong>{fix.intervention_type.replace(/_/g, " ")}</strong>
            <p>{fix.corrected_output}</p>
            <p className="hint">Prototype corrector: it proposes text only and re-runs nothing.</p>
          </div>
        )}
      </article>
    </li>
  );
}

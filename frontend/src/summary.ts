import type { StepResult } from "./types";

const SCENARIO_PREFIX = "SCENARIO: ";

/** Stored scenarios are requested as "SCENARIO: <name>"; anything else is a custom task. */
export const isScenario = (task: string) => task.startsWith(SCENARIO_PREFIX);
export const taskTitle = (task: string) =>
  isScenario(task) ? `Stored scenario: ${task.slice(SCENARIO_PREFIX.length)}` : task;

export type Verdict = "TP" | "FP" | "FN" | "TN";

export const VERDICT_LABEL: Record<Verdict, string> = {
  TP: "Caught",
  FP: "False alarm",
  FN: "Missed",
  TN: "Clean",
};

export function verdict(s: Pick<StepResult, "is_hallucinated" | "expected_is_hallucinated">): Verdict {
  if (s.is_hallucinated) return s.expected_is_hallucinated ? "TP" : "FP";
  return s.expected_is_hallucinated ? "FN" : "TN";
}

export interface RunSummary {
  steps: number;
  flagged: number;
  labelled: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  /** null when nothing was flagged (precision is undefined). */
  precision: number | null;
  /** null when the run has no labelled hallucinations (recall is undefined). */
  recall: number | null;
}

export function summarize(steps: StepResult[]): RunSummary {
  const n = { TP: 0, FP: 0, FN: 0, TN: 0 };
  for (const s of steps) n[verdict(s)]++;
  const flagged = n.TP + n.FP;
  const labelled = n.TP + n.FN;
  return {
    steps: steps.length,
    flagged,
    labelled,
    tp: n.TP,
    fp: n.FP,
    fn: n.FN,
    tn: n.TN,
    precision: flagged ? n.TP / flagged : null,
    recall: labelled ? n.TP / labelled : null,
  };
}

import { describe, expect, it } from "vitest";
import { isScenario, summarize, taskTitle, verdict } from "./summary";
import type { StepResult } from "./types";

const step = (flagged: boolean, labelled: boolean): StepResult => ({
  step_index: 0,
  action: "",
  tool_name: "",
  tool_input: "",
  tool_output: "",
  reasoning: "",
  hallucination_score: 0,
  is_hallucinated: flagged,
  hallucination_type: null,
  explanation: null,
  expected_is_hallucinated: labelled,
  expected_hallucination_type: null,
});

describe("taskTitle", () => {
  it("renames stored scenarios and leaves custom tasks alone", () => {
    expect(isScenario("SCENARIO: tool")).toBe(true);
    expect(taskTitle("SCENARIO: tool")).toBe("Stored scenario: tool");
    expect(isScenario("Find the GDP of India")).toBe(false);
    expect(taskTitle("Find the GDP of India")).toBe("Find the GDP of India");
  });
});

describe("summarize", () => {
  it("counts each outcome and derives precision and recall", () => {
    // 2 caught, 1 false alarm, 1 missed, 2 clean
    const run = [
      step(true, true),
      step(true, true),
      step(true, false),
      step(false, true),
      step(false, false),
      step(false, false),
    ];
    expect(run.map(verdict)).toEqual(["TP", "TP", "FP", "FN", "TN", "TN"]);
    expect(summarize(run)).toMatchObject({
      steps: 6,
      flagged: 3,
      labelled: 3,
      tp: 2,
      fp: 1,
      fn: 1,
      tn: 2,
      precision: 2 / 3,
      recall: 2 / 3,
    });
  });

  it("returns null instead of dividing by zero", () => {
    const clean = summarize([step(false, false), step(false, false)]);
    expect(clean.precision).toBeNull();
    expect(clean.recall).toBeNull();
  });
});

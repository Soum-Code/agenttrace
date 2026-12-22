import { beforeEach, describe, expect, it, vi } from "vitest";
import { loadRuns, saveRun } from "./history";
import type { Trajectory } from "./types";

const run = (id: string): Trajectory => ({
  trajectory_id: id,
  task: "t",
  num_steps: 0,
  num_hallucinated: 0,
  overall_confidence: 1,
  created_at: "",
  steps: [],
});

let store: Map<string, string>;

beforeEach(() => {
  store = new Map();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
  });
});

describe("history", () => {
  it("keeps newest first, replaces a re-saved run, and caps the list", () => {
    saveRun(run("a"));
    saveRun(run("b"));
    saveRun(run("a"));
    expect(loadRuns().map((r) => r.trajectory_id)).toEqual(["a", "b"]);

    for (let i = 0; i < 30; i++) saveRun(run(`r${i}`));
    expect(loadRuns()).toHaveLength(20);
    expect(loadRuns()[0].trajectory_id).toBe("r29");
  });

  it("returns an empty list for corrupt or non-list storage", () => {
    store.set("agenttrace.history.v2", "{not json");
    expect(loadRuns()).toEqual([]);
    store.set("agenttrace.history.v2", '{"a":1}');
    expect(loadRuns()).toEqual([]);
  });
});

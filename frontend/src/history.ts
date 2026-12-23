import type { Trajectory } from "./types";

const KEY = "agenttrace.history.v2";
const MAX_RUNS = 20;

// Past runs live in this browser only. The public API must not list other visitors' tasks.

export function loadRuns(): Trajectory[] {
  try {
    const runs = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(runs) ? runs : [];
  } catch {
    return [];
  }
}

export function saveRun(run: Trajectory): void {
  const runs = [run, ...loadRuns().filter((r) => r.trajectory_id !== run.trajectory_id)].slice(0, MAX_RUNS);
  try {
    localStorage.setItem(KEY, JSON.stringify(runs));
  } catch {
    // Storage full or blocked: history is a convenience, not a requirement.
  }
}

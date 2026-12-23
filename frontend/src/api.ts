import type { Correction, Health, Trajectory } from "./types";

/** Error raised for any non-2xx response; `suggestions` is set by /analyze input validation. */
export class ApiError extends Error {
  suggestions: string[];
  constructor(message: string, suggestions: string[] = []) {
    super(message);
    this.suggestions = suggestions;
  }
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    // FastAPI sends `detail` as a string for HTTPException and as a list for 422 validation errors.
    const message =
      err.message ?? (typeof err.detail === "string" ? err.detail : `Request failed (${res.status})`);
    throw new ApiError(message, err.suggestions ?? []);
  }
  return res.json() as Promise<T>;
}

export const health = () => request<Health>("/health");
export const analyze = (task: string) => request<Trajectory>("/analyze", { task });
export const correct = (trajectoryId: string, stepIndex: number) =>
  request<Correction>("/correct", { trajectory_id: trajectoryId, step: stepIndex });

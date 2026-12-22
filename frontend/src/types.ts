// Mirrors the Pydantic models in api/main.py.

export interface StepResult {
  step_index: number;
  action: string;
  tool_name: string;
  tool_input: string;
  tool_output: string;
  reasoning: string;
  hallucination_score: number;
  is_hallucinated: boolean;
  hallucination_type: string | null;
  explanation: string | null;
  expected_is_hallucinated: boolean;
  expected_hallucination_type: string | null;
}

export interface Trajectory {
  trajectory_id: string;
  task: string;
  num_steps: number;
  num_hallucinated: number;
  overall_confidence: number;
  created_at: string;
  steps: StepResult[];
}

export interface Correction {
  trajectory_id: string;
  step_index: number;
  intervention_type: string;
  corrected_output: string;
}

export interface Health {
  status: string;
  models_loaded: boolean;
  version: string;
  uptime_seconds: number;
  openrouter_key_set: boolean;
}

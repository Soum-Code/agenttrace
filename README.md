---
title: AgentTrace Demo
colorFrom: indigo
colorTo: purple
sdk: docker
pinned: false
app_port: 7860
---

![AgentTrace: finds the step where an LLM agent's run goes wrong](docs/banner.jpg)

# AgentTrace

Step-level hallucination detection and attribution in multi-step LLM agent workflows.

This is a research prototype that flags the step where an LLM agent's run goes wrong and traces it back to a likely root cause, aiming for publication at EMNLP 2026 or ICLR 2027. It has not been evaluated on the AgentHallu benchmark (see [Results](#results)).

---

## Team

| Member | GitHub | Role |
|---|---|---|
| P. Somnath Reddy | Soum-Code | Research Lead and Architect |
| Ayaan | AyaanO7 | Detection and Attribution Lead |
| Aman | amano2 | Deployment, UI, Data, and Evaluation Lead |

---

## Project Structure

```
AgentTrace/
├── config.py                          # Central parameters, thresholds, and paths
├── requirements.txt                   # Pinned package versions
├── README.md                          # Project documentation
├── PROJECT_STATUS.md                  # Comprehensive module status report
│
├── api/                               # FastAPI backend core
│   └── main.py                        # Analysis and correction API endpoints
│
├── frontend/                          # React + Vite + TypeScript dashboard
│   └── src/                           # Trace strip, step timeline, history (served by the API)
│
├── tracer/                            # Execution tracer
│   └── step_logger.py                 # Real-time logging and step replay engine
│
├── detection/                         # Step hallucination detection
│   ├── semantic_checker.py            # Cosine similarity validation
│   ├── tool_validator.py              # Structured tool claim verification
│   ├── factual_grounding.py           # NLI grounding and dynamic RAG fallback
│   ├── contradiction.py               # Cross-step semantic drift contradiction
│   └── pipeline.py                    # Three-layer hybrid cascade fusion orchestrator
│
├── attribution/                       # Root cause attribution
│   ├── localizer.py                   # Localization and signal-weighted ranking
│   ├── causal_classifier.py           # Fine-tuned DistilBERT inference fallback
│   └── train_causal_classifier.py     # Causal classifier trainer
│
├── intervention/                      # Active correction
│   └── corrector.py                   # Tool requery, reasoning override, and rollback
│
├── evaluation/                        # Evaluation, charts, and paper assets
│   ├── metrics.py                     # Metric functions (Accuracy, Recall, Latency)
│   ├── benchmark.py                   # Dataset evaluator and WandB logger
│   ├── ablation.py                    # Component ablation evaluation
│   └── visualizer.py                  # Visualizations and paper tables generator
│
├── data/                              # Datasets and generators
│   ├── trajectories/                  # Trajectory dataset storage (gitignored)
│   ├── synthetic_generator.py         # OpenRouter-based trajectory generator
│   ├── agenthallu_loader.py           # Benchmark dataset loader
│   └── real_trajectory_generator.py   # Real-world user trajectory capturer
│
├── indexes/                           # Retrieval indexes
│   ├── build_index.py                 # FAISS vector builder
│   ├── fact_index.faiss               # FAISS vector database
│   └── fact_metadata.json             # Serialized source facts mapping
│
└── paper/                             # Project publication
    ├── main.tex                       # LaTeX source manuscript
    └── figures/                       # Generated charts and diagrams
```

---

## Status

**Phase 2 Development - Complete**
- **Nemotron Layer 3 judge**: Status is exposed via the `/health` API and visualized as a status badge in the dashboard header.
- **Three-Member Alignment**: Cleaned up the author list and redistributed files and responsibilities across the three members.
- **FAISS Index**: Built and serialized the index from 651 unique facts.
- **Dynamic RAG Grounding**: The factual grounding pipeline automatically performs a top-3 FAISS context lookup when a step's premise is missing or empty.
- **Benchmark Suite**: Verified functionality locally and inside Docker containers.

---

## Results

These numbers are the repo's own (`evaluation/results/`), measured on 200 synthetic trajectories (976 steps) that this project generated. They are **not comparable to AgentHallu's published figures**: `data/agenthallu_loader.py` does not load the AgentHallu benchmark (it falls back to the synthetic data), so AgentTrace has not been evaluated on it.

Ablation (`ablation_results.json`):

| System | Recall | Precision |
|---|---|---|
| Tool validator only | 0.898 | 0.365 |
| Layer 1 ensemble (4 signals) | 0.675 | 0.286 |
| Full 3-layer cascade (Llama and Nemotron inactive in this run) | 0.675 | 0.286 |

Full benchmark run (`benchmark_results.json`): recall 0.655, precision 0.316, false positive rate 0.503, macro F1 0.044; average latency 411.9 ms, p95 574.3 ms.

What to take from this:
- The metric the code calls "step localization accuracy" is **recall**: the share of labelled hallucinated steps that were flagged. It is not the exact-step accuracy AgentHallu reports.
- The tool-claim check alone beat all four Layer 1 checks combined (recall 0.898 vs 0.675, precision 0.365 vs 0.286) on this synthetic set.
- The Llama (Layer 2) and Nemotron (Layer 3) layers were **not measured** in this ablation. No LoRA weights are in the repo, so Llama runs its heuristic fallback; `judge()` returns nothing without `OPENROUTER_API_KEY` (or when confidence is already ≥ 0.70), and the Nemotron rows equal Layer 1 exactly. In `DetectionPipeline.detect()` the flag comes from Layer 1 unless Nemotron answers, so Llama can only change the predicted type, never recall or precision.
- About half of the clean steps are flagged (false positive rate 0.50). False alarms are the main open problem.
- The "HotpotQA" and "ToolBench" sets in `evaluation/real_eval.py` are generated from templates in the code, not real traces.

---

## Quickstart

### 1. Setup Environment
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build FAISS Index
To recreate the vector index from synthetic trajectories:
```bash
python indexes/build_index.py
```

### 3. Run Benchmark Suite
To run the full evaluation over the 200 trajectories:
```bash
python run_benchmark.py
```

### 4. Start Local Dashboard
Build the frontend once, then start the API. It serves the dashboard and the API from the same
origin at http://localhost:8000:
```bash
cd frontend && npm install && npm run build && cd ..
uvicorn api.main:app --port 8000
```

For frontend development, run the API as above and `npm run dev` in `frontend/` (Vite proxies
API calls to port 8000). `npm test` runs the unit tests.

---

## Tech Stack

Python, FAISS Vector Database, Sentence-Transformers (all-MiniLM-L6-v2), DeBERTa (nli-deberta-v3-small), DistilBERT, FastAPI, React, Vite, TypeScript, Weights and Biases, Docker, HuggingFace Spaces.

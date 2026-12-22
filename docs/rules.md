# Engineering Rules & Guidelines — AgentTrace Codebase

This document defines the core architecture constraints, coding standards, and deployment rules for the AgentTrace repository. All future pull requests and updates must comply with these guidelines.

---

## 1. Machine Learning & Memory Guidelines
*   **Shared Model Preloading (Strict):** No sub-module or checker class (`SemanticChecker`, `ToolValidator`, `FactualGrounder`, `ContradictionDetector`) is permitted to load its own copy of the `SentenceTransformer` or `DeBERTa` weights.
*   **Dependency Injection:** All encoders must be preloaded once in `DetectionPipeline` and passed to sub-modules via dependency injection during initialization.
*   **Offline Compliance:** All code must remain compatible with offline runtimes (`HF_HUB_OFFLINE="1"`). Do not introduce any network requests or auto-download routines inside models loader logic.

---

## 2. API Design & Validation
*   **Response Envelopes:** All endpoints must return standard responses following the defined Pydantic models. Error payloads must return the standard envelope structure:
    ```json
    { "status": "error", "message": "...", "detail": "...", "suggestions": [...] }
    ```
*   **Query Input Validation:** Any endpoint accepting task inputs (like `POST /analyze`) must validate queries using the `validate_query()` utility. Queries must satisfy:
    1.  Stripped character length $\ge 8$.
    2.  At least 2 words with length $> 2$.
    *   If validation fails, the API must reject with `400 Bad Request` and return structured suggestions.

---

## 3. Database & State Management
*   **SQLite Pathing:** All database CRUD transactions must route through the central database library ([api/db.py](file:///c:/Users/KIIT/OneDrive/Desktop/AgentHallu/agenttrace/api/db.py)). No raw sqlite queries are allowed outside this module.
*   **Autoprep Connection:** Tables must be auto-initialized when the database module is imported.
*   **Git Exclusion:** The SQLite binary file `data/trajectories.db` must never be added to git commits.

---

## 4. UI Dashboard Style Conventions
*   **Where the UI lives:** The dashboard is the React + Vite + TypeScript app in `frontend/`. It is built with `npm run build` and served by `api/main.py` from `frontend/dist` on the same origin. Do not reintroduce a second UI framework or a separate frontend server in production.
*   **Styling Tokens:** Colours, fonts and spacing come from the tokens at the top of `frontend/src/styles.css` (see [design.md](design.md)). Do not hardcode colours in components.
*   **Real data only:** Every figure shown in the UI must come from an API response. No hardcoded metrics, simulated activity or placeholder statistics.
*   **API contract:** If a Pydantic model in `api/main.py` changes, update `frontend/src/types.ts` in the same change, and run `npm test` and `npm run build` (the build type-checks).

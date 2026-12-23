# UI/UX Design System — AgentTrace Dashboard

The dashboard lives in `frontend/` (React + Vite + TypeScript) and is served by the FastAPI app from the same origin. It follows the system's light/dark preference (`prefers-color-scheme`); there is no manual theme or accent switcher.

---

## 1. Principles
*   **Show real data only.** Every number on screen comes from an API response (`/health`, `/analyze`, `/correct`) or from this browser's own saved runs. No hardcoded metrics, fake activity feeds or simulated trends.
*   **Be honest about scope.** Custom tasks are replayed against a template and the corrector is a prototype; the UI says so wherever it applies.
*   **Outcome is never colour alone.** Each outcome (Caught, False alarm, Missed, Clean) has an icon and a text label as well as a colour.

---

## 2. Visual Language: Liquid Glass
Panels, the top bar, buttons and chips are translucent glass: they blur and saturate whatever is behind them (`backdrop-filter`), carry a bright specular edge on the top, and sit over a slowly drifting colour aurora (`body::before`) so the blur has something to refract. Each step card is tinted by its outcome colour, as if light passed through coloured glass. The score ring is a masked conic gradient, so the glass shows through its centre.

Two fallbacks keep it usable: browsers without `backdrop-filter`, and users who set `prefers-reduced-transparency`, get opaque panels (`--glass-solid`) with the same layout. Motion respects `prefers-reduced-motion`, which also stops the aurora.

## 3. Design Tokens
Defined once in `frontend/src/styles.css` (`:root`, with a light override).

| Token | Dark | Use |
|---|---|---|
| `--bg` | `#060913` | Page, behind the aurora |
| `--glass` / `--glass-2` / `--glass-solid` | `rgba(20,28,52,.46)` / `rgba(255,255,255,.07)` / `#121a31` | Panels / small controls / opaque fallback |
| `--edge` / `--edge-hi` / `--sheen` | white at `.2` / `.5` / `.15` | Glass border, top specular line, corner highlight |
| `--text` / `--muted` | `#eef3ff` / `#a3b1cf` | Body and secondary text |
| `--acc` / `--acc-2` | `#5b9bff` / `#8b7cf6` | Brand gradient, score rings, primary button |
| `--ok` / `--warn` / `--bad` / `--neutral` | `#34d399` / `#fbbf24` / `#f87171` / `#7c8aa5` | Caught / False alarm / Missed / Clean |

Typography: the system font on Apple devices (SF Pro) with Inter as the bundled fallback, and JetBrains Mono for tool names and tool input/output. Inter and JetBrains Mono ship via `@fontsource-variable`, so the app works offline.

---

## 4. Components
*   **Stored scenario chips**: one click runs a labelled scenario from the synthetic dataset.
*   **Trace strip**: one bar per step, height = score, colour = outcome, a diamond marks a labelled hallucination. Bars link to the step below. A compact version is used on History cards.
*   **Run summary**: steps, flagged, labelled, plus precision and recall for that run, scored against the trajectory's own labels.
*   **Step timeline**: a vertical rail with one card per step (score ring, reasoning, detected vs labelled type, collapsible tool input/output, and a "Propose correction" action for flagged steps).
*   **History**: the last 20 analyses, kept in this browser's `localStorage`. The API has no endpoint that lists stored runs (`GET /trajectories` was removed), because on a public deployment it would expose every visitor's tasks.
*   **Health warning**: if `/health` reports `models_loaded: false`, a banner explains that nothing will be flagged.

Motion is limited to entrance and fill animations and is disabled under `prefers-reduced-motion`.

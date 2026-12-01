# Dashboard Overview

Most tuners show only a progress bar or a stream of log lines. EvoSynth shows **why** its budget goes where it goes: every promotion, swap, rollback, injection and elite exchange appears the moment it happens.

## How it fits together

```text
controller ──emit()──► events.jsonl (always)
     │
     └──HTTP POST /event──► evosynth serve (FastAPI relay, :8000) ──SSE /stream──► React dashboard (:5173)
```

The engine writes every event to the run's `events.jsonl` whether or not the dashboard is running. When the relay is up, it also posts each event to it in a background thread with a 1-second timeout and ignores failures, so telemetry can never slow down or crash a run. Details: [Event Stream (SSE)](/dashboard/sse-protocol).

## Running it

```bash
evosynth serve                                  # terminal 1: relay on :8000
cd dashboard && npm install && npm run dev      # terminal 2: dashboard on :5173
evosynth run                                    # terminal 3: any experiment
```

Open `http://localhost:5173`. The engine looks for the relay when a run starts and re-checks every 10 seconds, so the dashboard can also be started after a run has begun.

## The panels

| Panel | Shows | How to read it |
|---|---|---|
| **Header** | The current step (0–6) and an evaluations progress bar | Where the run is and how much budget is spent |
| **Tier Architecture** | Chips for Tier 1 (amber) and Tier 2 (purple) | Which optimizers hold which tier; chips change on promotion, swap and rollback |
| **Live Best Accuracy** | Each optimizer's best score, sorted, with a trophy on the leader | Which optimizer has found the best configuration so far |
| **Bandit Switch Feed** | A card per decision: action, optimizer, details | The audit trail of every meta-decision |
| **Terminal** | The full console output | The scoring tables, with diversity, composite, bonus and UCB score for every island |

## Shared-population mode

The dashboard was built for the island mode. In the shared-population mode there are no tiers, so the tier chips stay empty; the progress bar, the best scores and one `Shares` decision per generation (for example `GA:9 PSO:14 DE:11 CMAES:6`) still appear.

## Built with

React 19, Vite 8 and Tailwind CSS 4; the whole interface is in `dashboard/src/App.jsx`. `npm run build` makes a production build, `npm run preview` serves it, `npm run lint` runs oxlint.

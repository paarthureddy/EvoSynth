# Event Stream (SSE)

Telemetry flows one way, from the optimizer to the browser, so EvoSynth uses HTTP **Server-Sent Events** rather than WebSockets: they reconnect automatically and need nothing beyond plain HTTP.

```text
EventReporter.emit(type, data) ──POST /event──► FastAPI relay ──GET /stream (SSE)──► EventSource in the dashboard
   (src/evosynth/telemetry/reporter.py)          (evosynth serve)                       (dashboard/src/App.jsx)
```

## The engine side

* **`EventReporter`** is created when a run starts. It probes `http://localhost:8000/docs` (0.5 s timeout) and, while the relay is unreachable, re-probes every 10 seconds in the background.
* **`emit(type, data)`** always appends the event, with a timestamp, to the run's `events.jsonl`. When the relay is reachable it also POSTs `{"type": …, "data": …}` to `/event` from a daemon thread with a 1-second timeout; failures are ignored.
* **`LoggerWriter`** mirrors everything printed to the console, to `run.log` and as `log` events.

## The relay (`evosynth serve`)

A FastAPI app with two endpoints:

| Endpoint | Direction | What it does |
|---|---|---|
| `POST /event` | engine → relay | Puts the event on every connected client's queue |
| `GET /stream` | relay → browser | Keeps the connection open and sends each event as `data: {json}` |

The relay is stateless and in memory: a browser that connects late sees only later events (the full history is in `events.jsonl`). It has no authentication and allows all origins, which suits local use only. `--host` and `--port` override `[telemetry]`.

## Events

| `type` | `data` | Emitted when |
|---|---|---|
| `log` | `text` | Anything is printed |
| `step` | `num`, `name` | Each of Steps 0–6 starts, e.g. `{"num": 1, "name": "Initial Population (N=40)"}` |
| `progress` | `evals`, `budget` | After each batch or iteration |
| `tier_state` | `T1`, `T2` | After the split, a promotion, a swap or a rollback |
| `metric` | `algo`, `accuracy` | An optimizer's best score improves |
| `composite` | `algo`, `composite`, `diversity` | Every scoring table, once per island. `composite` carries the UCB score; `algo` has a tier prefix such as `T1_PSO` |
| `switch` | `action`, `algo`, `details` | A meta-decision: `Promotion`, `Swap`, `Rollback`, `Injection`, `Elite Sharing`, or `Shares` in shared mode |

Examples:

```json
{"type": "metric",     "data": {"algo": "PSO", "accuracy": 82.35}}
{"type": "tier_state", "data": {"T1": ["DE", "GA"], "T2": ["PSO", "CMAES"]}}
{"type": "switch",     "data": {"action": "Promotion", "algo": "System", "details": "Promoted ['CMAES', 'GA'] to Tier 2"}}
{"type": "switch",     "data": {"action": "Swap", "algo": "PSO <-> GA", "details": "Demoting T2 algorithm due to low composite score"}}
{"type": "switch",     "data": {"action": "Rollback", "algo": "PSO -> GA", "details": "Promoted algorithm failed grace period"}}
{"type": "switch",     "data": {"action": "Shares", "algo": "System", "details": "GA:9 PSO:14 DE:11 CMAES:6"}}
```

The shared-population controller has no tiers, so it emits no `step`, `tier_state` or `composite` events.

## Consuming the stream yourself

```js
const es = new EventSource("http://localhost:8000/stream");
es.onmessage = (e) => {
  const { type, data } = JSON.parse(e.data);
  if (type === "switch") console.log(data.action, data.algo, data.details);
};
```

Or read a finished run's `events.jsonl`, one JSON object per line.

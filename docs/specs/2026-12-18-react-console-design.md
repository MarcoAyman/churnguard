# ChurnGuard console: design spec (React + Vite, replaces Streamlit)

Status: accepted design, 2026-12-18. Implementation plan: kept locally (not published).

## 1. Goal and success criteria

One web console replaces the Streamlit dashboard (`dashboard/`) and shows the whole loop of the project: what it
predicts, how a run moves through the nine stages, how the model was built, who sales should call, what the engineer
watches, and where everything is stored.

Done means:

1. Six screens (section 4) reproduce the accepted design: same structure, palette, type and motion.
2. Every number on screen is read from the database (read role) or a sha256-verified stage file of a real run.
   Nothing is typed into the web app. A metric is shown next to its sample size.
3. The same build runs in two modes: **live** (FastAPI on 127.0.0.1:8000, can start a run) and **snapshot**
   (static JSON written by `make export`, no backend, deployable to any static host). In snapshot mode "Run project"
   becomes "Replay recorded run".
4. Every content block of the Streamlit dashboard has a home in the console (section 8.7); then `dashboard/`, its
   tests, its compose service and the Streamlit dependency are removed.
5. Keyboard reachable, WCAG AA contrast, `prefers-reduced-motion` honoured, usable at 390 px width with no
   horizontal page scroll.
6. Gates green: ruff, pytest (with the database tests), vitest, `tsc --noEmit`, `vite build`, `make web-check`,
   `make export` twice gives no diff, `make readme` gives no diff.

## 2. Decisions

| # | Decision | Why |
|---|---|---|
| 1 | One console, two audiences as tabs of the same app (no role switch, no second app) | One URL to share; the Stage Line ties both together |
| 2 | New read-only routes under `/api/*` on the existing FastAPI app; the console never reads SQL or files itself | Streamlit read SQL and files directly; a browser cannot |
| 3 | One write route: `POST /api/run` wraps `core.requests.submit_request`; 409 while `pending.json` exists | The watcher stays the only process that runs the pipeline |
| 4 | Database reads use the existing read role (`churnguard_read`) | Same least-privilege rule as the API and the old dashboard |
| 5 | Bodies are built once in `churnguard/api/bodies/` and reused by `make export`; pytest asserts export == API | One builder, so snapshot and live can never disagree |
| 6 | Polling every 1.5 s, no websocket | Matches the watcher cadence; nothing to keep alive |
| 7 | Hash routing (`#/run/...`) and `base: './'` | The same build works under FastAPI, `vite preview` and a static host |
| 8 | Pane and drawer text is formatted by the server (`core.stage_view.fmt_value`, `core.render.fmt_duration`) | The console and the terminal print identical values |
| 9 | Who to call, the Overview call-list card and Monitoring read the artefacts of the newest completed scoring run | They must equal what that run handed to sales; later runs (labels deactivate customers) would move live views |
| 10 | Training story reads the run folder of the production model's training run (`model_versions.trained_by_run_id`) | The story explains the model in production, not whichever run ran last |
| 11 | The snapshot never contains raw dataset rows: previews of the raw, cleaned and model-input parquet files are withheld, Database rows are live-only | The Kaggle data is CC BY-NC-SA and is never committed |
| 12 | The snapshot is a pure function of the database and run folders (no clock): `snapshot_of` is the newest exported run's `completed_at`, `code_version` is that run's recorded code version | `make export` is idempotent |
| 13 | No chart library: three hand-written SVG charts (share HIGH, max PSI, threshold curve) and bar rows | Small, accessible, styled by tokens |
| 14 | CSS animation only (no motion library, no 3D) | The five motions in section 3.4 are simple |
| 15 | Fonts are self-hosted (`@fontsource`), no request leaves 127.0.0.1 | The console runs offline |
| 16 | The `api` compose service serves the console; the `dashboard` service is removed; the app image gains a Node build stage | One process on 127.0.0.1:8000; no Node needed on the host for `make up` |
| 17 | Requests to `/api/*` are refused unless the Host header is `127.0.0.1` or `localhost`; `POST /api/run` requires `Content-Type: application/json` | Blocks DNS rebinding and cross-site form posts against the one write route |

## 3. Visual language: "Stage Line"

The banner's nine-dot line (teal for stages 0 to 5, amber for 6, coral for 7 and 8) is the spine of the product. It
sits under the top bar on every page; each page lights the stages it is about.

### 3.1 Palette (dark only)

| Token | Hex | Use |
|---|---|---|
| ground | `#141826` | page |
| surface / surface-2 | `#1b2033` / `#232941` | cards / table heads, selected |
| pane | `#0f1220` | terminal panes only |
| line | `#2f3654` | borders, grid |
| text | `#eef0f8` | body (about 15:1 on ground) |
| muted | `#c3c7d9` | secondary text (about 10:1) |
| dim | `#9aa3c2` | labels and units, 12 px minimum (6.7:1; 5.6:1 on surface-2) |
| coral | `#ff6b81` | brand accent, CRITICAL, HIGH, primary button fill (dark text on it) |
| coral-deep | `#c4324a` | wordmark gradient end only |
| amber | `#f5b942` | WARN, MEDIUM, stage 6, engineered features |
| teal | `#2dd4bf` | OK, passed, stages 0 to 5 |
| ice | `#9ecbff` | RUNNING, focus ring, LOW, neutral series |
| lilac | `#c9b3ff` | ONBOARDING |
| wine | `#3a1524` | hero gradient corner only |
| white | `#ffffff` | headlines, logo strokes |

Database table colours (fixed): training_rows `#2dd4bf`, feature_stats `#67d4ff`, model_versions `#b79cff`,
batch_runs `#f5b942`, pipeline_events `#d9c7a0`, customers `#7aa2ff`, quarantine_rows `#ff9f5a`, predictions
`#ff6b81`, customer_outcomes `#f49ad6`, monitor_results `#b6e36a`. Views are dashed white cards.

Rules: the banner gradient appears once (Overview hero) and the rail line carries the stage gradient; everything else
is flat. Colour never carries meaning alone: every status is a word in a bordered chip (OK, WARN, CRITICAL, FAILED,
RUNNING, WAITING, BLOCKED, NOT IN RUN, PASS, MISSED), tiers are words, charts carry direct labels. Stage-family colour
is used only on stage numbers and the rail; status colour only on chips.

### 3.2 Type

Bricolage Grotesque 700/800 for headlines and big numbers; Instrument Sans 400 to 700 for text and UI; JetBrains Mono
for panes, ids, numbers in tables and labels. Scale (px): 12 mono labels, 13 mono data, 14, 15 body, 17/18 lead,
26/28/32 section, 44 page h1, 58 hero, 64 hero number.

### 3.3 Spacing

8 px base; card padding 20 to 26; card gap 14 to 16; section gap 56 to 80; radius 14 cards, 10 buttons, 6 chips;
content max-width 1280 with 32 px gutters (16 px under 600 px); every grid is
`repeat(auto-fit, minmax(min(Npx, 100%), 1fr))`; wide tables scroll inside their own box; hit targets 44 px or more.

### 3.4 Motion (nothing else moves)

1. Pane ignition: a running stage's border turns ice and its chip pulses (opacity, 1.4 s loop); when it ends the chip
   settles to its status colour and the rail segment fills (200 ms).
2. Lines in a pane append one by one (120 ms stagger, no typing effect).
3. Overview numbers count up once (600 ms) on first view.
4. Page content rises 10 px over 550 ms on route change.
5. Bars grow from 0 once (400 ms).

`prefers-reduced-motion: reduce`: no pulse, no count-up, no rise, bars and panes appear in their final state, replay
jumps straight to the finished run.

## 4. Information architecture

Top-bar tabs, hash routes, the rail stages each page lights:

| # | Screen | Route | Lit | Content |
|---|---|---|---|---|
| 1 | Overview | `#/` | 0 to 8 | Hero sentence, latest scoring run card (scored, tiers, call list, expected loss, onboarding, alert), problem / objective / audience cards, the duplicate-customer leak with honest test numbers, nine stage cards in three families, primary action Run project |
| 2 | Pipeline run | `#/run`, `#/run/:id`, `#/run/:id/stage/:runId/:stage` | 0 to 8 | Controls, run status line, state rail, 3 x 3 terminal panes (+ labels strip), stage drawer |
| 3 | Training story | `#/training` | 0 to 5 | Cleaning and the leak; EDA tests; decisions and 17 engineered features; XGBoost, threshold curve, SHAP; gates, test set, golden check, registry |
| 4 | Who to call | `#/calls` | 6, 8 | Tier KPIs and expected loss, ranked call table, campaign sizes, onboarding, share-HIGH trend, CSV download |
| 5 | Monitoring | `#/monitoring` | 7 | Alert banner, PSI bars with bands, max-PSI history, prediction drift, schema drift and quarantine, delayed-label cohorts, registry, run heartbeat |
| 6 | Database | `#/db`, `#/db/:object` | 0 to 8 | 10 table cards (PK chip, FK chips in the target's colour), selected object's columns, 6 view cards with their sources, rows (live), prediction lineage |

## 5. Architecture

```
browser ── GET /api/* (read role) ─┐
        ── POST /api/run ──────────┤  FastAPI (churnguard.api.main, 127.0.0.1:8000)
        ── GET /* (web/dist) ──────┘     ├─ /health, /predict           (unchanged)
                                         ├─ /api/*  -> api/console.py -> api/bodies/*
                                         └─ /*      -> web/dist (index.html fallback)
make export ── api/export.py -> the same api/bodies/* -> web/public/data/*.json
watcher (unchanged) ── claims landing/requests/pending.json, runs the pipeline
```

### 5.1 Backend

- `churnguard/api/main.py`: `create_app(settings, paths, database, dist)` keeps `/health` and `/predict`, adds the
  trusted-host middleware, mounts `console.router`, then the SPA fallback (any non-`/api` GET that is not a file of
  `web/dist` returns `index.html`; 503 with a hint when `web/dist` is missing).
- `churnguard/api/reader.py`: `Reader` = one read-role connection per request (autocommit) + `Paths`; rows come
  back JSON-safe (Decimal to float, UUID to text, dates to ISO strings, NaN to null).
- `churnguard/api/files.py`: run-folder helpers: manifests, `verified()` (sha256 equals the manifest entry; hashes
  cached by path, mtime and size), CSV/JSON readers, `changed_files()`.
- `churnguard/api/bodies/`: `runs.py` (run list, run detail, panes, drawers, previews, `publishable`), `replay.py`,
  `overview.py`, `model.py` (model, trend, cohorts), `training.py` (training, eda), `risk.py`, `monitoring.py`,
  `database.py` (schema, rows, lineage), `requests.py` (request options and pending age).
- `churnguard/api/export.py` + CLI `python -m churnguard export` + `make export`.
- `core/requests.py` gains the request UI constants that lived in `dashboard/layout.py`: `PACE_CHOICES`,
  `DEFAULT_PACE`, `WATCHER_TIMEOUT_SECONDS`.

### 5.2 Frontend (`web/`)

Vite 8, React 19, TypeScript, vitest, Playwright. Layout:

```
web/src/api        client.ts (one Client, mode from /api/health), poll.ts, types.ts
web/src/model      pure, vitest-tested: format, route, stages, runState (reducer, follow, status line), notice,
                   replay, csv, charts, overview, training, calls, monitoring, database
web/src/copy       every sentence the console prints, as functions of data
web/src/styles     tokens.css, tokens.ts, global.css (+ token and "never" tests)
web/src/app        App shell, ConsoleContext, useResource, useRoute, useReducedMotion, useCountUp
web/src/components TopBar, ModeChip, StageRail, Chip, Card, Stat, DataTable, BarRow, LineChart, Pane, Drawer,
                   Section, States
web/src/views      Overview, PipelineRun, Training, Calls, Monitoring, Database (+ CSS modules)
web/e2e            Playwright: console.spec.ts (static build), states.spec.ts (live states via route mocks)
```

Vite: `base: './'`; dev server on 127.0.0.1:5173 proxies `/api` to `CHURNGUARD_API` (default
`http://127.0.0.1:8000`); `vite preview` has no proxy, so it exercises snapshot mode.

## 6. API contract

All routes are on 127.0.0.1, `GET` routes are read-only and answer `Cache-Control: no-store`. A database failure
answers 503 `{"detail": "database: <ExceptionName>"}`. Timestamps are ISO 8601 with offset; the console prints them
as `YYYY-MM-DD HH:MM UTC`. Every list has a stable order (`ORDER BY` with a unique tiebreaker).

Common shapes:

```ts
RunSummary = { run_id: string; batch_run_id: string; run_type: 'training'|'scoring'|'labels';
  status: 'running'|'completed'|'failed'; started_at: string; completed_at: string|null; as_of_date: string|null;
  failed_stage: string|null; failed_step: string|null; is_project: boolean;
  project: {format: string; training: string; scoring: string|null; labels: string|null;
            status: string; blocked_by: string|null} | null;
  request: {kind: string; tune: boolean; scenario: string; pace_seconds: number} | null }
Pane = { name: string; number: number; run_id: string|null;
  state: 'WAITING'|'RUNNING'|'OK'|'WARN'|'CRITICAL'|'FAILED'|'BLOCKED'|'NOT IN RUN';
  duration_ms: number|null; duration_text: string|null; steps: {name: string; status: string; detail: string}[];
  inputs: string[]; measures: {key: string; text: string}[]; decisions: string[]; outputs: string[];
  handoff: string[]; warnings: string[]; error: string|null; blocked_by: string|null;
  will_read: string[]; will_write: string[] }
Preview = { path: string; kind: 'table'|'json'|'markdown'|'binary'|'changed'|'withheld'|'missing';
  columns?: string[]; rows?: unknown[][]; total_rows?: number; json?: unknown; text?: string; bytes?: number }
Drawer = { run_id: string; stage: string; decisions: {subject: string; decision: string; evidence: string}[];
  checks: {name: string; status: string; value: string; expected: string}[]; changed: string[];
  preview: Preview|null; drift: {rows: {feature: string; kind: string; psi: number; status: string;
  n_rows: number}[]; bands: string|null} | null }
```

| Route | Body |
|---|---|
| `GET /api/health` | `{ok: true, version, database: 'ok'|'unavailable', model: {version, threshold, medium_floor}|null}`; `ok` is true whenever the server answers |
| `GET /api/overview` | `{results: <core.results.collect()>|null, latest_scoring: {run_id, as_of_date, scored, tiers: {HIGH, MEDIUM, LOW}, onboarding, call_list, expected_loss_eur, loss_per_customer_eur, rows_received, rows_quarantined, level, alerts: Alert[]}|null, project_run_id: string|null, stages: {name, number, level, state, model_version, metrics: {...}, tested_columns?: number}[]}` |
| `GET /api/runs` | `{runs: RunSummary[] (newest 50), running: id|null, latest_project: id|null, default: id|null}`; default = running, else the latest Run project, else the newest run |
| `GET /api/runs/{id}` | `{run: RunSummary, kind: 'project'|'training'|'scoring'|'labels', status, failed: {stage, step, message}|null, linked: {training, scoring, labels}, stages: Pane[], labels: Pane[]|null, drawers: {"<run_id>/<stage>": Drawer}}`; drawers exist for finished stages only; 404 for an unknown id |
| `GET /api/runs/{id}/replay` | `{run_id, initial: Pane[], frames: {t_ms, event: {run_id, seq, stage, kind, step, level, message}, pane: Pane}[], final_status}`; 409 while the run is running |
| `POST /api/run` | body `{kind, tune, scenario, pace_seconds}` (JSON only, else 415); 202 `{requested: true}`; 400 `{detail}` for a bad request; 409 `{detail: "a run is already requested"}` |
| `GET /api/requests` | `{pending_age_seconds: number|null, watcher_timeout_seconds, kinds, scenarios, pace_choices, default_pace, max_pace_seconds}` (live only) |
| `GET /api/training` | `{run_id, source: 'production'|'latest', model_version, cleaning, eda, features, model, registry, missing: string[]}` (section 8.3) |
| `GET /api/eda` | `{dataset_sha256, split: 'train', cramers_v_rule, tenure_bucket, tenure_segments: {tenure_from, tenure_to, n, churned, churn_rate}[], tenure0: {n, churned, rate}, churn_rate}` |
| `GET /api/model` | `{production: {...model_versions row}|null, registry: {version, stage, registered_at, promoted_at, archived_at, model_sha256}[], registry_events: {created_at, message}[], shap: {method, sample, seed, top: {feature, mean_abs_shap}[]}|null}` |
| `GET /api/risk` | `{run_id, as_of_date, model_version, threshold, medium_floor, scored, tiers: {HIGH, MEDIUM, LOW, ONBOARDING}, loss_per_customer_eur, call_list: CallRow[], call_list_total: {customers, expected_loss_eur}, campaigns: {rule_id, action, customers, total_offer_cost_eur, cost_basis}[], offer_cost_eur, offer_rules, onboarding: {customers: {...}[], rule: {rule_id, action, owner}|null}}` |
| `GET /api/trend` | `{runs: {run_id, as_of_date, completed_at, customers_scored, high_count, medium_count, low_count, onboarding_count, share_high, drift_alert, max_psi, max_psi_feature, alerts_raised}[]}` (last 10 completed scoring runs) |
| `GET /api/monitoring` | `{run_id, as_of_date, level, exit_code, alerts, bands, drift, prediction, schema, quarantine: {rows_received, rows_quarantined, rows}, reference: {recall, precision}|null, heartbeat: {completed, failed, last_finished, runs}, steady_note}` |
| `GET /api/cohorts` | `{cohorts: {cohort_run_id, as_of_date, n_labelled, n_churned, tp, fp, fn, tn, recall, precision, business_cost_eur}[], latest_labels: {run_id, cohort_run_id, auc_roc, brier, outcomes_loaded, linked, unlinked, deactivated}|null, waiting: string[]}` |
| `GET /api/db/schema` | `{tables: {name, columns: Column[], primary_key, foreign_keys: {column, table, ref_column}[], rows, insert_only, writers, has_run_filter}[], views: {name, columns: Column[], reads: string[], rows}[]}` |
| `GET /api/db/{object}?limit=1000&run=<uuid>` | `{object, total, limit, run, columns: string[], rows: unknown[][]}`; allow-list of the 16 objects (404 otherwise), `1 <= limit <= 10000`, `run` must be a UUID (400) and only on objects with `batch_run_id` (live only) |
| `GET /api/lineage/{prediction_id}` | the `v_prediction_lineage` row, 404 when unknown |

## 7. Snapshot export

`make export` (`python -m churnguard export`) rebuilds `web/public/data/` from scratch, committed:

```
meta.json        {format: "churnguard.console-snapshot/1", snapshot_of, code_version, model_version,
                  project_run_id, runs: [ids]}
overview.json  training.json  eda.json  model.json  risk.json  trend.json  monitoring.json  cohorts.json
runs.json                  the /api/runs body limited to the exported runs (default = the project)
runs/<run_id>.json         run detail of the newest completed Run project's training, scoring and labels runs,
                           passed through publishable() (raw dataset previews withheld)
replay/<run_id>.json       the replay of that Run project (keyed by its training run id)
db/schema.json             /api/db/schema
lineage/<prediction_id>.json   the call list's top 20 of the exported scoring run
```

Each file holds exactly the API body (`json.dumps(..., ensure_ascii=False, indent=1)` + newline). The run-detail
files equal `publishable(api_body)`; `runs.json` equals the API body filtered to the exported runs. Export refuses to
run (exit 1, nothing written) when there is no completed Run project or no production model.

## 8. Screens and their data

All sentences live in `web/src/copy`; numbers enter them as arguments. Sample sizes print next to metrics
("recall 0.694, 25 of 36 churners").

### 8.1 Overview (`/api/overview`, `/api/health`)
Hero (the only gradient), latest-scoring card from `latest_scoring` (tiers with share of scored, call list, expected
loss = sum of the call list's `expected_loss_eur`, onboarding, highest alert), three plain-word cards, the leak block
from `results.dataset` (rows read, copies removed, customers kept with shares), held-out test AUC / recall /
precision from `results.model.test` with counts (`flagged`, `n_churned`, `n_samples`) and the validation and
scoreable-only numbers beside them, nine stage cards whose one-liners come from each stage's manifest metrics.

### 8.2 Pipeline run (`/api/runs`, `/api/runs/{id}`, `/api/runs/{id}/replay`, `/api/requests`, `POST /api/run`)
Controls (live: kind, scenario, pace, re-tune with Optuna, Run project; snapshot: recorded run, pace, Replay recorded
run), run status line, state rail (one dot per pane), 3 x 3 panes (one column under 720 px), labels strip when the
project links a labels run, drawer. Pane groups by state: WAITING shows WILL READ / WILL WRITE dimmed; RUNNING shows
INPUT and STEPS with marks `ok`, `>>` (running), `..` (pending); finished shows INPUT, MEASURE, WARN, OUTPUT, NEXT;
BLOCKED and NOT IN RUN show one dim line. Clicking a pane pins the drawer (`#/run/:id/stage/:runId/:stage`);
Follow live unpins and the drawer follows RUNNING, else FAILED, else the next WAITING after a finished stage, else the
last finished stage. Drawer: INPUT | WHAT IT DID AND MEASURED (steps, measures, decisions, checks) | OUTPUT with
`next:` lines, then the verified preview of the primary output; stage 7 adds the PSI bar chart; a file whose hash
changed reads "changed since the run" and shows no preview.

### 8.3 Training story (`/api/training`, `/api/eda`, `/api/model`)
Five sections from the production model's training run: (1) cleaning: rows read, copies removed, customers kept,
family sizes, exact and near copies, cleaning steps table, split table with tenure-0 and scoreable counts, the WARN
level; (2) exploration: numeric tests (p-value, Cohen's d, band, skewness, transform), categorical tests (p-value,
Cramer's V with a rule marker at the configured 0.15, decision), class balance, drop candidates and max VIF, churn
rate by tenure segment (training split, `/api/eda`); (3) decisions and features: input counts by group, engineered
feature table (family, formula, Cohen's d, signal, constant and not-significant flags shown openly); (4) training:
parameters with source (frozen or tuned), MLflow run id, train and validation AUC and their gap, threshold curve
(precision and recall against threshold, the chosen threshold and medium floor marked), SHAP top 10 with engineered
features labelled; (5) gates (value, limit, PASS/MISSED), the overfit warning, the four metric sets (val,
val scoreable, test, test scoreable) with confusion counts and cost, the test-bound shortfall, cost against flagging
nobody, the golden check and registry stage.

### 8.4 Who to call (`/api/risk`, `/api/trend`, `/api/eda`)
Tier KPIs with their probability ranges, expected loss with its assumption, the call table (rank, customer,
probability, tier, three reasons, action, rule and owner, loss; 8 rows with "show all"), campaign sizes and offer cost,
onboarding card with the tenure-0 churn rate of the training split, share-HIGH line chart, CSV download built in the
browser from `call_list` (works in snapshot mode).

### 8.5 Monitoring (`/api/monitoring`, `/api/cohorts`, `/api/model`, `/api/trend`)
Alert banner from `alerts` (with the steady-scenario note when it applies), critical and warning counts of inputs,
PSI bars per input with the warning and critical bands, highest PSI per run line chart with alerts per run,
prediction drift (score PSI, flagged share against reference, mean probability), schema drift table, quarantine
count and first refused rows, graded cohorts with the scoreable-test reference tick and the warning drop, latest
graded cohort AUC and Brier, registry card and version list with registry events, run heartbeat (last 30 runs with
the highest stage level, counts of completed and failed runs, last finished time).

### 8.6 Database (`/api/db/schema`, `/api/db/{object}`, `/api/lineage/{id}`)
Ten table cards (colour, row count, PK chip, FK chips in the target table's colour, insert-only mark, written by),
the selected object's columns (key, name, type, reference), referenced-by and read-by-views lists, six dashed view
cards listing what they read, a rows panel (live: row limit and run filter; snapshot: row count and "rows are
available in live mode"), and on `predictions` a prediction-id lookup that shows the lineage row.

### 8.7 Where each Streamlit block went

| Streamlit | Console |
|---|---|
| Status caption (run counts, last finished, production model) | Monitoring heartbeat header; model chip in the top bar |
| Sales KPIs, who to call first, new customers, trend, CSV | Who to call |
| Last training: version, threshold, scoreable recall/precision, metrics table, gate results, SHAP, MLflow id | Training story sections 4 and 5; registry card on Monitoring |
| Run heartbeat, data drift, schema and prediction drift, delayed labels, registry, quarantine | Monitoring (the full feature-by-run PSI matrix stays in Database, `monitor_results`) |
| Lineage | Database, prediction-id lookup on `predictions` |
| EDA: feature decisions, encoding rule chart, churn by tenure segment | Training story sections 2 and 3 |
| Database tab | Database |
| Pipeline run page | Pipeline run |

## 9. Live, snapshot and replay

- Mode is decided once: `GET /api/health` answering JSON `{ok: true}` means live; anything else (no server, or a
  static host returning `index.html`) means snapshot, described by `data/meta.json`.
- Mode chip: live "LIVE <host>" in teal; snapshot "SNAPSHOT of <date> <code version>" in amber.
- Live run flow: Run project posts the request, then the page polls `GET /api/requests` and `GET /api/runs` every
  1.5 s until the new run appears, then `GET /api/runs/{id}` every 1.5 s while its `status` is `running` or a request
  is pending; polling stops when the run ends. The button is disabled while any run is running. Notices: pending age
  up to 10 s "Requested. Waiting for the watcher to start it."; older "Request queued behind the running run" when a
  run is running, else "Watcher not responding. Start it: make up".
- Replay: the client feeds `initial`, then each frame, into the same reducer the poller feeds (a poll result replaces
  the state; a frame replaces one pane). Pace (seconds per frame) comes from the request options in live mode and
  from the fixed choices 0, 1, 2, 5 in snapshot mode; 0 and reduced motion apply the final state at once. Live mode
  can replay any finished run; snapshot mode only the exported project.
- Snapshot mode never writes: no POST, the CSV is built from the JSON, lineage works for exported ids only.

## 10. Errors and empty states

Each screen shows its own states: loading, error with Retry (a 503 names the broken part), and empty ("No scoring run
yet. Start one from Pipeline run.", "No production model. Promote one: make promote VERSION=<version>.", "Waiting for
labels: a cohort is graded once its outcome window has closed."). A missing or changed stage file is listed by path
("changed since the run" / "missing"), never silently skipped.

## 11. Accessibility and layout

Skip link; one `h1` per screen; landmarks (`header`, `nav`, `main`); tabs are links with `aria-current="page"`; panes
are buttons with an accessible name ("stage4-training, OK, open details"); the drawer is a labelled region that
receives focus when pinned; charts have a text alternative (table or `aria-label` with the values); focus ring 2 px
ice; contrast pairs tested in vitest; at 390 px every grid is one column, tables scroll inside their box and the page
never scrolls sideways.

## 12. Testing

- **pytest** (`tests/api/`): each body against the test database and the real runs of the `project_runs` fixture
  (numbers equal the source rows and verified files); pane serialisation; preview kinds including changed and
  withheld; replay ends in the recorded panes; `POST /api/run` 202 / 400 / 409 / 415; trusted host; SPA fallback;
  allow-list and limits of `/api/db/{object}`; export files equal the API bodies; export twice is byte-identical;
  the export holds no raw dataset row.
- **vitest** (`web/src/**/*.test.ts`): client mode detection and URLs, poll stop rules, format, route, reducer,
  follow rule, status line, notice, replay schedule, CSV, chart scales, screen mappers on the committed snapshot,
  copy, tokens and contrast, the "never" list (no colour outside the palette, no gradient outside the hero and rail,
  no `backdrop-filter`, no 3D).
- **Playwright** (`make web-check`, static build at 1440 x 900 and 390 x 844): every route renders with no console
  error and no horizontal scroll, keyboard path through tabs, panes and drawer, reduced motion shows final states,
  replay reaches the recorded final panes; `states.spec.ts` mocks `/api/*` for live states (running run polling,
  409 notice, watcher notice, changed file, database unavailable). Screenshots are written for review.
- **CI**: the existing Python job plus a web job (`npm ci`, `tsc --noEmit`, `vitest run`, `vite build`).

## 13. What is removed and what changes

Removed after parity: `dashboard/`, `tests/dashboard/`, `.streamlit/`, the `streamlit` and `altair` dependencies,
the `dashboard` compose service, the `page_env` fixture. Changed: `make dashboard` builds the web app and serves the
console on 127.0.0.1:8000; new `make web`, `make web-test`, `make web-check`, `make export`; the app image builds
`web/` in a Node stage; the `api` service mounts `runs` (read-only) and `landing` (for request files); README and the
API docstring describe the console. The demo video under `docs/media/` is re-recorded later.

## 14. Out of scope

Light theme, i18n, login, settings page, 3D, particles, animated gradients, a chart library, an ER diagram with routed
lines, a SQL editor, editing offers or thresholds from the UI, websockets, separate sales and ML apps, a fairness
page (`fairness.csv` is the stage 5 drawer preview), a mobile-first redesign.

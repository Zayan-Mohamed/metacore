# The live system (ADR 0006)

Every hour the pipeline fetches today's weather for the four islands and runs it through the
modules. It stores everything, and the control room at `/` shows it.

```
Open-Meteo (only network call)
  → Module 1: today's inputs, per-asset vulnerability t+1..t+6 (ST-GNN, residual LSTM,
              persistence), the 28-feature state, grid snapshots for now..now+6
  → Module 2: uncertainty per asset (real EDL head, two-hour hysteresis)
  → Module 3: System 1 or System 2 plan for this hour (advice; docs/module3.md section 31)
  → Module 4: can the grid carry each hour with no action, and does M3's plan pass?
              (risk-certified, northern-islands-v1)
  → PostgreSQL: runs, weather_fetches, forecasts, uncertainty, gating, grid_checks, live_scores
  → scoring: each stored forecast is compared with the score its hour actually reached
```

**What is live and what is modelled.** Weather is today's: a numerical weather model, so it is
marked interpolated. Load is the latest ledger year's same month, shaped by today's temperature.
Fragility is carried forward from the last ledger month (stale). The islands have no electrical
telemetry, and nothing claims they do: Module 3's three SCADA inputs are marked missing. Nothing
in this system switches equipment. Module 3's gate is
`services/learned/module3_metapolicy/artifacts/pipeline/live_islands/gate_seed0.pt`
(`METACORE_M3_CKPT` overrides it).

## Run it on this laptop

```bash
# 1. the database (once per boot); data lives outside iCloud in ~/.metacore/pgdata
/opt/homebrew/opt/postgresql@18/bin/pg_ctl -D ~/.metacore/pgdata \
  -o "-p 5433 -c listen_addresses=127.0.0.1" -l ~/.metacore/postgres.log start

# 2. the hourly pipeline (runs now, then at five past every hour)
cd services/orchestrator && nohup ../../.venv/bin/python -m app.pipeline run >> ~/.metacore/pipeline.log 2>&1 &

# 3. the gateway and the dashboard
uv run uvicorn gateway.main:app --app-dir services/gateway --port 8010
cd apps/dashboard && GATEWAY_URL=http://127.0.0.1:8010 pnpm dev     # → http://localhost:5173
```

`python -m app.pipeline once` runs a single hour. The laptop must stay awake: an hour missed
while it sleeps is simply not forecast. When it wakes, the next run catches up.

## Run it on Windows (PowerShell)

Needs PostgreSQL 18, `uv`, Node.js and Module 2's `edl_real.onnx`. All commands start at the
repository root. Run the first block once.

```powershell
uv sync --all-packages --all-extras
corepack pnpm install
cd services\learned\module2_auq_engine
uv run python train_real.py
uv run python export_onnx.py --real
cd ..\..\..
$pg = "C:\Program Files\PostgreSQL\18\bin"
& "$pg\initdb.exe" -D "$HOME\.metacore\pgdata" -U metacore -A trust -E UTF8
```

Start the database (once per boot), then create the two databases (first time only; the second
one is for the tests):

```powershell
$pg = "C:\Program Files\PostgreSQL\18\bin"
& "$pg\pg_ctl.exe" -D "$HOME\.metacore\pgdata" -o "-p 5433 -c listen_addresses=127.0.0.1" -l "$HOME\.metacore\postgres.log" start
& "$pg\createdb.exe" -h 127.0.0.1 -p 5433 -U metacore metacore
& "$pg\createdb.exe" -h 127.0.0.1 -p 5433 -U metacore metacore_test
```

Then use one window each, and leave all three open:

```powershell
# the hourly pipeline (runs now, then at five past every hour)
cd services\orchestrator; $env:PYTHONUTF8 = "1"; ..\..\.venv\Scripts\python.exe -m app.pipeline run
```

```powershell
# the gateway
uv run uvicorn gateway.main:app --app-dir services/gateway --port 8010
```

```powershell
# the dashboard, at http://localhost:5173
cd apps\dashboard; $env:GATEWAY_URL = "http://127.0.0.1:8010"; corepack pnpm dev
```

`-A trust` lets any program on this computer connect without a password. That is acceptable only
because the database listens on 127.0.0.1; do not use it on a shared or networked machine.
If port 5433 is taken, pick another and set `METACORE_DB_URL` in the pipeline and gateway windows.

## On the home server (Raspberry Pi)

`docker-compose.yml` has the `db` service under profile `live`. Set `METACORE_DB_PASSWORD`. The
pipeline and gateway read `METACORE_DB_URL`. Module 2's `edl_real.onnx` must be on the machine:
it is git-ignored, so ask Duwaragie to publish it. Hosting the CEB-derived bundle needs the signed
approval first (ADR 0006, clauses 7 and 8).

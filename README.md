# AI Data Analyst

Upload CSV files and ask questions about them in plain English. The analyst answers with exact
figures, draws charts, finds anomalies and data quality problems, writes SQL and pandas code, and
shows how it reached every answer.

It is built as an agent: an LLM plans each answer and calls tools, while deterministic code runs the
SQL, draws the charts and detects the anomalies. Every number can be traced to a query result, and
the app checks this automatically.

**Demo video:** [watch the 38-second demo](https://cdn.jsdelivr.net/gh/manavjungi/ai-data-analyst@main/docs/demo.mp4) ([file](docs/demo.mp4)) · **API docs:** `http://localhost:8000/docs` once running

| Ask a question | See how it got the answer |
|---|---|
| ![Answer with insights](docs/screenshots/02-answer.jpg) | ![SQL behind the answer](docs/screenshots/04-sql-steps.jpg) |
| ![Anomaly report](docs/screenshots/05-anomalies.jpg) | ![Daily volume spikes](docs/screenshots/06-anomaly-chart.jpg) |

More screenshots: [home](docs/screenshots/01-home.jpg) · [chart](docs/screenshots/03-chart.jpg) ·
[API docs](docs/screenshots/07-api-docs.jpg)

---

## Features

| Requirement | How it is met |
|---|---|
| Upload and validate CSV files | Multi-file upload with per-file results. Detects encoding and delimiter, rejects malformed or binary files, cleans column names, converts currencies, dates and decimal commas, and warns about duplicates and empty columns |
| Answer questions in natural language | Tool-calling agent that writes DuckDB SQL against the uploaded tables, including joins across files |
| Business insights and summaries | Quantified insights (totals, trends, top and bottom performers, unusual values) in a consistent answer format |
| Charts | `create_chart` tool: bar, line, area, pie, scatter and histogram, validated before drawing (for example, no pie with 15 slices or negative values) |
| SQL and pandas code | Every executed SQL query is shown. Pandas code is generated on request and labelled as not executed |
| Anomaly detection with explanations | Robust z-scores against each value's own group (for example, a price against other prices for the same product), unexpected negatives and daily volume spikes, each with a plain-language reason |
| Explain the reasoning | Each answer ends with "How I got this", and the UI shows every step's purpose, SQL and result table |
| Conversation context | Per-session memory of recent turns, including the SQL used, so follow-ups like "Generate SQL for this analysis" work |

**Bonus features:** multi-file analysis (joins and foreign-key checks), dashboard-style answers,
data quality checks, agentic workflow with tool calling, streaming progress (Server-Sent Events),
Markdown report export, CSV download of every result, structured JSON logging with request IDs,
an evaluation framework, an automatic number self-check, Docker support, and a raspberry-and-cream
interface whose charts stay readable without relying on colour (outlines, dash patterns and marker shapes).

## Quick start

You need an API key for an OpenAI-compatible LLM. A free
[Gemini key](https://aistudio.google.com/apikey) works out of the box.

```bash
git clone https://github.com/manavjungi/ai-data-analyst.git
cd ai-data-analyst
cp .env.example .env        # then set LLM_API_KEY in .env
```

### With Docker (recommended)

```bash
docker compose up --build -d
docker compose ps            # api shows (healthy), ui shows Up
```

Open the UI at http://localhost:8501 and the API docs at http://localhost:8000/docs. Click
**Use sample data** to try it straight away. `docker compose logs api` shows the JSON logs and
`docker compose down` stops both services.

The API key is read from `.env` at runtime and is never copied into the image. Both services run
as a non-root user.

### Without Docker

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the locked dependencies.

```bash
uv sync
uv run uvicorn analyst.api.app:create_app --factory --port 8000 --no-access-log   # terminal 1
uv run streamlit run src/analyst/ui/app.py                                        # terminal 2
```

There is also a terminal chat: `uv run analyst` (or `uv run analyst path/to/file.csv`).

### Deploy on Render (free)

`render.yaml` describes both services, so Render can create them in one step.

1. In the [Render dashboard](https://dashboard.render.com), choose **New → Blueprint** and connect this repository.
2. When asked for values, enter your `LLM_API_KEY` and set `API_URL` to
   `https://ai-data-analyst-api.onrender.com`.
3. Apply. The first build takes several minutes. When both services are live, open the API service:
   if its URL differs from the one you entered (Render adds a suffix when a name is taken), update
   `API_URL` on the UI service under **Environment**. It redeploys automatically.
4. Open the UI service's URL.

On the free plan each service has 512 MB of RAM (in a local simulation with the same limits the API
peaked at about 330 MB) and sleeps after 15 minutes without traffic, so the first visit after a pause
takes about a minute to wake up. The API key is stored only in Render's environment settings.

### Configuration

All settings are environment variables (or `.env`); see [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | (required) | API key for the LLM provider |
| `LLM_BASE_URL` | Gemini's OpenAI-compatible endpoint | Use `https://api.openai.com/v1` for OpenAI |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Primary model |
| `LLM_FALLBACK_MODELS` | `gemini-flash-latest,gemini-3.5-flash` | Tried in order on rate limits, retired models or outages |
| `AGENT_VERIFY_NUMBERS` | `true` | Re-check answers whose numbers are not found in any tool result |
| `MAX_UPLOAD_MB` / `MAX_FILES_PER_SESSION` | `25` / `10` | Upload limits |
| `QUERY_TIMEOUT_S` / `QUERY_MAX_ROWS` | `10` / `1000` | Per-query time and row limits |
| `SESSION_TTL_MINUTES` / `MAX_SESSIONS` | `60` / `50` | Idle expiry and capacity of in-memory sessions |
| `LOG_JSON` | `false` (`true` in Docker) | One JSON object per log line |

## Architecture

```mermaid
flowchart TD
    user([User]) --> ui[Streamlit UI]
    ui -- "HTTP + Server-Sent Events" --> api[FastAPI backend]
    api --> sessions[Session manager: one sandboxed DuckDB + agent per user]
    sessions --> agent[Agent loop]
    agent <--> llm[(LLM: Gemini or any OpenAI-compatible API)]
    agent --> tools{{Tools}}
    tools --> sql[run_sql]
    tools --> chart[create_chart]
    tools --> anomalies[detect_anomalies]
    tools --> quality[check_data_quality]
    sql --> guard[SQL guard: read-only SELECT only]
    chart --> guard
    guard --> db[(DuckDB, no file or network access)]
    anomalies --> db
    quality --> db
    agent --> check[Number self-check before answering]
```

1. The **UI** talks to the backend only over HTTP, so either side can be replaced or scaled on its own.
2. Each **session** owns an in-memory DuckDB database and an agent with its own conversation memory.
   Sessions expire when idle, and the least recently used one is evicted at capacity.
3. The **agent** sends the question and a compact schema summary to the LLM. The LLM never sees the raw
   data. It asks for tools, our code runs them, and the results go back until it can answer. Failed tool
   calls are returned as errors, so the model fixes its own SQL.
4. **Statistics detect, the LLM explains.** Anomaly and quality checks are deterministic, reproducible
   Python; the LLM groups and explains their findings.
5. Before an answer is returned, a **self-check** looks for numbers that do not appear in any tool
   result. If it finds some, the agent gets one turn to recompute them with SQL. The revision is kept only
   if it is better, and anything still unverified is shown to the user.

### Security: three independent layers

LLM-written SQL is treated as untrusted:

| Layer | What it stops |
|---|---|
| Sandboxed DuckDB (`enable_external_access=false`, configuration locked) | Reading or writing files, URLs or extensions on the server |
| SQL guard (sqlglot syntax tree, allowlist) | Anything but a single read-only `SELECT` over known tables: no `DROP`, `DELETE`, `COPY`, `ATTACH`, `SET` or `read_*()` |
| Resource limits | Runaway queries (10 s timeout via interrupt, 1 GB memory cap, 1,000-row result cap) |

The LLM never generates code that is executed: charts are drawn from a validated spec, and pandas code
is shown, not run. Session IDs are masked in logs, and errors never expose internals.

## Evaluation

`uv run python -m analyst.evaluation` runs 13 cases from [eval/cases.toml](eval/cases.toml) against
the sample data, each in a fresh session, and writes [eval/results/latest.md](eval/results/latest.md).
Expected values were computed independently from the CSV files. The checks cover the tools used,
chart types, expected values (with numeric tolerance), planted-anomaly precision and recall, data quality
findings, refusal of destructive requests, honesty on unanswerable questions, and an LLM-call budget.

Latest run (Gemini 3.5 Flash-Lite, free tier):

| Metric | Result |
|---|---|
| Cases passed | **13/13** (51/51 checks) |
| Groundedness: numbers traced to tool results | **100%** of 106 numbers |
| Planted anomalies: recall / precision | **100% / 100%** |
| Answers revised by the number self-check | 4 of 13 |
| Mean LLM calls / tokens per question | 2.7 / 9,216 |
| Latency: median / p95 | 6.6 s / 12.5 s |

How the design changed with each run:

| Change | Effect measured by the suite |
|---|---|
| Statistical anomaly tool instead of LLM-written SQL | 15/20 → 20/20 planted issues found; 7 → 2 LLM calls; about 5× fewer tokens |
| Prompt rule: all arithmetic in SQL | Category shares that added up to 102.3% → exact values |
| Number self-check (keep the revision only if better) | Groundedness about 85–90% → 98.9%, for about one extra LLM call when triggered |
| Guard against degenerate replies (for example, an answer of just "5") | Caught a rare model failure seen in one run |
| Prompt: compute shares, running shares and totals in the first query; skip insights that need uncomputed numbers | Self-check revisions 6 → 4 of 13; mean LLM calls 3.1 → 2.7; median latency 10.5 s → 6.6 s |
| Prompt: answer without tools when the schema shows the data is missing | Unanswerable question: up to 7 LLM calls → 1 |

**Groundedness** is the share of numbers in answers that can be traced to a tool result. Numbers
are extracted from the answer, ignoring code, dates, IDs and small counts, and matched against tool
outputs with rounding tolerance. LLM output varies between runs even at temperature 0, which is why
this runs as a repeatable suite rather than a one-off check.

## Testing

```bash
uv run pytest                       # 173 tests, about 20 s, no network or API key needed
RUN_LIVE_TESTS=1 uv run pytest      # adds one test against the real LLM
uv run ruff check .                 # lint
```

The agent is tested with a scripted fake LLM, so tests are deterministic, free and offline. The
suite covers CSV validation edge cases, the SQL sandbox and guard (including attack queries), every
chart rule, the anomaly detector on synthetic data and on the planted ground truth, quality checks, the
agent loop (self-correction, step limits, memory, self-check), the LLM client's fallback rules, every
API status code, streaming, session expiry, and the UI client (including a Streamlit `AppTest`).

## Project structure

```
src/analyst/
├── data/          CSV validation, sandboxed DuckDB store, SQL guard
├── agent/         agent loop, tools (sql, chart, analysis), prompts, number grounding check
├── analysis/      anomaly detection and data quality checks (pure pandas)
├── llm/           OpenAI-compatible client with retries and model fallback
├── api/           FastAPI app, routes, sessions, schemas
├── ui/            Streamlit app and API client
├── evaluation/    evaluation runner, scoring and reports
├── charts.py      validated Plotly chart builder
├── cli.py         terminal chat
└── config.py      settings from environment variables
data/samples/      sample CSVs with planted anomalies (see its README)
eval/              evaluation cases and latest results
tests/             pytest suite
```

## Assumptions and implementation notes

- **Data size:** files up to 25 MB each, at most 10 per session, held in memory. For much larger
  files, DuckDB would read the CSV directly from disk instead of going through pandas.
- **Sample data** is synthetic and generated with a fixed seed (`scripts/generate_sample_data.py`), so
  planted anomalies and quality issues are known exactly. See [data/samples/README.md](data/samples/README.md).
- **Duplicates** are reported but kept, so totals include them unless the user asks otherwise. The
  anomaly detector ignores exact duplicates only when the table has an ID column.
- **Relative dates** ("last month") are interpreted against the latest date in the data.
- **Ambiguous terms** (for example, "underperforming") are given an explicit definition in the answer.
- **Sessions** are in memory: they are lost on restart and not shared across API replicas.
- **Model choice:** Gemini 3.5 Flash-Lite was chosen after measuring latency on the free tier (about 1 s
  per call against 20–50 s for larger Flash models) with equal accuracy on the evaluation set.
- **No authentication:** session IDs are random and unguessable, but anyone with an ID can use that session.

## Limitations and future work

- Authentication, per-client rate limiting and Redis-backed sessions for multi-replica deployment.
- Anomaly detection is per column. Next: consistency rules (revenue vs quantity × price) and a
  multivariate model such as Isolation Forest.
- Forecasting (for example Holt-Winters on monthly series) as an additional tool.
- Run generated pandas code in an isolated sandbox to verify it against the SQL result.
- An LLM-as-judge rubric for answer clarity alongside the deterministic checks.

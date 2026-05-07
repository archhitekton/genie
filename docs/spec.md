# GENIE — GE Intelligence Engine for IS300

## Why
A personal AI mechanic that knows your car inside-out — answering technical questions
with citations from the workshop manual, IS300 forums, live parts pricing from
Amayama/eBay AU, and relevant YouTube DIY videos. Car identity loaded from a
centralised profile — not hardcoded anywhere.

## What
A Python RAG chatbot with:
- **Car Profile** — centralised Supabase record that is the single source of truth for all car identity, specs, and history. Loaded once, injected everywhere. Scales to multiple cars and users.
- Multi-source ingestion pipeline (PDFs, forums, YouTube transcripts)
- Supabase pgvector store with namespace-aware retrieval
- Voyage-3.5-lite embeddings for all document chunks
- Claude Haiku 4.5 as the LLM reasoning layer
- Agentic query router that directs queries to the correct namespace
- Streamlit chat UI with cited answers, parts links, and YouTube cards
- **PredictionEngine** — TimesFM 2.5 (200M, PyTorch) time-series forecasting for:
  - Second-hand market car price tracking and prediction
  - Parts price trend forecasting (per part number)
  - Mechanical job cost forecasting (per job type)

---

## Constraints

### Must
- Python 3.11+
- `anthropic` SDK — model: `claude-haiku-4-5`
- `voyageai` SDK — model: `voyage-3.5-lite` (exact API model string)
- `supabase-py` for all vector and structured storage
- `llama-index` as the RAG orchestration framework
- `llama-index-vector-stores-supabase` for pgvector integration
- Supabase pgvector extension enabled on the project
- All secrets via `.env` — never hardcoded
- Chunking strategy: hierarchical for PDFs, semantic for forum/web content
- Every answer must include source citations (document title + URL or page number)
- Car context loaded exclusively from `car_profiles` Supabase table — never from `.env` or hardcoded values
- Car profile injected into every system prompt via `CarProfileService.get_system_prompt(car_id)`
- `timesfm` — model: `TimesFM_2p5_200M_torch` (PyTorch backend), loaded from `google/timesfm-2.5-200m-pytorch`
- TimesFM `ForecastConfig` with `use_continuous_quantile_head=True` for prediction intervals
- `pytest` for all unit and integration tests
- `ruff` for linting

### Must Not
- No LangChain — LlamaIndex only
- No Pinecone, Qdrant, Chroma or any external vector DB — Supabase pgvector only
- No OpenAI embeddings — Voyage only
- No GPT-4 / GPT-4o — Claude Haiku 4.5 only
- No async frameworks (FastAPI, asyncio) in Phase 1 — synchronous only
- No authentication layer in Phase 1
- No Docker in Phase 1
- Do not scrape live eBay/Amayama in Phase 1 — use static fixture JSON for parts data
- Never hardcode car details in `.env`, config files, or source code — always load from `car_profiles` table

### Out of Scope (Phase 1)
- Live eBay AU API integration
- Live Amayama scraper
- Repco / Burson's / Sparesbox scrapers
- Proactive maintenance alerts
- Mobile UI
- Multi-car support
- User accounts / auth
- Deployment to cloud (Railway, Fly.io, Vercel)
- **PredictionEngine (T7) — deferred to Phase 2**
  - Reason: insufficient historical data exists at Phase 1 launch
  - TimesFM needs minimum 10 data points per series
  - Car market prices: ~10 weeks of weekly scraping to reach threshold
  - Parts prices + job costs: months–years of real transactions to reach threshold
  - Phase 1 builds the schema + tables only — data collection starts immediately
  - Phase 2 activates TimesFM once data thresholds are met

### Phase 2 — PredictionEngine (activate when ready)
Conditions to unlock Phase 2:
- `car_market_prices` has ≥ 10 weekly data points (~10 weeks after Phase 1 launch)
- Weekly Carsales/Gumtree scraper running in background (cron job)
- `parts_price_history` and `job_cost_history` populated from real transactions

Phase 2 constraints (apply only when building T7):
- `timesfm` — model: `TimesFM_2p5_200M_torch`, loaded from `google/timesfm-2.5-200m-pytorch`
- `ForecastConfig` with `use_continuous_quantile_head=True` for prediction intervals
- `TIMESFM_DEVICE=mps` on Apple Silicon for faster inference
- No custom time-series model — TimesFM 2.5 zero-shot only before any fine-tuning
- No Prophet, ARIMA, or statsmodels — TimesFM only for all forecasting

---

## Current State
- No existing codebase — greenfield
- Relevant reference files: none
- Existing patterns: none — establish conventions in T1

---

## Architecture Overview

```
User Query (Streamlit)
        ↓
CarProfileService.load(car_id)     ← single source of truth
        ↓
Query Router (Claude Haiku 4.5)
        ↓
┌─────────────────────────────────────────────────┐
│  RAG Namespace selector (Phase 1 ✅):           │
│  - workshop_manual  (PDFs)                      │
│  - forums           (web scraped)               │
│  - youtube          (transcripts)               │
│  - parts_catalogue  (fixture JSON)              │
│  - service_history  (your invoices)             │
├─────────────────────────────────────────────────┤
│  PredictionEngine — Phase 2 ⏳ (data pending):  │
│  - car_market_prices  (second-hand valuations)  │
│  - parts_prices       (per part_number)         │
│  - job_costs          (per mechanical job type) │
└─────────────────────────────────────────────────┘
        ↓
Supabase pgvector retrieval + price_history tables
(voyage-3.5-lite embeddings, car_id scoped)
        ↓
Reranked top-k chunks (+ forecast results in Phase 2)
        ↓
Claude Haiku 4.5 — car profile injected as system prompt
        ↓
Streamlit UI — answer + sources + parts panel + YouTube cards
(+ price charts in Phase 2)
```

---

## Data Sources

| Namespace | Source | Ingestion Method |
|---|---|---|
| `workshop_manual` | Lexus IS300 2001–2005 FSM PDF | PDF loader → hierarchical chunker |
| `forums` | ClubLexus IS300 threads (top 100) | Web scraper → semantic chunker |
| `youtube` | YouTube IS300 DIY videos | YouTube Data API v3 → transcript chunker |
| `parts_catalogue` | Amayama fixture JSON (your cart data) | JSON loader → structured chunks |
| `service_history` | Frank's invoice + your parts orders | PDF/manual upload → flat chunker |

---

## Supabase Schema

```sql
-- Enable pgvector
create extension if not exists vector;

-- Car Profile table — the Instagram profile for your car
create table car_profiles (
  id               uuid primary key default gen_random_uuid(),

  -- Identity
  nickname         text not null,           -- e.g. "The Beast", "Project 2JZ"
  vin              text unique not null,
  registration     text,                    -- e.g. "ABC123"
  compliance_year  int,                     -- e.g. 2002

  -- Specs
  make             text not null,           -- e.g. "Lexus"
  model            text not null,           -- e.g. "IS300"
  chassis_code     text not null,           -- e.g. "JCE10R"
  engine_code      text not null,           -- e.g. "2JZ-GE"
  displacement_cc  int,                     -- e.g. 2997
  power_kw         int,                     -- e.g. 157
  transmission     text,                    -- e.g. "ATM"
  drivetrain       text,                    -- e.g. "RWD"
  body_style       text,                    -- e.g. "Sedan"
  colour           text,

  -- Current state
  odometer_km      int,                     -- e.g. 150000
  fuel_type        text,                    -- e.g. "Petrol"
  recommended_fuel text,                    -- e.g. "RON 98"
  tyre_size        text,                    -- e.g. "215/45R17"
  location         text,                    -- e.g. "Sydney, Australia"

  -- Owner
  owner_name       text,                    -- e.g. "John"
  mechanic_name    text,                    -- e.g. "Peter @ Frank's Auto"
  mechanic_phone   text,

  -- Meta
  avatar_url       text,                    -- photo of the car
  bio              text,                    -- e.g. "2JZ daily. Full OEM maintenance."
  created_at       timestamptz default now(),
  updated_at       timestamptz default now()
);

-- Documents table — scoped per car profile
create table documents (
  id          uuid primary key default gen_random_uuid(),
  car_id      uuid references car_profiles(id) on delete cascade,
  namespace   text not null,
  source_url  text,
  title       text,
  content     text not null,
  metadata    jsonb,
  embedding   vector(1024), -- voyage-3.5-lite default (supports 2048/1024/512/256)
  created_at  timestamptz default now()
);

-- Index for fast ANN search scoped by car
create index on documents
  using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

create index on documents (car_id, namespace);

-- Parts table — scoped per car profile
create table parts (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  part_number  text not null,
  description  text,
  supplier     text,
  price_aud    numeric,
  url          text,
  in_stock     boolean,
  updated_at   timestamptz default now()
);

-- -------------------------------------------------------
-- PREDICTION ENGINE TABLES (TimesFM 2.5)
-- -------------------------------------------------------

-- Car market price history — second-hand valuations over time
create table car_market_prices (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  source       text not null,           -- e.g. "carsales.com.au", "gumtree.com.au"
  listing_url  text,
  price_aud    numeric not null,
  odometer_km  int,
  listed_at    date not null,
  recorded_at  timestamptz default now()
);

create index on car_market_prices (car_id, listed_at);

-- Parts price history — tracks price per part_number over time
create table parts_price_history (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  part_number  text not null,
  supplier     text not null,
  price_aud    numeric not null,
  recorded_at  date not null
);

create index on parts_price_history (car_id, part_number, recorded_at);

-- Mechanical job cost history — tracks labour + parts cost per job type
create table job_cost_history (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  job_type     text not null,           -- e.g. "ignition_coil_replacement", "timing_belt"
  mechanic     text,
  parts_cost   numeric,
  labour_cost  numeric,
  total_cost   numeric not null,
  job_date     date not null,
  odometer_km  int,
  notes        text
);

create index on job_cost_history (car_id, job_type, job_date);

-- Forecast results cache — stores TimesFM outputs
create table forecast_results (
  id              uuid primary key default gen_random_uuid(),
  car_id          uuid references car_profiles(id) on delete cascade,
  forecast_type   text not null,        -- "car_price" | "part_price" | "job_cost"
  subject_key     text not null,        -- car_id for car_price, part_number for part_price, job_type for job_cost
  forecast_date   date not null,        -- when the forecast was generated
  horizon_days    int not null,         -- e.g. 90, 180, 365
  point_forecast  jsonb not null,       -- array of {date, value}
  quantile_10     jsonb,                -- lower bound (10th percentile)
  quantile_90     jsonb,                -- upper bound (90th percentile)
  context_points  int,                  -- number of historical data points used
  created_at      timestamptz default now()
);

create index on forecast_results (car_id, forecast_type, subject_key, forecast_date);
```

---

## Tasks

### T1: Project scaffold and environment setup
**What:** Create repo structure, install dependencies, configure `.env`,
validate Supabase connection and pgvector extension, validate Voyage and
Anthropic API keys with a smoke test call each.

**Files:**
```
genie/
├── .env.example
├── .gitignore
├── pyproject.toml              # uv-compatible, ruff + pytest config
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py               # loads .env, exposes settings
│   ├── db.py                   # Supabase client singleton
│   ├── car_profile.py          # CarProfile Pydantic model + CarProfileService
│   └── models.py               # Document, Part, ChatMessage Pydantic models
└── tests/
    ├── __init__.py
    └── test_config.py          # validates env vars load correctly
```

**Verify:**
```bash
uv sync
python -c "from src.config import settings; print(settings.supabase_url)"
python -c "from src.db import get_client; c = get_client(); print('supabase ok')"
uv run pytest tests/test_config.py -v
uv run ruff check src/
```

---

### T2: Supabase schema migration, car profile, and vector store setup
**What:**
- Run SQL migration to create `car_profiles`, `documents`, and `parts` tables
- Implement `CarProfileService` with methods:
  - `create(profile: CarProfile) -> CarProfile`
  - `get(car_id: str) -> CarProfile`
  - `get_by_vin(vin: str) -> CarProfile`
  - `update(car_id: str, **kwargs) -> CarProfile`
  - `get_system_prompt(car_id: str) -> str` — renders full car context string for LLM injection
  - `seed_default() -> CarProfile` — seeds Pubudu's IS300 as the default profile
- Implement `VectorStore` class wrapping supabase-py with methods:
  `upsert(docs)`, `similarity_search(query_embedding, car_id, namespace, top_k)`,
  `delete_namespace(car_id, namespace)`

`get_system_prompt()` output format:
```
You are GENIE, an expert mechanic assistant. You are helping with:

🚗 [nickname] — [year] [make] [model]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VIN:          [vin]
Chassis:      [chassis_code]
Engine:       [engine_code] [displacement_cc]cc [power_kw]kW
Transmission: [transmission] | Drive: [drivetrain]
Compliance:   [compliance_year] | Colour: [colour]
Odometer:     [odometer_km]km
Fuel:         [fuel_type] — Recommended: [recommended_fuel]
Tyres:        [tyre_size]
Location:     [location]
Mechanic:     [mechanic_name] [mechanic_phone]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[bio]

Answer only from the provided context. Always cite your sources.
```

**Files:**
```
src/
├── car_profile.py          # CarProfile Pydantic model + CarProfileService
├── vector_store.py         # VectorStore class
└── migrations/
    └── 001_initial.sql     # car_profiles + documents + parts tables
tests/
├── test_car_profile.py     # create, get, get_by_vin, get_system_prompt
└── test_vector_store.py    # upsert + search round-trip test
```

**Verify:**
```bash
python -m src.migrations.run
python -c "
from src.car_profile import CarProfileService
svc = CarProfileService()
profile = svc.seed_default()
print(svc.get_system_prompt(str(profile.id)))
"
uv run pytest tests/test_car_profile.py -v
uv run pytest tests/test_vector_store.py -v
```

---

### T3: Embedding pipeline and document ingestion
**What:** Build ingestion pipeline with:
- `EmbeddingService` wrapping `voyageai` client, model `voyage-3.5-lite`,
  output_dimension=1024, input_type="document" for ingestion / "query" for retrieval,
  batch size 128, with retry on rate limit
- `PDFIngester` — hierarchical chunking via LlamaIndex `HierarchicalNodeParser`,
  chunk sizes [2048, 512, 128], targets `workshop_manual` and `service_history`
  namespaces
- `WebIngester` — semantic chunking via LlamaIndex `SemanticSplitterNodeParser`,
  targets `forums` namespace. Scrape ClubLexus IS300 tech index, top 50 threads.
- `YouTubeIngester` — YouTube Data API v3 transcript fetch + flat sentence
  chunking, targets `youtube` namespace
- `PartsIngester` — load fixture JSON, insert into `parts` table (no embedding)
- CLI entrypoint: `python -m src.ingest --car-id <uuid> --source [pdf|web|youtube|parts] --path <path>`
  — all ingested documents and parts are scoped to the provided `car_id`

**Files:**
```
src/
├── embeddings.py           # EmbeddingService
├── chunkers.py             # PDFChunker, WebChunker, YouTubeChunker
├── ingestors/
│   ├── __init__.py
│   ├── pdf.py
│   ├── web.py
│   ├── youtube.py
│   └── parts.py
├── ingest.py               # CLI entrypoint
└── fixtures/
    └── parts_sample.json   # 10 IS300 parts with part_no, desc, price, url
tests/
└── test_ingestion.py       # ingest fixture PDF + assert docs in Supabase
```

**Verify:**
```bash
export CAR_ID=$(python -c "from src.car_profile import CarProfileService; print(CarProfileService().seed_default().id)")
python -m src.ingest --car-id $CAR_ID --source parts --path src/fixtures/parts_sample.json
python -m src.ingest --car-id $CAR_ID --source pdf --path tests/fixtures/sample_manual_page.pdf
uv run pytest tests/test_ingestion.py -v
```

---

### T4: Query router and RAG retrieval engine
**What:** Build `QueryRouter` that uses Claude Haiku 4.5 to classify the
incoming query into one or more namespaces from:
`[workshop_manual, forums, youtube, parts_catalogue, service_history]`.

Build `RAGEngine` that accepts `car_id` at initialisation and:
1. Loads `CarProfile` via `CarProfileService.get(car_id)`
2. Embeds query via `EmbeddingService` with `input_type="query"`
3. Calls `QueryRouter` to get target namespaces
4. Runs `VectorStore.similarity_search(query_embedding, car_id, namespace, top_k=5)` per namespace
5. Merges and deduplicates results
6. Builds context string with chunk content + source metadata
7. Calls Claude Haiku 4.5 with `CarProfileService.get_system_prompt(car_id)` as system prompt
8. Returns `RAGResponse(answer, sources, parts, videos)`

Car context is **never hardcoded** — always loaded live from `car_profiles` table.

**Files:**
```
src/
├── router.py               # QueryRouter
├── rag_engine.py           # RAGEngine
└── schemas.py              # RAGResponse, Source, PartResult, VideoResult
tests/
├── test_router.py          # assert "torque spec" → workshop_manual
└── test_rag_engine.py      # end-to-end query with fixture data
```

**Verify:**
```bash
uv run pytest tests/test_router.py -v
uv run pytest tests/test_rag_engine.py -v
python -c "
from src.car_profile import CarProfileService
from src.rag_engine import RAGEngine
car_id = str(CarProfileService().seed_default().id)
r = RAGEngine(car_id=car_id)  # GENIE engine — car profile loaded from Supabase
resp = r.query('What is the torque spec for the cam tower bolts?')
print(resp.answer[:200])
print(resp.sources)
"
```

---

### T5: Streamlit chat UI
**What:** Build `app.py` Streamlit chatbot with:
- `car_id` loaded from `st.session_state` — defaults to `GENIE_DEFAULT_CAR_ID` from `.env`
- **Car Profile Card** in sidebar — displays avatar, nickname, make/model, chassis,
  engine, odometer, fuel recommendation, tyre size, mechanic — like an Instagram profile card
- Persistent `st.session_state` conversation history
- Chat input → `RAGEngine(car_id).query()` → streamed response display
- **Answer panel** — markdown answer with inline citations as `[Source N]` links
- **Sources sidebar** — expander showing title, URL, excerpt for each source
- **Parts panel** — if `parts` in response, show card per part:
  part number, description, price AUD, supplier, buy link button
- **YouTube panel** — if `videos` in response, show thumbnail + title + link
- Header: `GENIE | [nickname] | [chassis_code] | [engine_code] | [odometer_km]km`
- Dark theme preferred (Streamlit config)

**Files:**
```
src/
└── app.py                  # Streamlit entrypoint
.streamlit/
└── config.toml             # theme: dark background
```

**Verify:**
```bash
streamlit run src/app.py
# Manual: confirm car profile card renders in sidebar with IS300 details
# Manual: type "What oil does the 2JZ-GE take?" → answer appears with sources
# Manual: type "Where can I buy ignition coils?" → parts panel appears
```

---

### T6: End-to-end integration test and README
**What:** Write one full integration test that:
1. Ingests `tests/fixtures/sample_manual_page.pdf` (single page IS300 FSM excerpt)
2. Runs query: `"What is the spark plug gap for the 2JZ-GE?"`
3. Asserts answer is non-empty
4. Asserts at least one source with `namespace == "workshop_manual"`
5. Asserts no hallucinated part numbers (answer only references ingested content)

Write `README.md` with: setup steps, `.env` variables required, ingest commands,
how to run the app, how to run tests.

**Files:**
```
tests/
├── fixtures/
│   └── sample_manual_page.pdf   # single FSM page for testing
└── test_integration.py
README.md
```

**Verify:**
```bash
uv run pytest tests/test_integration.py -v
# README smoke test:
grep "GENIE" README.md
grep "SUPABASE_URL" README.md
grep "VOYAGE_API_KEY" README.md
grep "ANTHROPIC_API_KEY" README.md
```

---

### T7: PredictionEngine — TimesFM 2.5 forecasting ⏳ PHASE 2 — DEFERRED

> **Do not build in Phase 1.**
> Build the Supabase schema tables (already in migration) and seed fixture data only.
> Activate T7 when `car_market_prices` reaches ≥ 10 weekly data points.
> Estimated unlock: ~10 weeks after Phase 1 launch assuming weekly Carsales scrape.

**Phase 1 deliverable for T7 (schema + fixtures only):**
- Tables `car_market_prices`, `parts_price_history`, `job_cost_history`, `forecast_results`
  are created by the `001_initial.sql` migration ✅ already included
- Seed fixture files created and committed to repo (no forecasting yet):
  - `src/fixtures/car_market_prices_sample.json` — 20 sample IS300 listings over 24 months
  - `src/fixtures/parts_price_history_sample.json` — price history for 5 key part numbers
  - `src/fixtures/job_cost_history_sample.json` — 5 sample job records

**Phase 2 full implementation (activate when data threshold met):**

TimesFM initialisation (shared singleton):
```python
import timesfm
import torch

torch.set_float32_matmul_precision("high")

model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)
model.compile(
    timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=365,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,       # prices are always positive
        fix_quantile_crossing=True,
    )
)
```

Three forecast methods:

1. `forecast_car_price(car_id, horizon_days=180) -> ForecastResult`
   - Reads `car_market_prices` for the car's make/model/chassis
   - Builds time series: `listed_at → price_aud`
   - Forecasts market value trend for `horizon_days`
   - Returns point forecast + 10th/90th quantile bounds

2. `forecast_part_price(car_id, part_number, horizon_days=90) -> ForecastResult`
   - Reads `parts_price_history` for the given `part_number`
   - Builds time series: `recorded_at → price_aud`
   - Returns point forecast + bounds

3. `forecast_job_cost(car_id, job_type, horizon_days=365) -> ForecastResult`
   - Reads `job_cost_history` for the given `job_type`
   - Builds time series: `job_date → total_cost`
   - Returns point forecast + bounds

Minimum data requirement: 10 historical data points per series.
If fewer than 10 points — return `ForecastResult(insufficient_data=True)`. Never call TimesFM.

Streamlit UI additions (Phase 2 only):
- **Price Intelligence panel** — car market value chart + confidence band
- **Parts price sparklines** — mini trend chart + arrow (↑↓→) per part
- **Job cost forecast** — projected cost for upcoming jobs

**Files (Phase 2):**
```
src/
├── prediction/
│   ├── __init__.py
│   ├── engine.py           # PredictionEngine singleton + 3 forecast methods
│   ├── schemas.py          # ForecastResult, ForecastPoint Pydantic models
│   └── collectors/
│       ├── __init__.py
│       ├── car_prices.py   # Carsales + Gumtree weekly scraper
│       ├── part_prices.py  # reads parts_price_history
│       └── job_costs.py    # reads job_cost_history
src/fixtures/
├── car_market_prices_sample.json    ← create in Phase 1
├── parts_price_history_sample.json  ← create in Phase 1
└── job_cost_history_sample.json     ← create in Phase 1
tests/
├── test_prediction_engine.py
└── test_prediction_insufficient.py
```

**Phase 1 Verify (fixtures only):**
```bash
# Confirm fixture files exist and are valid JSON
python -c "import json; json.load(open('src/fixtures/car_market_prices_sample.json')); print('fixtures ok')"
```

**Phase 2 Verify (full engine):**
```bash
python -c "
from src.prediction.engine import PredictionEngine
engine = PredictionEngine()
print('TimesFM 2.5 loaded OK')
"
uv run pytest tests/test_prediction_engine.py -v
uv run pytest tests/test_prediction_insufficient.py -v
```

---

```bash
# =============================================================
# GENIE — GE Intelligence Engine
# .env.example — copy to .env and fill in your values
# Car details are NOT stored here — they live in Supabase.
# Run: python -m src.car_profile seed  after first setup.
# =============================================================

# -------------------------------------------------------------
# ANTHROPIC — LLM (Claude Haiku 4.5)
# https://console.anthropic.com/settings/keys
# -------------------------------------------------------------
ANTHROPIC_API_KEY=sk-ant-...

# -------------------------------------------------------------
# VOYAGE AI — Embeddings (voyage-3.5-lite)
# https://dash.voyageai.com/api-keys
# -------------------------------------------------------------
VOYAGE_API_KEY=pa-...

# -------------------------------------------------------------
# SUPABASE — Vector store + structured data
# https://supabase.com/dashboard/project/<id>/settings/api
# Use the service_role key (not anon) — required for server-side writes
# -------------------------------------------------------------
SUPABASE_URL=https://xxxx.supabase.co
SUPABASE_SERVICE_KEY=eyJ...

# -------------------------------------------------------------
# YOUTUBE DATA API v3 — Video transcript ingestion
# https://console.cloud.google.com/apis/credentials
# Enable: YouTube Data API v3
# -------------------------------------------------------------
YOUTUBE_API_KEY=AIza...

# -------------------------------------------------------------
# TIMESFM — Prediction Engine (Phase 2 — uncomment when activating T7)
# Model: google/timesfm-2.5-200m-pytorch (~800MB, downloaded on first run)
# https://github.com/google-research/timesfm
# -------------------------------------------------------------
# HF_HOME=.cache/huggingface
# TIMESFM_DEVICE=mps             # cpu | cuda | mps (use mps on Apple Silicon M1+)
# FORECAST_CAR_PRICE_HORIZON=180
# FORECAST_PART_PRICE_HORIZON=90
# FORECAST_JOB_COST_HORIZON=365
# FORECAST_MIN_DATA_POINTS=10
# Log level: DEBUG | INFO | WARNING | ERROR
LOG_LEVEL=INFO

# Default car profile UUID — set after running seed_default()
# Run: python -m src.car_profile seed
# Then paste the returned UUID here
GENIE_DEFAULT_CAR_ID=

# Embedding config
VOYAGE_EMBEDDING_DIMENSION=1024
VOYAGE_BATCH_SIZE=128

# RAG retrieval config
RAG_TOP_K=5
```

---

## Dependencies (pyproject.toml with uv)

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "genie"
version = "0.1.0"
description = "GENIE — GE Intelligence Engine for IS300"
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.40.0",
    "voyageai>=0.3.2",
    "supabase>=2.0.0",
    "llama-index>=0.11.0",
    "llama-index-vector-stores-supabase>=0.1.0",
    "llama-index-embeddings-voyageai>=0.1.0",
    "streamlit>=1.40.0",
    "python-dotenv>=1.0.0",
    "pydantic>=2.0.0",
    "requests>=2.31.0",
    "beautifulsoup4>=4.12.0",
    "google-api-python-client>=2.100.0",
    "youtube-transcript-api>=0.6.0",
    "pypdf>=4.0.0",
    "numpy>=1.26.0",
    "pandas>=2.0.0",
    "plotly>=5.18.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0.0",
    "ruff>=0.6.0",
]

# --- Phase 2 only (uncomment when T7 is activated) ---
# "timesfm[torch]>=1.3.0",
# "torch>=2.0.0",

[tool.uv]
# uv configuration
```

---

## Delivery Checklist

### Phase 1 — Build now ✅
- [ ] T1 — scaffold + env validated
- [ ] T2 — car_profiles schema + CarProfileService + VectorStore
- [ ] T2 — `seed_default()` seeds the default car profile correctly
- [ ] T2 — `get_system_prompt()` renders full car context string
- [ ] T3 — ingestion pipeline (PDF + web + YouTube + parts) scoped by car_id
- [ ] T4 — query router + RAG engine loads car profile from Supabase
- [ ] T5 — Streamlit UI renders car profile card in sidebar
- [ ] T6 — integration test + README
- [ ] T7 (Phase 1) — fixture JSON files committed for all 3 price history tables
- [ ] `uv run ruff check src/` passes with zero errors
- [ ] `uv run pytest` passes with zero failures
- [ ] App runs locally: `streamlit run src/app.py`

### Phase 2 — Activate when car_market_prices ≥ 10 data points ⏳
- [ ] T7 — TimesFM 2.5 loads and compiles without error
- [ ] T7 — `forecast_car_price()` returns point + quantile forecast
- [ ] T7 — `forecast_part_price()` returns point + quantile forecast
- [ ] T7 — `forecast_job_cost()` returns point + quantile forecast
- [ ] T7 — insufficient data guard returns `ForecastResult(insufficient_data=True)`
- [ ] T7 — price intelligence panel renders in Streamlit UI
- [ ] T7 — weekly Carsales scraper running as background cron job
# GENIE — GE Intelligence Engine for IS300

A personal AI mechanic that knows your car inside-out — answering technical questions with citations from the workshop manual, IS300 forums, live parts pricing, and relevant YouTube DIY videos.

## Setup

### Prerequisites
- Python 3.11+
- Supabase account with pgvector enabled
- Anthropic API key
- Voyage AI API key
- YouTube Data API key

### Installation

1. Clone repo
2. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and fill in your API keys:
   ```bash
   cp .env.example .env
   ```

### Environment Variables

Required:
- `ANTHROPIC_API_KEY` — Claude API key
- `VOYAGE_API_KEY` — Voyage AI embeddings key
- `SUPABASE_URL` — Supabase project URL
- `SUPABASE_SERVICE_KEY` — Supabase service role key
- `YOUTUBE_API_KEY` — YouTube Data API key

Optional:
- `LOG_LEVEL` — DEBUG | INFO | WARNING | ERROR (default: INFO)
- `GENIE_DEFAULT_CAR_ID` — UUID of default car profile
- `VOYAGE_EMBEDDING_DIMENSION` — 1024 (default)
- `VOYAGE_BATCH_SIZE` — 128 (default)
- `RAG_TOP_K` — 5 (default)

## Development

### Run tests
```bash
pytest
```

### Lint
```bash
ruff check src/
```

### Run Streamlit app
```bash
streamlit run src/app.py
```

## Phase 1

- T1: Project scaffold ✅
- T2: Supabase schema + car profiles
- T3: Embedding pipeline
- T4: Query router + RAG engine
- T5: Streamlit UI
- T6: Integration tests + docs
- T7: (Phase 2) PredictionEngine with TimesFM 2.5

## Phase 2

TimesFM 2.5 price forecasting (deferred until sufficient historical data).

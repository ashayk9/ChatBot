# PartSelect Chat Agent

AI-powered chat assistant for PartSelect e-commerce — helps customers find, evaluate, and purchase Refrigerator and Dishwasher replacement parts.

## Architecture

- **Frontend**: Next.js (App Router) + Tailwind CSS
- **Backend**: Python/FastAPI + Groq (Llama 3.3 70B)
- **Search**: Hybrid retrieval — Exact ID + BM25 (SQLite FTS5) + Dense Vector (ChromaDB) + Cross-Encoder Re-ranking
- **Agent**: Tool-calling with guardrail scope classification

## Prerequisites

- Python 3.10+
- Node.js 20+
- A [Groq API key](https://console.groq.com) (free tier works)

## Quick Start

### 1. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

### 2. Data Pipeline (first time only)

If you already have JSONL data files in `backend/data/`, skip the scraping step.

```bash
# Option A: Scrape fresh data from PartSelect.com
python -m scripts.scraper.run --max-products 100

# Option B: Skip scraping if you already have JSONL files

# Build search indexes (ChromaDB + SQLite FTS)
python -m scripts.ingest
```

### 3. Start Backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Backend runs at http://localhost:8000. API docs at http://localhost:8000/docs.

### 4. Frontend Setup

```bash
cd frontend

# Ensure Node.js 20+ is active
node --version  # Must show v20.x or higher
# If not: mise use node@20  (or: nvm use 20)

# Clean install (important after Node version change)
rm -rf node_modules package-lock.json .next
npm install

# Configure environment
cp .env.local.example .env.local  # or create manually:
# NEXT_PUBLIC_BACKEND_URL=http://localhost:8000

# Start dev server
npm run dev
```

Frontend runs at http://localhost:3000.

## Environment Variables

### Backend (`backend/.env`)

| Variable | Default | Description |
|---|---|---|
| GROQ_API_KEY | (required) | Your Groq API key |
| GROQ_MODEL | llama-3.3-70b-versatile | LLM model name |
| CHROMA_DIR | data/chroma | ChromaDB storage path |
| FTS_DB_PATH | data/fts.sqlite | SQLite FTS database path |
| DATA_DIR | data | Data directory path |
| MAX_RETRIES | 1 | Self-eval retry attempts |
| PRIMARY_K | 8 | Initial retrieval count |
| RETRY_K | 12 | Expanded retrieval count on retry |
| SKIP_EVAL | true | Skip self-evaluation (reduces API calls) |

### Frontend (`frontend/.env.local`)

| Variable | Default | Description |
|---|---|---|
| NEXT_PUBLIC_BACKEND_URL | http://localhost:8000 | Backend API URL |

## Project Structure

```
my_chatbot/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI entry point
│   │   ├── agent.py         # Agent orchestrator (guardrail → tools → answer)
│   │   ├── guardrail.py     # Scope classifier
│   │   ├── llm.py           # Groq API client with rate limit handling
│   │   ├── retriever.py     # Hybrid search (exact + BM25 + vector + re-rank)
│   │   ├── tools.py         # 6 LLM-callable tools
│   │   ├── evaluator.py     # Self-evaluation (configurable)
│   │   ├── context.py       # Context builder for grounding prompts
│   │   ├── config.py        # Environment configuration
│   │   └── models.py        # Pydantic API models
│   ├── scripts/
│   │   ├── scraper/         # Web scraper (crawler + parser)
│   │   └── ingest.py        # Build ChromaDB + SQLite from JSONL
│   ├── data/                # Scraped data + search indexes
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/             # Next.js App Router pages + API route
│   │   ├── components/      # Chat UI components
│   │   └── lib/             # Hooks and types
│   └── package.json
└── README.md
```

## Test Queries

```
Tell me about part PS11752778
My dishwasher is leaking from the bottom
Is PS11752778 compatible with WDT780SAEM1?
I need a water filter for my refrigerator
What is the capital of France?  (should be rejected — out of scope)
```

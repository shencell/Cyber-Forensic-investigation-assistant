# 🕵️ Cyber Forensic & Legal Investigation Assistant

A production-grade, containerized **Multi-Agent System** implementing **Advanced
RAG** for cyber-forensic and Indonesian cyber-law (UU ITE) investigation.

A Supervisor/Router intercepts every query and dispatches it to one of three
specialised agents, fronted by a custom **Hybrid Semantic Cache Middleware**
(FAISS + SQLite, with an LRU eviction policy).

---

## ✨ Features

- **Supervisor / Router** that classifies queries and decides cacheability.
- **Three specialised agents**
  - ⚖️ **Legal RAG Agent** — answers UU ITE / legal-theory questions grounded in
    a Chroma vector store (cacheable).
  - 🗄️ **Forensic SQL Agent** — natural-language → safe read-only SQL over the
    SQLite forensic log database.
  - 📊 **Data Analytics Agent** — generates & executes pandas/matplotlib code to
    render charts from forensic data.
- **Hybrid Semantic Cache Middleware**
  1. Static Indonesian slang/typo **normalizer**.
  2. LLM-based **contextual query rewriting** (history-aware).
  3. **Conditional caching** — dynamic queries bypass the cache entirely.
  4. **FAISS (vectors) + SQLite (metadata)** semantic lookup with a
     **threshold** and **`last_accessed`** refresh on hit. The vector layer is
     powered by the [`hybrid-semantic-cache`](https://pypi.org/project/hybrid-semantic-cache/)
     library, wrapped by an adapter that adds persistence, SQLite id-mapping,
     and eviction support (see `backend/app/middleware/semantic_cache.py`).
  5. **LRU eviction** at a hard capacity limit.
- **LangSmith** tracing (LLMOps), `.env`-driven config, async FastAPI, full
  Docker Compose deployment.

---

## 🏗️ Architecture

```
                         ┌──────────────────────────────────────────────┐
  User (Streamlit) ──▶   │              FastAPI  /api/v1/chat            │
                         │                                              │
                         │   ┌────────────── Pipeline (middleware) ──┐  │
                         │   │ 1. normalize_text  (static dict)       │  │
                         │   │ 2. rewrite_query   (Gemini + history)  │  │
                         │   │ 3. Supervisor.route → {route, cache?}  │  │
                         │   └───────────────┬───────────────────────┘  │
                         │     cacheable?    │                          │
                         │   ┌───────────────┴───────────────┐          │
                         │   │ YES (Legal)         NO (live)  │          │
                         │   ▼                     ▼          │          │
                         │  SemanticCache    ┌─────────────┐  │          │
                         │  FAISS + SQLite   │ SQL Agent   │  │          │
                         │  (LRU eviction)   │ Analytics   │  │          │
                         │   │ hit│miss      └─────────────┘  │          │
                         │   │    ▼                            │          │
                         │   │  Legal RAG Agent → Chroma       │          │
                         │   └─────────────────────────────────┘          │
                         └──────────────────────────────────────────────┘
        Gemini 3.1 Flash-Lite · multilingual-e5-base · ChromaDB · FAISS · SQLite
```

### Why a custom orchestrator instead of raw ASGI middleware?
The caching decision depends on the **routing** result (only Legal/RAG answers
are cacheable). That requires running normalization → rewrite → supervisor
*before* the cache lookup, and conditionally invoking an agent afterward. This is
expressed cleanly as an injectable pipeline service
([`app/services/pipeline.py`](backend/app/services/pipeline.py)) wired into the
chat route via FastAPI dependency injection — the "middleware" semantics the spec
asks for, with full access to the routing decision.

---

## 📁 Project Structure

```
.
├── docker-compose.yml          # backend + frontend services
├── .env.example                # copy to .env and fill in keys
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── pytest.ini
│   ├── app/
│   │   ├── main.py             # FastAPI app + lifespan
│   │   ├── config.py           # pydantic-settings (.env)
│   │   ├── core/               # logging, LangSmith observability
│   │   ├── db/                 # SQLAlchemy models, engine, mock seeder
│   │   ├── llm/                # Gemini factory + e5 embeddings
│   │   ├── vectorstore/        # ChromaDB document store
│   │   ├── middleware/         # normalizer, rewriter, semantic_cache (FAISS+SQLite+LRU)
│   │   ├── agents/             # supervisor + 3 specialised agents
│   │   ├── services/           # pipeline orchestrator + session store
│   │   └── api/                # schemas + routes (chat, health, cache)
│   ├── scripts/                # bootstrap (seed+ingest) & ingest_documents
│   ├── data/legal_docs/        # UU ITE + forensic guide (RAG corpus)
│   └── tests/                  # unit tests (normalizer, sql sanitizer, router)
└── frontend/
    ├── Dockerfile
    ├── requirements.txt
    └── app.py                  # Streamlit chat UI
```

---

## 🚀 Quick Start (Docker — recommended)

> Requires Docker + Docker Compose. The backend image uses Python 3.11 for ML
> wheel compatibility (torch/faiss/sentence-transformers).

```bash
# 1. Configure environment
cp .env.example .env            # Windows: Copy-Item .env.example .env
#   then edit .env and set GOOGLE_API_KEY=...

# 2. Build & launch both services
docker compose up --build
```

On first boot the backend automatically:
1. creates the SQLite schema,
2. seeds ~600 mock forensic log events across 5 cases,
3. downloads `multilingual-e5-base` and ingests the legal corpus into Chroma,
4. warms the FAISS cache index.

| Service        | URL                                   |
|----------------|---------------------------------------|
| Streamlit UI   | http://localhost:8501                 |
| FastAPI docs   | http://localhost:8000/docs            |
| Health         | http://localhost:8000/api/v1/health   |

---

## 🧑‍💻 Local Development (without Docker)

> Use **Python 3.11** (heavy ML deps may lack wheels on very new Python).

```bash
# --- Backend ---
cd backend
python -m venv .venv && . .venv/Scripts/activate   # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp ../.env.example ../.env                          # set GOOGLE_API_KEY

python -m scripts.bootstrap                         # seed DB + ingest docs (one-off)
uvicorn app.main:app --reload --port 8000

# --- Frontend (new terminal) ---
cd frontend
pip install -r requirements.txt
$env:BACKEND_URL="http://localhost:8000"            # PowerShell
streamlit run app.py
```

---

## ⚙️ Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | **Required.** Gemini API key. |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Main reasoning/generation model. |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | HF embedding model. |
| `CACHE_SIMILARITY_THRESHOLD` | `0.92` | Min cosine similarity for a cache hit. |
| `CACHE_MAX_RECORDS` | `1000` | Hard cache capacity → triggers LRU eviction. |
| `RAG_TOP_K` | `4` | Chunks retrieved per legal query. |
| `LANGCHAIN_TRACING_V2` | `false` | Enable LangSmith tracing. |
| `LANGCHAIN_API_KEY` | — | LangSmith key (when tracing enabled). |

See [`.env.example`](.env.example) for the full list.

---

## 🔌 API

`POST /api/v1/chat`
```json
{ "message": "Apa ancaman pidana Pasal 27 ayat 3 UU ITE?", "session_id": "abc" }
```
Response (abridged):
```json
{
  "answer": "…",
  "agent": "legal_rag",
  "route": "legal_rag",
  "is_cacheable": true,
  "cached": false,
  "similarity": null,
  "normalized_query": "…",
  "rewritten_query": "…",
  "latency_ms": 812.4,
  "sources": [{ "source": "uu_ite.md", "snippet": "…" }],
  "sql": null, "data": null, "chart": null
}
```

Other endpoints: `GET /api/v1/health`, `GET /api/v1/cache/stats`,
`POST /api/v1/cache/clear`.

### Try these queries
- **Legal (cacheable):** *"Apa ancaman pidana untuk akses ilegal Pasal 30?"*
  — ask a near-identical phrasing again to see a **cache HIT**.
- **Forensic SQL:** *"Berapa jumlah event login_failed dengan severity critical?"*
- **Analytics:** *"Tampilkan grafik jumlah event per tipe."*

---

## 🗄️ Mock Forensic Schema

`cases(id, case_number, title, category, status, lead_investigator, opened_at)`
`forensic_logs(id, case_id, timestamp, event_type, severity, source_ip, dest_ip,
username, device, action, status, bytes_transferred, country, description)`

Regenerate at any time: `python -m app.db.seed` (run from `backend/`).

---

## 🧪 Tests

```bash
cd backend
pip install pytest
pytest
```
Covers the pure-logic units that need no API key: the normalizer, the SQL safety
sanitizer, and the heuristic router.

---

## 🔒 Security Notes

- The Forensic SQL agent only permits **single read-only `SELECT`/`WITH`**
  statements; DDL/DML and multi-statement injection are rejected
  ([`forensic_sql_agent.py`](backend/app/agents/forensic_sql_agent.py)).
- The Data Analytics agent executes LLM-generated plotting code in a **restricted
  namespace** with stripped builtins and a static deny-list (no `import`, `os`,
  `open`, `eval`, …). This is suitable for a **trusted/educational** deployment.
  For hardened production, run the executor in an isolated sandbox/container.
- Never commit your `.env`; keys are loaded from the environment only.

---

## 🧰 Tech Stack

FastAPI · Streamlit · LangChain · Google **Gemini 3.1 Flash-Lite** ·
**multilingual-e5-base** · **ChromaDB** (docs) ·
**hybrid-semantic-cache** + **FAISS** (cache) · **SQLite** ·
**LangSmith** · Docker Compose.

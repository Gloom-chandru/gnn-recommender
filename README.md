# GNN movie recommender

Production-style demo: **Graph Attention Network (PyTorch Geometric)** on the MovieLens 100k bipartite graph, **FAISS** inner-product retrieval over **precomputed item embeddings**, plus **FastAPI** and **Streamlit**.

## Architecture

| Layer | Choice | Why |
|--------|--------|-----|
| Graph encoder | 2-layer GAT | Propagates signals across users and movies |
| Retrieval | FAISS `IndexFlatIP` + L2-normalized vectors | Sub-millisecond ANN-style search on the CPU |
| Serving | FastAPI + lifespan hooks | One-time load: graph, weights, full forward, item index |
| UI | Streamlit | Quick iteration; reads `API_BASE` for Docker |

Training uses a **stable BPR-style loss** (`softplus(-(pos−neg))`), **Adam @ 1e-3**, and **gradient clipping** to avoid the previous `log(sigmoid(·))` blow-ups.

## Quick start (local)

```bash
python -m pip install -r requirements.txt
# from repo root — required so `backend` imports resolve
set PYTHONPATH=.          # Windows CMD
# $env:PYTHONPATH = (Get-Location).Path   # PowerShell
export PYTHONPATH=.       # macOS / Linux

python backend/train.py
python -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000
```

Second terminal:

```bash
streamlit run frontend/app.py
```

- API: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  
- UI: [http://localhost:8501](http://localhost:8501)

### Tamil + English titles

- MovieLens titles stay **English** in `u.item`.
- Optional Tamil display names live in **`data/bilingual_titles.csv`** (`item_id`, `title_ta`, UTF‑8). Add rows to cover more movies.
- API query parameter **`lang`**: `en` | `ta` | `both` on `/recommend`, `/items/{id}`, and `/items/{id}/similar` (movie titles, genre labels, and explanation text).
- Streamlit sidebar: choose **English**, **தமிழ்**, or **Tamil + English titles**.

### HTTP API (high level)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/recommend?user_id=&top_k=&lang=` | Personalized top‑k (`lang=en\|ta\|both`) |
| GET | `/items/{item_id}?lang=` | Title (both scripts), genres, `in_training_graph` |
| GET | `/items/{item_id}/similar?top_k=&lang=` | FAISS neighbors in item embedding space |

Optional: copy `.env.example` → `.env` to tune `CORS_ORIGINS`, `DEFAULT_TOP_K`.

## Docker Compose

```bash
docker compose build
docker compose run --rm api python backend/train.py   # first time: creates ./models
docker compose up
```

- API: `http://localhost:8000`  
- UI: `http://localhost:8501` (uses `API_BASE=http://api:8000`)

## Evaluation

```bash
PYTHONPATH=. python backend/evaluate.py
```

## Tests & CI

```bash
PYTHONPATH=. pytest
```

GitHub Actions (`.github/workflows/ci.yml`) installs deps, runs training, then pytest.

## Project layout

```
backend/     # graph_builder, model, train, service, api
frontend/    # Streamlit app
models/      # checkpoint (gitignored `*.pt`, keep `.gitkeep`)
data/        # MovieLens download target (gitignored zip)
tests/       # API contract tests
```

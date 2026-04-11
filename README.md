# GNN Movie Recommender v2.0

Production-grade **Graph Neural Network** recommender system on the MovieLens 100K bipartite graph, featuring multiple GNN architectures, comprehensive evaluation, attention-based explainability, cold start handling, and research-ready experiment infrastructure.

## Highlights

| Feature | Description |
|---------|-------------|
| **Multi-Architecture** | GAT (multi-head + residual), LightGCN, GraphSAGE |
| **Baselines** | Popularity, BPR-MF, Item-CF — all on same evaluation metrics |
| **Evaluation** | Precision@K, Recall@K, NDCG@K, HitRate, MRR, MAP, Coverage |
| **Explainability** | Embedding bridges, GAT attention weights, co-rater analysis |
| **Cold Start** | Genre-weighted popularity for new users, content projection for new items |
| **Ablation Studies** | Automated sweeps over layers, embedding dim, heads, dropout |
| **Retrieval** | FAISS (Flat / IVF / HNSW) with configurable backends |
| **API** | FastAPI with caching, rate limiting, optional API key auth |
| **Frontend** | Streamlit with bilingual (English / Tamil) support |
| **Reproducibility** | Seeded everything, `.env` config, TensorBoard logging |

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  MovieLens   │────>│  Graph       │────>│  GNN Model   │
│  100K Data   │     │  Builder     │     │  (GAT/LGC/   │
│  + Tamil     │     │  (bipartite) │     │   GraphSAGE) │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                          Node Embeddings
                                                  │
                     ┌──────────────┐     ┌──────┴───────┐
                     │  FAISS Index │<────│  BPR Loss    │
                     │  (Flat/IVF/  │     │  Training    │
                     │   HNSW)      │     └──────────────┘
                     └──────┬───────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
      ┌───────┴──────┐ ┌───┴───┐ ┌───────┴──────┐
      │ FastAPI      │ │ Eval  │ │ Streamlit    │
      │ + Cache      │ │ Suite │ │ Frontend     │
      │ + Rate Limit │ │       │ │ (Bilingual)  │
      └──────────────┘ └───────┘ └──────────────┘
```

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Set PYTHONPATH (required for module imports)
$env:PYTHONPATH = (Get-Location).Path   # PowerShell
# export PYTHONPATH=.                   # Linux/macOS

# Train the model (default: GAT)
python backend/train.py

# Start the API
python -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000

# Start the UI (separate terminal)
streamlit run frontend/app.py
```

### Configuration

Copy `.env.example` → `.env` and adjust:

```bash
MODEL_TYPE=gat          # gat, lightgcn, graphsage
EMBEDDING_DIM=64
NUM_LAYERS=2
NUM_HEADS=4
FAISS_INDEX_TYPE=flat   # flat, ivf, hnsw
CACHE_TTL=300
API_KEY=                # leave empty to disable auth
```

## Evaluation & Benchmarks

```bash
# Full evaluation with all baselines
PYTHONPATH=. python backend/evaluate.py

# Ablation study (vary one dimension)
PYTHONPATH=. python backend/ablation.py num_layers
PYTHONPATH=. python backend/ablation.py embedding_dim

# Full ablation sweep
PYTHONPATH=. python backend/ablation.py
```

Results are saved to `results/evaluation_results.csv` and `results/ablation/`.

## Model Architectures

### GAT (Graph Attention Network)
Multi-head attention with residual connections and layer normalization.
Best for: capturing heterogeneous interaction patterns.

### LightGCN
Simplified graph convolution without feature transformation or nonlinearities.
Best for: pure collaborative filtering with fast training.

### GraphSAGE
Sampling-based neighborhood aggregation with mean pooling.
Best for: inductive learning and scalability to new nodes.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/recommend?user_id=&top_k=&lang=` | Personalized top-K |
| GET | `/items/{id}?lang=` | Item detail + genres |
| GET | `/items/{id}/similar?top_k=&lang=` | FAISS item neighbors |
| GET | `/cold-start/recommend?genres=&top_k=` | New user recommendations |
| GET | `/health` | System health check |
| GET | `/metrics` | Cache stats & config |

### Language Support

All content endpoints accept `lang=en|ta|both` for English, Tamil, or both.

### Authentication

Set `API_KEY` in `.env` to enable. Send the key via `X-API-Key` header.

## Docker

```bash
docker compose build
docker compose run --rm api python backend/train.py
docker compose up
```

- API: `http://localhost:8000` (with healthcheck)
- UI: `http://localhost:8501`

## Project Structure

```
backend/
├── models/              # GNN architectures
│   ├── base.py          #   Abstract base GNN
│   ├── gat.py           #   Enhanced GAT (multi-head, residual)
│   ├── lightgcn.py      #   LightGCN
│   └── graphsage.py     #   GraphSAGE
├── baselines/           # Baseline models
│   ├── popularity.py    #   Popularity-based
│   ├── matrix_factorization.py  # BPR-MF
│   └── item_cf.py       #   Item-based CF
├── api.py               # FastAPI + caching + auth
├── service.py           # Recommender service layer
├── train.py             # Training pipeline
├── evaluate.py          # Evaluation + comparison
├── ablation.py          # Ablation study runner
├── metrics.py           # NDCG, Precision, Recall, etc.
├── data_split.py        # Train/val/test splitting
├── graph_builder.py     # Bipartite graph construction
├── faiss_index.py       # FAISS (Flat/IVF/HNSW)
├── attention_extractor.py # GAT attention visualization
├── cold_start.py        # Cold start solutions
├── explain.py           # Recommendation explanations
├── config.py            # Centralized settings
├── model.py             # Legacy model (backward compat)
└── ...
frontend/
├── app.py               # Streamlit UI
docs/
├── paper.md             # Research paper structure
results/                 # Evaluation outputs
tests/
├── test_api.py          # API contract tests
```

## Testing

```bash
PYTHONPATH=. pytest -q
```

## Citation

If you use this work in research, please cite:

```bibtex
@software{gnn-recommender,
  title = {GNN Movie Recommender: A Comparative Study of Graph Neural Networks for Recommendation},
  year = {2026},
  url = {https://github.com/your-repo/gnn-recommender}
}
```

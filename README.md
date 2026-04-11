# 🎬 GNN Movie Recommender v3.0

> Production-grade, research-level **Graph Neural Network** recommender system with multi-architecture support, attention-based explainability, comprehensive evaluation, and a premium dark-themed UI.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-2.x-orange.svg)](https://pyg.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-32%20passed-brightgreen.svg)](#testing)

---

## ✨ Highlights

| Feature | Description |
|---------|-------------|
| **Multi-Architecture** | GAT (multi-head + residual), LightGCN, GraphSAGE, NGCF |
| **Baselines** | Popularity, BPR-MF, Item-CF — unified evaluation |
| **Evaluation** | 7 ranking metrics: Precision, Recall, NDCG, HitRate, MRR, MAP, Coverage |
| **Explainability** | GAT attention weights + embedding bridges + co-rater analysis |
| **Cold Start** | Genre-weighted popularity for new users |
| **Ablation Studies** | Automated sweeps: layers, embedding dim, heads, dropout, architecture |
| **Retrieval** | FAISS (Flat / IVF / HNSW) with configurable backends |
| **API** | FastAPI with LRU caching, rate limiting, optional API key auth |
| **Frontend** | Premium Streamlit UI with dark/light theme, Plotly charts, attention viz |
| **Reproducibility** | Seeded training, `.env` config, TensorBoard logging |

---

## 🏗️ Architecture

```mermaid
graph LR
    A[MovieLens 100K<br>+ Tamil Data] --> B[Graph Builder<br>Bipartite]
    B --> C[GNN Model<br>GAT/LightGCN/<br>GraphSAGE/NGCF]
    C --> D[Node Embeddings]
    D --> E[FAISS Index<br>Flat/IVF/HNSW]
    D --> F[BPR Loss<br>Training]
    E --> G[FastAPI<br>+ Cache + Auth]
    G --> H[Streamlit<br>Premium UI]
    G --> I[Eval Suite<br>+ Ablation]
    C --> J[Attention<br>Extractor]
    J --> G
```

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────┐
│  MovieLens   │───▶│  Bipartite   │───▶│  GNN Model    │───▶│  FAISS   │
│  100K + Tamil│    │  Graph       │    │  (GAT/LGC/    │    │  Index   │
│  Dataset     │    │  Builder     │    │   SAGE/NGCF)  │    │  (ANN)   │
└─────────────┘    └──────────────┘    └───────┬───────┘    └────┬─────┘
                                                │                 │
                                        ┌───────▼───────┐  ┌────▼─────┐
                                        │  BPR Loss     │  │ FastAPI  │
                                        │  + L2 Reg     │  │ + Cache  │
                                        │  + Attention  │  │ + Auth   │
                                        └───────────────┘  └────┬─────┘
                                                                 │
                                        ┌───────────────────────┬┘
                                        │                       │
                                 ┌──────▼──────┐        ┌──────▼──────┐
                                 │  Streamlit  │        │  Eval Suite │
                                 │  Premium UI │        │  + Ablation │
                                 │  (Dark/Lite)│        │  + Radar    │
                                 └─────────────┘        └─────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- PyTorch + PyTorch Geometric
- FAISS (optional GPU support)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/gnn-recommender.git
cd gnn-recommender

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env
```

### Train & Run

```bash
# Set PYTHONPATH (required)
$env:PYTHONPATH = (Get-Location).Path   # PowerShell
# export PYTHONPATH=.                   # Linux/macOS

# 1. Train the model (default: GAT)
python backend/train.py

# 2. Run evaluation + baselines
python backend/evaluate.py

# 3. Start the API
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000

# 4. Start the UI (separate terminal)
streamlit run frontend/app.py
```

### Docker

```bash
docker compose build
docker compose run --rm api python backend/train.py
docker compose up
```

- API: `http://localhost:8000` (with healthcheck)
- UI: `http://localhost:8501`

---

## ⚙️ Configuration

Copy `.env.example` → `.env` and adjust:

```bash
# Model Architecture
MODEL_TYPE=gat          # gat, lightgcn, graphsage, ngcf
EMBEDDING_DIM=64
HIDDEN_DIM=64
OUTPUT_DIM=32
NUM_LAYERS=2
NUM_HEADS=4
DROPOUT=0.1

# FAISS Retrieval
FAISS_INDEX_TYPE=flat   # flat, ivf, hnsw

# API Settings
CACHE_TTL=300
RATE_LIMIT_PER_MINUTE=60
API_KEY=                # leave empty to disable auth

# Experiment Tracking
USE_TENSORBOARD=false
EXPERIMENT_NAME=default
```

---

## 🧠 Model Architectures

### GAT (Graph Attention Network)
Multi-head attention with residual connections and layer normalization.
**Best for**: capturing heterogeneous interaction patterns with full explainability.
- Configurable attention heads (1–8)
- Residual skip connections
- Attention weight extraction for explainability

### LightGCN
Simplified graph convolution — no feature transformation or nonlinearities.
**Best for**: pure collaborative filtering with fast training and inference.

### GraphSAGE
Sampling-based neighborhood aggregation with mean pooling.
**Best for**: inductive learning and scalability to unseen nodes.

### NGCF (Neural Graph Collaborative Filtering)
Feature transformation at each propagation layer with bi-interaction.
**Best for**: capturing complex user-item interaction patterns.

---

## 📊 Evaluation & Benchmarks

### Running Evaluation

```bash
# Full evaluation with all baselines
PYTHONPATH=. python backend/evaluate.py

# Ablation studies
PYTHONPATH=. python backend/ablation.py num_layers
PYTHONPATH=. python backend/ablation.py embedding_dim
PYTHONPATH=. python backend/ablation.py num_heads

# Full ablation sweep
PYTHONPATH=. python backend/ablation.py
```

### Metrics

| Metric | Description |
|--------|-------------|
| **Precision@K** | Fraction of top-K items that are relevant |
| **Recall@K** | Fraction of relevant items in top-K |
| **NDCG@K** | Normalized Discounted Cumulative Gain |
| **Hit Rate@K** | Whether any relevant item appears in top-K |
| **MRR** | Mean Reciprocal Rank of first relevant item |
| **MAP@K** | Mean Average Precision |
| **Coverage** | Catalog coverage of recommendations |

### Ablation Dimensions

| Dimension | Values Tested | Description |
|-----------|--------------|-------------|
| `num_layers` | 1, 2, 3, 4 | GNN depth |
| `embedding_dim` | 16, 32, 64, 128 | Embedding dimensionality |
| `num_heads` | 1, 2, 4, 8 | Attention heads (GAT) |
| `dropout` | 0.0, 0.1, 0.2, 0.3, 0.5 | Regularization strength |
| `model_type` | gat, lightgcn, graphsage | Architecture comparison |

---

## 🔬 Explainability

The system provides **three layers of explainability**:

### 1. Embedding Bridge Analysis
Shows which movies from the user's history are most similar (in embedding space) to the recommended movie.

### 2. GAT Attention Weights
Extracts real attention weights from the trained GAT model, showing:
- **User's top attention neighbors** — which nodes most influenced the user's embedding
- **Item's top attention neighbors** — which nodes shaped the item's embedding
- **Shared bridge connections** — nodes that influence both user and item

### 3. Co-Rater Analysis
Identifies how many users rated both the bridge movie and the recommendation, providing social proof.

---

## 🌐 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/recommend?user_id=&top_k=&lang=` | Personalized top-K |
| GET | `/explain?user_id=&item_id=&lang=` | Deep explainability |
| GET | `/items/{id}?lang=` | Item detail + genres |
| GET | `/items/{id}/similar?top_k=&lang=` | FAISS item neighbors |
| GET | `/cold-start/recommend?genres=&top_k=` | New user recommendations |
| GET | `/evaluation/dashboard` | Evaluation metrics data |
| GET | `/evaluation/ablation` | Ablation study results |
| GET | `/health` | System health check |
| GET | `/metrics` | Cache stats & config |

### Language Support

All content endpoints accept `lang=en|ta|both` for English, Tamil, or bilingual output.

### Authentication

Set `API_KEY` in `.env` to enable. Send via `X-API-Key` header.

---

## 🎨 UI Features

- **Dark/Light Theme** — Toggle between premium dark and clean light modes
- **Plotly Interactive Charts** — Bar charts, radar charts with hover tooltips
- **Movie Cards** — Rich cards with rank badges, score badges, genre pills
- **Deep Explain** — Bridge movies, attention weights, co-rater data
- **Evaluation Dashboard** — Model comparison tables, radar charts, metric cards
- **Insights Tab** — Architecture overview, research contributions, API metrics
- **Cold Start** — Genre picker + popularity-based recommendations

---

## 📁 Project Structure

```
backend/
├── models/                # GNN architectures
│   ├── base.py            #   Abstract base GNN
│   ├── gat.py             #   Enhanced GAT (multi-head, residual)
│   ├── lightgcn.py        #   LightGCN
│   ├── graphsage.py       #   GraphSAGE
│   └── ngcf.py            #   NGCF
├── baselines/             # Baseline models
│   ├── popularity.py      #   Popularity-based
│   ├── matrix_factorization.py  # BPR-MF
│   └── item_cf.py         #   Item-based CF
├── api.py                 # FastAPI + caching + auth + attention integration
├── service.py             # Recommender service layer
├── train.py               # Training pipeline (BPR loss)
├── evaluate.py            # Evaluation suite + comparison tables
├── ablation.py            # Ablation study runner
├── attention_extractor.py # GAT attention weight extraction
├── metrics.py             # 7 ranking metrics
├── data_split.py          # Train/val/test splitting
├── graph_builder.py       # Bipartite graph construction
├── faiss_index.py         # FAISS (Flat/IVF/HNSW)
├── cold_start.py          # Cold start solutions
├── explain.py             # Explanation formatting
├── config.py              # Centralized settings (.env)
├── schemas.py             # Pydantic API schemas
├── i18n.py                # Bilingual support (EN/TA)
└── model.py               # Legacy model (backward compat)
frontend/
├── app.py                 # Premium Streamlit UI v3.0
docs/
├── paper.md               # Research paper draft
tests/
├── test_metrics.py        # Metrics unit tests (20 tests)
├── test_attention.py      # Attention extractor tests (12 tests)
└── test_api.py            # API integration tests
results/                   # Evaluation outputs
```

---

## 🧪 Testing

```bash
PYTHONPATH=. pytest -v
```

**32 tests** covering:
- Ranking metrics (precision, recall, NDCG, HitRate, MRR, MAP)
- Attention extraction (profiles, explanations, JSON export)
- API endpoints (health, recommend, explain, items, cold start, evaluation)

---

## 📄 Research Contributions

1. **Comparative study** of 4 GNN architectures (GAT, LightGCN, GraphSAGE, NGCF) for recommendation
2. **Hybrid explainability** combining attention weights with embedding bridge analysis
3. **Comprehensive ablation** across depth, width, attention heads, and dropout
4. **Production-grade system** with caching, authentication, rate limiting, and FAISS-backed retrieval
5. **Cold start solution** via content-collaborative genre-weighted popularity hybrid

---

## 📖 Citation

```bibtex
@software{gnn-recommender,
  title   = {GNN Movie Recommender: A Comparative Study of Graph Neural
             Networks for Explainable Recommendation},
  author  = {Chandru},
  year    = {2026},
  url     = {https://github.com/Gloom-chandru/gnn-recommender},
  version = {3.0}
}
```

---

## 📜 License

MIT License. See [LICENSE](LICENSE) for details.

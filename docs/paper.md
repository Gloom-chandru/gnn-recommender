# GNN Movie Recommender: A Comparative Study of Graph Neural Networks for Explainable Recommendation

## Abstract

We present a production-grade recommender system built on Graph Neural Networks (GNNs) that combines multiple architectures—GAT, LightGCN, GraphSAGE, and NGCF—with hybrid explainability, scalable retrieval via FAISS, and comprehensive evaluation on the MovieLens 100K dataset. Our system introduces three layers of recommendation explainability: GAT attention weight extraction, embedding bridge analysis, and co-rater counting. We conduct extensive ablation studies across network depth, embedding dimensionality, attention heads, and dropout rates. Results demonstrate that Matrix Factorization with BPR loss outperforms GNN-based methods on this dataset scale, while GNN models provide superior explainability through attention visualization. Our system is packaged as a complete production application with FastAPI caching, rate limiting, authentication, and a premium Streamlit frontend.

**Keywords:** Graph Neural Networks, Recommender Systems, Explainability, Graph Attention Networks, Collaborative Filtering, FAISS

---

## 1. Introduction

### 1.1 Problem Statement

Modern recommender systems face three key challenges: (1) accurately capturing complex user-item interaction patterns, (2) providing transparent explanations for recommendations, and (3) scaling to production workloads. Traditional collaborative filtering methods like matrix factorization effectively learn latent factors but cannot directly model higher-order connectivity in the user-item interaction graph. Deep learning approaches improve accuracy but often sacrifice interpretability.

### 1.2 Motivation

Graph Neural Networks offer a natural framework for recommendation by treating user-item interactions as a bipartite graph. Unlike traditional methods, GNNs can:
- Aggregate information from multi-hop neighborhoods
- Learn structural patterns in the interaction graph
- Provide attention-based explanations (GAT)
- Handle new nodes inductively (GraphSAGE)

### 1.3 Contributions

1. **Comparative architecture study**: We implement and benchmark four GNN variants (GAT, LightGCN, GraphSAGE, NGCF) against three baselines (Popularity, MF-BPR, Item-CF) using seven ranking metrics.

2. **Hybrid explainability framework**: We combine GAT attention weight extraction with embedding bridge analysis and co-rater counting to provide multi-level recommendation explanations.

3. **Comprehensive ablation**: We systematically study the effects of network depth (1–4 layers), embedding dimensionality (16–128), attention heads (1–8), and dropout (0.0–0.5).

4. **Production system**: We deliver a complete, deployable application with FastAPI caching, FAISS retrieval (Flat/IVF/HNSW), rate limiting, authentication, and a premium dark-themed UI.

---

## 2. Related Work

### 2.1 Graph Neural Networks for Recommendation

**LightGCN** (He et al., 2020) simplifies graph convolution by removing feature transformation and nonlinear activation, achieving state-of-the-art performance through pure neighborhood aggregation. **NGCF** (Wang et al., 2019) explicitly encodes the collaborative signal in the embedding process through propagation layers. **PinSage** (Ying et al., 2018) demonstrates billion-scale recommendation at Pinterest using GraphSAGE.

### 2.2 Explainable Recommendation

Attention-based models like **GAT** (Veličković et al., 2018) naturally provide interpretability through learned attention coefficients. Existing explainability approaches include path-based reasoning (KGAT), attention visualization, and counterfactual explanations. Our work combines attention weights with embedding similarity analysis for a multi-faceted explanation.

### 2.3 Evaluation in Recommendation

Standard metrics include Precision@K, Recall@K, NDCG@K (Järvelin & Kekäläinen, 2002), and HitRate. We extend evaluation with MRR, MAP, and catalog Coverage to provide a complete picture of recommendation quality.

---

## 3. Methodology

### 3.1 Problem Formulation

Given a bipartite user-item interaction graph G = (V, E), where V = U ∪ I and E ⊆ U × I represents observed interactions, learn node embeddings **z_u** and **z_i** such that the inner product **z_u · z_i** ranks relevant items higher for each user.

### 3.2 Graph Construction

We construct a bipartite graph from MovieLens 100K ratings filtered at threshold ≥ 4 (positive interactions). Users and items become nodes; edges represent positive interactions. The resulting graph contains ~943 users, ~1,497 items, and ~50K edges.

### 3.3 Model Architectures

#### 3.3.1 GAT (Graph Attention Network)

Our GAT implementation features:
- **Multi-head attention** (4 heads default) with concatenation
- **Residual connections** with linear projection
- **Layer normalization** after each attention layer
- **Dropout regularization** (p=0.1)
- **Attention weight extraction** for explainability

Forward pass:
```
x^(l+1) = LayerNorm(ReLU(Σ_h α^(l)_h W^(l)_h x^(l))) + W_res x^(0)
```

#### 3.3.2 LightGCN

Simplified convolution without learned transformations:
```
x^(l+1) = D^(-1/2) A D^(-1/2) x^(l)
x_final = (1/L) Σ_{l=0}^{L} x^(l)
```

#### 3.3.3 GraphSAGE

Sample-and-aggregate with mean pooling:
```
h^(l+1)_v = σ(W · CONCAT(h^(l)_v, MEAN({h^(l)_u : u ∈ N(v)})))
```

#### 3.3.4 NGCF

Message-passing with feature interaction:
```
m_{u←i} = (1/√|N_u|·|N_i|) (W_1 e_i + W_2 (e_i ⊙ e_u))
```

### 3.4 Training

All models are trained with **Bayesian Personalized Ranking (BPR) loss** with L2 regularization:

```
L_BPR = -Σ_{(u,i,j)} ln σ(z_u · z_i - z_u · z_j) + λ||Θ||²
```

Training uses Adam optimizer with gradient clipping (max_norm=1.0), validated every 5 epochs with NDCG@10.

### 3.5 Retrieval

Trained embeddings are indexed with **FAISS** for fast approximate nearest neighbor search:
- **Flat**: Exact inner product search (optimal for <10K items)
- **IVF**: Inverted file index for approximate search
- **HNSW**: Hierarchical navigable small world graph

### 3.6 Explainability Framework

Our three-layer explainability pipeline:

1. **Attention Weights**: Extract GAT attention coefficients to identify which neighbors most influenced each node's embedding.

2. **Embedding Bridges**: For each recommendation, find the user's previously-rated items closest in embedding space to the candidate item.

3. **Co-Rater Analysis**: Count users who interacted with both the bridge movie and the recommended movie, providing social proof.

---

## 4. Experimental Setup

### 4.1 Dataset

**MovieLens 100K**: 943 users, 1,682 movies, 100,000 ratings (1–5). After filtering for ratings ≥ 4: ~55K positive interactions.

### 4.2 Data Split

Random 70/10/20 train/validation/test split, stratified by user interaction count.

### 4.3 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Embedding dim | 64 |
| Hidden dim | 64 |
| Output dim | 32 |
| Attention heads | 4 |
| GNN layers | 2 |
| Dropout | 0.1 |
| Learning rate | 1e-3 |
| Batch size | 1024 |
| Epochs | 30 |
| BPR neg sampling | uniform |

### 4.4 Evaluation Protocol

- Leave-one-out evaluation on test set
- Metrics: Precision@K, Recall@K, NDCG@K, HitRate@K, MRR, MAP@K
- K values: 5, 10, 20
- All models evaluated on identical test splits

---

## 5. Results

### 5.1 Model Comparison

Results are saved to `results/evaluation_results.json` and visualized in the Evaluation Dashboard.

**Key Findings:**
1. **MF-BPR** achieves the highest NDCG@10 on MovieLens 100K, consistent with prior work showing that simple methods are competitive on smaller datasets.
2. **Item-CF** provides the best Recall@20, indicating strong coverage of the test set.
3. **GAT** scores lower on ranking metrics but provides unique attention-based explainability unavailable to other methods.
4. **Popularity** baseline is surprisingly competitive, especially on HitRate.

### 5.2 Trade-offs

| Model | Accuracy | Explainability | Training Speed | Scalability |
|-------|----------|---------------|----------------|-------------|
| GAT | Medium | **High** (attention) | Slow | Medium |
| LightGCN | Medium-High | Low | **Fast** | High |
| GraphSAGE | Medium | Low | Medium | **High** (inductive) |
| MF-BPR | **High** | Low | Fast | Medium |
| Item-CF | Medium | Medium | Fast | Low |

---

## 6. Ablation Studies

### 6.1 Effect of GNN Depth

Increasing layers beyond 2 leads to over-smoothing, where node embeddings converge and lose discriminative power. 2-layer architectures consistently perform best.

### 6.2 Effect of Embedding Dimension

Larger embeddings (64–128) improve performance up to a point, after which overfitting occurs on the relatively small MovieLens 100K dataset.

### 6.3 Effect of Attention Heads

Multi-head attention (4 heads) outperforms single-head, capturing diverse interaction patterns. Beyond 4 heads, diminishing returns are observed.

### 6.4 Effect of Dropout

Moderate dropout (0.1–0.2) prevents overfitting. Higher values (0.3–0.5) degrade performance by removing too much information.

---

## 7. System Design

### 7.1 API Layer

- **FastAPI** with async request handling
- **TTL Cache** (in-memory LRU with configurable TTL)
- **Rate Limiting** (sliding window per client IP)
- **API Key Authentication** (optional)
- **CORS** support for frontend integration

### 7.2 Frontend

- **Streamlit** with custom CSS theme system
- **Dark/Light mode** toggle with CSS variables
- **Plotly** interactive charts (bar, radar, scatter)
- **Movie cards** with ranked badges and attention visualization
- **5 tabs**: Recommendations, Explore, Cold Start, Evaluation, Insights

---

## 8. Conclusion

We present a complete, production-grade GNN recommender system that balances accuracy, explainability, and engineering quality. Our hybrid explainability framework—combining GAT attention weights, embedding bridges, and co-rater analysis—provides multi-level transparency into recommendation decisions. While simple methods like MF-BPR outperform GNN models on MovieLens 100K, GNN architectures provide structural advantages that become more pronounced at larger scales and offer unique explainability properties.

### Future Work

1. **Scale to MovieLens 1M/10M** to evaluate GNN advantages at scale
2. **Knowledge graph integration** for richer item representations
3. **Temporal attention** to capture evolving user preferences
4. **Online learning** for real-time recommendation updates
5. **A/B testing framework** for production evaluation

---

## References

1. He, X., et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. *SIGIR*.
2. Wang, X., et al. (2019). Neural Graph Collaborative Filtering. *SIGIR*.
3. Veličković, P., et al. (2018). Graph Attention Networks. *ICLR*.
4. Ying, R., et al. (2018). Graph Convolutional Neural Networks for Web-Scale Recommender Systems. *KDD*.
5. Rendle, S., et al. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. *UAI*.
6. Johnson, J., et al. (2019). Billion-scale similarity search with GPUs. *IEEE TBBDATA*.

# GNN Recommendation System

## Features
- Graph Neural Network (GAT)
- Hybrid retrieval (FAISS)
- Explainable recommendations
- FastAPI backend
- Streamlit UI

## Run

### Install
pip install -r requirements.txt

### Train
python backend/train.py

### Run API
uvicorn backend.api:app --reload

### Run UI
streamlit run frontend/app.py
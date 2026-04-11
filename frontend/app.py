import os

import requests
import streamlit as st

_DEFAULT_API = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="GNN Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def fetch_health(base: str):
    try:
        r = requests.get(f"{base}/health", timeout=5)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)


with st.sidebar:
    st.header("Configuration")
    api_url = st.text_input(
        "API base URL",
        value=_DEFAULT_API,
        help="Inside Docker Compose use http://api:8000",
    ).rstrip("/")
    st.caption(f"REST docs: {api_url}/docs")
    st.divider()
    health, err = fetch_health(api_url)
    if err:
        st.error(f"API unreachable: {err}")
    elif health:
        st.success("API connected")
        c1, c2 = st.columns(2)
        c1.metric("Users", health.get("num_users", "—"))
        c2.metric("Items", health.get("num_items", "—"))
        st.caption(f"Status: **{health.get('status')}** · v{health.get('version', '?')}")

st.title("Graph neural movie recommendations")
st.markdown(
    "Hybrid **GAT** embeddings on the user–movie graph, with **FAISS** inner-product "
    "retrieval for fast top‑k suggestions."
)

col_a, col_b = st.columns([1, 2])
with col_a:
    user_id = st.number_input(
        "MovieLens user ID",
        min_value=1,
        max_value=10_000,
        value=1,
        step=1,
        help="ML-100k contains users 1–943",
    )
    top_k = st.slider("How many recommendations", 5, 30, 10)
    go = st.button("Get recommendations", type="primary", use_container_width=True)

with col_b:
    if go:
        try:
            res = requests.get(
                f"{api_url}/recommend",
                params={"user_id": int(user_id), "top_k": int(top_k)},
                timeout=60,
            )
            if res.status_code == 404:
                st.warning(res.json().get("detail", "User not found"))
            elif res.status_code == 503:
                st.error(res.json().get("detail", "Model not loaded — train first."))
            elif not res.ok:
                st.error(f"HTTP {res.status_code}: {res.text}")
            else:
                data = res.json()
                recs = data.get("recommendations", [])
                st.subheader(f"Top {len(recs)} for user **{data.get('user_id')}**")
                for rank, rec in enumerate(recs, start=1):
                    with st.container(border=True):
                        st.markdown(f"**{rank}.** {rec.get('title', 'Unknown')}")
                        st.caption(
                            f"`item_id={rec.get('item_id')}` · similarity **{rec.get('score', 0):.4f}**"
                        )
                        st.write(rec.get("reason", ""))
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")

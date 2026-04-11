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


def genre_pills(genres: list) -> str:
    if not genres:
        return "_No genre tags_"
    return " · ".join(f"`{g}`" for g in genres)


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
    "retrieval. Open a recommendation to see **genres**, **embedding neighbors**, and "
    "**grounded explanations**."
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
                st.session_state["last_recommendations"] = recs
                st.session_state["last_api"] = api_url
                st.session_state.pop("inspect_item_id", None)
                st.session_state.pop("inspect_api", None)

                for rank, rec in enumerate(recs, start=1):
                    iid = rec.get("item_id")
                    with st.expander(f"{rank}. {rec.get('title', 'Unknown')} · id `{iid}`", expanded=False):
                        st.write(rec.get("reason", ""))
                        st.caption(f"Similarity score: **{rec.get('score', 0):.4f}**")
                        if st.button("Load detail & similar", key=f"detail_{iid}_{rank}"):
                            st.session_state["inspect_item_id"] = iid
                            st.session_state["inspect_api"] = api_url
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")

inspect_id = st.session_state.get("inspect_item_id")
inspect_api = st.session_state.get("inspect_api", api_url)
if inspect_id is not None:
    st.divider()
    st.subheader(f"Movie detail · item `{inspect_id}`")
    try:
        dres = requests.get(f"{inspect_api}/items/{inspect_id}", timeout=30)
        sres = requests.get(
            f"{inspect_api}/items/{inspect_id}/similar",
            params={"top_k": 10},
            timeout=30,
        )
        if dres.status_code != 200:
            st.error(dres.json().get("detail", dres.text))
        elif sres.status_code != 200:
            st.warning(sres.json().get("detail", sres.text))
        else:
            detail = dres.json()
            sim = sres.json()
            st.markdown(f"### {detail.get('title')}")
            st.caption(
                f"Release: `{detail.get('release_date') or 'n/a'}` · "
                f"In training graph: **{detail.get('in_training_graph')}**"
            )
            st.markdown(genre_pills(detail.get("genres") or []))
            st.markdown("#### Similar movies (FAISS on item embeddings)")
            for j, row in enumerate(sim.get("similar") or [], start=1):
                with st.container(border=True):
                    st.markdown(f"**{j}.** {row.get('title')} `id={row.get('item_id')}`")
                    st.caption(f"score **{row.get('score', 0):.4f}** · {genre_pills(row.get('genres') or [])}")
    except requests.RequestException as e:
        st.error(str(e))

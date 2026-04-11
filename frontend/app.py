"""
GNN Movie Recommender — Premium Streamlit Frontend

Features:
- 🎬 Personalized recommendations with explainability
- 📊 Evaluation dashboard with interactive charts
- 🧊 Cold start recommendations
- 🔍 Item detail + similar items
- 🧠 Attention-based explanation visualization
- 🌐 Bilingual support (English / Tamil)
"""

import os
import sys
from pathlib import Path

import requests
import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.i18n import Lang, normalize_lang, ui

_DEFAULT_API = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")

# ── Page Config ──────────────────────────────────────────────────────

st.set_page_config(
    page_title="GNN Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

.stApp { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #3730a3 100%);
    padding: 2rem; border-radius: 16px; margin-bottom: 1.5rem;
    border: 1px solid rgba(99, 102, 241, 0.2);
}
.main-header h1 {
    background: linear-gradient(135deg, #c7d2fe, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.2rem; font-weight: 700; margin: 0;
}
.main-header p { color: #94a3b8; margin: 0.5rem 0 0; font-size: 1rem; }

.genre-pill {
    display: inline-block; background: rgba(99, 102, 241, 0.15);
    color: #818cf8; padding: 2px 10px; border-radius: 12px;
    font-size: 0.75rem; margin: 2px 3px;
    border: 1px solid rgba(99, 102, 241, 0.2);
}

.score-badge {
    display: inline-block; background: linear-gradient(135deg, #10b981, #059669);
    color: white; padding: 3px 12px; border-radius: 8px;
    font-weight: 600; font-size: 0.85rem;
}

.explain-box {
    background: rgba(245, 158, 11, 0.08); border-left: 3px solid #f59e0b;
    padding: 0.8rem 1rem; border-radius: 0 8px 8px 0;
    margin: 0.5rem 0; font-size: 0.9rem; color: #fbbf24;
}

.bridge-movie {
    background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.2);
    border-radius: 8px; padding: 0.5rem 0.8rem; margin: 4px 0; font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────


def fetch_json(url: str, params: dict = None, timeout: int = 60):
    try:
        r = requests.get(url, params=params, timeout=timeout)
        if r.ok:
            return r.json(), None
        return None, f"HTTP {r.status_code}: {r.json().get('detail', r.text)}"
    except Exception as e:
        return None, str(e)


def genre_pills_html(genres: list) -> str:
    if not genres:
        return ""
    return " ".join(f'<span class="genre-pill">{g}</span>' for g in genres)


LANG_OPTIONS = [("English", "en"), ("தமிழ் (Tamil)", "ta"), ("Both", "both")]


# ── Sidebar ──────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_url = st.text_input("API URL", value=_DEFAULT_API).rstrip("/")
    st.caption(f"📚 [API Docs]({api_url}/docs)")

    api_lang_choice = st.selectbox(
        "🌐 Language",
        options=[x[1] for x in LANG_OPTIONS],
        format_func=lambda v: next(l for l, k in LANG_OPTIONS if k == v),
    )

    st.divider()
    health, err = fetch_json(f"{api_url}/health")
    if err:
        st.error(f"❌ API unreachable: {err}")
    elif health:
        if health.get("status") == "ok":
            st.success("✅ API Connected")
        else:
            st.warning(f"⚠️ Status: {health.get('status')}")
        c1, c2 = st.columns(2)
        c1.metric("👥 Users", health.get("num_users", "—"))
        c2.metric("🎬 Items", health.get("num_items", "—"))
        st.caption(
            f"Model: **{health.get('model_type', '?')}** · "
            f"FAISS: **{health.get('faiss_index_type', '?')}** · "
            f"v{health.get('version', '?')}"
        )


# ── Main Header ──────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🎬 GNN Movie Recommender</h1>
    <p>Graph Neural Network-powered recommendations with attention-based explainability</p>
</div>
""", unsafe_allow_html=True)


# ── Session state init ──────────────────────────────────────────────

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
if "rec_user_id" not in st.session_state:
    st.session_state.rec_user_id = None
if "explain_data" not in st.session_state:
    st.session_state.explain_data = {}
if "explore_result" not in st.session_state:
    st.session_state.explore_result = None
if "cold_start_result" not in st.session_state:
    st.session_state.cold_start_result = None


# ── Tabs ─────────────────────────────────────────────────────────────

tab_rec, tab_explore, tab_cold, tab_eval = st.tabs([
    "🎯 Recommendations",
    "🔍 Explore Movies",
    "🧊 New User (Cold Start)",
    "📊 Evaluation Dashboard",
])


# ═══════════════════════════════════════════════════════════════════
# TAB 1: Recommendations
# ═══════════════════════════════════════════════════════════════════

with tab_rec:
    col_input, col_results = st.columns([1, 3])

    with col_input:
        st.markdown("### 👤 User Settings")
        user_id = st.number_input("User ID", min_value=1, max_value=10_000, value=1, step=1)
        top_k = st.slider("Number of Recommendations", 5, 30, 10)
        go = st.button("🚀 Get Recommendations", type="primary", use_container_width=True)

    # Fetch recommendations when button is clicked
    if go:
        with st.spinner("Finding the best movies for you..."):
            data, err = fetch_json(
                f"{api_url}/recommend",
                params={"user_id": int(user_id), "top_k": int(top_k), "lang": api_lang_choice},
            )
        if err:
            st.error(err)
            st.session_state.recommendations = None
        elif data:
            st.session_state.recommendations = data.get("recommendations", [])
            st.session_state.rec_user_id = data.get("user_id")
            st.session_state.explain_data = {}  # Clear old explanations

    # Display results (persists across reruns)
    with col_results:
        recs = st.session_state.recommendations
        rec_uid = st.session_state.rec_user_id

        if recs is not None:
            st.markdown(f"### 🎬 Top {len(recs)} for User {rec_uid}")

            for rank, rec in enumerate(recs, start=1):
                iid = rec.get("item_id")
                title = rec.get("title", "Unknown")
                score = rec.get("score", 0)
                reason = rec.get("reason", "")
                genres = rec.get("genres", [])

                with st.expander(f"**{rank}.** {title}  ·  Score: {score:.4f}", expanded=(rank <= 3)):
                    # Genre pills
                    if genres:
                        st.markdown(genre_pills_html(genres), unsafe_allow_html=True)

                    # Explanation
                    st.markdown(f'<div class="explain-box">💡 {reason}</div>', unsafe_allow_html=True)

                    # Action buttons in columns
                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        explain_clicked = st.button(
                            "🔬 Deep Explain", key=f"explain_{iid}_{rank}"
                        )
                    with btn_c2:
                        similar_clicked = st.button(
                            "🔗 Similar Movies", key=f"similar_{iid}_{rank}"
                        )

                    # Handle Deep Explain
                    if explain_clicked:
                        with st.spinner("Analyzing recommendation path..."):
                            exp_data, exp_err = fetch_json(
                                f"{api_url}/explain",
                                params={
                                    "user_id": int(rec_uid),
                                    "item_id": int(iid),
                                    "lang": api_lang_choice,
                                },
                            )
                        if exp_err:
                            st.warning(exp_err)
                        else:
                            st.session_state.explain_data[iid] = exp_data

                    # Show explanation if we have it
                    if iid in st.session_state.explain_data:
                        exp_data = st.session_state.explain_data[iid]
                        st.markdown("#### 🧠 Recommendation Explanation")
                        st.info(exp_data.get("explanation_text", ""))

                        bridges = exp_data.get("bridge_movies", [])
                        if bridges:
                            st.markdown("**🌉 Bridge Movies** (from your history → this recommendation):")
                            for b in bridges[:5]:
                                sim_pct = b.get("similarity", 0) * 100
                                b_genres = b.get("genres", [])
                                st.markdown(
                                    f'<div class="bridge-movie">'
                                    f'🎬 <strong>{b.get("title", "?")}</strong> '
                                    f'— Similarity: <span class="score-badge">{sim_pct:.1f}%</span> '
                                    f'{genre_pills_html(b_genres)}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                        co = exp_data.get("co_rater_count", 0)
                        if co > 0:
                            st.caption(
                                f"👥 **{co}** users rated both the top bridge movie "
                                f"and this recommendation."
                            )

                    # Handle Similar Movies → navigate to Explore tab
                    if similar_clicked:
                        st.session_state.explore_target = iid
                        st.info(f"👉 Switch to the **🔍 Explore Movies** tab to see movies similar to '{title}'")


# ═══════════════════════════════════════════════════════════════════
# TAB 2: Explore Movies
# ═══════════════════════════════════════════════════════════════════

with tab_explore:
    st.markdown("### 🔍 Movie Explorer")

    explore_col1, explore_col2 = st.columns([1, 3])

    with explore_col1:
        default_explore = st.session_state.pop("explore_target", 1)
        explore_id = st.number_input(
            "Movie ID", min_value=1, max_value=10_000,
            value=int(default_explore), step=1, key="explore_id"
        )
        explore_k = st.slider("Similar movies to show", 5, 20, 10, key="explore_k")
        explore_go = st.button("🔍 Explore", type="primary", use_container_width=True)

    if explore_go:
        with st.spinner("Loading movie details..."):
            detail, d_err = fetch_json(
                f"{api_url}/items/{explore_id}", params={"lang": api_lang_choice}
            )
            sim_data, s_err = fetch_json(
                f"{api_url}/items/{explore_id}/similar",
                params={"top_k": explore_k, "lang": api_lang_choice},
            )
        st.session_state.explore_result = {
            "detail": detail, "d_err": d_err,
            "sim_data": sim_data, "s_err": s_err,
        }

    with explore_col2:
        er = st.session_state.explore_result
        if er:
            detail = er.get("detail")
            d_err = er.get("d_err")
            sim_data = er.get("sim_data")
            s_err = er.get("s_err")

            if d_err:
                st.error(d_err)
            elif detail:
                st.markdown(f"### {detail.get('title')}")
                if detail.get("title_ta"):
                    st.caption(detail.get("title_en", ""))
                st.markdown(genre_pills_html(detail.get("genres", [])), unsafe_allow_html=True)
                st.caption(
                    f"📅 Release: `{detail.get('release_date') or 'n/a'}` · "
                    f"In Graph: **{detail.get('in_training_graph')}**"
                )

                if s_err:
                    st.warning(s_err)
                elif sim_data:
                    st.markdown("#### 🔗 Similar Movies")
                    for j, row in enumerate(sim_data.get("similar", []), start=1):
                        with st.container(border=True):
                            st.markdown(
                                f"**{j}.** {row.get('title')} · "
                                f'<span class="score-badge">{row.get("score", 0):.4f}</span>',
                                unsafe_allow_html=True,
                            )
                            if row.get("genres"):
                                st.markdown(genre_pills_html(row["genres"]), unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 3: Cold Start
# ═══════════════════════════════════════════════════════════════════

with tab_cold:
    st.markdown("### 🧊 New User Recommendations")
    st.markdown(
        "No account? No history? No problem! Select your preferred genres "
        "and we'll find movies you'll love using popularity + genre matching."
    )

    ALL_GENRES = [
        "Action", "Adventure", "Animation", "Children's", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
        "Thriller", "War", "Western",
    ]

    cold_col1, cold_col2 = st.columns([1, 2])

    with cold_col1:
        selected_genres = st.multiselect(
            "🎭 Pick your favorite genres", options=ALL_GENRES,
            default=["Action", "Sci-Fi"],
        )
        cold_k = st.slider("Number of recommendations", 5, 20, 10, key="cold_k")
        cold_go = st.button("🎲 Get Cold Start Recs", type="primary", use_container_width=True)

    if cold_go:
        genres_str = ",".join(selected_genres) if selected_genres else ""
        with st.spinner("Finding movies for you..."):
            cold_data, cold_err = fetch_json(
                f"{api_url}/cold-start/recommend",
                params={"genres": genres_str, "top_k": cold_k},
            )
        if cold_err:
            st.session_state.cold_start_result = {"error": cold_err}
        else:
            st.session_state.cold_start_result = cold_data

    with cold_col2:
        cs = st.session_state.cold_start_result
        if cs:
            if "error" in cs:
                st.error(cs["error"])
            else:
                strategy = cs.get("strategy", "?")
                pref = cs.get("preferred_genres", [])
                st.markdown(
                    f"**Strategy**: `{strategy}` · "
                    f"Genres: {', '.join(pref) if pref else 'All'}"
                )
                for j, rec in enumerate(cs.get("recommendations", []), 1):
                    with st.container(border=True):
                        st.markdown(f"**{j}.** Item `{rec.get('item_id')}`")
                        st.caption(rec.get("reason", ""))


# ═══════════════════════════════════════════════════════════════════
# TAB 4: Evaluation Dashboard
# ═══════════════════════════════════════════════════════════════════

with tab_eval:
    st.markdown("### 📊 Model Evaluation Dashboard")
    st.caption("Run `PYTHONPATH=. python backend/evaluate.py` to generate results.")

    dash_data, dash_err = fetch_json(f"{api_url}/evaluation/dashboard")

    if dash_err:
        st.warning(f"⚠️ {dash_err}")
        st.info("Run evaluation first: `PYTHONPATH=. python backend/evaluate.py`")
    elif dash_data:
        best = dash_data.get("best_model", "")
        best_ndcg = dash_data.get("best_ndcg_at_10", 0)
        if best:
            st.success(f"🏆 **Best Model**: {best} — NDCG@10: {best_ndcg:.4f}")

        metrics = dash_data.get("metrics", [])
        if metrics:
            import pandas as pd

            df = pd.DataFrame([
                {
                    "Model": m["model"], "K": m["k"],
                    "Precision": m["precision"], "Recall": m["recall"],
                    "NDCG": m["ndcg"], "Hit Rate": m["hit_rate"],
                    "MRR": m["mrr"], "MAP": m["map_score"],
                }
                for m in metrics
            ])

            st.dataframe(
                df.style.format({
                    "Precision": "{:.4f}", "Recall": "{:.4f}",
                    "NDCG": "{:.4f}", "Hit Rate": "{:.4f}",
                    "MRR": "{:.4f}", "MAP": "{:.4f}",
                }).highlight_max(
                    subset=["NDCG", "Precision", "Recall", "Hit Rate"],
                    color="rgba(16, 185, 129, 0.2)",
                ),
                use_container_width=True, hide_index=True,
            )

            st.divider()

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.markdown("#### NDCG by Model & K")
                st.bar_chart(df.pivot(index="K", columns="Model", values="NDCG"))
            with chart_col2:
                st.markdown("#### Precision by Model & K")
                st.bar_chart(df.pivot(index="K", columns="Model", values="Precision"))

            chart_col3, chart_col4 = st.columns(2)
            with chart_col3:
                st.markdown("#### Recall by Model & K")
                st.bar_chart(df.pivot(index="K", columns="Model", values="Recall"))
            with chart_col4:
                st.markdown("#### Hit Rate by Model & K")
                st.bar_chart(df.pivot(index="K", columns="Model", values="Hit Rate"))

            st.divider()
            st.markdown("#### 🎯 Model Comparison at K=10")
            k10 = df[df["K"] == 10]
            if not k10.empty:
                metric_cols = ["Precision", "Recall", "NDCG", "Hit Rate", "MRR", "MAP"]
                for _, row in k10.iterrows():
                    cols = st.columns(len(metric_cols))
                    for c, mc in zip(cols, metric_cols):
                        c.metric(mc, f"{row[mc]:.4f}")
                    st.caption(f"— **{row['Model']}**")

    # Ablation results
    st.divider()
    st.markdown("### 🔬 Ablation Studies")
    st.caption("Run `PYTHONPATH=. python backend/ablation.py` to generate results.")

    abl_data, abl_err = fetch_json(f"{api_url}/evaluation/ablation")
    if abl_err:
        st.info("No ablation results available yet.")
    elif abl_data and isinstance(abl_data, dict):
        import pandas as pd
        for dim_name, dim_results in abl_data.items():
            if dim_results:
                st.markdown(f"#### Effect of `{dim_name}`")
                abl_df = pd.DataFrame(dim_results)
                show_cols = [c for c in abl_df.columns if c not in ("dimension", "error")]
                if show_cols:
                    st.dataframe(abl_df[show_cols], use_container_width=True, hide_index=True)

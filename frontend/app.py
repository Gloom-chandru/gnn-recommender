"""
GNN Movie Recommender — Professional Streamlit Frontend v3.0

Premium UI with:
- 🎨 Dark/light theme toggle with CSS variables
- 📊 Plotly interactive charts
- 🎬 Rich movie cards with poster placeholders
- 🧠 Attention weight visualization (network graph)
- 🔍 Search functionality
- 📱 Responsive layout
- 🌐 Bilingual support (English / Tamil)
"""

import os
import sys
from pathlib import Path

import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as pgo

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

# ── Theme State ──────────────────────────────────────────────────────

if "theme" not in st.session_state:
    st.session_state.theme = "dark"


def get_theme():
    return st.session_state.theme


THEMES = {
    "dark": {
        "bg": "#0f0f1a",
        "surface": "#1a1a2e",
        "surface2": "#16213e",
        "card": "#1e2745",
        "border": "rgba(99, 102, 241, 0.15)",
        "text": "#e2e8f0",
        "text_muted": "#94a3b8",
        "primary": "#818cf8",
        "primary_bg": "rgba(99, 102, 241, 0.12)",
        "accent": "#f59e0b",
        "success": "#10b981",
        "danger": "#ef4444",
        "gradient_start": "#1e1b4b",
        "gradient_mid": "#312e81",
        "gradient_end": "#3730a3",
        "chart_bg": "#1a1a2e",
        "plotly_template": "plotly_dark",
    },
    "light": {
        "bg": "#f8fafc",
        "surface": "#ffffff",
        "surface2": "#f1f5f9",
        "card": "#ffffff",
        "border": "rgba(99, 102, 241, 0.15)",
        "text": "#1e293b",
        "text_muted": "#64748b",
        "primary": "#6366f1",
        "primary_bg": "rgba(99, 102, 241, 0.08)",
        "accent": "#f59e0b",
        "success": "#059669",
        "danger": "#dc2626",
        "gradient_start": "#312e81",
        "gradient_mid": "#4338ca",
        "gradient_end": "#6366f1",
        "chart_bg": "#ffffff",
        "plotly_template": "plotly_white",
    },
}

# ── Custom CSS ───────────────────────────────────────────────────────

t = THEMES[get_theme()]
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {{
    --bg: {t['bg']};
    --surface: {t['surface']};
    --surface2: {t['surface2']};
    --card: {t['card']};
    --border: {t['border']};
    --text: {t['text']};
    --text-muted: {t['text_muted']};
    --primary: {t['primary']};
    --primary-bg: {t['primary_bg']};
    --accent: {t['accent']};
    --success: {t['success']};
    --danger: {t['danger']};
}}

.stApp {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg) !important;
    color: var(--text);
}}

/* Header */
.hero-banner {{
    background: linear-gradient(135deg, {t['gradient_start']} 0%, {t['gradient_mid']} 50%, {t['gradient_end']} 100%);
    padding: 2.5rem 2.5rem 2rem; border-radius: 20px; margin-bottom: 1.5rem;
    border: 1px solid rgba(99,102,241,0.2);
    position: relative; overflow: hidden;
}}
.hero-banner::before {{
    content: ''; position: absolute; top: -50%; right: -20%;
    width: 300px; height: 300px; border-radius: 50%;
    background: radial-gradient(circle, rgba(129,140,248,0.15) 0%, transparent 70%);
}}
.hero-banner h1 {{
    background: linear-gradient(135deg, #c7d2fe, #a5b4fc, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.4rem; font-weight: 800; margin: 0; letter-spacing: -0.02em;
}}
.hero-banner .subtitle {{
    color: #94a3b8; margin: 0.5rem 0 0; font-size: 1.05rem; font-weight: 300;
}}
.hero-banner .version-badge {{
    display: inline-block; background: rgba(99,102,241,0.2); color: #a5b4fc;
    padding: 3px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600;
    margin-top: 0.8rem; border: 1px solid rgba(99,102,241,0.3);
}}

/* Movie Card */
.movie-card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 1.5rem; margin-bottom: 1rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative; overflow: hidden;
}}
.movie-card:hover {{
    border-color: var(--primary);
    box-shadow: 0 8px 32px rgba(99,102,241,0.12);
    transform: translateY(-2px);
}}
.movie-card .rank-badge {{
    position: absolute; top: -1px; left: -1px;
    background: linear-gradient(135deg, var(--primary), #6366f1);
    color: white; padding: 6px 14px; border-radius: 16px 0 12px 0;
    font-weight: 700; font-size: 0.85rem;
}}
.movie-card .movie-title {{
    font-size: 1.15rem; font-weight: 700; color: var(--text);
    margin: 0 0 0.5rem 2.5rem;
}}
.movie-card .movie-score {{
    display: inline-flex; align-items: center; gap: 6px;
    background: linear-gradient(135deg, var(--success), #059669);
    color: white; padding: 4px 14px; border-radius: 10px;
    font-weight: 700; font-size: 0.85rem; font-family: 'JetBrains Mono', monospace;
}}

/* Genre Pill */
.genre-pill {{
    display: inline-block; background: var(--primary-bg);
    color: var(--primary); padding: 3px 12px; border-radius: 14px;
    font-size: 0.73rem; font-weight: 500; margin: 2px 3px;
    border: 1px solid rgba(99,102,241,0.2); letter-spacing: 0.02em;
}}

/* Explain Box */
.explain-box {{
    background: rgba(245,158,11,0.06); border-left: 3px solid var(--accent);
    padding: 0.9rem 1.2rem; border-radius: 0 12px 12px 0;
    margin: 0.6rem 0; font-size: 0.88rem; color: var(--text); line-height: 1.6;
}}

/* Bridge Card */
.bridge-card {{
    background: rgba(16,185,129,0.05); border: 1px solid rgba(16,185,129,0.15);
    border-radius: 12px; padding: 0.7rem 1rem; margin: 5px 0; font-size: 0.85rem;
    display: flex; align-items: center; gap: 10px;
}}
.bridge-card .sim-badge {{
    background: linear-gradient(135deg, var(--success), #059669);
    color: white; padding: 3px 10px; border-radius: 8px;
    font-weight: 700; font-size: 0.8rem; font-family: 'JetBrains Mono', monospace;
    white-space: nowrap;
}}

/* Attention Node */
.attn-node {{
    background: rgba(139,92,246,0.08); border: 1px solid rgba(139,92,246,0.2);
    border-radius: 10px; padding: 0.5rem 0.8rem; margin: 4px 0;
    display: flex; justify-content: space-between; align-items: center;
}}
.attn-weight {{
    background: linear-gradient(135deg, #8b5cf6, #7c3aed);
    color: white; padding: 2px 10px; border-radius: 6px;
    font-weight: 600; font-size: 0.78rem; font-family: 'JetBrains Mono', monospace;
}}

/* Stats Card */
.stat-card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 1.2rem 1.5rem; text-align: center;
}}
.stat-card .stat-value {{
    font-size: 2rem; font-weight: 800; color: var(--primary);
    font-family: 'JetBrains Mono', monospace;
}}
.stat-card .stat-label {{
    font-size: 0.78rem; color: var(--text-muted); font-weight: 500;
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px;
}}

/* Section Header */
.section-header {{
    font-size: 1.4rem; font-weight: 700; color: var(--text);
    margin: 1.5rem 0 1rem; display: flex; align-items: center; gap: 10px;
}}

/* Sidebar Styling */
[data-testid="stSidebar"] {{
    background: var(--surface) !important;
}}
[data-testid="stSidebar"] * {{
    color: var(--text) !important;
}}

/* Tab Styling */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px; background: var(--surface); border-radius: 12px; padding: 4px;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 8px; padding: 8px 20px; font-weight: 500;
}}

/* Metric cards */
[data-testid="stMetric"] {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 1rem;
}}

/* Container borders */
[data-testid="stExpander"] {{
    border: 1px solid var(--border) !important; border-radius: 12px !important;
}}

/* Poster placeholder */
.poster-placeholder {{
    width: 60px; height: 85px; border-radius: 8px;
    background: linear-gradient(135deg, #312e81 0%, #4338ca 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.8rem; flex-shrink: 0;
}}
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


def movie_card_html(rank, title, score, genres, reason=""):
    genre_html = genre_pills_html(genres)
    poster_emoji = ["🎬", "🎭", "🎪", "🎯", "🎲", "🎮", "🎺", "🎸", "🎹", "🎻"][rank % 10]
    reason_html = f'<div class="explain-box">💡 {reason}</div>' if reason else ""
    return f"""
    <div class="movie-card">
        <div class="rank-badge">#{rank}</div>
        <div style="display:flex;gap:16px;align-items:flex-start;">
            <div class="poster-placeholder">{poster_emoji}</div>
            <div style="flex:1;">
                <div class="movie-title">{title}</div>
                <div style="margin-bottom:8px;">
                    <span class="movie-score">⭐ {score:.4f}</span>
                    <span style="margin-left:10px;">{genre_html}</span>
                </div>
                {reason_html}
            </div>
        </div>
    </div>
    """


LANG_OPTIONS = [("English", "en"), ("தமிழ் (Tamil)", "ta"), ("Both", "both")]


# ── Sidebar ──────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    # Theme Toggle
    theme_col1, theme_col2 = st.columns(2)
    with theme_col1:
        if st.button("🌙 Dark", use_container_width=True,
                      type="primary" if get_theme() == "dark" else "secondary"):
            st.session_state.theme = "dark"
            st.rerun()
    with theme_col2:
        if st.button("☀️ Light", use_container_width=True,
                      type="primary" if get_theme() == "light" else "secondary"):
            st.session_state.theme = "light"
            st.rerun()

    st.divider()
    api_url = st.text_input("API URL", value=_DEFAULT_API).rstrip("/")
    st.caption(f"📚 [API Docs]({api_url}/docs)")

    api_lang_choice = st.selectbox(
        "🌐 Language", options=[x[1] for x in LANG_OPTIONS],
        format_func=lambda v: next(l for l, k in LANG_OPTIONS if k == v),
    )

    st.divider()
    health, err = fetch_json(f"{api_url}/health")
    if err:
        st.error(f"❌ API unreachable")
    elif health:
        if health.get("status") == "ok":
            st.success("✅ API Connected")
        else:
            st.warning(f"⚠️ Status: {health.get('status')}")

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px;">
            <div class="stat-card">
                <div class="stat-value">{health.get('num_users', 0)}</div>
                <div class="stat-label">Users</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{health.get('num_items', 0)}</div>
                <div class="stat-label">Items</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.caption(
            f"Model: **{health.get('model_type', '?')}** · "
            f"FAISS: **{health.get('faiss_index_type', '?')}** · "
            f"v{health.get('version', '?')}"
        )


# ── Main Header ──────────────────────────────────────────────────────

st.markdown("""
<div class="hero-banner">
    <h1>🎬 GNN Movie Recommender</h1>
    <p class="subtitle">Graph Neural Network-powered recommendations with attention-based explainability</p>
    <span class="version-badge">Research-Grade · v3.0</span>
</div>
""", unsafe_allow_html=True)


# ── Session state init ──────────────────────────────────────────────

for key, default in {
    "recommendations": None, "rec_user_id": None, "explain_data": {},
    "explore_result": None, "cold_start_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Tabs ─────────────────────────────────────────────────────────────

tab_rec, tab_explore, tab_cold, tab_eval, tab_insights = st.tabs([
    "🎯 Recommendations",
    "🔍 Explore Movies",
    "🧊 Cold Start",
    "📊 Evaluation",
    "🧠 Insights",
])


# ═══════════════════════════════════════════════════════════════════
# TAB 1: Recommendations
# ═══════════════════════════════════════════════════════════════════

with tab_rec:
    col_input, col_results = st.columns([1, 3])

    with col_input:
        st.markdown('<div class="section-header">👤 User Settings</div>', unsafe_allow_html=True)
        user_id = st.number_input("User ID", min_value=1, max_value=10_000, value=1, step=1)
        top_k = st.slider("Recommendations", 5, 30, 10)
        go = st.button("🚀 Get Recommendations", type="primary", use_container_width=True)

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
            st.session_state.explain_data = {}

    with col_results:
        recs = st.session_state.recommendations
        rec_uid = st.session_state.rec_user_id

        if recs is not None:
            st.markdown(
                f'<div class="section-header">🎬 Top {len(recs)} for User {rec_uid}</div>',
                unsafe_allow_html=True,
            )

            for rank, rec in enumerate(recs, start=1):
                iid = rec.get("item_id")
                title = rec.get("title", "Unknown")
                score = rec.get("score", 0)
                reason = rec.get("reason", "")
                genres = rec.get("genres", [])

                # Render movie card
                st.markdown(
                    movie_card_html(rank, title, score, genres, reason),
                    unsafe_allow_html=True,
                )

                # Action buttons
                btn_c1, btn_c2, btn_c3 = st.columns([1, 1, 2])
                with btn_c1:
                    explain_clicked = st.button("🔬 Deep Explain", key=f"explain_{iid}_{rank}")
                with btn_c2:
                    similar_clicked = st.button("🔗 Similar", key=f"similar_{iid}_{rank}")

                # Handle Deep Explain
                if explain_clicked:
                    with st.spinner("Extracting attention weights & building explanation..."):
                        exp_data, exp_err = fetch_json(
                            f"{api_url}/explain",
                            params={"user_id": int(rec_uid), "item_id": int(iid), "lang": api_lang_choice},
                        )
                    if exp_err:
                        st.warning(exp_err)
                    else:
                        st.session_state.explain_data[iid] = exp_data

                # Show explanation if available
                if iid in st.session_state.explain_data:
                    exp = st.session_state.explain_data[iid]

                    with st.container(border=True):
                        st.markdown("#### 🧠 Deep Explanation")
                        st.info(exp.get("explanation_text", ""))

                        # Bridge Movies
                        bridges = exp.get("bridge_movies", [])
                        if bridges:
                            st.markdown("**🌉 Bridge Movies** (your history → this recommendation)")
                            for b in bridges[:5]:
                                sim_pct = b.get("similarity", 0) * 100
                                st.markdown(
                                    f'<div class="bridge-card">'
                                    f'<span>🎬 <strong>{b.get("title", "?")}</strong></span>'
                                    f'<span class="sim-badge">{sim_pct:.1f}%</span>'
                                    f'{genre_pills_html(b.get("genres", []))}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                        co = exp.get("co_rater_count", 0)
                        if co > 0:
                            st.caption(f"👥 **{co}** users rated both the top bridge movie and this one")

                        # Attention Visualization
                        user_attn = exp.get("user_attention_neighbors", [])
                        item_attn = exp.get("item_attention_neighbors", [])

                        if user_attn or item_attn:
                            st.markdown("#### 🔮 GAT Attention Weights")
                            attn_col1, attn_col2 = st.columns(2)

                            with attn_col1:
                                if user_attn:
                                    st.markdown("**User's Top Attention Neighbors**")
                                    for n in user_attn[:5]:
                                        st.markdown(
                                            f'<div class="attn-node">'
                                            f'<span>{n.get("label", "?")}</span>'
                                            f'<span class="attn-weight">{n.get("attention_weight", 0):.4f}</span>'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )

                            with attn_col2:
                                if item_attn:
                                    st.markdown("**Item's Top Attention Neighbors**")
                                    for n in item_attn[:5]:
                                        st.markdown(
                                            f'<div class="attn-node">'
                                            f'<span>{n.get("label", "?")}</span>'
                                            f'<span class="attn-weight">{n.get("attention_weight", 0):.4f}</span>'
                                            f'</div>',
                                            unsafe_allow_html=True,
                                        )

                            # Attention bar chart using Plotly
                            if user_attn:
                                labels = [n["label"][:25] for n in user_attn[:8]]
                                weights = [n["attention_weight"] for n in user_attn[:8]]
                                fig = pgo.Figure(pgo.Bar(
                                    x=weights, y=labels, orientation='h',
                                    marker_color='#818cf8',
                                    text=[f"{w:.4f}" for w in weights],
                                    textposition='outside',
                                ))
                                fig.update_layout(
                                    title="User Attention Distribution",
                                    xaxis_title="Attention Weight",
                                    template=t["plotly_template"],
                                    height=300, margin=dict(l=0, r=40, t=40, b=0),
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    plot_bgcolor="rgba(0,0,0,0)",
                                )
                                st.plotly_chart(fig, use_container_width=True)

                        shared = exp.get("shared_bridge_neighbors", [])
                        if shared:
                            st.markdown("**🔗 Shared Bridge Connections**")
                            for s in shared:
                                st.markdown(f"   • **{s.get('label', s.get('node', '?'))}**")

                    st.divider()

                # Handle Similar Movies
                if similar_clicked:
                    st.session_state.explore_target = iid
                    st.info(f"👉 Switch to **🔍 Explore Movies** tab to see movies similar to '{title}'")


# ═══════════════════════════════════════════════════════════════════
# TAB 2: Explore Movies
# ═══════════════════════════════════════════════════════════════════

with tab_explore:
    st.markdown('<div class="section-header">🔍 Movie Explorer</div>', unsafe_allow_html=True)

    explore_col1, explore_col2 = st.columns([1, 3])

    with explore_col1:
        default_explore = st.session_state.pop("explore_target", 1)
        explore_id = st.number_input(
            "Movie ID", min_value=1, max_value=10_000,
            value=int(default_explore), step=1, key="explore_id",
        )
        explore_k = st.slider("Similar movies", 5, 20, 10, key="explore_k")
        explore_go = st.button("🔍 Explore", type="primary", use_container_width=True)

    if explore_go:
        with st.spinner("Loading..."):
            detail, d_err = fetch_json(f"{api_url}/items/{explore_id}", params={"lang": api_lang_choice})
            sim_data, s_err = fetch_json(
                f"{api_url}/items/{explore_id}/similar",
                params={"top_k": explore_k, "lang": api_lang_choice},
            )
        st.session_state.explore_result = {"detail": detail, "d_err": d_err, "sim_data": sim_data, "s_err": s_err}

    with explore_col2:
        er = st.session_state.explore_result
        if er:
            detail, d_err = er.get("detail"), er.get("d_err")
            sim_data, s_err = er.get("sim_data"), er.get("s_err")

            if d_err:
                st.error(d_err)
            elif detail:
                st.markdown(f"""
                <div class="movie-card" style="border-color: var(--primary);">
                    <div style="display:flex;gap:16px;align-items:flex-start;">
                        <div class="poster-placeholder" style="width:80px;height:115px;font-size:2.5rem;">🎬</div>
                        <div>
                            <div style="font-size:1.5rem;font-weight:800;color:var(--text);">{detail.get('title')}</div>
                            {"<div style='color:var(--text-muted);font-size:0.9rem;'>" + detail.get('title_en', '') + "</div>" if detail.get('title_ta') else ""}
                            <div style="margin:8px 0;">{genre_pills_html(detail.get('genres', []))}</div>
                            <div style="color:var(--text-muted);font-size:0.85rem;">
                                📅 Release: <code>{detail.get('release_date') or 'n/a'}</code> ·
                                In Graph: <strong>{'✅' if detail.get('in_training_graph') else '❌'}</strong>
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if s_err:
                    st.warning(s_err)
                elif sim_data:
                    st.markdown('<div class="section-header">🔗 Similar Movies</div>', unsafe_allow_html=True)

                    # Similarity chart
                    sim_items = sim_data.get("similar", [])
                    if sim_items:
                        sim_titles = [s.get("title", "?")[:30] for s in sim_items[:10]]
                        sim_scores = [s.get("score", 0) for s in sim_items[:10]]
                        fig = pgo.Figure(pgo.Bar(
                            x=sim_scores, y=sim_titles, orientation='h',
                            marker=dict(
                                color=sim_scores,
                                colorscale=[[0, '#6366f1'], [1, '#10b981']],
                            ),
                            text=[f"{s:.4f}" for s in sim_scores],
                            textposition='outside',
                        ))
                        fig.update_layout(
                            title="Embedding Similarity Scores",
                            xaxis_title="Cosine Similarity",
                            template=t["plotly_template"],
                            height=350, margin=dict(l=0, r=60, t=40, b=0),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            yaxis=dict(autorange="reversed"),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    for j, row in enumerate(sim_items, start=1):
                        st.markdown(
                            movie_card_html(j, row.get("title", "?"), row.get("score", 0), row.get("genres", [])),
                            unsafe_allow_html=True,
                        )


# ═══════════════════════════════════════════════════════════════════
# TAB 3: Cold Start
# ═══════════════════════════════════════════════════════════════════

with tab_cold:
    st.markdown('<div class="section-header">🧊 New User Recommendations</div>', unsafe_allow_html=True)
    st.markdown(
        "No account? No history? Select your preferred genres and we'll find movies "
        "you'll love using popularity + genre matching."
    )

    ALL_GENRES = [
        "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
        "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]

    cold_col1, cold_col2 = st.columns([1, 2])

    with cold_col1:
        selected_genres = st.multiselect("🎭 Pick genres", options=ALL_GENRES, default=["Action", "Sci-Fi"])
        cold_k = st.slider("Recommendations", 5, 20, 10, key="cold_k")
        cold_go = st.button("🎲 Get Cold Start Recs", type="primary", use_container_width=True)

    if cold_go:
        genres_str = ",".join(selected_genres) if selected_genres else ""
        with st.spinner("Finding movies..."):
            cold_data, cold_err = fetch_json(
                f"{api_url}/cold-start/recommend", params={"genres": genres_str, "top_k": cold_k},
            )
        st.session_state.cold_start_result = {"error": cold_err} if cold_err else cold_data

    with cold_col2:
        cs = st.session_state.cold_start_result
        if cs:
            if "error" in cs:
                st.error(cs["error"])
            else:
                strategy = cs.get("strategy", "?")
                pref = cs.get("preferred_genres", [])
                st.markdown(f"**Strategy**: `{strategy}` · Genres: {', '.join(pref) if pref else 'All'}")
                for j, rec in enumerate(cs.get("recommendations", []), 1):
                    with st.container(border=True):
                        st.markdown(f"**{j}.** Item `{rec.get('item_id')}`")
                        st.caption(rec.get("reason", ""))


# ═══════════════════════════════════════════════════════════════════
# TAB 4: Evaluation Dashboard
# ═══════════════════════════════════════════════════════════════════

with tab_eval:
    st.markdown('<div class="section-header">📊 Model Evaluation Dashboard</div>', unsafe_allow_html=True)

    import pandas as pd

    dash_data, dash_err = fetch_json(f"{api_url}/evaluation/dashboard")

    if dash_err:
        st.warning(f"⚠️ {dash_err}")
        st.info("Run: `PYTHONPATH=. python backend/evaluate.py`")
    elif dash_data:
        best = dash_data.get("best_model", "")
        best_ndcg = dash_data.get("best_ndcg_at_10", 0)

        # Best model highlight
        if best:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(16,185,129,0.1),rgba(16,185,129,0.05));
                border:1px solid rgba(16,185,129,0.3);border-radius:14px;padding:1.2rem 1.5rem;margin-bottom:1rem;">
                <div style="font-size:1.1rem;font-weight:700;color:var(--success);">
                    🏆 Best Model: {best}
                </div>
                <div style="font-size:0.9rem;color:var(--text-muted);margin-top:4px;">
                    NDCG@10 = <span style="font-weight:700;color:var(--success);font-family:'JetBrains Mono';">
                    {best_ndcg:.4f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        metrics = dash_data.get("metrics", [])
        if metrics:
            df = pd.DataFrame([{
                "Model": m["model"], "K": m["k"],
                "Precision": m["precision"], "Recall": m["recall"],
                "NDCG": m["ndcg"], "Hit Rate": m["hit_rate"],
                "MRR": m["mrr"], "MAP": m["map_score"],
            } for m in metrics])

            # Interactive data table
            st.dataframe(
                df.style.format({
                    "Precision": "{:.4f}", "Recall": "{:.4f}", "NDCG": "{:.4f}",
                    "Hit Rate": "{:.4f}", "MRR": "{:.4f}", "MAP": "{:.4f}",
                }).highlight_max(
                    subset=["NDCG", "Precision", "Recall", "Hit Rate"],
                    color="rgba(16,185,129,0.2)",
                ),
                use_container_width=True, hide_index=True,
            )

            st.divider()

            # ── Plotly Interactive Charts ──
            color_map = {
                "GAT (legacy)": "#818cf8", "GAT (enhanced)": "#6366f1",
                "Popularity": "#f472b6", "MF-BPR": "#ef4444",
                "Item-CF": "#38bdf8", "LightGCN": "#10b981",
                "GraphSAGE": "#f59e0b", "NGCF": "#8b5cf6",
            }

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                fig = px.bar(
                    df, x="K", y="NDCG", color="Model", barmode="group",
                    color_discrete_map=color_map,
                    title="NDCG by Model & K",
                )
                fig.update_layout(
                    template=t["plotly_template"], height=380,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

            with chart_col2:
                fig = px.bar(
                    df, x="K", y="Precision", color="Model", barmode="group",
                    color_discrete_map=color_map,
                    title="Precision by Model & K",
                )
                fig.update_layout(
                    template=t["plotly_template"], height=380,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

            chart_col3, chart_col4 = st.columns(2)

            with chart_col3:
                fig = px.bar(
                    df, x="K", y="Recall", color="Model", barmode="group",
                    color_discrete_map=color_map,
                    title="Recall by Model & K",
                )
                fig.update_layout(
                    template=t["plotly_template"], height=380,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

            with chart_col4:
                fig = px.bar(
                    df, x="K", y="Hit Rate", color="Model", barmode="group",
                    color_discrete_map=color_map,
                    title="Hit Rate by Model & K",
                )
                fig.update_layout(
                    template=t["plotly_template"], height=380,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

            # ── Radar Chart: Model Comparison at K=10 ──
            st.divider()
            st.markdown('<div class="section-header">🎯 Model Comparison at K=10</div>', unsafe_allow_html=True)

            k10 = df[df["K"] == 10]
            if not k10.empty:
                radar_metrics = ["Precision", "Recall", "NDCG", "Hit Rate", "MRR", "MAP"]
                fig = pgo.Figure()
                for _, row in k10.iterrows():
                    model_name = row["Model"]
                    values = [row[m] for m in radar_metrics]
                    values.append(values[0])  # Close the polygon
                    fig.add_trace(pgo.Scatterpolar(
                        r=values,
                        theta=radar_metrics + [radar_metrics[0]],
                        fill='toself',
                        name=model_name,
                        line_color=color_map.get(model_name, "#818cf8"),
                        opacity=0.7,
                    ))
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, max(k10[radar_metrics].max()) * 1.1]),
                    ),
                    template=t["plotly_template"],
                    title="Model Performance Radar (K=10)",
                    height=480,
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=-0.15),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Metric cards row
                for _, row in k10.iterrows():
                    cols = st.columns(len(radar_metrics))
                    for c, mc in zip(cols, radar_metrics):
                        c.metric(mc, f"{row[mc]:.4f}")
                    st.caption(f"— **{row['Model']}**")

    # ── Ablation Results ──
    st.divider()
    st.markdown('<div class="section-header">🔬 Ablation Studies</div>', unsafe_allow_html=True)

    abl_data, abl_err = fetch_json(f"{api_url}/evaluation/ablation")
    if abl_err:
        st.info("Run: `PYTHONPATH=. python backend/ablation.py`")
    elif abl_data and isinstance(abl_data, dict):
        for dim_name, dim_results in abl_data.items():
            if dim_results:
                st.markdown(f"#### Effect of `{dim_name}`")
                abl_df = pd.DataFrame(dim_results)
                show_cols = [c for c in abl_df.columns if c not in ("dimension", "error")]
                if show_cols:
                    st.dataframe(abl_df[show_cols], use_container_width=True, hide_index=True)

                    # Try to find NDCG column for a chart
                    ndcg_col = next((c for c in show_cols if "NDCG" in c and "@10" in c), None)
                    val_col = next((c for c in show_cols if c in (dim_name, "param", "value")), show_cols[0] if show_cols else None)
                    if ndcg_col and val_col:
                        fig = px.line(
                            abl_df, x=val_col, y=ndcg_col,
                            markers=True, title=f"NDCG@10 vs {dim_name}",
                        )
                        fig.update_layout(
                            template=t["plotly_template"], height=300,
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 5: Insights
# ═══════════════════════════════════════════════════════════════════

with tab_insights:
    st.markdown('<div class="section-header">🧠 System Insights & Analytics</div>', unsafe_allow_html=True)

    insight_col1, insight_col2 = st.columns(2)

    with insight_col1:
        # Architecture Summary
        st.markdown("""
        <div class="movie-card">
            <div style="font-size:1.1rem;font-weight:700;margin-bottom:12px;">🏗️ Architecture Overview</div>
            <div style="color:var(--text-muted);font-size:0.9rem;line-height:1.8;">
                <strong>Models:</strong> GAT, LightGCN, GraphSAGE, NGCF<br>
                <strong>Training:</strong> BPR Loss + L2 Regularization<br>
                <strong>Retrieval:</strong> FAISS (Flat / IVF / HNSW)<br>
                <strong>Explainability:</strong> Attention Weights + Embedding Bridges<br>
                <strong>Cold Start:</strong> Genre-Weighted Popularity<br>
                <strong>Evaluation:</strong> 7 Ranking Metrics (P, R, NDCG, HR, MRR, MAP, Cov)
            </div>
        </div>
        """, unsafe_allow_html=True)

    with insight_col2:
        # Research Contribution
        st.markdown("""
        <div class="movie-card">
            <div style="font-size:1.1rem;font-weight:700;margin-bottom:12px;">📄 Research Contributions</div>
            <div style="color:var(--text-muted);font-size:0.9rem;line-height:1.8;">
                <strong>1.</strong> Comparative study of 4 GNN architectures for recommendation<br>
                <strong>2.</strong> Hybrid explainability: attention weights + embedding bridges<br>
                <strong>3.</strong> Comprehensive ablation across depth, width, and heads<br>
                <strong>4.</strong> Production-grade system: caching, auth, rate limiting<br>
                <strong>5.</strong> Cold start via content-collaborative hybrid
            </div>
        </div>
        """, unsafe_allow_html=True)

    # API Performance Metrics
    st.divider()
    st.markdown('<div class="section-header">📈 API Performance</div>', unsafe_allow_html=True)

    api_metrics, m_err = fetch_json(f"{api_url}/metrics")
    if m_err:
        st.warning(f"Cannot fetch API metrics: {m_err}")
    elif api_metrics:
        cache = api_metrics.get("cache", {})
        config = api_metrics.get("config", {})

        m_cols = st.columns(4)
        m_cols[0].metric("Cache Hits", cache.get("hits", 0))
        m_cols[1].metric("Cache Misses", cache.get("misses", 0))
        m_cols[2].metric("Hit Rate", f"{cache.get('hit_rate', 0):.1%}")
        m_cols[3].metric("Rate Limit", f"{config.get('rate_limit_per_minute', 0)}/min")

        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px;">
            <div class="stat-card">
                <div class="stat-value" style="font-size:1.2rem;">{config.get('model_type','?')}</div>
                <div class="stat-label">Active Model</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="font-size:1.2rem;">{config.get('faiss_index_type','?')}</div>
                <div class="stat-label">FAISS Backend</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="font-size:1.2rem;">{config.get('cache_ttl',0)}s</div>
                <div class="stat-label">Cache TTL</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Model Architecture Diagram
    st.divider()
    st.markdown('<div class="section-header">🔧 GNN Training Pipeline</div>', unsafe_allow_html=True)
    st.markdown("""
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
                                            │  Training     │  │ + Auth   │
                                            └───────────────┘  └────┬─────┘
                                                                     │
                                           ┌────────────────────────┬┘
                                           │                        │
                                    ┌──────▼──────┐          ┌─────▼──────┐
                                    │  Streamlit  │          │  Eval      │
                                    │  Frontend   │          │  Suite     │
                                    │  (Premium)  │          │  + Ablation│
                                    └─────────────┘          └────────────┘
    ```
    """)

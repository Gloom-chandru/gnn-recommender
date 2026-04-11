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


def chrome_lang(api_choice: str) -> Lang:
    if api_choice == "ta":
        return "ta"
    return "en"


LANG_OPTIONS = [
    ("English", "en"),
    ("தமிழ் (Tamil titles & text)", "ta"),
    ("Tamil + English titles", "both"),
]


with st.sidebar:
    st.header(ui("config_header", "en"))
    api_url = st.text_input(
        ui("api_url", "en"),
        value=_DEFAULT_API,
        help=ui("api_url_help", "en"),
    ).rstrip("/")
    st.caption(f"{ui('rest_docs', 'en')}: {api_url}/docs")
    st.divider()

    api_lang_choice = st.selectbox(
        ui("lang_label", "en"),
        options=[x[1] for x in LANG_OPTIONS],
        format_func=lambda v: next(l for l, k in LANG_OPTIONS if k == v),
        help=ui("lang_help", "en"),
    )
    ui_chrome = chrome_lang(api_lang_choice)

    health, err = fetch_health(api_url)
    if err:
        st.error(f"API unreachable: {err}")
    elif health:
        st.success(ui("api_connected", ui_chrome))
        c1, c2 = st.columns(2)
        c1.metric(ui("users", ui_chrome), health.get("num_users", "—"))
        c2.metric(ui("items", ui_chrome), health.get("num_items", "—"))
        st.caption(
            f"{ui('status', ui_chrome)}: **{health.get('status')}** · v{health.get('version', '?')}"
        )

st.title(ui("title_main", ui_chrome))
st.markdown(ui("page_blurb", ui_chrome))

col_a, col_b = st.columns([1, 2])
with col_a:
    user_id = st.number_input(
        ui("user_id", ui_chrome),
        min_value=1,
        max_value=10_000,
        value=1,
        step=1,
        help=ui("user_id_help", ui_chrome),
    )
    top_k = st.slider(ui("top_k", ui_chrome), 5, 30, 10)
    go = st.button(ui("btn_recommend", ui_chrome), type="primary", use_container_width=True)

with col_b:
    if go:
        try:
            with st.spinner(ui("btn_recommend", ui_chrome) + "..."):
                res = requests.get(
                    f"{api_url}/recommend",
                    params={
                        "user_id": int(user_id),
                        "top_k": int(top_k),
                        "lang": api_lang_choice,
                    },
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
                sub = ui("top_for_user", ui_chrome).format(
                    n=len(recs), uid=data.get("user_id")
                )
                st.subheader(sub)
                st.session_state["last_recommendations"] = recs
                st.session_state["last_api"] = api_url
                st.session_state["last_api_lang"] = api_lang_choice
                st.session_state.pop("inspect_item_id", None)
                st.session_state.pop("inspect_api", None)

                for rank, rec in enumerate(recs, start=1):
                    iid = rec.get("item_id")
                    title_line = rec.get("title", "Unknown")
                    with st.expander(f"{rank}. {title_line} · id `{iid}`", expanded=False):
                        if rec.get("title_ta") and normalize_lang(api_lang_choice) != "ta":
                            st.caption(rec.get("title_en", ""))
                        st.write(rec.get("reason", ""))
                        st.caption(
                            f"{ui('similarity_score', ui_chrome)}: **{rec.get('score', 0):.4f}**"
                        )
                        if st.button(
                            ui("btn_detail", ui_chrome),
                            key=f"detail_{iid}_{rank}",
                        ):
                            st.session_state["inspect_item_id"] = iid
                            st.session_state["inspect_api"] = api_url
                            st.session_state["inspect_lang"] = api_lang_choice
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")

inspect_id = st.session_state.get("inspect_item_id")
inspect_api = st.session_state.get("inspect_api", api_url)
inspect_lang = st.session_state.get("inspect_lang") or api_lang_choice
if inspect_id is not None:
    st.divider()
    st.subheader(f"{ui('movie_detail', chrome_lang(inspect_lang))} `{inspect_id}`")
    try:
        with st.spinner(ui("btn_detail", chrome_lang(inspect_lang)) + "..."):
            dres = requests.get(
                f"{inspect_api}/items/{inspect_id}",
                params={"lang": inspect_lang},
                timeout=30,
            )
            sres = requests.get(
                f"{inspect_api}/items/{inspect_id}/similar",
                params={"top_k": 10, "lang": inspect_lang},
                timeout=30,
            )
        ichrome = chrome_lang(inspect_lang)
        if dres.status_code != 200:
            st.error(dres.json().get("detail", dres.text))
        elif sres.status_code != 200:
            st.warning(sres.json().get("detail", sres.text))
        else:
            detail = dres.json()
            sim = sres.json()
            st.markdown(f"### {detail.get('title')}")
            if detail.get("title_ta") and normalize_lang(inspect_lang) != "ta":
                st.caption(detail.get("title_en", ""))
            st.caption(
                f"{ui('release', ichrome)}: `{detail.get('release_date') or 'n/a'}` · "
                f"{ui('in_graph', ichrome)}: **{detail.get('in_training_graph')}**"
            )
            st.markdown(genre_pills(detail.get("genres") or []))
            st.markdown(f"#### {ui('similar_header', ichrome)}")
            for j, row in enumerate(sim.get("similar") or [], start=1):
                with st.container(border=True):
                    st.markdown(f"**{j}.** {row.get('title')} `id={row.get('item_id')}`")
                    if row.get("title_ta") and normalize_lang(inspect_lang) != "ta":
                        st.caption(row.get("title_en", ""))
                    st.caption(
                        f"score **{row.get('score', 0):.4f}** · {genre_pills(row.get('genres') or [])}"
                    )
    except requests.RequestException as e:
        st.error(str(e))

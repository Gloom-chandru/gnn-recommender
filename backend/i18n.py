"""Bilingual (English / Tamil) UI copy and explanation templates."""

from __future__ import annotations

from typing import Literal

Lang = Literal["en", "ta", "both"]

GENRE_TA: dict[str, str] = {
    "unknown": "தெரியாதது",
    "Action": "ஆக்ஷன்",
    "Adventure": "சாகசம்",
    "Animation": "அனிமேஷன்",
    "Children's": "குழந்தைகள்",
    "Comedy": "நகைச்சுவை",
    "Crime": "குற்றம்",
    "Documentary": "ஆவணப்படம்",
    "Drama": "நாடகம்",
    "Fantasy": "கற்பனை",
    "Film-Noir": "ஃபிலிம் நுவார்",
    "Horror": "திகில்",
    "Musical": "இசை நாடகம்",
    "Mystery": "ரகசியம்",
    "Romance": "காதல்",
    "Sci-Fi": "அறிவியல் புனை",
    "Thriller": "த்ரில்லர்",
    "War": "போர்",
    "Western": "மேற்கத்திய",
}

UI_EN: dict[str, str] = {
    "page_blurb": "Hybrid **GAT** embeddings on the user–movie graph, with **FAISS** inner-product retrieval. Open a recommendation for **genres**, **similar movies**, and **explanations**.",
    "config_header": "Configuration",
    "api_url": "API base URL",
    "api_url_help": "Inside Docker Compose use http://api:8000",
    "rest_docs": "REST docs",
    "api_connected": "API connected",
    "users": "Users",
    "items": "Items",
    "status": "Status",
    "title_main": "Graph neural movie recommendations",
    "user_id": "MovieLens user ID",
    "user_id_help": "ML-100k contains users 1–943",
    "top_k": "How many recommendations",
    "btn_recommend": "Get recommendations",
    "lang_label": "Display language",
    "lang_help": "English, Tamil script, or both for movie titles",
    "similarity_score": "Similarity score",
    "btn_detail": "Load detail & similar",
    "movie_detail": "Movie detail · item",
    "release": "Release",
    "in_graph": "In training graph",
    "similar_header": "Similar movies (FAISS on item embeddings)",
    "no_genres": "No genre tags",
    "top_for_user": "Top {n} for user **{uid}**",
}

UI_TA: dict[str, str] = {
    "page_blurb": "**GAT** எம்பெடிங்குகள் பயனர்–திரைப்பட வரைபடத்தில்; **FAISS** மூலம் விரைவான தேடல். பரிந்துரையைத் திறந்து **வகை**, **ஒத்த திரைப்படங்கள்**, **விளக்கங்கள்** காண்க.",
    "config_header": "அமைப்பு",
    "api_url": "API முகவரி",
    "api_url_help": "Docker இல் http://api:8000",
    "rest_docs": "REST ஆவணம்",
    "api_connected": "API இணைக்கப்பட்டது",
    "users": "பயனர்கள்",
    "items": "திரைப்படங்கள்",
    "status": "நிலை",
    "title_main": "கிராஃப் நியுரல் திரைப்பட பரிந்துரை",
    "user_id": "MovieLens பயனர் ID",
    "user_id_help": "ML-100k: பயனர்கள் 1–943",
    "top_k": "எத்தனை பரிந்துரைகள்",
    "btn_recommend": "பரிந்துரை பெறு",
    "lang_label": "காட்சி மொழி",
    "lang_help": "ஆங்கிலம், தமிழ், அல்லது இரண்டும்",
    "similarity_score": "ஒற்றுமை மதிப்பெண்",
    "btn_detail": "விவரம் & ஒத்த படங்கள்",
    "movie_detail": "திரைப்பட விவரம் · id",
    "release": "வெளியீடு",
    "in_graph": "பயிற்சி வரைபடத்தில்",
    "similar_header": "ஒத்த திரைப்படங்கள் (FAISS)",
    "no_genres": "வகை இல்லை",
    "top_for_user": "பயனர் **{uid}** க்கு முதல் {n}",
}


def ui(key: str, lang: Lang) -> str:
    if lang == "ta":
        return UI_TA.get(key, UI_EN.get(key, key))
    if lang == "both":
        en = UI_EN.get(key, key)
        ta = UI_TA.get(key, en)
        if ta != en:
            return f"{ta} · {en}"
        return en
    return UI_EN.get(key, key)


def normalize_lang(value: str) -> Lang:
    v = (value or "en").lower().strip()
    if v in ("ta", "tamil"):
        return "ta"
    if v in ("both", "en_ta", "en+ta"):
        return "both"
    return "en"


def format_movie_title(title_en: str, title_ta: str | None, lang: Lang) -> tuple[str, str | None]:
    """Returns (primary display title, title_ta or None)."""
    if not title_ta:
        return title_en, None
    if lang == "en":
        return title_en, title_ta
    if lang == "ta":
        return title_ta, title_ta
    return f"{title_ta} / {title_en}", title_ta


def format_genres(genres: list[str], lang: Lang) -> list[str]:
    if lang == "ta":
        return [GENRE_TA.get(g, g) for g in genres]
    if lang == "both":
        return [f"{GENRE_TA.get(g, g)} ({g})" for g in genres]
    return list(genres)


def format_explanation(
    lang: Lang,
    bridge_titles: list[str],
    co_count: int,
    anchor_title: str,
    nu_bits: list[str],
) -> str:
    if lang == "ta":
        parts = []
        if bridge_titles:
            names = " மற்றும் ".join(f"*{t}*" for t in bridge_titles)
            parts.append(
                f"உங்கள் உயர் மதிப்பெண் படங்களில் {names} ஆகியவற்றிற்கு நெருக்கமான **எம்பெடிங் இடைவெளியில்** இந்த திரைப்படம் அமைகிறது."
            )
            if co_count > 0:
                parts.append(
                    f"வரைபடத்தில் **{co_count}** பயனர்கள் இந்த தலைப்பையும் *{anchor_title}*-யையும் இரண்டையும் மதிப்பிட்டுள்ளனர்."
                )
        else:
            parts.append(
                "**பயனர்–திரைப்பட வரைபட பரப்பல்** மற்றும் உங்கள் சுயவிவரத்திற்கான ஒற்றுமை மூலம் பரிந்துரைக்கப்பட்டது."
            )
        if nu_bits:
            parts.append("குறிப்பிடத்தக்க அண்டை பயனர்கள்: " + "; ".join(nu_bits) + ".")
        return " ".join(parts)

    parts = []
    if bridge_titles:
        names = " and ".join(f"*{t}*" for t in bridge_titles)
        parts.append(
            f"Closest in **embedding space** among your highly-rated picks to {names}."
        )
        if co_count > 0:
            parts.append(
                f"**{co_count}** users in the graph also rated both this title and *{anchor_title}*."
            )
    else:
        parts.append(
            "Surfaced by **user–movie graph propagation** and similarity to your overall profile."
        )
    if nu_bits:
        parts.append("Notable graph neighbors: " + "; ".join(nu_bits) + ".")
    return " ".join(parts)

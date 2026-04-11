from pathlib import Path

import pandas as pd

# ML-100k u.item: id | title | rdate | vdate | url | 19 genre flags
GENRE_COLUMNS = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def load_tamil_titles(csv_path: Path) -> dict[int, str]:
    if not csv_path.is_file():
        return {}
    df = pd.read_csv(csv_path, encoding="utf-8")
    if "item_id" not in df.columns or "title_ta" not in df.columns:
        return {}
    out: dict[int, str] = {}
    for _, row in df.iterrows():
        try:
            iid = int(row["item_id"])
            ta = str(row["title_ta"]).strip()
            if ta:
                out[iid] = ta
        except (ValueError, TypeError):
            continue
    return out


def _load_tamil_movie_catalog(
    tamil_csv: Path,
) -> tuple[dict[int, str], dict[int, str], dict[int, list[str]], dict[int, str]]:
    """Load Tamil movie metadata from tamil_movies.csv."""
    if not tamil_csv.is_file():
        return {}, {}, {}, {}

    df = pd.read_csv(tamil_csv, encoding="utf-8")
    titles_en: dict[int, str] = {}
    titles_ta: dict[int, str] = {}
    genres: dict[int, list[str]] = {}
    release: dict[int, str] = {}

    for _, row in df.iterrows():
        iid = int(row["item_id"])
        titles_en[iid] = str(row["title_en"])
        titles_ta[iid] = str(row["title_ta"])
        release[iid] = str(row["release_date"]) if pd.notna(row.get("release_date")) else ""
        active = [g for g in GENRE_COLUMNS if g in row.index and int(row[g]) == 1]
        genres[iid] = active

    return titles_en, titles_ta, genres, release


def load_movielens_items(
    ml100k_dir: Path,
    bilingual_csv: Path | None = None,
    tamil_movies_csv: Path | None = None,
) -> tuple[dict[int, str], dict[int, str], dict[int, list[str]], dict[int, str]]:
    path = ml100k_dir / "u.item"
    cols = ["item_id", "title", "release_date", "video_release", "url"] + GENRE_COLUMNS
    df = pd.read_csv(path, sep="|", names=cols, encoding="latin-1", engine="python")

    titles_en: dict[int, str] = {}
    genres: dict[int, list[str]] = {}
    release: dict[int, str] = {}
    for _, row in df.iterrows():
        iid = int(row["item_id"])
        titles_en[iid] = str(row["title"])
        release[iid] = str(row["release_date"]) if pd.notna(row["release_date"]) else ""
        active = [g for g in GENRE_COLUMNS if int(row[g]) == 1]
        genres[iid] = active

    titles_ta = load_tamil_titles(bilingual_csv) if bilingual_csv else {}

    # Merge Tamil movie metadata
    if tamil_movies_csv and tamil_movies_csv.is_file():
        t_en, t_ta, t_genres, t_release = _load_tamil_movie_catalog(tamil_movies_csv)
        titles_en.update(t_en)
        titles_ta.update(t_ta)
        genres.update(t_genres)
        release.update(t_release)

    return titles_en, titles_ta, genres, release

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


def load_movielens_items(ml100k_dir: Path) -> tuple[dict[int, str], dict[int, list[str]], dict[int, str]]:
    path = ml100k_dir / "u.item"
    cols = ["item_id", "title", "release_date", "video_release", "url"] + GENRE_COLUMNS
    df = pd.read_csv(path, sep="|", names=cols, encoding="latin-1", engine="python")

    titles: dict[int, str] = {}
    genres: dict[int, list[str]] = {}
    release: dict[int, str] = {}
    for _, row in df.iterrows():
        iid = int(row["item_id"])
        titles[iid] = str(row["title"])
        release[iid] = str(row["release_date"]) if pd.notna(row["release_date"]) else ""
        active = [g for g in GENRE_COLUMNS if int(row[g]) == 1]
        genres[iid] = active

    return titles, genres, release

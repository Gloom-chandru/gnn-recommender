import random
import zipfile

import numpy as np
import pandas as pd
import torch
import urllib.request

from backend.config import settings

DATA_DIR = settings.data_dir

# ML-100k genre columns (same order as u.item)
GENRE_COLUMNS = [
    "unknown", "Action", "Adventure", "Animation", "Children's",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western",
]


def download_movielens() -> None:
    ml_dir = settings.ml100k_dir
    if ml_dir.is_dir():
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "ml-100k.zip"
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

    print("Downloading MovieLens 100k...")
    urllib.request.urlretrieve(url, zip_path)

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    print("Dataset ready.")


def _load_tamil_movies() -> pd.DataFrame | None:
    """Load Tamil movie catalog if it exists."""
    path = settings.tamil_movies_path
    if not path.is_file():
        return None
    return pd.read_csv(path, encoding="utf-8")


def _build_user_genre_profile(df: pd.DataFrame, ml_items_path) -> dict[int, set[str]]:
    """Build {user_id: set(genres)} from MovieLens items + ratings."""
    cols = ["item_id", "title", "release_date", "video_release", "url"] + GENRE_COLUMNS
    items = pd.read_csv(ml_items_path, sep="|", names=cols, encoding="latin-1", engine="python")

    item_genres: dict[int, list[str]] = {}
    for _, row in items.iterrows():
        iid = int(row["item_id"])
        item_genres[iid] = [g for g in GENRE_COLUMNS if int(row[g]) == 1]

    user_genres: dict[int, set[str]] = {}
    for _, row in df.iterrows():
        uid = int(row["user_id"])
        iid = int(row["item_id"])
        for g in item_genres.get(iid, []):
            user_genres.setdefault(uid, set()).add(g)
    return user_genres


def _generate_tamil_ratings(
    tamil_df: pd.DataFrame,
    user_genres: dict[int, set[str]],
    seed: int = 42,
    ratings_per_movie: int = 15,
) -> pd.DataFrame:
    """
    Generate synthetic ratings for Tamil movies.
    Users whose genre profile overlaps with a Tamil movie's genres
    are more likely to be assigned a high rating for that movie.
    """
    rng = random.Random(seed)
    all_users = sorted(user_genres.keys())
    rows: list[dict] = []

    for _, movie in tamil_df.iterrows():
        iid = int(movie["item_id"])
        movie_genres = {g for g in GENRE_COLUMNS if int(movie.get(g, 0)) == 1}

        # Score each user by genre overlap with this movie
        candidates: list[tuple[int, int]] = []
        for uid in all_users:
            overlap = len(user_genres.get(uid, set()) & movie_genres)
            if overlap > 0:
                candidates.append((uid, overlap))

        # Weight selection by overlap count
        if not candidates:
            candidates = [(uid, 1) for uid in rng.sample(all_users, min(30, len(all_users)))]

        weights = [w for _, w in candidates]
        total = sum(weights)
        probs = [w / total for w in weights]

        n = min(ratings_per_movie, len(candidates))
        chosen_indices = set()
        while len(chosen_indices) < n:
            idx = rng.choices(range(len(candidates)), weights=probs, k=1)[0]
            chosen_indices.add(idx)

        for idx in chosen_indices:
            uid = candidates[idx][0]
            rating = rng.choices([4, 5], weights=[0.4, 0.6], k=1)[0]
            rows.append({
                "user_id": uid,
                "item_id": iid,
                "rating": rating,
                "timestamp": 900000000 + rng.randint(0, 100000),
            })

    return pd.DataFrame(rows)


def build_graph():
    download_movielens()

    data_path = settings.ml100k_dir / "u.data"
    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )

    # Merge Tamil movies if available
    tamil_df = _load_tamil_movies()
    if tamil_df is not None:
        user_genres = _build_user_genre_profile(
            df[df["rating"] >= 4], settings.ml100k_dir / "u.item"
        )
        tamil_ratings = _generate_tamil_ratings(tamil_df, user_genres)
        print(f"Added {len(tamil_ratings)} synthetic ratings for {len(tamil_df)} Tamil movies")
        df = pd.concat([df, tamil_ratings], ignore_index=True)

    df = df[df["rating"] >= 4]

    users = df["user_id"].unique()
    items = df["item_id"].unique()

    user_map = {u: idx for idx, u in enumerate(users)}
    item_map = {i: idx + len(users) for idx, i in enumerate(items)}

    # Vectorized edge construction (user<->item, bidirectional)
    u_indices = df["user_id"].map(user_map).values
    i_indices = df["item_id"].map(item_map).values
    forward = np.stack([u_indices, i_indices])
    backward = np.stack([i_indices, u_indices])
    edge_index = torch.tensor(
        np.concatenate([forward, backward], axis=1), dtype=torch.long
    ).contiguous()

    num_nodes = len(users) + len(items)

    return num_nodes, edge_index, user_map, item_map, df

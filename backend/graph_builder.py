import zipfile

import pandas as pd
import torch
import urllib.request

from backend.config import settings

DATA_DIR = settings.data_dir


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


def build_graph():
    download_movielens()

    data_path = settings.ml100k_dir / "u.data"
    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )

    df = df[df["rating"] >= 4]

    users = df["user_id"].unique()
    items = df["item_id"].unique()

    user_map = {u: idx for idx, u in enumerate(users)}
    item_map = {i: idx + len(users) for idx, i in enumerate(items)}

    edges = []
    for _, row in df.iterrows():
        u = user_map[row["user_id"]]
        i = item_map[row["item_id"]]
        edges.append([u, i])
        edges.append([i, u])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    num_nodes = len(users) + len(items)
    x = torch.randn((num_nodes, 16))

    return x, edge_index, user_map, item_map, df

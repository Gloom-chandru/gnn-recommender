import pandas as pd
import torch
import os
import urllib.request
import zipfile


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def download_movielens():
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

    if not os.path.exists(os.path.join(DATA_DIR, "ml-100k")):
        os.makedirs(DATA_DIR, exist_ok=True)

        print("📥 Downloading MovieLens dataset...")
        urllib.request.urlretrieve(url, os.path.join(DATA_DIR, "ml-100k.zip"))

        print("📦 Extracting dataset...")
        with zipfile.ZipFile(os.path.join(DATA_DIR, "ml-100k.zip"), 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)

        print("✅ Dataset ready!")


def build_graph():
    download_movielens()

    df = pd.read_csv(
        os.path.join(DATA_DIR, "ml-100k", "u.data"),
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"]
    )

    # 🔥 Keep only positive interactions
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
"""Download and preprocess the PubMed-Diabetes dataset into PyG tensors.

This is a script version of ``notebooks/prepare_data/`` (01 + 02): it downloads
the raw LINQS archive, parses the node/edge files, makes a stratified
70/15/15 split, and saves the processed tensors that ``src.data`` loads. Running
it once makes the whole pipeline reproducible from scratch.

    poetry run python -m src.prepare_data
"""

from __future__ import annotations

import urllib.request
import zipfile

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from src.data import PROCESSED_DIR, PROJECT_ROOT

URL = "https://linqs-data.soe.ucsc.edu/public/datasets/pubmed-diabetes/pubmed-diabetes.zip"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "pubmed-diabetes" / "data"
NODE_FILE = RAW_DIR / "Pubmed-Diabetes.NODE.paper.tab"
CITES_FILE = RAW_DIR / "Pubmed-Diabetes.DIRECTED.cites.tab"

CLASS_MAP = {
    "1": "Diabetes Mellitus, Experimental",
    "2": "Diabetes Mellitus Type 1",
    "3": "Diabetes Mellitus Type 2",
}

SEED = 42
TRAIN_RATIO, VALID_RATIO, TEST_RATIO = 0.7, 0.15, 0.15


def download() -> None:
    """Download and extract the raw archive (skips if already present)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "pubmed-diabetes.zip"
    if not zip_path.exists():
        print("Downloading archive...")
        urllib.request.urlretrieve(URL, zip_path)
    else:
        print("Archive already present, skipping download.")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    print("Extraction complete.")


def parse_feature_names(path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        header = f.readline().strip().split("\t")
    names = []
    for token in header[1:]:
        if token.startswith("numeric:"):
            _, name, _ = token.split(":", 2)
            names.append(name)
    return names


def build_node_rows(path, feature_names) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            node_id = parts[0]
            label_id = parts[1].split("=", 1)[1]
            values = {name: 0.0 for name in feature_names}
            for token in parts[2:-1]:
                name, value = token.split("=", 1)
                values[name] = float(value)
            row = {"node": node_id, "label_id": label_id, "label": CLASS_MAP[label_id]}
            row.update(values)
            rows.append(row)
    return rows


def build_edge_rows(path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        f.readline()
        for line in f:
            cols = line.strip().split("\t")
            if len(cols) < 4:
                continue
            rows.append(
                {"source": cols[1].split(":", 1)[1], "target": cols[3].split(":", 1)[1]}
            )
    return rows


def process() -> None:
    """Parse raw files, make the split, and save processed tensors."""
    feature_names = parse_feature_names(NODE_FILE)
    nodes_df = pd.DataFrame(build_node_rows(NODE_FILE, feature_names))
    edges_df = pd.DataFrame(build_edge_rows(CITES_FILE))
    print(f"nodes: {nodes_df.shape}, edges: {edges_df.shape}")

    # Stratified 70/15/15 split (preserves class proportions).
    train_idx, temp_idx = train_test_split(
        nodes_df.index,
        test_size=(1 - TRAIN_RATIO),
        random_state=SEED,
        stratify=nodes_df["label_id"],
    )
    valid_idx, test_idx = train_test_split(
        temp_idx,
        test_size=TEST_RATIO / (TEST_RATIO + VALID_RATIO),
        random_state=SEED,
        stratify=nodes_df.loc[temp_idx, "label_id"],
    )

    x = torch.tensor(nodes_df[feature_names].values, dtype=torch.float32)
    y = torch.tensor((nodes_df["label_id"].astype(int) - 1).values, dtype=torch.long)

    node_to_idx = {nid: i for i, nid in enumerate(nodes_df["node"].astype(str))}
    edge_pairs = [
        (node_to_idx[s], node_to_idx[t])
        for s, t in zip(edges_df["source"], edges_df["target"])
        if s in node_to_idx and t in node_to_idx
    ]
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()

    def mask_for(index) -> torch.Tensor:
        m = torch.zeros(len(nodes_df), dtype=torch.bool)
        m[list(index)] = True
        return m

    train_mask, val_mask, test_mask = (
        mask_for(train_idx),
        mask_for(valid_idx),
        mask_for(test_idx),
    )
    node_ids = nodes_df["node"].astype(str).tolist()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "x": x,
        "y": y,
        "edge_index": edge_index,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "paper_ids": node_ids,
        "feature_names": feature_names,
        "class_ids": [int(k) - 1 for k in CLASS_MAP],
    }
    torch.save(payload, PROCESSED_DIR / "pubmed_graph.pt")

    pyg = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    pyg.node_id = node_ids
    torch.save(pyg, PROCESSED_DIR / "pubmed_graph_pyg.pt")
    print(f"Saved processed tensors to {PROCESSED_DIR}")


def main() -> None:
    download()
    process()


if __name__ == "__main__":
    main()

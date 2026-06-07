"""Data loading for the PubMed-Diabetes citation network.

The team uses the **PubMed-Diabetes** (LINQS) citation graph, prepared by the
notebooks in ``notebooks/prepare_data/``:

  * ``01_download_pubmed_diabetes.ipynb`` downloads + unzips the raw data,
  * ``02_prepare_data.ipynb`` parses it, makes a stratified 70/15/15
    train/val/test split, and saves two files into
    ``data/pubmed-diabetes-processed/``:
        - ``pubmed_graph_pyg.pt``  — a ready ``torch_geometric.data.Data`` object,
        - ``pubmed_graph.pt``      — a plain dict ("payload") with the same
          tensors plus ``feature_names``, ``paper_ids`` and ``class_ids``.

This module just loads those processed files, so the rest of the project does
not need to know where the data lives. If the files are missing, run the two
notebooks above first.

Graph at a glance: ~19,717 publications (nodes), citation edges, ~500 TF-IDF
features per node, and 3 classes.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Data

# Project root = two levels up from this file (src/ -> project root).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "pubmed-diabetes-processed"
GRAPH_PYG_PATH = PROCESSED_DIR / "pubmed_graph_pyg.pt"
PAYLOAD_PATH = PROCESSED_DIR / "pubmed_graph.pt"
PLANETOID_ROOT = PROJECT_ROOT / "data" / "planetoid"

# Class index (the ``y`` label, 0-based) -> human-readable name.
# In the raw data labels are 1/2/3; the prep notebook stores ``y = label_id - 1``.
CLASS_NAMES = [
    "Diabetes Mellitus, Experimental",  # y == 0
    "Diabetes Mellitus Type 1",  # y == 1
    "Diabetes Mellitus Type 2",  # y == 2
]

_MISSING_MSG = (
    "Processed PubMed data not found at:\n  {path}\n\n"
    "Generate it first by running the prep notebooks (in order):\n"
    "  notebooks/prepare_data/01_download_pubmed_diabetes.ipynb\n"
    "  notebooks/prepare_data/02_prepare_data.ipynb"
)


def get_graph(path: Path | str = GRAPH_PYG_PATH) -> Data:
    """Load and return the PubMed graph as a PyG ``Data`` object.

    The ``Data`` object holds:
      - ``x``          node features, shape [num_nodes, num_features]
      - ``edge_index`` the citation edges, shape [2, num_edges]
      - ``y``          the class label (0/1/2) for every node
      - ``train_mask`` / ``val_mask`` / ``test_mask``
                       boolean masks selecting the train / val / test nodes.

    ``weights_only=False`` is required because the file stores a full ``Data``
    object (not just plain tensors).

    The raw citations are directed, but for node classification we treat the
    graph as **undirected** (the standard choice for citation networks): a
    citation is evidence of topical relatedness in both directions. Symmetrising
    here lets message passing flow both ways and improves all GNNs by ~3-5 points
    (see the report). ``to_undirected`` is idempotent, so this is safe.
    """
    from torch_geometric.utils import to_undirected

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(_MISSING_MSG.format(path=path))
    data = torch.load(path, weights_only=False)
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    return data


def get_planetoid_graph(root: Path | str = PLANETOID_ROOT):
    """Load PubMed via torch-geometric ``Planetoid`` with its STANDARD public
    split (60 train / 500 val / 1000 test nodes) — the low-label regime used in
    the GNN literature (Kipf & Welling, 2017).

    Same underlying graph as our processed data (19,717 nodes, 500 features,
    3 classes), but only 60 labelled training nodes, so the model must lean on
    the graph structure. Returned as a PyG ``Data`` object, drop-in compatible
    with our training pipeline. Downloaded to ``data/planetoid`` on first use.
    """
    from torch_geometric.datasets import Planetoid

    return Planetoid(root=str(root), name="PubMed")[0]


def get_lowlabel_graph(per_class: int = 20, seed: int = 42):
    """Our processed graph, but with the training set reduced to a few labels.

    Keeps the same features, graph, and val/test masks as :func:`get_graph`, and
    only shrinks the **training** mask to ``per_class`` nodes per class (default
    20 -> 60 total), drawn from the existing training nodes. This isolates the
    effect of label scarcity on a single, consistent dataset (our preferred
    low-label setting, replacing the external Planetoid split).
    """
    graph = get_graph().clone()
    gen = torch.Generator().manual_seed(seed)
    new_train = torch.zeros_like(graph.train_mask)
    for c in range(int(graph.y.max()) + 1):
        idx = ((graph.y == c) & graph.train_mask).nonzero(as_tuple=True)[0]
        pick = idx[torch.randperm(len(idx), generator=gen)[:per_class]]
        new_train[pick] = True
    graph.train_mask = new_train
    return graph


def edge_homophily(graph=None) -> float:
    """Fraction of edges that connect two nodes of the SAME class.

    A high value (close to 1) means citations mostly link papers on the same
    topic — exactly the situation in which message-passing GNNs help, because a
    node's neighbours carry useful signal about its own label.
    """
    from torch_geometric.utils import homophily

    if graph is None:
        graph = get_graph()
    return float(homophily(graph.edge_index, graph.y, method="edge"))


def load_payload(path: Path | str = PAYLOAD_PATH) -> dict:
    """Load the plain-dict version of the data.

    Useful when you need the extra metadata that the ``Data`` object does not
    carry as nicely: ``feature_names``, ``paper_ids``, ``class_ids``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(_MISSING_MSG.format(path=path))
    return torch.load(path, weights_only=False)


def describe(path: Path | str = GRAPH_PYG_PATH) -> None:
    """Print a human-readable summary of the dataset. Handy as a sanity check."""
    graph = get_graph(path)
    num_classes = int(graph.y.max().item()) + 1

    print("=== PubMed-Diabetes graph ===")
    print(f"Nodes:               {graph.num_nodes}")
    print(f"Edges:               {graph.num_edges}")
    print(f"Features per node:   {graph.num_node_features}")
    print(f"Number of classes:   {num_classes}")
    print(f"Avg node degree:     {graph.num_edges / graph.num_nodes:.2f}")
    print(f"Has isolated nodes:  {graph.has_isolated_nodes()}")
    print(f"Has self-loops:      {graph.has_self_loops()}")
    print(f"Is undirected:       {graph.is_undirected()}")

    print("\n=== Classes (label -> name : node count) ===")
    for c in range(num_classes):
        count = int((graph.y == c).sum())
        name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"class {c}"
        print(f"  {c}: {name:<34} {count}")

    print("\n=== Train / val / test split (number of nodes) ===")
    print(f"Training nodes:      {int(graph.train_mask.sum())}")
    print(f"Validation nodes:    {int(graph.val_mask.sum())}")
    print(f"Test nodes:          {int(graph.test_mask.sum())}")


if __name__ == "__main__":
    # ``poetry run python -m src.data`` loads the processed data and prints the
    # summary above (a quick check that data loading works end to end).
    describe()

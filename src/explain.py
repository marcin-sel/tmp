"""Graph-specific explainability for the trained GNN (Ewa's main task).

For a few publications we ask: *why did the model assign this topic?* Using
PyG's ``GNNExplainer`` we extract, per node:
  * the **influential subgraph** — which neighbouring papers/citations mattered,
  * the **most important input features**,
and we score the explanations with **fidelity** (does removing the important part
change the prediction?).

Outputs go to ``figures/`` (subgraph + feature-importance plots).

    poetry run python -m src.explain --dataset processed --nodes 10 20 30
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.metric import fidelity
from torch_geometric.utils import k_hop_subgraph

from src.data import CLASS_NAMES, PROJECT_ROOT, get_graph, get_planetoid_graph, load_payload
from src.training_utils import train_model

FIGURES_DIR = PROJECT_ROOT / "figures"
DATASETS = {"processed": get_graph, "planetoid": get_planetoid_graph}
SHORT_NAMES = ["Experimental", "Type 1", "Type 2"]
CLASS_COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def pick_nodes(graph, pred, k=3):
    """Pick a few correctly-classified test nodes with a non-trivial neighbourhood."""
    test_idx = graph.test_mask.nonzero(as_tuple=True)[0]
    chosen = []
    for n in test_idx.tolist():
        if pred[n] == graph.y[n]:
            deg = int((graph.edge_index[0] == n).sum())
            if 3 <= deg <= 12:  # readable subgraph
                chosen.append(n)
        if len(chosen) == k:
            break
    return chosen


def plot_subgraph(graph, explanation, node_idx, path):
    """Draw the 2-hop neighbourhood, edge width/opacity ∝ explained importance."""
    subset, sub_edge_index, mapping, edge_hop_mask = k_hop_subgraph(
        node_idx, num_hops=2, edge_index=graph.edge_index, relabel_nodes=True
    )
    importance = explanation.edge_mask[edge_hop_mask].cpu()
    if importance.numel() == 0:
        return False
    importance = importance / (importance.max() + 1e-12)

    g = nx.DiGraph()
    g.add_nodes_from(range(subset.size(0)))
    edges = sub_edge_index.t().tolist()
    for (u, v), w in zip(edges, importance.tolist()):
        g.add_edge(u, v, weight=w)

    target = int(mapping.item())
    node_colors = [CLASS_COLORS[int(graph.y[subset[i]])] for i in range(subset.size(0))]
    sizes = [420 if i == target else 130 for i in range(subset.size(0))]
    pos = nx.spring_layout(g, seed=0, k=0.9)

    plt.figure(figsize=(6.5, 5.5))
    nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=sizes,
                           edgecolors="black", linewidths=[2 if i == target else 0.5
                                                           for i in range(subset.size(0))])
    nx.draw_networkx_edges(
        g, pos, width=[0.5 + 4 * g[u][v]["weight"] for u, v in g.edges()],
        alpha=0.6, edge_color="gray", arrows=True, arrowsize=8,
    )
    pred_name = SHORT_NAMES[int(graph.y[node_idx])]
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                          markersize=9, label=n) for c, n in zip(CLASS_COLORS, SHORT_NAMES)]
    plt.legend(handles=handles, fontsize=8, loc="best")
    plt.title(f"Influential subgraph for node {node_idx} (class: {pred_name})\n"
              "thicker edge = more important citation")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="GNNExplainer explanations.")
    parser.add_argument("--dataset", choices=list(DATASETS), default="processed")
    parser.add_argument("--model", default="gcn")
    parser.add_argument("--nodes", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    FIGURES_DIR.mkdir(exist_ok=True)
    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1

    module = train_model(args.model, graph, num_classes, seed=0)
    model = module.model

    with torch.no_grad():
        pred = model(graph.x, graph.edge_index).argmax(dim=1)

    nodes = args.nodes if args.nodes else pick_nodes(graph, pred)
    print(f"Explaining nodes: {nodes}")

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=args.epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    # Optional human-readable feature names (only for our processed dataset).
    feat_labels = None
    if args.dataset == "processed":
        try:
            feat_labels = load_payload()["feature_names"]
        except Exception:
            feat_labels = None

    for node_idx in nodes:
        explanation = explainer(graph.x, graph.edge_index, index=node_idx)

        fid_pos, fid_neg = fidelity(explainer, explanation)
        n_edges = int((explanation.edge_mask > 0.1).sum())
        print(
            f"\nnode {node_idx} | class={SHORT_NAMES[int(graph.y[node_idx])]} | "
            f"fidelity+={fid_pos:.3f} fidelity-={fid_neg:.3f} | "
            f"important edges(>0.1)={n_edges}"
        )

        sub_path = FIGURES_DIR / f"explain_node{node_idx}_subgraph.png"
        if plot_subgraph(graph, explanation, node_idx, sub_path):
            print(f"  saved {sub_path}")

        feat_path = FIGURES_DIR / f"explain_node{node_idx}_features.png"
        explanation.visualize_feature_importance(
            path=str(feat_path), feat_labels=feat_labels, top_k=15
        )
        print(f"  saved {feat_path}")


if __name__ == "__main__":
    main()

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
import json

import matplotlib.pyplot as plt
import networkx as nx
import torch
from torch_geometric.explain import DummyExplainer, Explainer, GNNExplainer
from torch_geometric.explain.metric import fidelity
from torch_geometric.utils import k_hop_subgraph

from src.config import EXPLAIN
from src.data import (
    PROJECT_ROOT,
    get_graph,
    get_planetoid_graph,
    load_payload,
)
from src.training_utils import train_model

FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
DATASETS = {"processed": get_graph, "planetoid": get_planetoid_graph}
SHORT_NAMES = ["Experimental", "Type 1", "Type 2"]
CLASS_COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def make_explainer(model, algorithm):
    """Wrap a model + an explanation algorithm into a node-level Explainer."""
    return Explainer(
        model=model,
        algorithm=algorithm,
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )


def evaluate_explainer(explainer, graph, nodes, threshold):
    """Average fidelity (+/-) and explanation size over several nodes."""
    fid_pos, fid_neg, n_edges = [], [], []
    for node_idx in nodes:
        explanation = explainer(graph.x, graph.edge_index, index=node_idx)
        fp, fn = fidelity(explainer, explanation)
        fid_pos.append(float(fp))
        fid_neg.append(float(fn))
        n_edges.append(int((explanation.edge_mask > threshold).sum()))
    n = len(nodes)
    return {
        "fidelity_pos": sum(fid_pos) / n,
        "fidelity_neg": sum(fid_neg) / n,
        "important_edges": sum(n_edges) / n,
    }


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
    nx.draw_networkx_nodes(
        g,
        pos,
        node_color=node_colors,
        node_size=sizes,
        edgecolors="black",
        linewidths=[2 if i == target else 0.5 for i in range(subset.size(0))],
    )
    nx.draw_networkx_edges(
        g,
        pos,
        width=[0.5 + 4 * g[u][v]["weight"] for u, v in g.edges()],
        alpha=0.6,
        edge_color="gray",
        arrows=True,
        arrowsize=8,
    )
    pred_name = SHORT_NAMES[int(graph.y[node_idx])]
    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=n
        )
        for c, n in zip(CLASS_COLORS, SHORT_NAMES)
    ]
    plt.legend(handles=handles, fontsize=8, loc="best")
    plt.title(
        f"Influential subgraph for node {node_idx} (class: {pred_name})\n"
        "thicker edge = more important citation"
    )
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
    parser.add_argument("--epochs", type=int, default=EXPLAIN.epochs)
    parser.add_argument("--eval-nodes", type=int, default=EXPLAIN.n_eval_nodes)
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

    explainer = make_explainer(model, GNNExplainer(epochs=args.epochs))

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

    # --- Quality evaluation: GNNExplainer vs a random baseline ---
    # Average fidelity and explanation size over several correctly-classified
    # nodes. fidelity+ high = the highlighted part is necessary; fidelity- low =
    # it is sufficient. A good explainer should clearly beat the random one.
    eval_nodes = [
        n
        for n in graph.test_mask.nonzero(as_tuple=True)[0].tolist()
        if pred[n] == graph.y[n]
    ][: args.eval_nodes]
    print(f"\n=== Explanation quality over {len(eval_nodes)} nodes ===")
    methods = {
        "GNNExplainer": make_explainer(model, GNNExplainer(epochs=args.epochs)),
        "Random (baseline)": make_explainer(model, DummyExplainer()),
    }
    report = {}
    for name, expl in methods.items():
        m = evaluate_explainer(expl, graph, eval_nodes, EXPLAIN.edge_threshold)
        report[name] = m
        print(
            f"  {name:<20} fidelity+={m['fidelity_pos']:.3f}  "
            f"fidelity-={m['fidelity_neg']:.3f}  "
            f"avg important edges={m['important_edges']:.1f}"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"explainability_{args.dataset}.json"
    path.write_text(json.dumps({"dataset": args.dataset, "methods": report}, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()

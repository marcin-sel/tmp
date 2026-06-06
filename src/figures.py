"""Generate analysis figures for the report/presentation.

Trains one model and produces:
  * a confusion matrix on the test nodes (which classes get confused),
  * per-class F1 scores (printed),
  * a 2-D t-SNE of the learned node embeddings, coloured by true class
    (shows whether the model separates the topics).

Figures are written to ``figures/``.

    poetry run python -m src.figures --model sage --dataset processed
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # headless: write files, no interactive window
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score

from src.config import TRAIN
from src.data import CLASS_NAMES, PROJECT_ROOT, get_graph, get_planetoid_graph
from src.training_utils import train_model

FIGURES_DIR = PROJECT_ROOT / "figures"
DATASETS = {"processed": get_graph, "planetoid": get_planetoid_graph}
SHORT_NAMES = ["Experimental", "Type 1", "Type 2"]  # compact axis labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analysis figures.")
    parser.add_argument("--model", default="sage")
    parser.add_argument("--dataset", choices=list(DATASETS), default="processed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tsne-sample", type=int, default=3000)
    # Hyperparameters — pass the tuned values so the figures match the chosen
    # configuration instead of always using the defaults.
    parser.add_argument("--hidden", type=int, default=TRAIN.hidden)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--num-layers", type=int, default=2)
    args = parser.parse_args()

    FIGURES_DIR.mkdir(exist_ok=True)
    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1

    module = train_model(
        args.model,
        graph,
        num_classes,
        seed=args.seed,
        hidden=args.hidden,
        dropout=args.dropout,
        num_layers=args.num_layers,
    )
    model = module.model

    with torch.no_grad():
        logits = model(graph.x, graph.edge_index)
        pred = logits.argmax(dim=1)
        emb = model.embeddings(graph.x, graph.edge_index).cpu().numpy()

    # --- Confusion matrix + per-class F1 on the test nodes ---
    mask = graph.test_mask
    y_true = graph.y[mask].cpu().numpy()
    y_pred = pred[mask].cpu().numpy()

    cm = confusion_matrix(y_true, y_pred)
    per_class_f1 = f1_score(y_true, y_pred, average=None)
    print(f"\nPer-class F1 ({args.model}, {args.dataset}):")
    for name, score in zip(CLASS_NAMES, per_class_f1):
        print(f"  {name:<34} {score:.4f}")

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SHORT_NAMES,
        yticklabels=SHORT_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion matrix — {args.model.upper()} ({args.dataset})")
    plt.tight_layout()
    cm_path = FIGURES_DIR / f"confusion_{args.model}_{args.dataset}.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"saved {cm_path}")

    # --- t-SNE of node embeddings (subsampled for speed) ---
    n = emb.shape[0]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(n, size=min(args.tsne_sample, n), replace=False)
    coords = TSNE(
        n_components=2, init="pca", perplexity=30, random_state=args.seed
    ).fit_transform(emb[idx])
    y_idx = graph.y[idx].cpu().numpy()

    plt.figure(figsize=(6, 5))
    for c in range(num_classes):
        sel = y_idx == c
        plt.scatter(
            coords[sel, 0], coords[sel, 1], s=6, alpha=0.6, label=SHORT_NAMES[c]
        )
    plt.legend(markerscale=2, fontsize=9)
    plt.title(f"t-SNE of {args.model.upper()} embeddings ({args.dataset})")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    tsne_path = FIGURES_DIR / f"tsne_{args.model}_{args.dataset}.png"
    plt.savefig(tsne_path, dpi=150)
    plt.close()
    print(f"saved {tsne_path}")


if __name__ == "__main__":
    main()

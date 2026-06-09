"""Small hyperparameter search for a GNN, with a sensitivity heatmap.

Grid-searches the depth (number of conv layers), hidden size and dropout for one
model, selecting the best configuration by **validation** accuracy (never the
test set), then reports that configuration's test metrics. Also saves a heatmap
of validation accuracy (hidden x dropout at the best depth), which shows how
sensitive the model is to these choices.

    poetry run python -m src.tuning --model gcn --dataset lowlabel
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import DROPOUT_GRID, HIDDEN_GRID, LAYERS_GRID, TRAIN
from src.data import PROJECT_ROOT, get_graph, get_lowlabel_graph
from src.training_utils import evaluate, train_model

FIGURES_DIR = PROJECT_ROOT / "figures"
DATASETS = {"processed": get_graph, "lowlabel": get_lowlabel_graph}
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid hyperparameter search.")
    parser.add_argument("--model", default="gcn")
    parser.add_argument("--dataset", choices=list(DATASETS), default="lowlabel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=TRAIN.lr)
    parser.add_argument("--layers", nargs="+", type=int, default=LAYERS_GRID)
    args = parser.parse_args()

    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1

    # 3D grid: depth x hidden size x dropout.
    val_grid = np.zeros((len(args.layers), len(HIDDEN_GRID), len(DROPOUT_GRID)))
    best = {"val_acc": -1.0}
    records = []  # full grid, saved to JSON

    for k, num_layers in enumerate(args.layers):
        for i, hidden in enumerate(HIDDEN_GRID):
            for j, dropout in enumerate(DROPOUT_GRID):
                module = train_model(
                    args.model,
                    graph,
                    num_classes,
                    seed=args.seed,
                    hidden=hidden,
                    dropout=dropout,
                    num_layers=num_layers,
                    lr=args.lr,
                )
                metrics = evaluate(module, graph)
                val_grid[k, i, j] = metrics["val_acc"]
                rec = {
                    "hidden": hidden,
                    "dropout": dropout,
                    "num_layers": num_layers,
                    "val_acc": metrics["val_acc"],
                    "test_acc": metrics["test_acc"],
                    "test_f1": metrics["test_f1"],
                }
                records.append(rec)
                print(
                    f"  layers={num_layers} hidden={hidden:<3} dropout={dropout}  "
                    f"val_acc={metrics['val_acc']:.4f}  test_acc={metrics['test_acc']:.4f}"
                )
                if metrics["val_acc"] > best["val_acc"]:
                    best = rec

    print(
        f"\nBest by validation: layers={best['num_layers']}, hidden={best['hidden']}, "
        f"dropout={best['dropout']}"
        f"  ->  test_acc={best['test_acc']:.4f}, test_f1={best['test_f1']:.4f}"
    )

    # Save the full grid + best config (point 1: search results were not saved).
    res_path = RESULTS_DIR / f"tuning_{args.model}_{args.dataset}.json"
    res_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "dataset": args.dataset,
                "best": best,
                "grid": records,
            },
            indent=2,
        )
    )
    print(f"saved {res_path}")

    # Sensitivity heatmap (validation accuracy) at the best depth.
    best_k = args.layers.index(best["num_layers"])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        val_grid[best_k],
        annot=True,
        fmt=".3f",
        cmap="viridis",
        xticklabels=DROPOUT_GRID,
        yticklabels=HIDDEN_GRID,
    )
    plt.xlabel("dropout")
    plt.ylabel("hidden size")
    plt.title(
        f"Validation accuracy — {args.model.upper()} ({args.dataset}), "
        f"layers={best['num_layers']}"
    )
    plt.tight_layout()
    path = FIGURES_DIR / f"tuning_{args.model}_{args.dataset}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


if __name__ == "__main__":
    main()

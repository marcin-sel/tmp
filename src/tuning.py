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
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DROPOUT_GRID, HIDDEN_GRID, LAYERS_GRID, TRAIN
from src.data import PROJECT_ROOT, get_graph, get_lowlabel_graph
from src.training_utils import evaluate, train_model

FIGURES_DIR = PROJECT_ROOT / "figures"
DATASETS = {"processed": get_graph, "lowlabel": get_lowlabel_graph}
RESULTS_DIR = PROJECT_ROOT / "results"


def save(path, args, best, records):
    path.write_text(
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid hyperparameter search.")
    parser.add_argument("--model", default="gcn")
    parser.add_argument("--dataset", choices=list(DATASETS), default="lowlabel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_iter", type=int, default=None)
    parser.add_argument("--lr", type=float, default=TRAIN.lr)
    args = parser.parse_args()

    res_path = RESULTS_DIR / f"tuning_{args.model}_{args.dataset}.json"

    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1

    SAVE_EVERY = 10

    # 3D grid: depth x hidden size x dropout.
    best = {"val_acc": -1.0}
    records = []  # full grid, saved to JSON

    combinations = list(itertools.product(LAYERS_GRID, HIDDEN_GRID, DROPOUT_GRID))
    np.random.shuffle(combinations)

    if args.n_iter is not None:
        # random shuffle to get a more representative sample if not doing the full grid.
        combinations = combinations[: args.n_iter]

    for i, (num_layers, hidden, dropout) in enumerate(combinations):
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
        rec = {
            "hidden": hidden,
            "dropout": dropout,
            "num_layers": num_layers,
        }
        for split in ["val", "test"]:
            for metric in [
                "acc",
                "f1",
                "roc_auc",
                "average_precision",
                "precision",
                "recall",
            ]:
                rec[f"{split}_{metric}"] = metrics[f"{split}_{metric}"]
        records.append(rec)
        print(
            f"  layers={num_layers} hidden={hidden:<3} dropout={dropout}  "
            f"val_acc={metrics['val_acc']:.4f}  test_acc={metrics['test_acc']:.4f}"
        )
        if metrics["val_acc"] > best["val_acc"]:
            best = rec

        if (i + 1) % SAVE_EVERY == 0:
            save(res_path, args, best, records)
            print(f"saved intermediate results to {res_path}")

    print(
        f"\nBest by validation: layers={best['num_layers']}, hidden={best['hidden']}, "
        f"dropout={best['dropout']}"
        f"  ->  test_acc={best['test_acc']:.4f}, test_f1={best['test_f1']:.4f}"
    )

    save(res_path, args, best, records)
    print(f"saved {res_path}")

    # Sensitivity heatmap (validation accuracy) at the best depth.
    # Built from records via pivot, so it tolerates shuffled order and partial
    # grids (--n_iter): any missing hidden x dropout cell stays NaN.
    grid_df = pd.DataFrame(records)
    best_depth = grid_df[grid_df["num_layers"] == best["num_layers"]]
    pivot = best_depth.pivot_table(index="hidden", columns="dropout", values="val_acc")
    pivot = pivot.reindex(index=HIDDEN_GRID, columns=DROPOUT_GRID)

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="viridis",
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

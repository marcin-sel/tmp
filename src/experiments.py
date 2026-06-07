"""Run every model over several random seeds and report mean +/- std metrics.

This is the experimental backbone of the project: it trains the feature-only
baseline (``mlp``) and the GNNs (``gcn``, ``gat``, ``sage``), each repeated over
a few seeds, then prints a comparison table of test accuracy and macro-F1 and
saves it to ``results/``. The gap between the baseline and the GNNs is the
headline result (does the graph help?).

    poetry run python -m src.experiments
    poetry run python -m src.experiments --dataset lowlabel --class-weights
"""

from __future__ import annotations

import argparse
import json
from statistics import mean, pstdev

import torch

from src.config import DEFAULT_MODELS, SEEDS
from src.data import PROJECT_ROOT, get_graph, get_lowlabel_graph
from src.training_utils import evaluate, train_model

# Datasets: our full 70/15/15 split, or the same graph with only 60 training
# labels (low-label regime on a single, consistent dataset).
DATASETS = {"processed": get_graph, "lowlabel": get_lowlabel_graph}
RESULTS_DIR = PROJECT_ROOT / "results"


def class_weights_from(graph) -> torch.Tensor:
    """Inverse-frequency class weights computed on the training nodes."""
    y_train = graph.y[graph.train_mask]
    counts = torch.bincount(y_train, minlength=int(graph.y.max()) + 1).float()
    weights = counts.sum() / (counts * len(counts))
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models over seeds.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--dataset", choices=list(DATASETS), default="processed")
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="number of conv layers (study depth's effect)",
    )
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="use inverse-frequency class weights in the loss",
    )
    args = parser.parse_args()

    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1
    weights = class_weights_from(graph) if args.class_weights else None
    print(
        f"Dataset: {args.dataset} | train/val/test nodes: "
        f"{int(graph.train_mask.sum())}/{int(graph.val_mask.sum())}/"
        f"{int(graph.test_mask.sum())} | class_weights={args.class_weights}\n"
    )

    summary = {}
    for model_name in args.models:
        accs, f1s = [], []
        for seed in args.seeds:
            module = train_model(
                model_name,
                graph,
                num_classes,
                seed=seed,
                num_layers=args.num_layers,
                class_weights=weights,
            )
            metrics = evaluate(module, graph)
            accs.append(metrics["test_acc"])
            f1s.append(metrics["test_f1"])
            print(
                f"  {model_name:5s} seed={seed}  "
                f"acc={metrics['test_acc']:.4f}  f1={metrics['test_f1']:.4f}"
            )
        summary[model_name] = {"acc": accs, "f1": f1s}

    # Final comparison table (mean +/- std over seeds).
    print("\n" + "=" * 56)
    print(f"Results over {len(args.seeds)} seed(s) — {args.dataset}")
    print("=" * 56)
    print(f"{'model':<8}{'accuracy':<20}{'macro-F1':<20}")
    print("-" * 56)
    for model_name, r in summary.items():
        label = model_name + (" *" if model_name == "mlp" else "")
        print(
            f"{label:<8}"
            f"{mean(r['acc']):.4f} +/- {pstdev(r['acc']) if len(r['acc']) > 1 else 0.0:.4f}   "
            f"{mean(r['f1']):.4f} +/- {pstdev(r['f1']) if len(r['f1']) > 1 else 0.0:.4f}"
        )
    print("-" * 56)
    print("* mlp = feature-only baseline (ignores the graph)")

    # Persist machine-readable results for the report.
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {
        "dataset": args.dataset,
        "num_layers": args.num_layers,
        "class_weights": args.class_weights,
        "seeds": args.seeds,
        "metrics": {
            m: {
                "acc_mean": mean(r["acc"]),
                "acc_std": pstdev(r["acc"]) if len(r["acc"]) > 1 else 0.0,
                "f1_mean": mean(r["f1"]),
                "f1_std": pstdev(r["f1"]) if len(r["f1"]) > 1 else 0.0,
            }
            for m, r in summary.items()
        },
    }
    suffix = args.dataset
    if args.num_layers != 2:
        suffix += f"_L{args.num_layers}"
    if args.class_weights:
        suffix += "_weighted"
    path = RESULTS_DIR / f"results_{suffix}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()

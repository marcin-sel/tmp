"""Study how the number of conv layers affects accuracy.

Trains a model at several depths (``num_layers``), each over a few seeds, and
reports mean +/- std test accuracy plus a line plot. On a homophilous graph we
expect a sweet spot around 2 layers and a drop for deeper models (over-smoothing).

    poetry run python -m src.depth_study --model gcn --dataset lowlabel
"""

from __future__ import annotations

import argparse
import json
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import SEEDS
from src.data import PROJECT_ROOT, get_graph, get_lowlabel_graph
from src.training_utils import evaluate, train_model

FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
DATASETS = {"processed": get_graph, "lowlabel": get_lowlabel_graph}


def main() -> None:
    parser = argparse.ArgumentParser(description="Effect of network depth.")
    parser.add_argument("--model", default="gcn")
    parser.add_argument("--dataset", choices=list(DATASETS), default="lowlabel")
    parser.add_argument("--layers", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1

    means, stds, records = [], [], []
    for n_layers in args.layers:
        accs = []
        for seed in args.seeds:
            module = train_model(
                args.model, graph, num_classes, seed=seed, num_layers=n_layers
            )
            accs.append(evaluate(module, graph)["test_acc"])
        m = mean(accs)
        s = pstdev(accs) if len(accs) > 1 else 0.0
        means.append(m)
        stds.append(s)
        records.append({"num_layers": n_layers, "acc_mean": m, "acc_std": s})
        print(f"  {args.model} layers={n_layers}  acc={m:.4f} +/- {s:.4f}")

    res_path = RESULTS_DIR / f"depth_{args.model}_{args.dataset}.json"
    res_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "dataset": args.dataset,
                "seeds": args.seeds,
                "results": records,
            },
            indent=2,
        )
    )
    print(f"saved {res_path}")

    plt.figure(figsize=(6, 4.2))
    plt.errorbar(
        args.layers, means, yerr=stds, marker="o", capsize=4, color="#6366f1", lw=2
    )
    plt.xticks(args.layers)
    plt.xlabel("number of conv layers")
    plt.ylabel("test accuracy")
    plt.title(f"Effect of depth — {args.model.upper()} ({args.dataset})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = FIGURES_DIR / f"depth_{args.model}_{args.dataset}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"saved {fig_path}")


if __name__ == "__main__":
    main()

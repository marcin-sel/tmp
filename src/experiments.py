"""Run every model over several random seeds and report mean +/- std metrics.

This is the experimental backbone of the project: it trains the feature-only
baseline (``mlp``) and the GNNs (``gcn``, ``gat``, ``sage``), each repeated over
a few seeds, then prints a comparison table of test accuracy and macro-F1. The
gap between the baseline and the GNNs is the headline result (does the graph
help?).

    poetry run python -m src.experiments
    poetry run python -m src.experiments --models mlp gcn --seeds 0 1
"""

from __future__ import annotations

import argparse
from statistics import mean, pstdev

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from src.data import get_graph, get_planetoid_graph
from src.datamodule import PubMedDataModule
from src.models import MODELS
from src.trainer import NodeClassifier

# Available datasets: our 70/15/15 processed split, or the standard low-label
# Planetoid public split (60 train nodes).
DATASETS = {"processed": get_graph, "planetoid": get_planetoid_graph}


def run_once(model_name, graph, num_classes, seed, epochs, patience):
    """Train one model with one seed and return (test_acc, test_f1)."""
    L.seed_everything(seed, workers=True)

    module = NodeClassifier(
        model_name=model_name,
        model_kwargs={
            "in_channels": graph.num_node_features,
            "hidden_channels": 64,
            "out_channels": num_classes,
        },
        num_classes=num_classes,
    )

    trainer = L.Trainer(
        max_epochs=epochs,
        callbacks=[
            EarlyStopping(monitor="val/loss", mode="min", patience=patience),
            ModelCheckpoint(
                monitor="val/loss",
                mode="min",
                save_top_k=1,
                dirpath=f"checkpoints/{model_name}_seed{seed}",
                filename="best",
            ),
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    datamodule = PubMedDataModule(graph)
    trainer.fit(module, datamodule=datamodule)
    result = trainer.test(module, datamodule=datamodule, ckpt_path="best", verbose=False)
    return result[0]["test/acc"], result[0]["test/f1"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models over seeds.")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--dataset", choices=list(DATASETS), default="processed")
    args = parser.parse_args()

    graph = DATASETS[args.dataset]()
    num_classes = int(graph.y.max().item()) + 1
    print(
        f"Dataset: {args.dataset} | train/val/test nodes: "
        f"{int(graph.train_mask.sum())}/{int(graph.val_mask.sum())}/"
        f"{int(graph.test_mask.sum())}\n"
    )

    summary = {}
    for model_name in args.models:
        accs, f1s = [], []
        for seed in args.seeds:
            acc, f1 = run_once(
                model_name, graph, num_classes, seed, args.epochs, args.patience
            )
            accs.append(acc)
            f1s.append(f1)
            print(f"  {model_name:5s} seed={seed}  acc={acc:.4f}  f1={f1:.4f}")
        summary[model_name] = (accs, f1s)

    # Final comparison table (mean +/- std over seeds).
    print("\n" + "=" * 56)
    print(f"Results over {len(args.seeds)} seed(s) — PubMed node classification")
    print("=" * 56)
    print(f"{'model':<8}{'accuracy':<20}{'macro-F1':<20}")
    print("-" * 56)
    for model_name, (accs, f1s) in summary.items():
        std_a = pstdev(accs) if len(accs) > 1 else 0.0
        std_f = pstdev(f1s) if len(f1s) > 1 else 0.0
        label = model_name + (" *" if model_name == "mlp" else "")
        print(
            f"{label:<8}"
            f"{mean(accs):.4f} +/- {std_a:.4f}   "
            f"{mean(f1s):.4f} +/- {std_f:.4f}"
        )
    print("-" * 56)
    print("* mlp = feature-only baseline (ignores the graph)")


if __name__ == "__main__":
    main()

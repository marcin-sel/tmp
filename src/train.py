"""Train and evaluate a node-classification GNN on PubMed.

Wires together the data (``src.data`` / ``src.datamodule``), a model
(``src.models``) and the Lightning training loop (``src.trainer``).

Run it with:
    poetry run python -m src.train            # default: GCN
    poetry run python -m src.train --model gat
"""

from __future__ import annotations

import argparse
import shutil

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from src.config import TRAIN
from src.data import PROJECT_ROOT, get_graph
from src.datamodule import PubMedDataModule
from src.models import MODELS
from src.trainer import NodeClassifier

MODELS_DIR = PROJECT_ROOT / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GNN on PubMed.")
    parser.add_argument("--model", choices=list(MODELS), default="gcn")
    parser.add_argument("--hidden", type=int, default=TRAIN.hidden)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=TRAIN.epochs)
    parser.add_argument("--lr", type=float, default=TRAIN.lr)
    parser.add_argument("--weight-decay", type=float, default=TRAIN.weight_decay)
    parser.add_argument("--patience", type=int, default=TRAIN.patience)
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="copy the best checkpoint to models/<model>.ckpt (kept locally)",
    )
    args = parser.parse_args()

    # Load the graph once to read its shape (features / classes).
    graph = get_graph()
    num_features = graph.num_node_features
    num_classes = int(graph.y.max().item()) + 1

    datamodule = PubMedDataModule(graph)

    module = NodeClassifier(
        model_name=args.model,
        model_kwargs={
            "in_channels": num_features,
            "hidden_channels": args.hidden,
            "out_channels": num_classes,
            "num_layers": args.num_layers,
        },
        num_classes=num_classes,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    checkpoint = ModelCheckpoint(
        monitor="val/loss", mode="min", save_top_k=1, filename="best"
    )
    callbacks = [
        EarlyStopping(monitor="val/loss", mode="min", patience=args.patience),
        checkpoint,
    ]

    trainer = L.Trainer(
        max_epochs=args.epochs,
        callbacks=callbacks,
        logger=False,
        enable_model_summary=True,
        # One "batch" per epoch (the whole graph) -> log every step.
        log_every_n_steps=1,
    )

    trainer.fit(module, datamodule=datamodule)
    results = trainer.test(module, datamodule=datamodule, ckpt_path="best")

    metrics = results[0] if results else {}
    print(f"\n=== FINAL TEST ({args.model.upper()}) ===")
    print(f"accuracy : {metrics.get('test/acc', float('nan')):.4f}")
    print(f"macro F1 : {metrics.get('test/f1', float('nan')):.4f}")

    # Persist the best model so it isn't lost (kept locally; models/ is git-ignored).
    if args.save_model and checkpoint.best_model_path:
        MODELS_DIR.mkdir(exist_ok=True)
        dest = MODELS_DIR / f"{args.model}.ckpt"
        shutil.copyfile(checkpoint.best_model_path, dest)
        print(f"saved model to {dest}")


if __name__ == "__main__":
    main()

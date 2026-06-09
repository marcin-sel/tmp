"""Shared helper to train a single model and hand back the trained module.

Used by the figure/explainability scripts (and handy in notebooks) so they do
not each re-implement the training loop. Returns the fitted ``NodeClassifier``
with its best-validation weights restored, ready for evaluation/inspection.
"""

from __future__ import annotations

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import f1_score

from src.config import TRAIN
from src.datamodule import PubMedDataModule
from src.trainer import NodeClassifier


def train_model(
    model_name: str,
    graph,
    num_classes: int,
    seed: int = 0,
    hidden: int = TRAIN.hidden,
    dropout: float | None = None,
    num_layers: int | None = None,
    lr: float = TRAIN.lr,
    weight_decay: float = TRAIN.weight_decay,
    epochs: int = TRAIN.epochs,
    patience: int = TRAIN.patience,
    class_weights: "torch.Tensor | None" = None,
) -> NodeClassifier:
    """Train one model on ``graph`` and return the fitted module (eval mode).

    ``hidden``/``dropout``/``lr``/``weight_decay`` expose the main
    hyperparameters so this helper can be reused for tuning.
    """
    L.seed_everything(seed, workers=True)

    model_kwargs = {
        "in_channels": graph.num_node_features,
        "hidden_channels": hidden,
        "out_channels": num_classes,
    }
    if dropout is not None:
        model_kwargs["dropout"] = dropout
    if num_layers is not None:
        model_kwargs["num_layers"] = num_layers

    module = NodeClassifier(
        model_name=model_name,
        model_kwargs=model_kwargs,
        num_classes=num_classes,
        lr=lr,
        weight_decay=weight_decay,
        class_weights=class_weights,
    )

    checkpoint = ModelCheckpoint(
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        dirpath=f"checkpoints/{model_name}_seed{seed}",
        filename="best",
    )
    trainer = L.Trainer(
        max_epochs=epochs,
        callbacks=[
            EarlyStopping(monitor="val/loss", mode="min", patience=patience),
            checkpoint,
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    datamodule = PubMedDataModule(graph)
    trainer.fit(module, datamodule=datamodule)

    # Restore the best-validation weights, then switch to eval mode.
    # class_weights is excluded from saved hyperparameters (it is a tensor), so
    # we re-supply it here; otherwise the loss's weight buffer would be missing
    # and the state_dict would not match.
    # Load onto CPU so downstream full-graph inference (which keeps the graph on
    # CPU) does not hit a device mismatch when training ran on a GPU.
    best = NodeClassifier.load_from_checkpoint(
        checkpoint.best_model_path, class_weights=class_weights, map_location="cpu"
    )
    best.eval()
    return best


@torch.no_grad()
def evaluate(module: NodeClassifier, graph) -> dict:
    """Return accuracy and macro-F1 of ``module`` on each split of ``graph``."""
    module.eval()
    pred = module.model(graph.x, graph.edge_index).argmax(dim=1)
    out = {}
    for split in ("train", "val", "test"):
        mask = getattr(graph, f"{split}_mask")
        y_true = graph.y[mask].cpu().numpy()
        y_pred = pred[mask].cpu().numpy()
        out[f"{split}_acc"] = float((y_pred == y_true).mean())
        out[f"{split}_f1"] = float(f1_score(y_true, y_pred, average="macro"))
    return out

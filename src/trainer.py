"""PyTorch Lightning module for node classification.

This mirrors the structure of Marcin's thesis ``trainer.py`` (a
``LightningModule`` wrapping a model, with torchmetrics and an LR scheduler) but
is adapted to our task:

  * **node-level** prediction (one big graph, masks select train/val/test nodes),
  * **multiclass** metrics (3 PubMed classes) instead of binary.

For transductive node classification the same graph is fed at every step; only
the mask differs between train / val / test.
"""

from __future__ import annotations

from typing import Optional

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from src.models import MODELS


class NodeClassifier(L.LightningModule):
    """Lightning wrapper that trains a node-classification GNN.

    Parameters
    ----------
    model_name : which model to build, a key of ``src.models.MODELS``
        (``"gcn"`` or ``"gat"``). Stored as a plain string so checkpoints stay
        safely loadable.
    model_kwargs : kwargs passed to the model constructor.
    num_classes : number of target classes (3 for PubMed).
    lr, weight_decay : AdamW hyperparameters.
    class_weights : optional per-class weights for the loss (class imbalance).
    """

    def __init__(
        self,
        model_name: str = "gcn",
        model_kwargs: Optional[dict] = None,
        num_classes: int = 3,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["class_weights"])

        self.model = MODELS[model_name](**(model_kwargs or {}))
        self.lr = lr
        self.weight_decay = weight_decay
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Accuracy = overall correctness (micro); F1 = macro average over classes,
        # which is fairer when classes are imbalanced — both are required metrics.
        metrics = MetricCollection(
            {
                "acc": MulticlassAccuracy(num_classes=num_classes, average="micro"),
                "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
            }
        )
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.model(x, edge_index)

    def _step(self, batch, mask: torch.Tensor):
        """Run the model on the full graph, then keep only the masked nodes."""
        logits = self(batch.x, batch.edge_index)
        loss = self.criterion(logits[mask], batch.y[mask])
        return loss, logits[mask].detach(), batch.y[mask]

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        loss, logits, y = self._step(batch, batch.train_mask)
        self.train_metrics.update(logits, y)
        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=1)
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        loss, logits, y = self._step(batch, batch.val_mask)
        self.val_metrics.update(logits, y)
        self.log("val/loss", loss, prog_bar=True, batch_size=1)
        self.log_dict(self.val_metrics, prog_bar=True, batch_size=1)

    def test_step(self, batch, batch_idx: int) -> None:
        _, logits, y = self._step(batch, batch.test_mask)
        self.test_metrics.update(logits, y)
        self.log_dict(self.test_metrics, batch_size=1)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
        }

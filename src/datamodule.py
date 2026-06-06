"""Lightning data module for the (single) PubMed graph.

Node classification is *transductive*: there is one graph, and the train / val /
test split is encoded as boolean masks on its nodes. So every dataloader yields
the very same graph exactly once; the ``NodeClassifier`` then picks the right
mask for each stage.
"""

from __future__ import annotations

import lightning as L
from torch_geometric.loader import DataLoader

from src.data import get_graph


class PubMedDataModule(L.LightningDataModule):
    def __init__(self, graph=None):
        super().__init__()
        # Allow passing a graph in (e.g. for tests); otherwise load from disk.
        self.graph = graph if graph is not None else get_graph()

    def _loader(self) -> DataLoader:
        # batch_size=1 over a one-element list -> the whole graph as a single batch.
        return DataLoader([self.graph], batch_size=1)

    def train_dataloader(self) -> DataLoader:
        return self._loader()

    def val_dataloader(self) -> DataLoader:
        return self._loader()

    def test_dataloader(self) -> DataLoader:
        return self._loader()

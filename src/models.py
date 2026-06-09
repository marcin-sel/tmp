"""GNN model definitions for node classification (GCN, GAT, GraphSAGE) + an MLP
baseline.

All models are **depth-configurable** via ``num_layers`` (default 2, the classic
setting), so one can easily study how the number of message-passing layers
affects performance. Each model also exposes ``embeddings()`` (the penultimate
representation) for visualisation (t-SNE).

These are *node-level* models: they take the whole graph (node features ``x`` and
the edges ``edge_index``) and output one class score per node. This matches our
task on PubMed (classify every publication).

Both models follow the same simple, well-tested 2-layer recipe used in the
PR #1 notebook (TinyGCN): conv -> ReLU -> dropout -> conv -> logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


def _layer_dims(
    in_channels: int, hidden_channels: int, out_channels: int, num_layers: int
):
    """[in, hidden, ..., hidden, out] with ``num_layers`` entries in the chain."""
    return [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]


class _StackedConv(nn.Module):
    """Shared skeleton: a stack of ``num_layers`` graph-conv layers.

    Subclasses only provide ``_make_conv`` (how to build one layer) and the
    activation. Between layers: activation + dropout; the final layer outputs raw
    class logits. With ``num_layers=1`` it is a single conv straight to the
    classes.
    """

    activation = staticmethod(F.relu)

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        dims = _layer_dims(in_channels, hidden_channels, out_channels, num_layers)
        for a, b in zip(dims[:-1], dims[1:]):
            self.convs.append(self._make_conv(a, b))

    def _make_conv(self, in_dim: int, out_dim: int):  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Penultimate node representation (input to the final layer) — for t-SNE."""
        for conv in self.convs[:-1]:
            x = self.activation(conv(x, edge_index))
        return x


class GCN(_StackedConv):
    """Graph Convolutional Network (Kipf & Welling, 2017)."""

    def _make_conv(self, in_dim, out_dim):
        return GCNConv(in_dim, out_dim)


class GraphSAGE(_StackedConv):
    """GraphSAGE with the mean aggregator (Hamilton et al., 2017)."""

    def _make_conv(self, in_dim, out_dim):
        return SAGEConv(in_dim, out_dim)


class GAT(nn.Module):
    """Graph Attention Network (Veličković et al., 2018), depth-configurable.

    The first ``num_layers - 1`` layers use ``heads`` attention heads whose
    outputs are concatenated; the final layer averages a single head down to the
    class logits.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 8,
        dropout: float = 0.6,
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(
                GATConv(
                    in_channels, out_channels, heads=1, concat=False, dropout=dropout
                )
            )
        else:
            self.convs.append(
                GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
            )
            for _ in range(num_layers - 2):
                self.convs.append(
                    GATConv(
                        hidden_channels * heads,
                        hidden_channels,
                        heads=heads,
                        dropout=dropout,
                    )
                )
            self.convs.append(
                GATConv(
                    hidden_channels * heads,
                    out_channels,
                    heads=1,
                    concat=False,
                    dropout=dropout,
                )
            )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Penultimate node representation — for t-SNE."""
        for conv in self.convs[:-1]:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.elu(conv(x, edge_index))
        return x


class MLP(nn.Module):
    """Feature-only baseline: an MLP that **ignores the graph** (no message passing).

    Comparing it against the GNNs shows how much the citation structure adds.
    ``edge_index`` is accepted but unused, so it drops into the same pipeline.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.lins = nn.ModuleList()
        dims = _layer_dims(in_channels, hidden_channels, out_channels, num_layers)
        for a, b in zip(dims[:-1], dims[1:]):
            self.lins.append(nn.Linear(a, b))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None) -> torch.Tensor:
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.lins) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(
        self, x: torch.Tensor, edge_index: torch.Tensor = None
    ) -> torch.Tensor:
        """Penultimate node representation — for t-SNE."""
        for lin in self.lins[:-1]:
            x = F.relu(lin(x))
        return x


# Convenient name -> class mapping, handy for config-driven training.
# "mlp" is the (graph-free) baseline; the rest are GNNs.
MODELS = {"mlp": MLP, "gcn": GCN, "gat": GAT, "sage": GraphSAGE}

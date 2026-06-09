"""GNN model definitions for node classification (GCN, GAT, GraphSAGE) + an MLP
baseline.

All models are **depth-configurable** via ``num_layers`` (default 2, the classic
setting), so one can easily study how the number of message-passing layers
affects performance. Each model also exposes ``embeddings()`` (the final hidden
representation feeding the head) for visualisation (t-SNE).

These are *node-level* models: they take the whole graph (node features ``x`` and
the edges ``edge_index``) and output one class score per node. This matches our
task on PubMed (classify every publication).

Every model is a stack of ``num_layers`` representation layers (graph conv or
linear) that all map into ``hidden_channels``, followed by a dedicated linear
**classification head** ``hidden -> out`` that produces the logits. Keeping the
head separate means ``hidden_channels`` is always used (even with
``num_layers=1``) and the message-passing depth is decoupled from the readout.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


def _conv_dims(in_channels: int, hidden_channels: int, num_layers: int):
    """[in, hidden, ..., hidden] — ``num_layers`` layers feeding the head."""
    return [in_channels] + [hidden_channels] * num_layers


class _StackedConv(nn.Module):
    """Shared skeleton: ``num_layers`` graph-conv layers + a linear head.

    Subclasses only provide ``_make_conv`` (how to build one layer) and the
    activation. Each conv maps into ``hidden_channels`` and is followed by
    activation + dropout; a dedicated ``nn.Linear`` head then maps the final
    hidden representation to the class logits. With ``num_layers=1`` it is a
    single conv ``in -> hidden`` followed by the head.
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
        dims = _conv_dims(in_channels, hidden_channels, num_layers)
        for a, b in zip(dims[:-1], dims[1:]):
            self.convs.append(self._make_conv(a, b))
        self.head = nn.Linear(hidden_channels, out_channels)

    def _make_conv(self, in_dim: int, out_dim: int):  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Final hidden representation (input to the head) — for t-SNE."""
        for conv in self.convs:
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

    Every layer uses ``heads`` attention heads whose outputs are concatenated
    (hidden width ``hidden_channels * heads``); a dedicated linear head then maps
    the final hidden representation to the class logits.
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
        self.convs.append(
            GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        )
        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(
                    hidden_channels * heads,
                    hidden_channels,
                    heads=heads,
                    dropout=dropout,
                )
            )
        self.head = nn.Linear(hidden_channels * heads, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Final hidden representation (input to the head) — for t-SNE."""
        for conv in self.convs:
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
        dims = _conv_dims(in_channels, hidden_channels, num_layers)
        for a, b in zip(dims[:-1], dims[1:]):
            self.lins.append(nn.Linear(a, b))
        self.head = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None) -> torch.Tensor:
        for lin in self.lins:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x)  # raw logits, shape [num_nodes, out_channels]

    def embeddings(
        self, x: torch.Tensor, edge_index: torch.Tensor = None
    ) -> torch.Tensor:
        """Final hidden representation (input to the head) — for t-SNE."""
        for lin in self.lins:
            x = F.relu(lin(x))
        return x


# Convenient name -> class mapping, handy for config-driven training.
# "mlp" is the (graph-free) baseline; the rest are GNNs.
MODELS = {"mlp": MLP, "gcn": GCN, "gat": GAT, "sage": GraphSAGE}

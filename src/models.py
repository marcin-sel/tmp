"""GNN model definitions for node classification (GCN, GAT).

These are *node-level* models: they take the whole graph (node features ``x`` and
the edges ``edge_index``) and output one class score per node. This matches our
task on PubMed (classify every publication), and differs from the graph-level
models in Marcin's thesis.

Both models follow the same simple, well-tested 2-layer recipe used in the
PR #1 notebook (TinyGCN): conv -> ReLU -> dropout -> conv -> logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class GCN(nn.Module):
    """A 2-layer Graph Convolutional Network for node classification.

    Parameters
    ----------
    in_channels : number of input features per node (500 for PubMed).
    hidden_channels : size of the hidden representation.
    out_channels : number of classes (3 for PubMed).
    dropout : dropout probability applied between the two layers.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Hidden node representation (output of the first layer) — for t-SNE."""
        return F.relu(self.conv1(x, edge_index))


class GAT(nn.Module):
    """A 2-layer Graph Attention Network for node classification.

    The first layer uses ``heads`` parallel attention heads whose outputs are
    concatenated; the second layer averages a single head down to the class
    logits.

    Parameters
    ----------
    in_channels : number of input features per node.
    hidden_channels : hidden size *per attention head*.
    out_channels : number of classes.
    heads : number of attention heads in the first layer.
    dropout : dropout applied to features and inside the attention.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        heads: int = 8,
        dropout: float = 0.6,
    ):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(
            hidden_channels * heads,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Hidden node representation (output of the first layer) — for t-SNE."""
        return F.elu(self.conv1(x, edge_index))


class GraphSAGE(nn.Module):
    """A 2-layer GraphSAGE network for node classification.

    GraphSAGE aggregates each node's neighbourhood (here with the default mean
    aggregator) and combines it with the node's own representation. It is a
    useful third point of comparison next to GCN and GAT.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Hidden node representation (output of the first layer) — for t-SNE."""
        return F.relu(self.conv1(x, edge_index))


class MLP(nn.Module):
    """Feature-only baseline: a plain 2-layer MLP that **ignores the graph**.

    It classifies each node from its features alone (no message passing), so
    comparing it against the GNNs shows how much the citation structure actually
    contributes. ``edge_index`` is accepted but unused, so this model is a
    drop-in for the same training pipeline.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None) -> torch.Tensor:
        x = self.lin1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        return x  # raw logits, shape [num_nodes, out_channels]

    def embeddings(
        self, x: torch.Tensor, edge_index: torch.Tensor = None
    ) -> torch.Tensor:
        """Hidden node representation (output of the first layer) — for t-SNE."""
        return F.relu(self.lin1(x))


# Convenient name -> class mapping, handy for config-driven training.
# "mlp" is the (graph-free) baseline; the rest are GNNs.
MODELS = {"mlp": MLP, "gcn": GCN, "gat": GAT, "sage": GraphSAGE}

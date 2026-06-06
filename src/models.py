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
from torch_geometric.nn import GATConv, GCNConv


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
            hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x  # raw logits, shape [num_nodes, out_channels]


# Convenient name -> class mapping, handy for config-driven training.
MODELS = {"gcn": GCN, "gat": GAT}

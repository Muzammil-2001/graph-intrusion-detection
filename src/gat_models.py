"""
Graph Attention Network (GAT) models
====================================

This module defines a graph attention network classifier suitable
for node‑level classification tasks.  The implementation uses the
`GATConv` layers from `torch_geometric.nn` and applies multi‑head
attention in the first layer followed by a second projection layer.
The classifier can be imported elsewhere or used by the training
script provided in `train_gat.py`.
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv

class GATClassifier(nn.Module):
    """Graph Attention Network for node classification.

    The model consists of two GAT convolution layers.  The first
    layer applies multi‑head attention to capture different aspects of
    the neighbourhood; the second layer aggregates these heads and
    produces class logits directly.  An ELU activation function
    follows the first layer, as recommended by the original GAT
    paper.

    Parameters
    ----------
    in_channels : int
        Dimensionality of the input node features.
    hidden_channels : int
        Number of hidden units per attention head in the first layer.
    num_classes : int
        Number of output classes.
    heads : tuple of int, optional
        Two integers specifying the number of attention heads in the
        first and second layers respectively.  By default (8, 1).
    dropout : float, optional
        Dropout probability applied to both attention coefficients and
        feature vectors.  Default is 0.6, as in the original GAT paper.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        heads: tuple[int, int] = (8, 1),
        dropout: float = 0.6,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(
            in_channels,
            hidden_channels,
            heads=heads[0],
            dropout=dropout,
            concat=True,
        )
        # The output dimension of the first layer is hidden_channels * heads[0]
        self.gat2 = GATConv(
            hidden_channels * heads[0],
            num_classes,
            heads=heads[1],
            dropout=dropout,
            concat=False,
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index)
        x = nn.functional.elu(x)
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        return x
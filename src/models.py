"""
Model definitions for graph-based intrusion detection
====================================================

This module defines neural network architectures used for graph
classification tasks.  In particular it provides a lightweight
GraphSAGE classifier suitable for node-level binary classification.
The model uses the `torch_geometric` library for graph convolutions.

The `GraphSAGEClassifier` class can be imported and used in other
modules, such as the `train_gnn` script, to construct a graph
neural network that operates on the PyTorch Geometric `Data`
structure.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGEClassifier(nn.Module):
    """A simple GraphSAGE-based node classifier.

    The model stacks two or more GraphSAGE convolution layers followed
    by a linear classifier.  Each convolution is followed by a ReLU
    activation.  The final output has shape ``(num_nodes, num_classes)``.

    Parameters
    ----------
    input_dim : int
        Dimensionality of node input features.
    hidden_dim : int
        Number of hidden units in the GraphSAGE layers.
    num_classes : int
        Number of target classes (e.g. 2 for binary classification).
    num_layers : int, optional
        Total number of GraphSAGE layers to stack.  Must be at least
        two.  Default is 2.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")
        self.convs = nn.ModuleList()
        self.dropout = dropout
        # First layer from input_dim to hidden_dim
        self.convs.append(SAGEConv(input_dim, hidden_dim))
        # Intermediate layers with hidden_dim
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        # Final GraphSAGE layer retains hidden_dim features
        self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        # Linear classifier
        self.lin = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute logits for each node.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix with shape ``(num_nodes, input_dim)``.
        edge_index : torch.Tensor
            Tensor containing source and destination node indices of the
            graph edges with shape ``(2, num_edges)``.

        Returns
        -------
        torch.Tensor
            Logits for each node with shape ``(num_nodes, num_classes)``.
        """
        for idx, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = torch.relu(x)
            if idx != len(self.convs) - 1 and self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin(x)

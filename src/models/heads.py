"""Prediction heads for the joint coordinate and categorical EGNN.

The EGNN backbone produces representations of a molecule. The prediction heads turn those
representations into three outputs: (1) a 3D velocity for every atom, (2) a categorical prediction for every atom, and 
(3) a categorical prediction for every atom pair. Each head is designed to respect the mathematical structure of molecular data

The coordinate head preserves the EGNN's equivariant vector output and
projects it onto the centered, padded molecular-coordinate space.  Categorical
heads operate only on invariant scalar features.  Bond predictions are built
from symmetric pair features and are masked on the diagonal and padding.
"""

from __future__ import annotations

import torch
from torch import nn


# Take the EGNN's vector output and make it a valid, centered molecular velocity.
class CoordinateVelocityHead(nn.Module):
    """Mask and center a directly predicted coordinate velocity.

    ``velocity`` is the sum of the EGNN's scalar-times-relative-vector
    updates, rather than a denoised coordinate prediction.  Centering removes
    translation drift while preserving rotation equivariance.
    
    Why center the velocity? Remove the translational component
    """

    def forward(self, velocity: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        # check
        if velocity.ndim != 3 or velocity.shape[-1] != 3:
            raise ValueError("velocity must have shape [B,N,3]")
        if atom_mask.shape != velocity.shape[:2] or atom_mask.dtype != torch.bool:
            raise ValueError("atom_mask must be bool with shape [B,N]")
        
        # Expand mask to broadcast using unsqueeze => from [B,N] to [B,N,1]
        mask = atom_mask.unsqueeze(-1).to(velocity.dtype)
        # Mask application to all the 3 dimensions of the velocity (so padded slots become 0)
        velocity = velocity * mask
        
        # Sum the boolean mask over atoms and clamp it to 1 if there are no atoms (useless...)
        count = atom_mask.sum(dim=1, keepdim=True).clamp_min(1).to(velocity.dtype)
        
        # Compute the mean velocity (sum velocities across the atom dim and divide by number of atoms or 1 due to clamping)
        mean = velocity.sum(dim=1, keepdim=True) / count.unsqueeze(-1)
        
        # Subtract mean from real atoms and mask
        return (velocity - mean * mask) * mask


# Predict a clean categorical class for each atom using the atom's invariant hidden representation
class CategoricalPredictionHead(nn.Module):
    """Predict clean categorical class logits from invariant node states."""

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.0):
        super().__init__()
        if hidden_dim < 1 or num_classes < 1:
            raise ValueError("hidden_dim and num_classes must be positive")
        
        # from node_states [B, N, hidden_dim] to a linear layer, to a SiLU
        layers: list[nn.Module] = [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        
        # dropout
        if dropout:
            layers.append(nn.Dropout(dropout))
        
        # Final layer from activations to num_classes = 5 logits
        layers.append(nn.Linear(hidden_dim, num_classes))
        
        self.projection = nn.Sequential(*layers)
        

    def forward(self, node_states: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        if node_states.ndim != 3:
            raise ValueError("node_states must have shape [B,N,H]")
        if atom_mask.shape != node_states.shape[:2] or atom_mask.dtype != torch.bool:
            raise ValueError("atom_mask must be bool with shape [B,N]")
        
        # logits computation with masking
        return self.projection(node_states) * atom_mask.unsqueeze(-1).to(node_states.dtype)


# Predict a categorical bond label for every valid pair of atoms.
class BondPredictionHead(nn.Module):
    """Predict symmetric undirected bond logits for valid off-diagonal pairs."""

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.0):
        super().__init__()
        if hidden_dim < 1 or num_classes < 1:
            raise ValueError("hidden_dim and num_classes must be positive")
        
        # from edge_states [B, N, N, hidden_dim] to a linear layer, to a SiLU
        layers: list[nn.Module] = [nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU()]
        
        if dropout:
            layers.append(nn.Dropout(dropout))
            
        layers.append(nn.Linear(hidden_dim, num_classes))
        
        self.projection = nn.Sequential(*layers)


    def forward(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        
        if node_states.ndim != 3:
            raise ValueError("node_states must have shape [B,N,H]")
        batch, nodes, hidden = node_states.shape
        if edge_states.shape != (batch, nodes, nodes, hidden):
            raise ValueError("edge_states must have shape [B,N,N,H]")
        if pair_mask.shape != (batch, nodes, nodes) or pair_mask.dtype != torch.bool:
            raise ValueError("pair_mask must be bool with shape [B,N,N]")
        
        h_i = node_states[:, :, None, :].expand(-1, -1, nodes, -1)
        h_j = node_states[:, None, :, :].expand(-1, nodes, -1, -1)
        
        # Pair feature construction. Each term has width H, so cat produces 3H features per pair.
        # h_i + h_j captures shared information
        # (h_i - h_j).abs() captures how different the two atoms' representations are, without depending on which atom is listed first
        # edge_states adds pair-specific context learned by the EGNN
        symmetric_features = torch.cat((h_i + h_j, 
                                        (h_i - h_j).abs(), 
                                        edge_states), dim=-1)
        
        # MLP applied independently to each pair's 3H-dimensional feature vector
        logits = self.projection(symmetric_features)
        
        # Keep the invariant explicit even if a future pair projection changes.
        # Average each prediction with its reverse guarantees logits[i,j] = logits[j,i] 
        logits = 0.5 * (logits + logits.transpose(1, 2))
        
        return logits * pair_mask.unsqueeze(-1).to(logits.dtype)

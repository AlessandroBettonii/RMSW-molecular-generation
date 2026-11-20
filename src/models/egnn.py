"""Vanilla EGNN adapted from SemlaFlow for joint QM9 flow matching.

This is a dense ``O(B N^2)`` model over all valid atom pairs.  Its coordinate
head predicts a velocity directly; it does not predict denoised coordinates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .heads import BondPredictionHead, CategoricalPredictionHead, CoordinateVelocityHead


# --------------------------------------------
# Data Classes
# --------------------------------------------

# EGNN conifguration class: currently supports only sinusoidal time embeddings
@dataclass(frozen=True)
class EGNNConfig:
    """Serializable architecture settings for the QM9 Vanilla EGNN."""

    num_layers: int = 4
    hidden_dim: int = 128
    time_embedding_dim: int = 64 # sinusoidal time encoding
    count_embedding_enabled: bool = True
    count_embedding_dim: int = 32
    max_atoms: int = 29
    
    # input
    atom_feature_dim: int = 5
    charge_feature_dim: int = 3
    bond_feature_dim: int = 5
    # output
    atom_classes: int = 5
    charge_classes: int = 3
    bond_classes: int = 5
    
    dropout: float = 0.0 # dropout probability
    residual: bool = True # residual connections
    edge_state_updates: bool = True
    coordinate_epsilon: float = 1e-8 # numerical stability constant
    
    time_embedding: str = "sinusoidal"
    normalization: str = "pre_layer_norm"
    neighbor_aggregation: str = "mean"

    # Check function for current configuration
    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.hidden_dim < 1 or self.time_embedding_dim < 1:
            raise ValueError("hidden_dim and time_embedding_dim must be positive")
        if self.count_embedding_enabled and self.count_embedding_dim < 1:
            raise ValueError("count_embedding_dim must be positive when count conditioning is enabled")
        if self.max_atoms < 1:
            raise ValueError("max_atoms must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.coordinate_epsilon <= 0:
            raise ValueError("coordinate_epsilon must be positive")
        if self.time_embedding != "sinusoidal":
            raise ValueError("time_embedding currently supports only 'sinusoidal'")
        if self.normalization != "pre_layer_norm":
            raise ValueError("normalization currently supports only 'pre_layer_norm'")
        if self.neighbor_aggregation != "mean":
            raise ValueError("neighbor_aggregation currently supports only 'mean'")
        for name in ("atom_feature_dim", "bond_feature_dim", "atom_classes", "charge_classes", "bond_classes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.charge_feature_dim < 0:
            raise ValueError("charge_feature_dim must be non-negative")

    # checkpoint dictionary
    def to_dict(self) -> dict[str, Any]:
        """Return a checkpoint/manifest-friendly representation."""
        return asdict(self)


# Container class for the inputs of the noisy molecules
@dataclass
class ModelState:
    """Noisy molecular state consumed by :class:`VanillaEgnnGenerator`."""

    coords: torch.Tensor
    atom_features: torch.Tensor
    charge_features: torch.Tensor | None
    bond_features: torch.Tensor
    atom_mask: torch.Tensor
    atom_counts: torch.Tensor
    pair_mask: torch.Tensor | None = None


# Container class of the 4 outputs of the model into a single structured object
@dataclass
class ModelPrediction:
    """Predictions for coordinate flow and clean categorical classes."""

    # Continuous: Flow Matching velocity-like prediction (not a direct prediction of clean coordinates)
    coord_velocity: torch.Tensor
    
    # Categorical: ogits that can be transformed into probabilities 
    atom_logits: torch.Tensor
    charge_logits: torch.Tensor
    bond_logits: torch.Tensor

    # compatibility alias
    @property
    def coord(self) -> torch.Tensor:
        """Compatibility alias for the common interface's coordinate field."""
        return self.coord_velocity


# --------------------------------------------
# Internal functions
# --------------------------------------------

# Message computation, node updates and edge updates reusable class
def _mlp(input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0) -> nn.Sequential:
    """Two-layer SiLU MLP, with dropout only on scalar hidden activations."""
    modules: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
    if dropout:
        modules.append(nn.Dropout(dropout))
    modules.extend((nn.Linear(hidden_dim, output_dim), nn.SiLU() if output_dim == hidden_dim else nn.Identity()))
    return nn.Sequential(*modules)


# Creates a set of exponentially spaced frequencies, multiplies each frequency by t, and concatenates sine and cosine values
class _SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, output_dim: int, hidden_dim: int):
        super().__init__()
        self.output_dim = output_dim
        # Projection mlp that maps the 64 time_embedding_dim into 128 hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(output_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )

    # One time t for molecule => [B]
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        # separate sine components from cosine components
        half = self.output_dim // 2
        
        # generate half frequencies
        if half:
            frequencies = torch.exp(
                # generate consecutive numbers and 
                torch.arange(half, device=time.device, dtype=time.dtype)
                * (-math.log(10000.0) / max(half - 1, 1))
            )
            # Calculate the angles by broadcastin time and frequencies
            angles = time[:, None] * frequencies[None, :]
            # Apply sine and cosine to the angles and concatenate using the last dimension.
            embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        # The resulting embedding for a molecule is 32 sin frequencies and 32 cosine frequencies
        
        # what if output_dim is 1? the embedding is just the time
        else:
            embedding = time[:, None]
            
        # what if half is odd? F.pad adds 1 zero to the last position
        if embedding.shape[-1] < self.output_dim:
            # in embedding add 0 elements on the left and add 1 element on the right
            embedding = F.pad(embedding, (0, self.output_dim - embedding.shape[-1]))
            
        # pass the embedding to the mlp, to obtain [B, hidden_dim]
        return self.projection(embedding)


# --------------------------------------------
# Architecture
# --------------------------------------------

# The core message-passing block
class VanillaEgnnLayer(nn.Module):
    """Masked equivariant node, edge, and coordinate update block.
    Update a molecule's atom representations, bond representations, and 3D coordinates 
    by exchanging information between every pair of atoms.
    
    Message Passing: We take a molecule, let its atoms communicate with each other, and use that information to improve 
    our understanding of both its chemical structure and its geometry.
    """

    # Configuration, implementing pairwise message passing and geometric coordinate updates
    def __init__(self, hidden_dim: int, dropout: float = 0.0, coordinate_epsilon: float = 1e-8,
                 residual: bool = True, edge_state_updates: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.coordinate_epsilon = coordinate_epsilon
        self.residual = residual
        self.edge_state_updates = edge_state_updates
        
        pair_dim = 3 * hidden_dim + 1 # 385 -> 128 for atom i, 128 for atom j, 128 for their edge state, and 1 for squared distance
        
        # message mlp
        self.message_mlp = _mlp(pair_dim, hidden_dim, hidden_dim, dropout)
        # attention module that generates a sigmoid-based scalar gating between 0 and 1 for the message
        # (not conventional softmax attention)
        self.attention = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        
        # 3 state updates simultaneously: Node and edge states are layer-normalized
        # Node State [N, 128]: learned atom representation
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.node_update = _mlp(2 * hidden_dim, hidden_dim, hidden_dim, dropout)
        # Edge State [N N, 128]: learned pairwise representation
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.edge_update = _mlp(2 * hidden_dim, hidden_dim, hidden_dim, dropout)
        # Coordinates [N, 3]: current 3D atom positions
        self.coordinate_update = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim), nn.SiLU(),
            *([nn.Dropout(dropout)] if dropout else []),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, coords: torch.Tensor, node_state: torch.Tensor, edge_state: torch.Tensor,
        time_embedding: torch.Tensor, atom_mask: torch.Tensor, pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, nodes, _ = node_state.shape
        mask_nodes = atom_mask.unsqueeze(-1).to(node_state.dtype)
        mask_pairs = pair_mask.unsqueeze(-1).to(node_state.dtype)
        
        # Layer normalization of node and edge states
        h = self.node_norm(node_state)
        e = self.edge_norm(edge_state)
        
        # Time conditioning of the nodes
        # broadcast operations
        h = h + time_embedding[:, None, :]
        # construct representations for every ordered atom pair (i,j)
        h_i = h[:, :, None, :].expand(batch, nodes, nodes, -1)
        h_j = h[:, None, :, :].expand(batch, nodes, nodes, -1)
        delta = coords[:, :, None, :] - coords[:, None, :, :]
        distance_sq = delta.square().sum(dim=-1, keepdim=True)
        pair_input = torch.cat((h_i, h_j, e, distance_sq), dim=-1)

        # Message computation and scalar gating
        messages = self.message_mlp(pair_input)
        messages = messages * self.attention(messages)
        messages = messages * mask_pairs
        
        # For each atom i, messages from valid neighbors are averaged.
        # Computes the valid degree, clamps it to at least one to avoid division by zero, sums messages over the
        #  neighbor dimension, and divides by the degree. The result has shape [B,N,128].
        degree = pair_mask.sum(dim=2, keepdim=True).clamp_min(1).to(messages.dtype)
        aggregate = messages.sum(dim=2) / degree
        # The node mask is applied so padded atoms remain zero.
        aggregate = aggregate * mask_nodes
        
        # 1) The node-update MLP receives the concatenation of the normalized previous node state and the aggregated message:
        node_delta = self.node_update(torch.cat((self.node_norm(node_state), aggregate), dim=-1))
        # Residual connection
        next_nodes = node_state + node_delta if self.residual else node_delta
        # Node mask application
        next_nodes = next_nodes * mask_nodes

        # 2) The edge-update MLP combines the previous normalized edge state and the pair message:
        edge_delta = self.edge_update(torch.cat((e, messages), dim=-1))
        # Residual connection
        next_edges = edge_state + edge_delta if self.residual else edge_delta
        if self.edge_state_updates:
            # Edges are undirected state variables; retain one symmetric latent state.
            next_edges = 0.5 * (next_edges + next_edges.transpose(1, 2))
            next_edges = next_edges * mask_pairs
        else:
            next_edges = edge_state * mask_pairs

        # 3) The coordinate-update MLP uses the same pair input but outputs one scalar per pair:
        scalar = self.coordinate_update(pair_input)
        normalized_delta = delta / torch.sqrt(distance_sq + self.coordinate_epsilon)
        coordinate_delta = (scalar * normalized_delta) * mask_pairs
        coordinate_delta = coordinate_delta.sum(dim=2) / degree
        coordinate_delta = coordinate_delta * mask_nodes
        next_coords = (coords + coordinate_delta) * mask_nodes
        
        # Remove any numerical center drift before the next equivariant block.
        # Calculates the mean coordinate of the real atoms and subtracts it from every real atom
        count = atom_mask.sum(dim=1, keepdim=True).clamp_min(1).to(coords.dtype)
        center = (next_coords.sum(dim=1, keepdim=True) / count[:, :, None])
        next_coords = (next_coords - center * mask_nodes) * mask_nodes
        
        return next_coords, next_nodes, next_edges


# Creates a ModuleList containing config.num_layers independent VanillaEgnnLayer modules
class VanillaEgnnDynamics(nn.Module):
    """Stacked dense EGNN blocks, returning summed equivariant updates."""

    def __init__(self, config: EGNNConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            VanillaEgnnLayer(
                config.hidden_dim, config.dropout, config.coordinate_epsilon,
                config.residual, config.edge_state_updates,
            )
            for _ in range(config.num_layers)
        )

    def forward(self, coords: torch.Tensor, node_state: torch.Tensor, edge_state: torch.Tensor,
                time_embedding: torch.Tensor, atom_mask: torch.Tensor,
                pair_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # initial coordinates 
        initial = coords
        # forward pass for each layer, retrieving coordinates, node_state and edge_state
        for layer in self.layers:
            coords, node_state, edge_state = layer(
                coords, node_state, edge_state, time_embedding, atom_mask, pair_mask
            )
        
        # Mean velocity from masked and centered coordinates
        velocity = coords - initial
        mask = atom_mask.unsqueeze(-1).to(velocity.dtype)
        velocity = velocity * mask
        count = atom_mask.sum(dim=1, keepdim=True).clamp_min(1).to(velocity.dtype)
        velocity = (velocity - velocity.sum(dim=1, keepdim=True) / count[:, :, None] * mask) * mask
        
        return velocity, node_state, edge_state


class VanillaEgnnGenerator(nn.Module):
    """Joint coordinate, atom, charge, and undirected bond predictor.

    Call ``predict(state, time)`` or ``forward(state, time)``.  State features
    must be noisy simplex inputs; clean categorical labels are not accepted.
    """

    def __init__(self, config: EGNNConfig | None = None):
        super().__init__()
        self.config = config or EGNNConfig()
        c = self.config
        h = c.hidden_dim
        
        # Input projections of atom, charge and bond information into a shared hidden space
        self.atom_input = nn.Linear(c.atom_feature_dim, h)
        self.charge_input = nn.Linear(c.charge_feature_dim, h) if c.charge_feature_dim else None
        self.edge_input = nn.Sequential(nn.Linear(c.bond_feature_dim, h), nn.SiLU(), nn.Linear(h, h))
        
        # Time embedding init
        self.time_embedding = _SinusoidalTimeEmbedding(c.time_embedding_dim, h)
        
        # If enabled, an embedding lookup maps the atom count to a learned 32-dimensional vectorm then a linear projection maps it into 128 dimensions
        self.count_embedding = nn.Embedding(c.max_atoms + 1, c.count_embedding_dim) if c.count_embedding_enabled else None
        self.count_projection = nn.Linear(c.count_embedding_dim, h) if c.count_embedding_enabled else None
        
        # Generate the layers
        self.dynamics = VanillaEgnnDynamics(c)
        
        # Four prediction heads
        self.coord_head = CoordinateVelocityHead()
        self.atom_head = CategoricalPredictionHead(h, c.atom_classes, c.dropout)
        self.charge_head = CategoricalPredictionHead(h, c.charge_classes, c.dropout)
        self.bond_head = BondPredictionHead(h, c.bond_classes, c.dropout)


    @staticmethod
    def _get(state: ModelState | Mapping[str, torch.Tensor | None], key: str):
        return getattr(state, key) if not isinstance(state, Mapping) else state.get(key)


    def forward(self, state: ModelState | Mapping[str, torch.Tensor | None],
                time: torch.Tensor | None = None, *, atom_mask: torch.Tensor | None = None,
                pair_mask: torch.Tensor | None = None, atom_counts: torch.Tensor | None = None) -> ModelPrediction:
        return self.predict(state, time, atom_mask=atom_mask, pair_mask=pair_mask, atom_counts=atom_counts)
    

    def predict(self, state: ModelState | Mapping[str, torch.Tensor | None],
                time: torch.Tensor | None = None, *, atom_mask: torch.Tensor | None = None,
                pair_mask: torch.Tensor | None = None, atom_counts: torch.Tensor | None = None) -> ModelPrediction:
        # Check
        coords = self._get(state, "coords")
        atom_features = self._get(state, "atom_features")
        charge_features = self._get(state, "charge_features")
        bond_features = self._get(state, "bond_features")
        atom_mask = atom_mask if atom_mask is not None else self._get(state, "atom_mask")
        pair_mask = pair_mask if pair_mask is not None else self._get(state, "pair_mask")
        atom_counts = atom_counts if atom_counts is not None else self._get(state, "atom_counts")
        time = time if time is not None else self._get(state, "time")
        if any(value is None for value in (coords, atom_features, bond_features, atom_mask, atom_counts, time)):
            raise ValueError("state must provide coords, atom_features, bond_features, atom_mask, atom_counts, and time")
        assert isinstance(coords, torch.Tensor)
        assert isinstance(atom_features, torch.Tensor)
        assert isinstance(bond_features, torch.Tensor)
        assert isinstance(atom_mask, torch.Tensor)
        assert isinstance(atom_counts, torch.Tensor)
        assert isinstance(time, torch.Tensor)
        if coords.ndim != 3 or coords.shape[-1] != 3:
            raise ValueError("coords must have shape [B,N,3]")
        batch, nodes, _ = coords.shape
        if atom_mask.shape != (batch, nodes) or atom_mask.dtype != torch.bool:
            raise ValueError("atom_mask must be bool with shape [B,N]")
        if atom_counts.shape != (batch,):
            raise ValueError("atom_counts must have shape [B]")
        actual_counts = atom_mask.sum(dim=1, dtype=atom_counts.dtype)
        if not torch.equal(actual_counts, atom_counts):
            raise ValueError("atom_counts must equal atom_mask.sum(dim=1)")
        if bool((atom_counts < 1).any()):
            raise ValueError("atom_counts must be positive")
        if self.config.count_embedding_enabled and bool((atom_counts > self.config.max_atoms).any()):
            raise ValueError(f"atom count exceeds configured max_atoms={self.config.max_atoms}")
        if time.shape != (batch,) or bool(((time < 0) | (time > 1)).any()):
            raise ValueError("time must have shape [B] with values in [0,1]")
        if atom_features.shape != (batch, nodes, self.config.atom_feature_dim):
            raise ValueError(f"atom_features must have shape [B,N,{self.config.atom_feature_dim}]")
        if bond_features.shape != (batch, nodes, nodes, self.config.bond_feature_dim):
            raise ValueError(f"bond_features must have shape [B,N,N,{self.config.bond_feature_dim}]")
        if charge_features is not None and self.config.charge_feature_dim == 0:
            raise ValueError("charge features provided but charge inputs are disabled")
        if charge_features is not None and charge_features.shape != (batch, nodes, self.config.charge_feature_dim):
            raise ValueError(f"charge_features must have shape [B,N,{self.config.charge_feature_dim}]")
        if pair_mask is None:
            pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
            pair_mask = pair_mask & ~torch.eye(nodes, dtype=torch.bool, device=coords.device)[None, :, :]
        if pair_mask.shape != (batch, nodes, nodes) or pair_mask.dtype != torch.bool:
            raise ValueError("pair_mask must be bool with shape [B,N,N]")
        expected_pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
        expected_pair_mask = expected_pair_mask & ~torch.eye(nodes, dtype=torch.bool, device=coords.device)[None, :, :]
        if not torch.equal(pair_mask, expected_pair_mask):
            raise ValueError("pair_mask must mark exactly the distinct pairs of real atoms")
        if not torch.allclose(bond_features, bond_features.transpose(1, 2)):
            raise ValueError("bond_features must be symmetric across atom pairs")

        node_mask = atom_mask.unsqueeze(-1).to(coords.dtype)
        nodes_state = self.atom_input(atom_features)
        if charge_features is not None:
            if self.charge_input is None:
                raise ValueError("charge features provided but charge inputs are disabled")
            nodes_state = nodes_state + self.charge_input(charge_features)
        if self.count_embedding is not None and self.count_projection is not None:
            counts = self.count_projection(self.count_embedding(atom_counts.long()))
            nodes_state = nodes_state + counts[:, None, :]
        time_embedding = self.time_embedding(time.to(dtype=coords.dtype))
        #nodes_state = (nodes_state + time_embedding[:, None, :]) * node_mask
        edges_state = self.edge_input(bond_features) * pair_mask.unsqueeze(-1).to(coords.dtype)
        centered_coords = coords * node_mask
        
        coord_velocity, nodes_state, edges_state = self.dynamics(
            centered_coords, nodes_state, edges_state, time_embedding, atom_mask, pair_mask
        )
        coord_velocity = self.coord_head(coord_velocity, atom_mask)
        atom_logits = self.atom_head(nodes_state, atom_mask)
        charge_logits = self.charge_head(nodes_state, atom_mask)
        bond_logits = self.bond_head(nodes_state, edges_state, pair_mask)
        
        return ModelPrediction(coord_velocity, atom_logits, charge_logits, bond_logits)


# Descriptive alias for callers that prefer an architecture-oriented name.
EGNN = VanillaEgnnGenerator


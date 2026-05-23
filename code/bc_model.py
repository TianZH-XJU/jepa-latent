"""Token-conditioned behavior cloning model and continuous baseline.

TokenConditionedBC:  (z_t [B,N,D], token_ids [B,]) → a_pred [B,13]
ContinuousBC:         (z_t [B,N,D]) → a_pred [B,13]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
    """FiLM modulation: scale + shift conditioned on an embedding."""

    def __init__(self, cond_dim: int, feature_dim: int):
        super().__init__()
        self.scale = nn.Linear(cond_dim, feature_dim)
        self.shift = nn.Linear(cond_dim, feature_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma = self.scale(cond)
        beta = self.shift(cond)
        return x * (1.0 + gamma) + beta


class FiLMMLP(nn.Module):
    """MLP with FiLM conditioning after each linear layer."""

    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, cond_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        layers = []
        dims = [in_dim] + hidden_dims
        self.films = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            self.films.append(FiLM(cond_dim, dims[i + 1]))
            self.dropouts.append(nn.Dropout(dropout))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(hidden_dims[-1], out_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        for layer, film, dropout in zip(self.layers, self.films, self.dropouts):
            x = layer(x)
            x = film(x, cond)
            x = F.gelu(x)
            x = dropout(x)
        return self.head(x)


class TokenConditionedBC(nn.Module):
    """Token-conditioned behavior cloning.

    Pools V-JEPA2 token grid into a single vector, conditions on action
    token via FiLM, and outputs a 13-D action prediction.
    """

    def __init__(
        self,
        n_tokens: int = 1568,
        token_dim: int = 1024,
        n_action_tokens: int = 128,
        action_token_dim: int = 256,
        hidden_dims: list[int] = None,
        action_out_dim: int = 13,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]  # smaller for low-data regime
        self.token_embed = nn.Embedding(n_action_tokens, action_token_dim)
        self.decoder = FiLMMLP(token_dim, hidden_dims, action_out_dim, action_token_dim, dropout=dropout)

    def forward(self, z_t: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Predict action from visual features and action token.

        Args:
            z_t:        [B, N, D] V-JEPA2 token grid (N=1568, D=1024).
            token_ids:  [B,] int64 token indices in [0, K-1].

        Returns:
            a_pred: [B, 13] predicted action (a_abs).
        """
        x = z_t.mean(dim=1)  # [B, D] mean pool over spatial tokens
        cond = self.token_embed(token_ids)  # [B, action_token_dim]
        return self.decoder(x, cond)


class ContinuousBC(nn.Module):
    """Continuous BC baseline: same architecture without token conditioning.

    This is control #5: tests whether gains come from discretization itself
    or from the action information encoded in tokens.
    """

    def __init__(
        self,
        token_dim: int = 1024,
        hidden_dims: list[int] = None,
        action_out_dim: int = 13,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]  # smaller for low-data regime
        dims = [token_dim] + hidden_dims
        layers = []
        self.dropouts = nn.ModuleList()
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            self.dropouts.append(nn.Dropout(dropout))
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(hidden_dims[-1], action_out_dim)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        """Predict action from visual features only."""
        x = z_t.mean(dim=1)
        for layer, dropout in zip(self.layers, self.dropouts):
            x = F.gelu(layer(x))
            x = dropout(x)
        return self.head(x)


def build_model(condition: str, n_action_tokens: int = 128) -> nn.Module:
    """Factory: build the right model for a condition.

    Args:
        condition: one of 'delta', 'z_t', 'shuffled', 'random_enc', 'continuous'.

    Returns:
        TokenConditionedBC or ContinuousBC.
    """
    if condition == "continuous":
        return ContinuousBC()
    return TokenConditionedBC(n_action_tokens=n_action_tokens)

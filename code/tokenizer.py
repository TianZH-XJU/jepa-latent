"""Unified tokenization interface for all 4 JEPA-LATENT conditions.

Conditions:
  - delta:       K-means on Δz = z_{t+1} - z_t
  - z_t:         K-means on absolute latents z_t
  - shuffled:    K-means on temporally deranged Δz
  - random_enc:  K-means on non-isometric random bottleneck(Δz)
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from scipy.spatial.distance import cdist


class BaseTokenizer:
    """Nearest-centroid tokenizer for a single condition.

    Centroids live in mean-pooled feature space (1024-D), so tokenize_pair
    and tokenize_frame MUST mean-pool spatial tokens before encoding.
    """

    def __init__(self, centroids: np.ndarray, name: str = "base"):
        self.centroids = centroids.astype(np.float32)
        self.K = len(centroids)
        self.name = name

    @staticmethod
    def _pool(features: np.ndarray) -> np.ndarray:
        """Mean-pool spatial tokens: (N, D) -> (D,)."""
        if features.ndim == 2:
            return features.mean(axis=0).astype(np.float32)
        return features.astype(np.float32)

    def encode(self, features: np.ndarray) -> np.ndarray:
        """Map feature vector(s) to token ID(s) via nearest centroid (L2).

        Args:
            features: (D,) or (N, D) float32 array (already pooled).

        Returns:
            token_ids: scalar int or (N,) int32 array.
        """
        flat = features.ndim == 1
        if flat:
            features = features[None, :]
        dists = cdist(features, self.centroids, metric="euclidean")
        ids = np.argmin(dists, axis=1).astype(np.int64)
        return ids[0] if flat else ids

    def decode(self, token_ids: np.ndarray) -> np.ndarray:
        """Map token ID(s) back to centroid vector(s).

        Args:
            token_ids: scalar int or (N,) int array.

        Returns:
            centroids: (D,) or (N, D) float32 array.
        """
        scalar = np.ndim(token_ids) == 0
        if scalar:
            token_ids = np.array([token_ids])
        out = self.centroids[token_ids]
        return out[0] if scalar else out


class DeltaTokenizer(BaseTokenizer):
    """Tokenizer for Δz = z_{t+1} - z_t condition."""

    def __init__(self, centroids_path: str):
        centroids = np.load(centroids_path)
        super().__init__(centroids, name="delta")

    def tokenize_pair(self, z_t: np.ndarray, z_tp1: np.ndarray) -> np.ndarray:
        """Compute mean-pooled Δz from pair and encode to token.

        Args:
            z_t:  (N, 1024) float32 — current frame's spatial tokens.
            z_tp1: (N, 1024) float32 — next frame's spatial tokens.

        Returns:
            token_ids: scalar int64 (one token per frame pair).
        """
        pooled_delta = self._pool(z_tp1) - self._pool(z_t)
        return self.encode(pooled_delta)


class AbsoluteTokenizer(BaseTokenizer):
    """Tokenizer for z_t (absolute latent) condition."""

    def __init__(self, centroids_path: str):
        centroids = np.load(centroids_path)
        super().__init__(centroids, name="z_t")

    def tokenize_frame(self, z_t: np.ndarray) -> np.ndarray:
        """Mean-pool z_t, then encode to token.

        Args:
            z_t: (N, 1024) float32.

        Returns:
            token_ids: scalar int64.
        """
        return self.encode(self._pool(z_t))


class ShuffledTokenizer(BaseTokenizer):
    """Tokenizer for shuffled control: uses delta centroids but applies a
    derangement mapping to break the semantic link between features and tokens.

    This preserves the EXACT token distribution of delta while ensuring each
    (z_t, z_tp1) pair gets a different token than its true delta token.
    """

    def __init__(self, centroids_path: str, delta_centroids_path: str = None, seed: int = 42):
        # Use delta centroids for the codebook, not shuffled centroids
        if delta_centroids_path is None:
            delta_centroids_path = centroids_path.replace("shuffled", "k128")
        centroids = np.load(delta_centroids_path)
        super().__init__(centroids, name="shuffled")

        # Build derangement mapping: label → different label
        rng = np.random.RandomState(seed)
        self.label_map = np.arange(self.K)
        while (self.label_map == np.arange(self.K)).any():
            self.label_map = rng.permutation(self.K)

    def tokenize_pair(self, z_t: np.ndarray, z_tp1: np.ndarray) -> np.ndarray:
        """Compute delta token using delta centroids, then apply derangement."""
        pooled_delta = self._pool(z_tp1) - self._pool(z_t)
        true_token = self.encode(pooled_delta)  # true delta cluster
        return self.label_map[true_token]  # mapped to different cluster


class RandomEncTokenizer(BaseTokenizer):
    """Tokenizer for non-isometric random bottleneck condition.

    Applies the same DimShuffle → Bottleneck(1024→8→1024) transform
    that was used to build the centroids, then finds nearest centroid.
    """

    def __init__(self, centroids_path: str, seed: int = 42):
        centroids = np.load(centroids_path)
        super().__init__(centroids, name="random_enc")
        self._build_transform(seed)

    def _build_transform(self, seed: int):
        torch.manual_seed(seed)
        self.perm = torch.randperm(1024)
        self.bottleneck = nn.Sequential(
            nn.Linear(1024, 8, bias=True),
            nn.GELU(),
            nn.Linear(8, 1024, bias=True),
        )
        for m in self.bottleneck:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=2.0)
                nn.init.normal_(m.bias, std=0.5)
        for p in self.bottleneck.parameters():
            p.requires_grad = False
        self.bottleneck.eval()

    def tokenize_pair(self, z_t: np.ndarray, z_tp1: np.ndarray) -> np.ndarray:
        """Mean-pool pair, apply random bottleneck to Δz, then encode."""
        pooled_delta = self._pool(z_tp1) - self._pool(z_t)
        delta = torch.from_numpy(pooled_delta).float().unsqueeze(0)  # (1, 1024)
        with torch.no_grad():
            projected = self.bottleneck(delta[:, self.perm])
        return self.encode(projected.numpy().astype(np.float32).squeeze(0))


def build_tokenizers(run_dir: str, seed: int = 42) -> dict:
    """Build all 4 discrete tokenizers from Phase 1 centroids.

    Returns:
        dict mapping condition name -> tokenizer.
    """
    run_dir = Path(run_dir)
    delta_path = str(run_dir / "centroids_k128.npy")
    return {
        "delta": DeltaTokenizer(delta_path),
        "z_t": AbsoluteTokenizer(str(run_dir / "centroids_z_k128.npy")),
        "shuffled": ShuffledTokenizer(
            str(run_dir / "centroids_shuffled_k128.npy"),
            delta_centroids_path=delta_path, seed=seed),
        "random_enc": RandomEncTokenizer(str(run_dir / "centroids_random_enc_k128.npy"), seed=seed),
    }

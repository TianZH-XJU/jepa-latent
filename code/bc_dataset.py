"""BC dataset with demo-ladder support and episode-level splitting.

Loads V-JEPA2 features + actions from the pairs_g1 index, tokenizes
using the specified condition's tokenizer, and supports few-shot
demo ladders (5/10/20/50/100 demonstrations).
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional


class BCDataset(Dataset):
    """Token-conditioned behavior cloning dataset.

    Each sample: (z_t [1568, 1024], token_id int, a_abs [13,])
    For continuous BC: token_id is ignored (set to 0).
    """

    def __init__(
        self,
        index_path: str,
        tokenizer=None,
        condition: str = "delta",
        n_demos: int = 20,
        split: str = "train",
        seed: int = 42,
    ):
        """
        Args:
            index_path: Path to pairs_g1/index.parquet.
            tokenizer: Tokenizer object with tokenize_pair() or tokenize_frame().
            condition: One of 'delta', 'z_t', 'shuffled', 'random_enc', 'continuous'.
            n_demos: Number of demonstrations (episodes) to use.
            split: 'train' or 'val'.
            seed: Random seed for episode selection.
        """
        self.tokenizer = tokenizer
        self.condition = condition
        self.n_demos = n_demos
        self.split = split

        df = pd.read_parquet(index_path)
        df = df[df["split"] == split].copy()

        # Select episodes
        all_episodes = sorted(df["episode_id"].unique())
        rng = np.random.RandomState(seed)
        if n_demos > 0 and n_demos < len(all_episodes):
            selected = rng.choice(all_episodes, size=n_demos, replace=False)
            df = df[df["episode_id"].isin(selected)]

        self.df = df.reset_index(drop=True)
        self._episodes = sorted(self.df["episode_id"].unique())

        # Pre-parse actions (stored as lists in parquet)
        self._actions = np.array([np.asarray(a, dtype=np.float32) for a in self.df["a_abs"]])

        # Pre-compute tokens if tokenizer available
        self._token_ids = None
        if tokenizer is not None and condition != "continuous":
            self._precompute_tokens()

    def _precompute_tokens(self):
        tokens = []
        for i in range(len(self.df)):
            z_t = self._load_array(self.df["z_t_npy"].iloc[i])
            if self.condition == "z_t":
                tok = self.tokenizer.tokenize_frame(z_t)
            else:
                z_tp1 = self._load_array(self.df["z_tp1_npy"].iloc[i])
                tok = self.tokenizer.tokenize_pair(z_t, z_tp1)
            tokens.append(tok)
        self._token_ids = np.array(tokens, dtype=np.int64)

    def _load_array(self, path: str) -> np.ndarray:
        """Load a .npy feature file."""
        return np.load(path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        z_t = np.asarray(self._load_array(self.df["z_t_npy"].iloc[idx]), dtype=np.float32)
        action = self._actions[idx]

        if self.condition == "continuous":
            token_id = 0
        else:
            token_id = int(self._token_ids[idx])

        return torch.from_numpy(z_t), token_id, torch.from_numpy(action)

    @property
    def episodes(self) -> list:
        return self._episodes

    @property
    def n_episodes(self) -> int:
        return len(self._episodes)


def collate_bc(batch: list) -> tuple:
    """Collate BC batch.

    Returns:
        z_t:       [B, N, D] float32
        token_ids: [B,] int64
        actions:   [B, 13] float32
    """
    z_t_list, tok_list, act_list = zip(*batch)
    z_t = torch.stack([t for t in z_t_list], dim=0)
    token_ids = torch.tensor(tok_list, dtype=torch.long)
    actions = torch.stack(act_list, dim=0)
    return z_t, token_ids, actions

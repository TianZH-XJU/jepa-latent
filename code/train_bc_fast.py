"""Memory-efficient BC training with pre-loaded features for fast iteration.

Pre-loads all z_t features + actions into GPU memory, avoiding the
IO bottleneck from per-sample .npy loading. Runs in ~2 min/condition.

Usage:
    python scripts/jepa_latent/train_bc_fast.py --condition delta --n_demos 20 --seed 42
    python scripts/jepa_latent/train_bc_fast.py --condition continuous --n_demos 20 --seed 42
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepa_latent.tokenizer import build_tokenizers
from jepa_latent.bc_model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", type=str, required=True,
                   choices=["delta", "z_t", "shuffled", "random_enc", "continuous"])
    p.add_argument("--n_demos", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--run_dir", type=str, default="runs/jepa_latent")
    p.add_argument("--index_path", type=str,
                   default="datasets_cache/sage_features/pairs_g1/index.parquet")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log_interval", type=int, default=20)
    return p.parse_args()


def preload_features(index_path: str, n_demos: int, seed: int, split: str, device: torch.device):
    """Load all z_t features + actions into GPU tensors."""
    df = pd.read_parquet(index_path)
    df = df[df["split"] == split].copy()

    # Select episodes
    all_episodes = sorted(df["episode_id"].unique())
    rng = np.random.RandomState(seed)
    if n_demos > 0 and n_demos < len(all_episodes):
        selected = rng.choice(all_episodes, size=n_demos, replace=False)
        df = df[df["episode_id"].isin(selected)]
    df = df.reset_index(drop=True)

    # Load all z_t features
    z_t_list = []
    for path in df["z_t_npy"]:
        z_t_list.append(torch.from_numpy(np.load(path, mmap_mode="r").copy()))
    z_t = torch.stack(z_t_list).to(device=device, dtype=torch.float32)

    # Parse actions
    actions = torch.tensor(
        np.array([np.asarray(a, dtype=np.float32) for a in df["a_abs"]]),
        device=device, dtype=torch.float32
    )

    return z_t, actions, df


def precompute_tokens(z_t_all, z_tp1_paths, tokenizer, condition, df):
    """Pre-compute all token IDs by loading z_{t+1} on demand."""
    tokens = []
    for i in range(len(df)):
        if condition == "z_t":
            z = z_t_all[i].cpu().numpy()
            tok = tokenizer.tokenize_frame(z)
        else:
            zt = z_t_all[i].cpu().numpy()
            ztp1 = np.load(df["z_tp1_npy"].iloc[i], mmap_mode="r").copy()
            tok = tokenizer.tokenize_pair(zt, ztp1)
        tokens.append(int(tok))
    return torch.tensor(tokens, dtype=torch.long)


def train_epoch(model, loader, optimizer, condition, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        z_t, token_ids, actions = (b.to(device) for b in batch)
        pred = model(z_t) if condition == "continuous" else model(z_t, token_ids)
        loss = nn.functional.mse_loss(pred, actions)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * z_t.size(0)
        n += z_t.size(0)
    return total / n


@torch.no_grad()
def eval_epoch(model, loader, condition, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        z_t, token_ids, actions = (b.to(device) for b in batch)
        pred = model(z_t) if condition == "continuous" else model(z_t, token_ids)
        loss = nn.functional.mse_loss(pred, actions)
        total += loss.item() * z_t.size(0)
        n += z_t.size(0)
    return total / n


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)

    # Build tokenizer
    tokenizer = None
    if args.condition != "continuous":
        tokenizers = build_tokenizers(str(run_dir), seed=42)
        tokenizer = tokenizers[args.condition]

    # Pre-load features
    print(f"[data] Loading {args.condition} features into {device}...")
    z_train, a_train, df_train = preload_features(
        args.index_path, args.n_demos, args.seed, "train", device
    )
    z_val, a_val, df_val = preload_features(
        args.index_path, 0, args.seed, "val", device  # 0 = use ALL val episodes
    )
    print(f"[data] train: {len(z_train)} samples, val: {len(z_val)} samples")

    # Pre-compute tokens
    if tokenizer is not None:
        tok_train = precompute_tokens(z_train, df_train["z_tp1_npy"], tokenizer, args.condition, df_train)
        tok_val = precompute_tokens(z_val, df_val["z_tp1_npy"], tokenizer, args.condition, df_val)
        print(f"[tokens] train unique: {len(tok_train.unique())}/{tokenizer.K}, "
              f"val covered: {(sum(1 for t in tok_val if t in set(tok_train.tolist())))}/{len(tok_val)}")
    else:
        tok_train = torch.zeros(len(z_train), dtype=torch.long)
        tok_val = torch.zeros(len(z_val), dtype=torch.long)

    # Dataloaders
    train_ds = TensorDataset(z_train, tok_train, a_train)
    val_ds = TensorDataset(z_val, tok_val, a_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Model
    model = build_model(args.condition).to(device)
    print(f"[model] {args.condition}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Output
    out_dir = run_dir / "bc" / args.condition / f"n{args.n_demos}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {"train_loss": [], "val_loss": [], "args": vars(args)}
    best_val, best_epoch = float("inf"), 0

    import time
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, args.condition, device)
        val_loss = eval_epoch(model, val_loader, args.condition, device)
        scheduler.step()
        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "val_loss": val_loss, "args": vars(args),
            }, out_dir / "best_model.pt")

        if epoch % args.log_interval == 0:
            print(f"[epoch {epoch:3d}] train={train_loss:.6f}  val={val_loss:.6f}  "
                  f"best={best_val:.6f}@{best_epoch}  time={time.time()-t0:.0f}s")

    # Mean-predict baseline (train mean on val set)
    train_mean = a_train.mean(dim=0)
    baseline_mse = nn.functional.mse_loss(
        train_mean.unsqueeze(0).expand(len(a_val), -1), a_val
    ).item()

    metrics["train_mean_action"] = train_mean.cpu().tolist()
    metrics["baseline_mse"] = float(baseline_mse)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nRESULT {args.condition} n={args.n_demos} s={args.seed} "
          f"val_mse={best_val:.6f} baseline_mse={baseline_mse:.6f} "
          f"time={time.time()-t0:.0f}s")
    print(f"Improvement: {(1-best_val/baseline_mse)*100:.1f}%")


if __name__ == "__main__":
    main()

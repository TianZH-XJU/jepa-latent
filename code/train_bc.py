"""Token-conditioned behavior cloning training script.

Trains a model to predict a_abs (13-D action) from V-JEPA2 features z_t,
optionally conditioned on an action token. Compares 5 causal conditions.

Usage:
    python scripts/jepa_latent/train_bc.py --condition delta --n_demos 20 --seed 42
    python scripts/jepa_latent/train_bc.py --condition continuous --n_demos 20 --seed 42
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from jepa_latent.tokenizer import build_tokenizers
from jepa_latent.bc_model import build_model

# Import from scripts sibling
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bc_dataset import BCDataset, collate_bc


def parse_args():
    p = argparse.ArgumentParser(description="JEPA-LATENT BC Training")
    p.add_argument("--condition", type=str, required=True,
                   choices=["delta", "z_t", "shuffled", "random_enc", "continuous"])
    p.add_argument("--n_demos", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--run_dir", type=str,
                   default="runs/jepa_latent")
    p.add_argument("--index_path", type=str,
                   default="datasets_cache/sage_features/pairs_g1/index.parquet")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log_interval", type=int, default=10)
    return p.parse_args()


def train_epoch(model, loader, optimizer, device, condition):
    model.train()
    total_loss = 0.0
    n = 0
    for z_t, token_ids, actions in loader:
        z_t = z_t.to(device)
        token_ids = token_ids.to(device)
        actions = actions.to(device)

        if condition == "continuous":
            pred = model(z_t)
        else:
            pred = model(z_t, token_ids)

        loss = nn.functional.mse_loss(pred, actions)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * z_t.size(0)
        n += z_t.size(0)
    return total_loss / n


@torch.no_grad()
def eval_epoch(model, loader, device, condition):
    model.eval()
    total_loss = 0.0
    n = 0
    for z_t, token_ids, actions in loader:
        z_t = z_t.to(device)
        token_ids = token_ids.to(device)
        actions = actions.to(device)

        if condition == "continuous":
            pred = model(z_t)
        else:
            pred = model(z_t, token_ids)

        loss = nn.functional.mse_loss(pred, actions)
        total_loss += loss.item() * z_t.size(0)
        n += z_t.size(0)
    return total_loss / n


def main():
    args = parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = Path(args.run_dir)
    centroids_dir = run_dir

    # Build tokenizer (None for continuous)
    tokenizer = None
    if args.condition != "continuous":
        tokenizers = build_tokenizers(str(centroids_dir), seed=42)
        tokenizer = tokenizers[args.condition]
        print(f"[tokenizer] Loaded {args.condition}: K={tokenizer.K}")

    # Datasets
    train_ds = BCDataset(
        index_path=args.index_path,
        tokenizer=tokenizer,
        condition=args.condition,
        n_demos=args.n_demos,
        split="train",
        seed=args.seed,
    )
    val_ds = BCDataset(
        index_path=args.index_path,
        tokenizer=tokenizer,
        condition=args.condition,
        n_demos=args.n_demos,
        split="val",
        seed=args.seed,  # val uses same episodes for consistency
    )

    print(f"[data] train: {len(train_ds)} samples, {train_ds.n_episodes} episodes")
    print(f"[data] val:   {len(val_ds)} samples, {val_ds.n_episodes} episodes")

    train_loader = DataLoader(
        train_ds, batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True, collate_fn=collate_bc, num_workers=args.workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(args.batch_size, len(val_ds)),
        shuffle=False, collate_fn=collate_bc, num_workers=args.workers, pin_memory=True,
    )

    # Model
    device = torch.device(args.device)
    model = build_model(args.condition).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {args.condition}: {n_params/1e6:.2f}M params")

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Output dir
    out_dir = Path(args.run_dir) / "bc" / args.condition / f"n{args.n_demos}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[output] {out_dir}")

    metrics = {"train_loss": [], "val_loss": [], "args": vars(args)}
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, args.condition)
        val_loss = eval_epoch(model, val_loader, device, args.condition)
        scheduler.step()

        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "args": vars(args),
            }, out_dir / "best_model.pt")

        if epoch % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"[epoch {epoch:3d}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  "
                  f"lr={lr:.2e}  best={best_val:.6f}@{best_epoch}")

    # Save metrics
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Baseline: mean predictor (always predict mean action of training set)
    train_actions = torch.stack([train_ds[i][2] for i in range(len(train_ds))])
    mean_action = train_actions.mean(dim=0)
    val_actions = torch.stack([val_ds[i][2] for i in range(len(val_ds))])
    baseline_mse = nn.functional.mse_loss(
        mean_action.unsqueeze(0).expand(len(val_ds), -1), val_actions
    ).item()

    print(f"\n=== Results ({args.condition}, n={args.n_demos}, seed={args.seed}) ===")
    print(f"Best val MSE:   {best_val:.6f} (epoch {best_epoch})")
    print(f"Mean-predict MSE: {baseline_mse:.6f}")
    print(f"Improvement:     {(1 - best_val / baseline_mse) * 100:.1f}%")
    print(f"Saved: {out_dir / 'metrics.json'}")

    # Final line for grep-ability
    print(f"RESULT {args.condition} n={args.n_demos} s={args.seed} "
          f"val_mse={best_val:.6f} baseline_mse={baseline_mse:.6f}")


if __name__ == "__main__":
    main()

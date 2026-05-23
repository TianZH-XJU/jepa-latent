"""Fast K-sweep: pre-computed tokens + GPU-preloaded features.

Usage:
    python scripts/jepa_latent/train_bc_sweep.py --K 4 --n_demos 20
"""

import argparse, json, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from jepa_latent.tokenizer import BaseTokenizer
from jepa_latent.bc_model import TokenConditionedBC, ContinuousBC


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--n_demos", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--run_dir", type=str, default="runs/jepa_latent")
    p.add_argument("--index_path", type=str,
                   default="datasets_cache/sage_features/pairs_g1/index.parquet")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def preload_z_t(index_path, n_demos, seed, split, device):
    """Load z_t features + actions into GPU tensors."""
    df = pd.read_parquet(index_path)
    df = df[df["split"] == split].copy()
    all_episodes = sorted(df["episode_id"].unique())
    rng = np.random.RandomState(seed)
    if n_demos > 0 and n_demos < len(all_episodes):
        selected = rng.choice(all_episodes, size=n_demos, replace=False)
        df = df[df["episode_id"].isin(selected)]
    df = df.reset_index(drop=True)

    z_t_list = [torch.from_numpy(np.load(p, mmap_mode="r").copy()) for p in df["z_t_npy"]]
    z_t = torch.stack(z_t_list).to(device=device, dtype=torch.float32)
    actions = torch.tensor(
        np.array([np.asarray(a, dtype=np.float32) for a in df["a_abs"]]),
        device=device, dtype=torch.float32)
    return z_t, actions, df


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)

    # Load centroids for this K
    centroids = np.load(run_dir / f"centroids_k{args.K}.npy")
    tok = BaseTokenizer(centroids.astype(np.float32))

    # Load all pair deltas + episode info
    all_deltas = np.load(run_dir / "all_pair_deltas.npy", mmap_mode="r")
    df = pd.read_parquet(args.index_path)
    pair_episodes = df["episode_id"].values
    pair_splits = df["split"].values

    # Pre-compute all tokens
    all_tokens = tok.encode(all_deltas.astype(np.float32))

    # Select episodes
    train_eps = np.unique(pair_episodes[pair_splits == "train"])
    rng = np.random.RandomState(args.seed)
    selected = rng.choice(train_eps, size=args.n_demos, replace=False)
    train_idx = np.where(np.isin(pair_episodes, selected))[0]
    val_idx = np.where(pair_splits == "val")[0]

    # Load features to GPU
    print(f"[load] K={args.K} n={args.n_demos}...")
    z_train, a_train, _ = preload_z_t(args.index_path, args.n_demos, args.seed, "train", device)
    z_val, a_val, _ = preload_z_t(args.index_path, 0, args.seed, "val", device)  # 0 = all val
    tok_train = torch.from_numpy(all_tokens[train_idx]).long().to(device)
    tok_val = torch.from_numpy(all_tokens[val_idx]).long().to(device)

    n_unique = len(torch.unique(tok_train))
    _, counts = torch.unique(tok_train, return_counts=True)
    min_spt, mean_spt = counts.min().item(), counts.float().mean().item()
    print(f"[data] train={len(z_train)} val={len(z_val)} unq={n_unique} "
          f"spt_min={min_spt} spt_mean={mean_spt:.0f}")

    # ---- Token BC ----
    model = TokenConditionedBC(n_action_tokens=args.K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_ds = TensorDataset(z_train, tok_train, a_train)
    val_ds = TensorDataset(z_val, tok_val, a_val)
    train_ldr = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_ldr = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    t0 = time.time()
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for z_b, t_b, a_b in train_ldr:
            loss = nn.functional.mse_loss(model(z_b, t_b), a_b)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        val_mse = 0.0
        with torch.no_grad():
            for z_b, t_b, a_b in val_ldr:
                val_mse += nn.functional.mse_loss(model(z_b, t_b), a_b).item() * z_b.size(0)
        val_mse /= len(z_val)
        if val_mse < best_val:
            best_val = val_mse

    # ---- Continuous BC ----
    torch.manual_seed(args.seed)
    model_cont = ContinuousBC().to(device)
    opt_cont = torch.optim.AdamW(model_cont.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_ldr_cont = DataLoader(TensorDataset(z_train, a_train), batch_size=args.batch_size, shuffle=True)
    val_ldr_cont = DataLoader(TensorDataset(z_val, a_val), batch_size=args.batch_size, shuffle=False)

    best_val_cont = float("inf")
    for epoch in range(1, args.epochs + 1):
        model_cont.train()
        for z_b, a_b in train_ldr_cont:
            loss = nn.functional.mse_loss(model_cont(z_b), a_b)
            opt_cont.zero_grad(); loss.backward(); opt_cont.step()
        model_cont.eval()
        val_mse_cont = 0.0
        with torch.no_grad():
            for z_b, a_b in val_ldr_cont:
                val_mse_cont += nn.functional.mse_loss(model_cont(z_b), a_b).item() * z_b.size(0)
        val_mse_cont /= len(z_val)
        if val_mse_cont < best_val_cont:
            best_val_cont = val_mse_cont

    baseline_mse = nn.functional.mse_loss(
        a_train.mean(0).unsqueeze(0).expand(len(a_val), -1), a_val).item()

    imp_token = (1 - best_val / baseline_mse) * 100
    imp_cont = (1 - best_val_cont / baseline_mse) * 100
    elapsed = time.time() - t0

    print(f"RESULT K={args.K} n={args.n_demos}: "
          f"token={best_val:.4f} cont={best_val_cont:.4f} base={baseline_mse:.4f} "
          f"timp={imp_token:+5.1f}% cimp={imp_cont:+5.1f}% Δ={imp_token-imp_cont:+5.1f}% "
          f"unq={n_unique} spt_mean={mean_spt:.0f} time={elapsed:.0f}s")


if __name__ == "__main__":
    main()

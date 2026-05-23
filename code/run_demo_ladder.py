"""Full demo ladder runner: n ∈ {5,10,20,50} × 5 conditions × 3 seeds = 60 runs.

Uses GPU preloading for n≤20, CPU batch loading for n=50 to avoid OOM.
Saves all results to runs/jepa_latent/bc/demo_ladder_results.json.
"""

import json, sys, time, numpy as np, torch, torch.nn as nn
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from jepa_latent.tokenizer import build_tokenizers
from jepa_latent.bc_model import TokenConditionedBC, ContinuousBC

# Import preload_features from train_bc_fast
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_bc_fast import preload_features

INDEX = "datasets_cache/sage_features/pairs_g1/index.parquet"
CENTROIDS_DIR = "runs/jepa_latent"
OUT_DIR = Path("runs/jepa_latent/bc")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONDITIONS = ["delta", "z_t", "shuffled", "random_enc", "continuous"]
SEEDS = [42, 123, 456]
N_DEMOS = [5, 10, 20, 50]
EPOCHS = 100
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-3

tokenizers = build_tokenizers(CENTROIDS_DIR, seed=42)


def train_token_bc(model, z_train, a_train, tok_train, z_val, a_val, tok_val, epochs, device):
    """Train token-conditioned BC with batch transfer to GPU."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val = float("inf")
    n_train = len(z_train)
    n_val = len(z_val)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            z_b = z_train[idx].to(device)
            a_b = a_train[idx].to(device)
            t_b = tok_train[idx].to(device)
            loss = nn.functional.mse_loss(model(z_b, t_b), a_b)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        val_mse = 0.0
        with torch.no_grad():
            for i in range(0, n_val, BATCH_SIZE):
                idx = slice(i, min(i + BATCH_SIZE, n_val))
                z_b = z_val[idx].to(device)
                a_b = a_val[idx].to(device)
                t_b = tok_val[idx].to(device)
                val_mse += nn.functional.mse_loss(model(z_b, t_b), a_b).item() * (idx.stop - idx.start)
        val_mse /= n_val
        if val_mse < best_val:
            best_val = val_mse
    return best_val


def train_cont_bc(model, z_train, a_train, z_val, a_val, epochs, device):
    """Train continuous BC with batch transfer to GPU."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val = float("inf")
    n_train = len(z_train)
    n_val = len(z_val)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            z_b = z_train[idx].to(device)
            a_b = a_train[idx].to(device)
            loss = nn.functional.mse_loss(model(z_b), a_b)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        val_mse = 0.0
        with torch.no_grad():
            for i in range(0, n_val, BATCH_SIZE):
                idx = slice(i, min(i + BATCH_SIZE, n_val))
                z_b = z_val[idx].to(device)
                a_b = a_val[idx].to(device)
                val_mse += nn.functional.mse_loss(model(z_b), a_b).item() * (idx.stop - idx.start)
        val_mse /= n_val
        if val_mse < best_val:
            best_val = val_mse
    return best_val


def run_one(condition, n_demos, seed):
    """Run one BC training configuration. Returns dict with results."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load features to CPU (always, to avoid OOM for n=50)
    z_train, a_train, df_train = preload_features(INDEX, n_demos, seed, "train", torch.device("cpu"))
    z_val, a_val, df_val = preload_features(INDEX, 0, seed, "val", torch.device("cpu"))

    # Compute tokens
    if condition != "continuous":
        tok = tokenizers[condition]
        tok_train_list = []
        for i in range(len(df_train)):
            if condition == "z_t":
                tid = tok.tokenize_frame(z_train[i].numpy())
            else:
                ztp1 = np.load(df_train["z_tp1_npy"].iloc[i], mmap_mode="r").copy()
                tid = tok.tokenize_pair(z_train[i].numpy(), ztp1)
            tok_train_list.append(int(tid))
        tok_train = torch.tensor(tok_train_list, dtype=torch.long)

        tok_val_list = []
        for i in range(len(df_val)):
            if condition == "z_t":
                tid = tok.tokenize_frame(z_val[i].numpy())
            else:
                ztp1 = np.load(df_val["z_tp1_npy"].iloc[i], mmap_mode="r").copy()
                tid = tok.tokenize_pair(z_val[i].numpy(), ztp1)
            tok_val_list.append(int(tid))
        tok_val = torch.tensor(tok_val_list, dtype=torch.long)
    else:
        tok_train = torch.zeros(len(z_train), dtype=torch.long)
        tok_val = torch.zeros(len(z_val), dtype=torch.long)

    n_unique = len(torch.unique(tok_train)) if condition != "continuous" else 0

    # Token BC
    model = TokenConditionedBC().to(DEVICE)
    t0 = time.time()
    token_val_mse = train_token_bc(model, z_train, a_train, tok_train, z_val, a_val, tok_val, EPOCHS, DEVICE)
    token_time = time.time() - t0

    # Continuous BC
    torch.manual_seed(seed)
    model_cont = ContinuousBC().to(DEVICE)
    t0 = time.time()
    cont_val_mse = train_cont_bc(model_cont, z_train, a_train, z_val, a_val, EPOCHS, DEVICE)
    cont_time = time.time() - t0

    # Baselines
    mean_mse = nn.functional.mse_loss(
        a_train.mean(0).unsqueeze(0).expand(len(a_val), -1), a_val
    ).item()
    train_mean_action = a_train.mean(0).cpu().tolist()

    token_imp = (1 - token_val_mse / mean_mse) * 100
    cont_imp = (1 - cont_val_mse / mean_mse) * 100

    # Save model
    out_dir = OUT_DIR / condition / f"n{n_demos}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "val_mse": token_val_mse, "seed": seed},
               out_dir / "best_model.pt")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"token_val_mse": token_val_mse, "cont_val_mse": cont_val_mse,
                   "baseline_mse": mean_mse, "train_mean_action": train_mean_action,
                   "token_imp_pct": token_imp, "cont_imp_pct": cont_imp,
                   "seed": seed, "n_demos": n_demos, "condition": condition}, f, indent=2)

    return {
        "condition": condition, "n_demos": n_demos, "seed": seed,
        "token_val_mse": round(token_val_mse, 6),
        "cont_val_mse": round(cont_val_mse, 6),
        "baseline_mse": round(mean_mse, 6),
        "token_imp_pct": round(token_imp, 2),
        "cont_imp_pct": round(cont_imp, 2),
        "delta_imp_pct": round(token_imp - cont_imp, 2),
        "n_train": len(z_train), "n_val": len(z_val),
        "unique_tokens": n_unique,
        "token_time_s": round(token_time, 1),
        "cont_time_s": round(cont_time, 1),
    }


def main():
    results = []
    total = len(CONDITIONS) * len(N_DEMOS) * len(SEEDS)
    i = 0

    t_start = time.time()
    for condition in CONDITIONS:
        for n_demos in N_DEMOS:
            for seed in SEEDS:
                i += 1
                print(f"[{i:3d}/{total}] {condition:>12s} n={n_demos:2d} s={seed:3d} ...", end=" ", flush=True)
                try:
                    r = run_one(condition, n_demos, seed)
                    results.append(r)
                    print(f"token={r['token_val_mse']:.4f} cont={r['cont_val_mse']:.4f} "
                          f"base={r['baseline_mse']:.4f} Δ={r['delta_imp_pct']:+.2f}% "
                          f"({r['token_time_s']+r['cont_time_s']:.0f}s)")
                except Exception as e:
                    print(f"FAILED: {e}")
                    results.append({"condition": condition, "n_demos": n_demos, "seed": seed, "error": str(e)})

    elapsed = time.time() - t_start

    # Save
    with open(OUT_DIR / "demo_ladder_results.json", "w") as f:
        json.dump({"results": results, "elapsed_s": elapsed, "total_runs": total}, f, indent=2)

    # Summary table
    print(f"\n=== Demo Ladder Results ({elapsed:.0f}s, {len(results)}/{total} succeeded) ===\n")
    print(f"{'Condition':>14s} {'n':>4s} {'Δ vs Cont':>10s} {'Token Imp':>10s} {'Cont Imp':>10s} {'Unq':>5s}")
    print("-" * 60)

    # Aggregate by condition × n_demos (mean over seeds)
    from collections import defaultdict
    agg = defaultdict(list)
    for r in results:
        if "error" not in r:
            agg[(r["condition"], r["n_demos"])].append(r)

    for (cond, n_demos), runs in sorted(agg.items()):
        avg_delta = np.mean([r["delta_imp_pct"] for r in runs])
        avg_timp = np.mean([r["token_imp_pct"] for r in runs])
        avg_cimp = np.mean([r["cont_imp_pct"] for r in runs])
        avg_unq = np.mean([r.get("unique_tokens", 0) for r in runs])
        print(f"{cond:>14s} {n_demos:4d} {avg_delta:+9.2f}% {avg_timp:+9.2f}% {avg_cimp:+9.2f}% {avg_unq:5.0f}")

    # Best result
    valid = [r for r in results if "error" not in r]
    if valid:
        best = max(valid, key=lambda r: r["delta_imp_pct"])
        print(f"\nBest token advantage: {best['condition']} n={best['n_demos']} s={best['seed']} Δ={best['delta_imp_pct']:+.2f}%")
        worst = min(valid, key=lambda r: r["delta_imp_pct"])
        print(f"Worst token advantage: {worst['condition']} n={worst['n_demos']} s={worst['seed']} Δ={worst['delta_imp_pct']:+.2f}%")


if __name__ == "__main__":
    main()

"""Fast demo ladder: pre-computed tokens + memmap features.

Pre-computed data:
  - all_pair_deltas.npy (5000, 1024)
  - all_pair_z_t_pooled.npy (5000, 1024)
  - all_pair_tokens.npz: {delta, z_t, shuffled, random_enc} -> (5000,) int64
  - z_t_all_5000.npy (5000, 1568, 1024) memmap
  - actions_all_5000.npy (5000, 13) memmap
"""

import json, sys, time, numpy as np, torch, torch.nn as nn, pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from jepa_latent.bc_model import TokenConditionedBC, ContinuousBC

INDEX = "datasets_cache/sage_features/pairs_g1/index.parquet"
DATA_DIR = Path("runs/jepa_latent")
OUT_DIR = DATA_DIR / "bc"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CONDITIONS = ["delta", "z_t", "shuffled", "random_enc", "continuous"]
SEEDS = [42, 123, 456]
N_DEMOS = [5, 10, 20, 50]
EPOCHS = 100
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-3

# Load all pre-computed data
print("Loading pre-computed data...")
z_t_all = np.load(DATA_DIR / "z_t_all_5000.npy", mmap_mode="r")
actions_all = np.load(DATA_DIR / "actions_all_5000.npy", mmap_mode="r")
all_tokens_data = np.load(DATA_DIR / "all_pair_tokens.npz")
all_tokens = {k: all_tokens_data[k] for k in all_tokens_data.files}
all_tokens["continuous"] = np.zeros(len(z_t_all), dtype=np.int64)

df = pd.read_parquet(INDEX)
pair_episodes = df["episode_id"].values
pair_splits = df["split"].values
train_eps_all = np.unique(pair_episodes[pair_splits == "train"])
val_idx_all = np.where(pair_splits == "val")[0]
print(f"Train episodes: {len(train_eps_all)}, Val pairs: {len(val_idx_all)}")


def train_model(model, z_train, a_train, tok_train, z_val, a_val, tok_val, use_token, epochs):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val = float("inf")
    best_state = None
    n_train, n_val = len(z_train), len(z_val)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            z_b = z_train[idx].to(DEVICE)
            a_b = a_train[idx].to(DEVICE)
            loss = nn.functional.mse_loss(
                model(z_b, tok_train[idx].to(DEVICE)) if use_token else model(z_b), a_b)
            opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        val_mse = 0.0
        with torch.no_grad():
            for i in range(0, n_val, BATCH_SIZE):
                idx = slice(i, min(i + BATCH_SIZE, n_val))
                z_b = z_val[idx].to(DEVICE)
                a_b = a_val[idx].to(DEVICE)
                pred = model(z_b, tok_val[idx].to(DEVICE)) if use_token else model(z_b)
                val_mse += nn.functional.mse_loss(pred, a_b).item() * (idx.stop - idx.start)
        val_mse /= n_val
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return best_val, best_state


def run_one(condition, n_demos, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.RandomState(seed)

    # Select train episodes
    selected = rng.choice(train_eps_all, size=n_demos, replace=False)
    train_idx = np.where(np.isin(pair_episodes, selected))[0]
    val_idx = val_idx_all

    # Load from memmap to CPU tensors
    z_train_cpu = torch.from_numpy(z_t_all[train_idx].copy()).float()
    a_train_cpu = torch.from_numpy(actions_all[train_idx].copy()).float()
    z_val_cpu = torch.from_numpy(z_t_all[val_idx].copy()).float()
    a_val_cpu = torch.from_numpy(actions_all[val_idx].copy()).float()
    tok_train_cpu = torch.from_numpy(all_tokens[condition][train_idx].copy()).long()
    tok_val_cpu = torch.from_numpy(all_tokens[condition][val_idx].copy()).long()

    n_unique = len(torch.unique(tok_train_cpu)) if condition != "continuous" else 0

    # Token BC — use ContinuousBC for continuous arm, TokenConditionedBC otherwise
    if condition == "continuous":
        model = ContinuousBC().to(DEVICE)
        use_token = False
    else:
        model = TokenConditionedBC().to(DEVICE)
        use_token = True

    t0 = time.time()
    token_mse, best_state = train_model(model, z_train_cpu, a_train_cpu, tok_train_cpu,
                                         z_val_cpu, a_val_cpu, tok_val_cpu, use_token, EPOCHS)
    token_time = time.time() - t0

    # Continuous BC — always trained as a matched baseline
    torch.manual_seed(seed)
    model_cont = ContinuousBC().to(DEVICE)
    tok_zero_train = torch.zeros(len(z_train_cpu), dtype=torch.long)
    tok_zero_val = torch.zeros(len(z_val_cpu), dtype=torch.long)
    t0 = time.time()
    cont_mse, cont_best_state = train_model(model_cont, z_train_cpu, a_train_cpu, tok_zero_train,
                                            z_val_cpu, a_val_cpu, tok_zero_val, False, EPOCHS)
    cont_time = time.time() - t0

    mean_mse = nn.functional.mse_loss(
        a_train_cpu.mean(0).unsqueeze(0).expand(len(a_val_cpu), -1), a_val_cpu).item()
    token_imp = (1 - token_mse / mean_mse) * 100
    cont_imp = (1 - cont_mse / mean_mse) * 100

    # Save checkpoint (best epoch model, not final)
    out_d = OUT_DIR / condition / f"n{n_demos}_s{seed}"
    out_d.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "val_mse": token_mse,
                 "condition": condition, "seed": seed, "n_demos": n_demos},
               out_d / "best_model.pt")
    with open(out_d / "metrics.json", "w") as f:
        json.dump({"token_val_mse": token_mse, "cont_val_mse": cont_mse,
                   "baseline_mse": mean_mse, "train_mean_action": a_train_cpu.mean(0).tolist(),
                   "token_imp_pct": token_imp, "cont_imp_pct": cont_imp,
                   "seed": seed, "n_demos": n_demos, "condition": condition}, f)

    return {
        "condition": condition, "n_demos": n_demos, "seed": seed,
        "token_val_mse": round(token_mse, 6), "cont_val_mse": round(cont_mse, 6),
        "baseline_mse": round(mean_mse, 6),
        "token_imp_pct": round(token_imp, 2), "cont_imp_pct": round(cont_imp, 2),
        "delta_imp_pct": round(token_imp - cont_imp, 2),
        "n_train": len(train_idx), "n_val": len(val_idx),
        "unique_tokens": n_unique,
        "time_s": round(token_time + cont_time, 1),
    }


def main():
    results = []
    total = len(CONDITIONS) * len(N_DEMOS) * len(SEEDS)
    t_start = time.time()

    for i, condition in enumerate(CONDITIONS):
        for n_demos in N_DEMOS:
            for seed in SEEDS:
                idx = len(results) + 1
                print(f"[{idx:3d}/{total}] {condition:>12s} n={n_demos:2d} s={seed:3d} ...", end=" ", flush=True)
                try:
                    r = run_one(condition, n_demos, seed)
                    results.append(r)
                    print(f"tok={r['token_val_mse']:.4f} cont={r['cont_val_mse']:.4f} "
                          f"base={r['baseline_mse']:.4f} Δ={r['delta_imp_pct']:+.2f}% ({r['time_s']:.0f}s)")
                except Exception as e:
                    print(f"FAIL: {e}")
                    results.append({"condition": condition, "n_demos": n_demos, "seed": seed, "error": str(e)})

    elapsed = time.time() - t_start

    with open(OUT_DIR / "demo_ladder_results.json", "w") as f:
        json.dump({"results": results, "elapsed_s": elapsed}, f, indent=2)

    # Summary
    valid = [r for r in results if "error" not in r]
    print(f"\n=== Demo Ladder Results ({elapsed:.0f}s, {len(valid)}/{total} OK) ===\n")
    print(f"{'Condition':>14s} {'n':>4s} {'Δ Tok-Cont':>12s} {'Token Imp':>10s} {'Cont Imp':>10s} {'Unq':>5s}")
    print("-" * 65)

    from collections import defaultdict
    agg = defaultdict(list)
    for r in valid:
        agg[(r["condition"], r["n_demos"])].append(r)

    for (cond, n_demos), runs in sorted(agg.items()):
        avg_d = np.mean([r["delta_imp_pct"] for r in runs])
        avg_t = np.mean([r["token_imp_pct"] for r in runs])
        avg_c = np.mean([r["cont_imp_pct"] for r in runs])
        avg_u = np.mean([r["unique_tokens"] for r in runs])
        print(f"{cond:>14s} {n_demos:4d} {avg_d:+11.2f}% {avg_t:+9.2f}% {avg_c:+9.2f}% {avg_u:5.0f}")

    best = max(valid, key=lambda r: r["delta_imp_pct"])
    worst = min(valid, key=lambda r: r["delta_imp_pct"])
    print(f"\nBest:  {best['condition']} n={best['n_demos']} s={best['seed']} Δ={best['delta_imp_pct']:+.2f}%")
    print(f"Worst: {worst['condition']} n={worst['n_demos']} s={worst['seed']} Δ={worst['delta_imp_pct']:+.2f}%")


if __name__ == "__main__":
    main()

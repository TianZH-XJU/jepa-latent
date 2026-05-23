"""Token entropy vs BC rollout deviation analysis (Phase 3).

Computes per-episode token entropy and correlates with BC prediction error.
Tests whether token uncertainty predicts action prediction quality.
"""

import json, sys, numpy as np, pandas as pd, torch
from pathlib import Path
from collections import defaultdict
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepa_latent.tokenizer import build_tokenizers
from bc_dataset import BCDataset, collate_bc
from torch.utils.data import DataLoader
from jepa_latent.bc_model import TokenConditionedBC, ContinuousBC

INDEX = "datasets_cache/sage_features/pairs_g1/index.parquet"
CENTROIDS_DIR = "runs/jepa_latent"
OUT_DIR = Path("runs/jepa_latent/bc")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_episode_token_entropy(dataset, condition):
    """Compute per-episode token distribution entropy."""
    ep_tokens = defaultdict(list)
    for i in range(len(dataset)):
        ep = dataset.df["episode_id"].iloc[i]
        tid = int(dataset._token_ids[i])
        ep_tokens[ep].append(tid)

    results = {}
    for ep, tokens in ep_tokens.items():
        counts = np.bincount(tokens, minlength=128)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log(probs))
        n_unique = len(np.unique(tokens))
        results[ep] = {
            "entropy": entropy,
            "n_unique": n_unique,
            "n_samples": len(tokens),
            "entropy_norm": entropy / np.log(len(tokens)) if len(tokens) > 1 else 0,
        }
    return results


def load_bc_predictions(model_path, condition, dataset, device):
    """Get per-sample MSE predictions from a trained BC model."""
    ckpt = torch.load(model_path, map_location=device)
    if condition == "continuous":
        model = ContinuousBC().to(device)
    else:
        model = TokenConditionedBC().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_bc)
    per_sample_mse = []
    with torch.no_grad():
        for z_t, token_ids, actions in loader:
            z_t = z_t.to(device)
            token_ids = token_ids.to(device)
            actions = actions.to(device)
            if condition == "continuous":
                pred = model(z_t)
            else:
                pred = model(z_t, token_ids)
            mse = torch.nn.functional.mse_loss(pred, actions, reduction="none").mean(dim=1)
            per_sample_mse.append(mse.cpu().numpy())
    return np.concatenate(per_sample_mse)


def main():
    tokenizers = build_tokenizers(CENTROIDS_DIR, seed=42)

    print("=== Token Entropy vs BC Rollout Analysis ===\n")

    for condition in ["delta", "z_t", "shuffled", "random_enc", "continuous"]:
        for n_demos in [20, 50]:
            for seed in [42]:
                model_dir = OUT_DIR / condition / f"n{n_demos}_s{seed}"
                if not (model_dir / "best_model.pt").exists():
                    continue

                # Build dataset
                tok = None if condition == "continuous" else tokenizers[condition]
                ds = BCDataset(INDEX, tok, condition, n_demos=n_demos, split="val", seed=seed)

                # Token entropy
                if condition != "continuous":
                    ep_entropy = compute_episode_token_entropy(ds, condition)

                # BC predictions
                per_sample = load_bc_predictions(str(model_dir / "best_model.pt"), condition, ds, DEVICE)

                # Per-episode MSE
                ep_mse = defaultdict(list)
                for i in range(len(ds)):
                    ep = ds.df["episode_id"].iloc[i]
                    ep_mse[ep].append(per_sample[i])
                ep_avg_mse = {ep: np.mean(v) for ep, v in ep_mse.items()}

                # Correlate entropy with MSE
                if condition != "continuous":
                    common_eps = set(ep_entropy.keys()) & set(ep_avg_mse.keys())
                    entropies = [ep_entropy[ep]["entropy"] for ep in common_eps]
                    n_uniques = [ep_entropy[ep]["n_unique"] for ep in common_eps]
                    mses = [ep_avg_mse[ep] for ep in common_eps]

                    if len(entropies) >= 3:
                        r_ent, p_ent = spearmanr(entropies, mses)
                        r_uniq, p_uniq = spearmanr(n_uniques, mses)
                        print(f"{condition:>12s} n={n_demos:2d}: "
                              f"ρ(entropy, MSE)={r_ent:+.3f} p={p_ent:.3f}  "
                              f"ρ(n_unique, MSE)={r_uniq:+.3f} p={p_uniq:.3f}")
                    else:
                        print(f"{condition:>12s} n={n_demos:2d}: too few episodes ({len(common_eps)})")

    # Cross-condition comparison at n=50
    print("\n=== Cross-Condition Token Entropy @ n=50 ===\n")
    for condition in ["delta", "z_t", "shuffled", "random_enc"]:
        tok = tokenizers[condition]
        ds = BCDataset(INDEX, tok, condition, n_demos=50, split="val", seed=42)
        ep_entropy = compute_episode_token_entropy(ds, condition)
        entropies = [v["entropy"] for v in ep_entropy.values()]
        n_unique = [v["n_unique"] for v in ep_entropy.values()]
        print(f"{condition:>12s}: entropy={np.mean(entropies):.2f}±{np.std(entropies):.2f}  "
              f"n_unique={np.mean(n_unique):.1f}  total_eps={len(ep_entropy)}")


if __name__ == "__main__":
    main()

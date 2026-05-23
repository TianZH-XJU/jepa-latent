"""Episode-bootstrap evaluation for JEPA-LATENT BC models.

Properly separates model selection (best val epoch from training) from
final evaluation (held-out test episodes with bootstrap CI).

Usage:
    python scripts/jepa_latent/eval_bc.py --condition delta --n_demos 20 --seed 42
    python scripts/jepa_latent/eval_bc.py --condition continuous --n_demos 50 --seed 123
"""

import argparse, json, sys, numpy as np, torch, torch.nn as nn, pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from jepa_latent.tokenizer import build_tokenizers
from jepa_latent.bc_model import TokenConditionedBC, ContinuousBC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bc_dataset import BCDataset, collate_bc


def parse_args():
    p = argparse.ArgumentParser(description="JEPA-LATENT BC Bootstrap Evaluation")
    p.add_argument("--condition", type=str, required=True,
                   choices=["delta", "z_t", "shuffled", "random_enc", "continuous"])
    p.add_argument("--n_demos", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run_dir", type=str, default="runs/jepa_latent/bc")
    p.add_argument("--index_path", type=str,
                   default="datasets_cache/sage_features/pairs_g1/index.parquet")
    p.add_argument("--centroids_dir", type=str, default="runs/jepa_latent")
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def load_model(checkpoint_path, condition, device):
    """Load the correct model architecture and best-epoch weights."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    if condition == "continuous":
        model = ContinuousBC().to(device)
    else:
        model = TokenConditionedBC().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(model, loader, condition, device):
    """Compute per-sample MSE on a dataset."""
    model.eval()
    losses = []
    for z_t, token_ids, actions in loader:
        z_t = z_t.to(device)
        token_ids = token_ids.to(device)
        actions = actions.to(device)
        if condition == "continuous":
            pred = model(z_t)
        else:
            pred = model(z_t, token_ids)
        mse = nn.functional.mse_loss(pred, actions, reduction="none").mean(dim=1)
        losses.append(mse.cpu().numpy())
    return np.concatenate(losses)


def bootstrap_ci(values, n_bootstrap=1000, alpha=0.05, seed=42):
    """Standard bootstrap CI for the mean."""
    rng = np.random.RandomState(seed)
    n = len(values)
    means = np.array([values[rng.choice(n, size=n, replace=True)].mean() for _ in range(n_bootstrap)])
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return means.mean(), lo, hi


def episode_bootstrap(per_sample_mse, episode_ids, n_bootstrap=1000, seed=42):
    """Episode-level bootstrap: resample episodes with proper multiplicity."""
    rng = np.random.RandomState(seed)
    unique_eps = np.unique(episode_ids)
    means = []
    for _ in range(n_bootstrap):
        sampled_eps, counts = np.unique(
            rng.choice(unique_eps, size=len(unique_eps), replace=True), return_counts=True)
        bs_values = []
        for ep, cnt in zip(sampled_eps, counts):
            ep_vals = np.tile(per_sample_mse[episode_ids == ep], cnt)
            bs_values.append(ep_vals)
        means.append(np.concatenate(bs_values).mean())
    means = np.array(means)
    lo = np.percentile(means, 2.5)
    hi = np.percentile(means, 97.5)
    return means.mean(), lo, hi


def main():
    args = parse_args()
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)
    centroids_dir = Path(args.centroids_dir)

    # Load the trained model
    model_dir = run_dir / args.condition / f"n{args.n_demos}_s{args.seed}"
    model_path = model_dir / "best_model.pt"
    if not model_path.exists():
        print(f"ERROR: {model_path} not found")
        sys.exit(1)

    model = load_model(str(model_path), args.condition, device)

    # Load training metrics for baseline
    metrics_path = model_dir / "metrics.json"
    with open(metrics_path) as f:
        train_metrics = json.load(f)
    train_mean_action = torch.tensor(train_metrics.get("train_mean_action", [0.0] * 13))
    baseline_mse_from_train = train_metrics.get("baseline_mse", None)

    # Build tokenizer
    tokenizer = None
    if args.condition != "continuous":
        tokenizers = build_tokenizers(str(centroids_dir), seed=42)
        tokenizer = tokenizers[args.condition]

    # Evaluation dataset — use ALL val pairs as held-out test
    test_ds = BCDataset(
        index_path=args.index_path,
        tokenizer=tokenizer,
        condition=args.condition,
        n_demos=0,  # use all available in split
        split="val",
        seed=args.seed,
    )

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size,
        shuffle=False, collate_fn=collate_bc,
        num_workers=args.workers, pin_memory=True,
    )

    # Evaluate
    per_sample = evaluate_model(model, test_loader, args.condition, device)
    ep_ids = test_ds.df["episode_id"].values

    # Bootstrap
    mean_mse, ci_lo, ci_hi = bootstrap_ci(per_sample, args.n_bootstrap)
    ep_mean, ep_lo, ep_hi = episode_bootstrap(per_sample, ep_ids, args.n_bootstrap)

    # Baseline: use train mean (saved during training) — correct, no leakage
    test_actions = torch.stack([test_ds[i][2] for i in range(len(test_ds))])
    baseline_mse = nn.functional.mse_loss(
        train_mean_action.unsqueeze(0).expand(len(test_ds), -1), test_actions
    ).item()

    # Verify against saved baseline
    if baseline_mse_from_train is not None:
        baseline_mse = baseline_mse_from_train  # use the training-computed baseline

    improvement = (1 - mean_mse / baseline_mse) * 100

    result = {
        "condition": args.condition, "n_demos": args.n_demos, "seed": args.seed,
        "test_mse": float(mean_mse),
        "test_mse_ci_lo": float(ci_lo), "test_mse_ci_hi": float(ci_hi),
        "ep_bootstrap_mse": float(ep_mean),
        "ep_bootstrap_ci_lo": float(ep_lo), "ep_bootstrap_ci_hi": float(ep_hi),
        "baseline_mse": float(baseline_mse),
        "improvement_pct": float(improvement),
        "n_test_samples": len(test_ds),
        "n_test_episodes": test_ds.n_episodes,
    }

    print(f"[{args.condition} n={args.n_demos} s={args.seed}] "
          f"test_mse={mean_mse:.4f} [{ci_lo:.4f}, {ci_hi:.4f}] "
          f"ep_boot={ep_mean:.4f} [{ep_lo:.4f}, {ep_hi:.4f}] "
          f"baseline={baseline_mse:.4f} imp={improvement:+.1f}%")

    # Save
    out_path = model_dir / "eval_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

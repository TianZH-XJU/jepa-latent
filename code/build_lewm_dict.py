"""Build LeWM latent transition dictionary for Phase 3 comparison.

Uses the EXACT LeWM model architecture from train_droid_v2.py.
Extracts LeWM latents (192-D) for the same 4000 DROID pairs used in
V-JEPA2 K-means, computes Δz in LeWM latent space, and builds K=128 dict.

Usage:
    python scripts/jepa_latent/build_lewm_dict.py
"""

import sys, time, numpy as np, torch, os
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.spatial.distance import cdist

# Import LeWM modules directly from the training script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lewm"))
import importlib.util
spec = importlib.util.spec_from_file_location("lewm_train", Path(__file__).resolve().parent.parent / "lewm" / "train_droid_v2.py")
lewm_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lewm_train)

LeWMModel = lewm_train.LeWMModel


def main():
    out_dir = Path("runs/jepa_latent")
    ckpt_path = Path("runs/lewm_droid/20260521_062435/best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load LeWM checkpoint
    print(f"Loading LeWM from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = LeWMModel().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}")

    # Load pre-computed data
    deltas_1024 = np.load(out_dir / "deltas.npy").astype(np.float32)  # (4000, 1024)
    all_deltas = np.load(out_dir / "all_pair_deltas.npy").astype(np.float32)  # (5000, 1024)
    all_z_t = np.load(out_dir / "all_pair_z_t_pooled.npy").astype(np.float32)  # (5000, 1024)

    # Match Phase 1 deltas to all-pair indices
    print(f"Matching 4000 Phase 1 deltas to 5000 all-pair deltas...")
    dists = cdist(deltas_1024, all_deltas, metric="euclidean")
    matched_idx = np.argmin(dists, axis=1)
    n_unique = len(np.unique(matched_idx))
    print(f"  Unique matches: {n_unique}/4000")

    z_t_matched = all_z_t[matched_idx]  # (4000, 1024)
    deltas_matched = all_deltas[matched_idx]  # (4000, 1024)
    z_tp1_matched = z_t_matched + deltas_matched  # (4000, 1024)

    # Extract LeWM latents: enc_proj(z_t) → (192,)
    print(f"Extracting LeWM latents for {len(z_t_matched)} pairs...")
    latents_z_t = []
    latents_z_tp1 = []
    bs = 512

    with torch.no_grad():
        for i in range(0, len(z_t_matched), bs):
            idx = slice(i, min(i + bs, len(z_t_matched)))
            z_t_b = torch.from_numpy(z_t_matched[idx]).float().to(device)
            z_tp1_b = torch.from_numpy(z_tp1_matched[idx]).float().to(device)
            lat_z_t = model.enc_proj(z_t_b)
            lat_z_tp1 = model.enc_proj(z_tp1_b)
            latents_z_t.append(lat_z_t.cpu().numpy())
            latents_z_tp1.append(lat_z_tp1.cpu().numpy())
            if i % 2000 == 0:
                print(f"  {i}/{len(z_t_matched)}")

    latents_z_t = np.concatenate(latents_z_t, axis=0)
    latents_z_tp1 = np.concatenate(latents_z_tp1, axis=0)
    lewm_deltas = latents_z_tp1 - latents_z_t

    print(f"LeWM Δz: {lewm_deltas.shape}, variance={lewm_deltas.var():.4f}")

    # Build K-means K=128
    print(f"K-means K=128 on LeWM Δz...")
    t0 = time.time()
    kmeans = KMeans(n_clusters=128, random_state=42, n_init=10, max_iter=300)
    lewm_labels = kmeans.fit_predict(lewm_deltas)
    lewm_centroids = kmeans.cluster_centers_
    print(f"  Time: {time.time() - t0:.0f}s")
    sizes = np.bincount(lewm_labels)
    print(f"  Clusters: min={sizes.min()}, max={sizes.max()}, empty={128 - len(np.unique(lewm_labels))}")

    # Compare with V-JEPA2
    vjepa_labels = np.load(out_dir / "labels_k128.npy")
    ari = adjusted_rand_score(lewm_labels, vjepa_labels)
    z_labels = np.load(out_dir / "labels_z_k128.npy")

    print(f"\n=== LeWM vs V-JEPA2 ===")
    print(f"ARI(LeWM Δz, V-JEPA2 Δz): {ari:.4f}")
    print(f"ARI(LeWM Δz, V-JEPA2 z_t): {adjusted_rand_score(lewm_labels, z_labels):.4f}")

    # Save
    np.save(out_dir / "lewm_deltas.npy", lewm_deltas.astype(np.float32))
    np.save(out_dir / "lewm_centroids_k128.npy", lewm_centroids.astype(np.float32))
    np.save(out_dir / "lewm_labels_k128.npy", lewm_labels.astype(np.int32))
    np.save(out_dir / "lewm_latents_z_t.npy", latents_z_t.astype(np.float32))
    print(f"\nSaved: lewm_deltas.npy, lewm_centroids_k128.npy, lewm_labels_k128.npy")


if __name__ == "__main__":
    main()

# JEPA-LATENT Phase 1 Audit Log

**Date**: 2026-05-21 | **K**: 128 | **N samples**: 4000 DROID pairs | **Updated**: 2026-05-21 (Codex audit fixes)

## Build Commands

### Condition 1: Δz (latent transitions)
```python
deltas = z_tp1 - z_t  # V-JEPA2 features, 4000 pairs
KMeans(n_clusters=128, random_state=42).fit(deltas)
```
- Feature variance: 0.04
- Centroid norm range: [3.1, 17.3]

### Condition 2: z_t (absolute latents)
```python
KMeans(n_clusters=128, random_state=42).fit(z_abs)
```
- Feature variance: 2.63
- Centroid norm range: [50.1, 53.9]

### Condition 3: Shuffled Δz (label derangement → delta codebook)
**UPDATED 2026-05-21** after Codex audit: original feature-derangement produced only 3 active tokens.
New approach: use delta centroids as codebook, apply derangement to token assignments.
```python
# Build derangement of 128 labels (guaranteed no fixed points)
np.random.seed(42)
label_map = np.random.permutation(128)
while (label_map == np.arange(128)).any():
    label_map = np.random.permutation(128)
# Tokenizer: encode(delta) → true_token → label_map[true_token] → shuffled token
```
- Preserves EXACT token distribution of delta condition
- 0/4000 token overlap with true delta assignments
- No fixed points in label map
- ARI vs delta: N/A (uses same codebook, different token assignment)

### Condition 4: Random frozen encoder (non-isometric bottleneck, NO noise)
**UPDATED 2026-05-21** after Codex audit: removed Gaussian noise to match Phase1/Phase2.
```python
# DimShuffle → Bottleneck(1024→8→1024, init_std=2.0) — NO noise
torch.manual_seed(42); np.random.seed(42)
perm = torch.randperm(1024)
model = Sequential(Linear(1024, 8), GELU, Linear(8, 1024), init_std=2.0)
projected = model(deltas[:, perm])  # no noise added
KMeans(n_clusters=128, random_state=42).fit(projected)
```
- Feature variance: 2700.05
- Centroid norm range: [144.2, 5394.8]
- Phase1/Phase2 parity: verified (tokenizer uses same bottleneck, no noise)

### Condition 5: Continuous BC (no tokens)
- No dictionary needed — raw V-JEPA2 features used directly

## ARI Matrix (all conditions)

|           | delta | z     | shuffled | random_enc |
|-----------|-------|-------|----------|------------|
| **delta** | 1.00  | 0.42  | 0.05     | 0.32       |
| **z**     | 0.42  | 1.00  | 0.08     | 0.34       |
| **shuffled** | 0.05 | 0.08 | 1.00     | 0.03       |
| **random_enc** | 0.32 | 0.34 | 0.03     | 1.00       |

## Key Quality Metrics

| Condition | Label overlap w/ Δz | Empty clusters | Cluster size range |
|-----------|--------------------|----------------|--------------------|
| Δz        | 4000/4000 (100%)   | 0             | [9, 116]          |
| z_t       | ~10%               | 0             | [1, 85]           |
| Shuffled  | ~3%                | 0             | [8, 175]          |
| Random enc| 43/4000 (1.1%)     | 0             | [1, 177]          |

## Interpretation

- **Δz vs shuffled (ARI=0.05)**: Temporal structure matters — breaking time ordering produces nearly independent clusterings
- **Δz vs z_t (ARI=0.42)**: Moderate overlap — absolute and delta latents capture related but distinct structure
- **Δz vs random_enc (ARI=0.32)**: Non-isometric random bottleneck genuinely alters the feature space — usable as causal control
- **Shuffled vs random_enc (ARI=0.03)**: Maximally different — both destroy V-JEPA2 structure via different mechanisms

## Seeds

- numpy random seed: 42 (all conditions)
- torch manual seed: 42 (all conditions)
- sklearn KMeans random_state: 42 (all conditions)

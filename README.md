# JEPA-LATENT: Discrete Latent Tokens Do Not Improve Visuomotor BC

[![Paper](https://img.shields.io/badge/Paper-ECCV%202026%20Workshop-blue)](paper/main.pdf)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A controlled falsification study: discretizing frozen V-JEPA2 latent transitions
into K-means action tokens does **not** improve behavior cloning over continuous
features, at any demonstration scale.

> **Paper**: "Discrete Latent Tokens Do Not Improve Visuomotor Behavior Cloning:
> A Controlled Falsification Study of JEPA Action Dictionaries"
> — ECCV 2026 Workshop on Safe World Models for Trustworthy Embodied AI

---

## Quick Summary

| Finding | Evidence |
|---------|----------|
| All token methods < continuous BC at all demo sizes | Table 1: 6 conditions × 5 sizes × 3 seeds |
| Tokens explain only 6% of action variance | Within/between cluster ratio ≈ 1.0 |
| Cross-dictionary token transfer fails (+15–23% MSE) | Table 6 |
| No K (4–128) or τ (1–8) rescues the result | Tables 3–4 |
| LeWM's learned projection (ARI≈0) also fails | Table 1, Table 5 |

**Pre-registered outcome**: **O3+** — all token methods are worse than continuous
BC regardless of semantic content.

---

## Repository Structure

```
release/
├── paper/
│   ├── main.pdf              # Compiled paper (14 pages, ECCV template)
│   ├── main.tex              # LaTeX source (anonymized)
│   ├── references.bib        # 30 verified references
│   └── JEPA.png              # Architecture diagram
├── code/
│   ├── tokenizer.py          # Unified tokenization (4 conditions + LeWM)
│   ├── bc_model.py           # TokenConditionedBC + ContinuousBC
│   ├── bc_dataset.py         # Demo-ladder data loading
│   ├── train_bc_fast.py      # GPU-preloaded BC training (~4s/run)
│   ├── train_bc_sweep.py     # K-sweep training
│   ├── run_demo_ladder_fast.py  # Full ladder runner
│   ├── eval_bc.py            # Episode-bootstrap evaluation
│   ├── build_lewm_dict.py    # LeWM dictionary construction
│   └── analyze_token_entropy.py  # Token-action analysis
├── data/
│   ├── centroids_k128.npy    # Δz dictionary (128 × 1024)
│   ├── centroids_z_k128.npy  # z_t dictionary (128 × 1024)
│   ├── centroids_shuffled_k128.npy  # Shuffled dictionary
│   ├── centroids_random_enc_k128.npy  # Random encoder dictionary
│   ├── lewm_centroids_k128.npy  # LeWM dictionary (128 × 192)
│   ├── labels_*.npy          # Cluster assignments (4000 pairs)
│   └── audit_log.md          # Full ARI matrix + build commands
└── results/
    ├── demo_ladder_results.json   # Main BC results (60 runs)
    ├── k_sweep_results.json       # K sensitivity (K=4–128)
    ├── tau_sensitivity.json       # τ sensitivity (τ=1–8)
    └── qualitative_full.json      # Token-action analysis
```

---

## Setup

### Requirements

```bash
pip install torch numpy pandas scikit-learn scipy einops
```

### Data

The DROID dataset is required for training. Download from the
[official DROID repository](https://droid-dataset.github.io/).

Feature extraction uses the frozen V-JEPA2 ViT-L checkpoint.

### Training

```bash
# Single condition, single demo size
python code/train_bc_fast.py --condition delta --n_demos 20 --seed 42

# Full demo ladder (all conditions)
python code/run_demo_ladder_fast.py

# K-sweep
python code/train_bc_sweep.py --K 8 --n_demos 20

# Build LeWM dictionary
python code/build_lewm_dict.py
```

### Evaluation

```bash
# Episode-bootstrap evaluation
python code/eval_bc.py --condition delta --n_demos 50 --seed 42

# Token entropy analysis
python code/analyze_token_entropy.py
```

---

## Five Causal Controls

| # | Condition | What it tests |
|---|-----------|---------------|
| 1 | **Δz** (latent transition) | Main hypothesis: transition structure encodes action knowledge |
| 2 | **z_t** (absolute latent) | "Just frozen + discretized?" |
| 3 | **Shuffled** (label derangement) | "Just temporal smoothness?" |
| 4 | **Random encoder** (BN8 bottleneck) | "Just any frozen bottleneck?" |
| 5 | **Continuous BC** (no tokens) | "Just discretization?" |
| 6 | **LeWM** (DROID-trained, 192-D) | "Embodiment-specific dynamics?" |

---

## Key Results

### Main Demo Ladder (Δ = token MSE − continuous MSE / baseline MSE × 100%)

| Condition | n=5 | n=10 | n=20 | n=50 | n=80 |
|-----------|------|------|------|------|------|
| Δz | −13.5 | −10.3 | −7.1 | −3.7 | −2.4 |
| z_t | −15.6 | −12.2 | −10.2 | −5.2 | −4.0 |
| Shuffled | −15.6 | −11.1 | −7.2 | −3.8 | −2.3 |
| Random enc | −14.1 | −8.7 | −5.6 | −2.5 | −1.8 |
| LeWM | −15.0 | −10.5 | −7.4 | −2.7 | −1.4 |

*All values are 3-seed averages. Negative = token method worse than continuous BC.*

---

## Citation

```bibtex
@inproceedings{anonymized2026jepa,
  title={Discrete Latent Tokens Do Not Improve Visuomotor Behavior Cloning:
         A Controlled Falsification Study of {JEPA} Action Dictionaries},
  author={Anonymous},
  booktitle={ECCV Workshop on Safe World Models for Trustworthy Embodied AI},
  year={2026}
}
```

## License

MIT

# V2 Non-Ceiling Evaluation Summary

**Protocol:** [PROTOCOL.md](PROTOCOL.md) | **Audit:** [dataset_audit_manifest.json](dataset_audit_manifest.json) | **Raw Results:** [v2_summary_results.json](results/v2_summary_results.json) | **Verification:** [v2_verification_report.json](results/v2_verification_report.json)

## 1. Primary Outcome & Per-Hop Difficulty Curve (Graph-Equal Balanced Accuracy, 40 Test Graphs × 10 Seeds, $T = 2.0$)

*(Boundary note: The primary long-hop macro-BA window uses $k \ge 12$, while `MixHop_Discrete`'s 6-layer receptive-field split uses $k \le 12$ vs. $k > 12$; $k = 12$ is included in both.)*

### `bottleneck_64` ($k \in \{4, 8, 12, 16, 20\}$, 2,400 test queries/seed; 40 graphs per bucket)
- **Primary Comparison (`Multiscale_ODE - Baseline_Damped_ODE`, macro-BA over $k \ge 12$ at fixed threshold $0.50$):** **`+0.1954`** (`95% CI [0.1788, 0.2142]`)
- `Baseline_Damped_ODE` (`1170` params, `64` NFEs): `k4=1.000, k8=1.000, k12=1.000, k16=0.907, k20=0.500` | `long_BA=0.8024 [0.7833, 0.8191]` | `AUROC=0.9135`, `AP=0.9427`, `CE=0.3235`, `Brier=0.0999`, `ECE=0.0893`
- `Multiscale_ODE` (`1166` params, `64` NFEs): `k4=1.000, k8=1.000, k12=1.000, k16=1.000, k20=0.994` | `long_BA=0.9978 [0.9934, 1.0000]` | `AUROC=1.0000`, `AP=1.0000`, `CE=0.0250`, `Brier=0.0029`, `ECE=0.0230`
- `Unconstrained_Multiscale_ODE` (`1166` params, `64` NFEs): `long_BA=1.0000 [1.0000, 1.0000]` | `AUROC=1.0000`, `AP=1.0000`, `ECE=0.0016`
- `MixHop_Discrete` (`1162` params, `12` NFEs, distinct compute): `k4=1.000, k8=1.000, k12=1.000, k16=0.500, k20=0.500` | `long_BA=0.6667`

### `bottleneck_128` ($k \in \{4, 8, 12, 16, 20, 24\}$, 2,880 test queries/seed; 40 graphs per bucket)
- **Primary Comparison (`Multiscale_ODE - Baseline_Damped_ODE`, macro-BA over $k \ge 12$ at fixed threshold $0.50$):** **`+0.1930`** (`95% CI [0.1804, 0.2046]`)
- `Baseline_Damped_ODE`: `k4=1.000, k8=1.000, k12=1.000, k16=0.983, k20=0.500, k24=0.500` | `long_BA=0.7456 [0.7414, 0.7487]` | `AUROC=0.8446`, `AP=0.8897`, `CE=0.4123`, `Brier=0.1355`, `ECE=0.0594`
- `Multiscale_ODE`: `k4=1.000, k8=1.000, k12=1.000, k16=1.000, k20=1.000, k24=0.755` | `long_BA=0.9386 [0.9264, 0.9503]` | `AUROC=0.9999`, `AP=0.9999`, `CE=0.1156`, `Brier=0.0285`, `ECE=0.0885`
- `Unconstrained_Multiscale_ODE`: `long_BA=1.0000 [1.0000, 1.0000]` | `AUROC=1.0000`, `AP=1.0000`, `ECE=0.0013`
- `MixHop_Discrete` (`12` NFEs): `k4=1.000, k8=1.000, k12=1.000, k16=0.500, k20=0.500, k24=0.500` | `long_BA=0.6250`

### Stratified `MixHop_Discrete` Metrics (Pooled ECE Cancellation Disclosure)
`MixHop_Discrete`'s pooled ECE (`0.0029` on `N=64`, `0.0027` on `N=128`) is a **cancellation artifact** of pooling two poorly calibrated strata, and its pooled AUROC (`0.8000` / `0.7500`) reflects its covered query fraction $f$ ($0.5 + 0.5f$ for $f=0.6$ and $0.5$):

| Dataset | Stratum | $n$ (prev=0.50) | AUROC | AP | 10-Bin ECE | Unique Probs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `bottleneck_64` | Within receptive field ($k \le 12$) | `14,400` | `1.0000` | `1.0000` | `0.1451` | `562` |
| `bottleneck_64` | Beyond receptive field ($k > 12$) | `9,600` | `0.5000` | `0.5000` | `0.2128` | `10` |
| `bottleneck_128` | Within receptive field ($k \le 12$) | `14,400` | `1.0000` | `1.0000` | `0.1688` | `565` |
| `bottleneck_128` | Beyond receptive field ($k > 12$) | `14,400` | `0.5000` | `0.5000` | `0.1653` | `10` |

### Threshold Robustness Check on Primary Long-Hop BA ($k \ge 12$)
*(Robustness check only; `0.50` remains the pre-specified headline threshold.)*
- `bottleneck_64`: `0.40: +0.1814` | `0.45: +0.1867` | **`0.50: +0.1954`** | `0.55: +0.2085` | `0.60: +0.2244`
- `bottleneck_128`: `0.40: +0.2092` | `0.45: +0.2006` | **`0.50: +0.1930`** | `0.55: +0.1857` | `0.60: +0.1811`

### Pre-Fix vs. Post-Fix Tie-Handling Corrections (Secondary Metrics; Primary BA & Rankings Unchanged)
| Dataset | Model | Pre-Fix AUROC → Post-Fix AUROC | Pre-Fix AP → Post-Fix AP |
| :--- | :--- | :---: | :---: |
| `bottleneck_64` | `MixHop_Discrete` | `0.7997 → 0.8000` | `0.8615 → 0.8522` |
| `bottleneck_128` | `Baseline_Damped_ODE` | `0.8450 → 0.8446` | `0.8942 → 0.8897` |
| `bottleneck_128` | `MixHop_Discrete` | `0.7497 → 0.7500` | `0.8205 → 0.8090` |

*(Unrounded `compute_binary_metrics` verified against `sklearn.metrics.roc_auc_score` and `average_precision_score` across 20 randomized tied cases and all real pooled + per-hop predictions with max difference `< 1e-12`.)*

## 2. Perturbation Robustness (Per-Coordinate $\sigma$, 20 Draws)
- **Noise-to-Signal Norm Ratio & Width Confound:** Every clean input $X$ is strictly one-hot at the source node ($\|X\|_2 = 1.0$ for all queries). Per-coordinate Gaussian noise $\sigma$ produces expected perturbation norm $\sigma\sqrt{N}$:
  - At $N = 64$: $\sigma\sqrt{64} \in \{0.008, 0.080, 0.400, 0.800\}$ for $\sigma \in \{10^{-3}, 10^{-2}, 5\times 10^{-2}, 10^{-1}\}$.
  - At $N = 128$: $\sigma\sqrt{128} \in \{0.011, 0.113, 0.566, 1.131\}$.
  - Because fixed per-coordinate $\sigma$ yields $\sqrt{2}\times$ the expected noise norm ($2\times$ total noise energy $\sigma^2 N$) at $N=128$ relative to $N=64$ and the two query sets are unpaired ($24,000$ vs. $28,800$), **cross-width robustness comparisons at fixed $\sigma$ are excluded**; at $\sigma = 0.1$, noise norm ($0.80$–$1.13$) approaches or exceeds the unit signal.
- **CI Scope & Reproducibility Gap:** Reported 95% CIs include **both graph-instance ($40$) and training-seed ($10$) variation** via the two-way crossed bootstrap, and are **conditional on the 20 perturbation draws** averaged within each `(graph, seed)` cell. Clean per-query predictions are persisted in `per_query_predictions.csv.gz`; draw-level perturbed predictions were aggregated in-memory rather than persisted per draw, so perturbation metrics require re-running `run_v2_evaluation.py`.

## 3. Figures
- [fig1_difficulty_curve_ba_vs_hop.png](figures/fig1_difficulty_curve_ba_vs_hop.png)
- [fig2_robustness_vs_noise.png](figures/fig2_robustness_vs_noise.png)
- [fig3_calibration_reliability.png](figures/fig3_calibration_reliability.png)

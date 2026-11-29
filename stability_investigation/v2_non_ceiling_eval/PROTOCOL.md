# Frozen Evaluation Protocol: V2 Non-Ceiling Graph Propagation Study

**Version:** `v2_non_ceiling_eval` (Isolated from original Gate 3 results)  
**Status:** FROZEN PRIOR TO FINAL TEST EVALUATION

---

## 1. Graph Families, Sizes, Hop Buckets, and Split Seeds

- **Graph Family:** Directed bottleneck graphs (`bottleneck_N`), consisting of two directed acyclic clusters of size $N/2$ connected by a single directed bridge edge $(N/2 - 1 \to N/2)$. To ensure structural feasibility of long hops up to $k=24$ while avoiding trivial separation:
  - Each cluster has a directed backbone chain $i \to i+1$ plus forward cross-edges $(i, j)$ ($j > i+1$) with probability $p_{\text{edge}} = 0.08$ (capped at span $j - i \le 4$ so shortest paths are not collapsed to $2$–$3$ hops).
- **Graph Sizes & Pre-Specified Hop Buckets:**
  - `N = 64`: $k \in \{4, 8, 12, 16, 20\}$
  - `N = 128`: $k \in \{4, 8, 12, 16, 20, 24\}$
- **Disjoint Graph-Instance Splits (Never Split by Query):**
  - **Pilot-only graphs:** seeds `50..59` (10 graphs)
  - **Training graphs:** seeds `1000..1019` (20 graphs per size)
  - **Validation graphs:** seeds `2000..2007` (8 graphs per size)
  - **Final Held-Out Test graphs:** seeds `3000..3039` (40 graphs per size; ensuring $\ge 30$ test graphs contain every reported hop bucket)
- **Query Sampling & Matched Negatives:**
  - Up to `6` positive pairs $(s, t)$ sampled **without replacement** per `(graph, hop_bucket)` cell.
  - Equal number of unreachable negative pairs $(s', t')$ matched per graph on source out-degree / target in-degree bins (specifically preferring cross-cluster or backward-within-cluster pairs so negatives are not trivially separable by a single degree cue).

---

## 2. Models, Capacity Matching, & Training Rules

- **Input Encoding:** $X \in \mathbb{R}^{N \times 1}$ one-hot at source node ($X_{s,0} = 1.0$, zero elsewhere), encoded via bias-free linear layer into $\mathbb{R}^{N \times d}$.
- **Readout & Loss:** Target node state $[z_t(T); \ln(\|z_t(T)\|_2 + 10^{-12})]$ passed to a 2-layer GELU MLP (2-class logits) under cross-entropy loss.
- **Comparators (Parameter-Matched within $\pm 0.5\%$):**
  - `Baseline_Damped_ODE`: $P$-only, $d=16$, readout hidden $32$ (`1,170` params), 16 RK4 steps (`64` NFEs/traj), fixed $d_{\text{eff}} = 1.50$ ($\alpha_{\min} = 0.50$).
  - `Multiscale_ODE`: $P_1=P, P_2=P^2$ ($\gamma_1=0.6, \gamma_2=0.4$), $d=12$, readout hidden $36$ (`1,166` params), 16 RK4 steps (`64` NFEs/traj), fixed $d_{\text{eff}} = 1.50$ ($\alpha_{\min} = 0.50$).
  - `Unconstrained_Multiscale_ODE`: Identical to `Multiscale_ODE` (`1,166` params, `64` NFEs/traj) with no spectral clamping and $d_{\text{eff}} = 0.0$.
  - `MixHop_Discrete`: 6-layer discrete $[P, P^2]$ (`1,162` params, `12` NFEs/traj; distinct compute budget).
- **Horizons:** $T = 2.0$ (primary finite-horizon regime for `N=64` and `N=128`) and $T = 4.0$ (secondary horizon-recovery check for `N=64`).
- **Training Schedule:** 15 epochs, Adam (`lr=5e-3`), fixed schedule (validation used as diagnostic only, not early stopping).
- **Initialization Seeds:** **10 seeds** (`0..9`) per `(model, size, horizon)`.

---

## 3. Metrics, Perturbation Protocol, & Statistical Analysis

- **Primary Outcome:** Balanced Accuracy $\text{BA}_{g,k} = \frac{1}{2}(\text{sensitivity}_{g,k} + \text{specificity}_{g,k})$ at fixed probability threshold $0.5$.
- **Primary Comparison:** `Multiscale_ODE - Baseline_Damped_ODE` macro-averaged $\text{BA}$ over long-hop buckets ($k \ge 12$). All other comparisons/metrics are secondary.
- **Full Metric Suite (Global & Per-Hop):** Accuracy, Balanced Accuracy, Precision, Recall, F1, Specificity, Confusion Matrix, AUROC, AP (PR-AUC), Cross-Entropy, Brier Score, and 10-bin Equal-Mass ECE. Both graph-equal macro averages and pooled query-weighted scores reported.
- **Perturbation Protocol (Separate from ODE Trajectory Contraction):**
  - Absolute Gaussian input noise $\delta_x \sim \mathcal{N}(0, \sigma^2 I)$ at $\sigma \in \{0, 10^{-3}, 10^{-2}, 5 \times 10^{-2}, 10^{-1}\}$, with **20 independent draws** per `(graph, seed)` cell (shared across models for paired comparison, separately seeded across cells).
  - Report perturbed Accuracy, perturbed BA, prediction flip rate, mean probability change, and mean logit sensitivity.
- **Uncertainty:** Two-way crossed cluster bootstrap (`2,000` resamples) over `(graph, seed)` pairs (resampling only graphs that contain a given hop bucket for hop-specific CIs).

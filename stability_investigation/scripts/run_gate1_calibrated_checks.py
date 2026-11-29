"""
Calibrated Pre-Gate-3 Checks:
1. Tree-NeighborsMatch (r=3, C=8, 1024 train / 256 test) with exact +-5% parameter match
   (Multiscale_ODE node_dim=26 -> 4,280 params vs MixHop_Discrete 4,168 params, +2.7%)
   and calibrated fixed damping d_eff = 1.0 + alpha_target for alpha_target in {0.05, 0.25, 0.50, 1.00}
   plus Unconstrained (d_eff=0.0, no bounded_weight).
2. Expanded Bottleneck_64 Replication at T=2.0: 12 train graphs, 30 test graphs, 5 seeds,
   with exact hop-12 counts, frozen mu2_hat, perturbation ratios, and two-way bootstrap 95% CI.
"""

import sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from external_validation.src.models import bounded_weight, explicit_rk4_step
from stability_investigation.scripts.run_gate1_pilot import (
    generate_tree_neighbors_match,
    generate_scaled_bottleneck,
    sample_hop_queries,
    PilotBaselineODE,
    PilotMultiscaleODE,
    PilotMixHopDiscrete,
    audit_trained_checkpoint,
    count_params,
)
from stability_investigation.scripts.run_pre_gate3_checks import measure_perturbation_stability


class CalibratedMultiscaleODE(PilotMultiscaleODE):
    """Multiscale_ODE with exact fixed damping d_eff = 1.0 + alpha_target (no softplus shift)."""
    def __init__(self, in_dim: int, node_dim: int, num_classes: int, alpha_target: float,
                 gamma1: float = 0.6, gamma2: float = 0.4, steps: int = 16, horizon: float = 4.0):
        super().__init__(in_dim, node_dim, num_classes, gamma1, gamma2, steps, horizon,
                         damping_offset=1.0 + alpha_target, constrained=True)
        self.alpha_target = alpha_target

    def field_parameters(self):
        d_fixed = torch.full((self.node_dim,), 1.0 + self.alpha_target)
        return (bounded_weight(self.w11.weight), bounded_weight(self.w12.weight),
                bounded_weight(self.w21.weight), bounded_weight(self.w22.weight), d_fixed)


def main():
    print("=== Calibrated Pre-Gate-3 Checks ===")

    # -----------------------------------------------------------------------
    # 1. Tree-NeighborsMatch r=3: Calibrated Margin Sweep (+-5% param match)
    # -----------------------------------------------------------------------
    print("\n[1] Tree-NeighborsMatch r=3 Calibrated Margin Sweep (1024 train / 256 test, seed=0):")
    seen_sigs = set()
    def make_disjoint_balanced_trees(per_class: int, base_seed: int):
        buckets = {c: [] for c in range(8)}
        s = base_seed
        while any(len(v) < per_class for v in buckets.values()):
            item = generate_tree_neighbors_match(3, seed=s)
            s += 1
            sig = (tuple(item["x"][7:, :8].argmax(dim=1).tolist()), item["label"])
            if sig in seen_sigs:
                continue
            lbl = item["label"]
            if len(buckets[lbl]) < per_class:
                seen_sigs.add(sig)
                buckets[lbl].append(item)
        return [x for c in range(8) for x in buckets[c]]

    train_trees = make_disjoint_balanced_trees(128, 10000)
    test_trees = make_disjoint_balanced_trees(32, 50000)
    P_tree = train_trees[0]["operator_P"]
    X_tr = torch.stack([t["x"] for t in train_trees])
    Y_tr = torch.tensor([t["label"] for t in train_trees], dtype=torch.long)
    T_tr = torch.zeros(len(train_trees), dtype=torch.long)
    X_te = torch.stack([t["x"] for t in test_trees])
    Y_te = torch.tensor([t["label"] for t in test_trees], dtype=torch.long)
    T_te = torch.zeros(len(test_trees), dtype=torch.long)

    tree_specs = [
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(16, 16, 8, num_layers=6)),
        ("Multiscale_alpha=1.00", 64, lambda: CalibratedMultiscaleODE(16, 26, 8, alpha_target=1.00)),
        ("Multiscale_alpha=0.50", 64, lambda: CalibratedMultiscaleODE(16, 26, 8, alpha_target=0.50)),
        ("Multiscale_alpha=0.25", 64, lambda: CalibratedMultiscaleODE(16, 26, 8, alpha_target=0.25)),
        ("Multiscale_alpha=0.05", 64, lambda: CalibratedMultiscaleODE(16, 26, 8, alpha_target=0.05)),
        ("Unconstrained_Multiscale", 64, lambda: PilotMultiscaleODE(16, 26, 8, steps=16, horizon=4.0, constrained=False)),
    ]

    for mname, nfe, make_fn in tree_specs:
        torch.manual_seed(0)
        model = make_fn()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        curve = []
        for ep in range(1, 121):
            model.train()
            opt.zero_grad()
            loss = F.cross_entropy(model(P_tree, X_tr, T_tr), Y_tr)
            loss.backward(); opt.step()
            if ep in (30, 60, 90, 120):
                model.eval()
                with torch.no_grad():
                    tr_acc = float((model(P_tree, X_tr, T_tr).argmax(-1) == Y_tr).float().mean().item())
                    te_acc = float((model(P_tree, X_te, T_te).argmax(-1) == Y_te).float().mean().item())
                curve.append(f"ep{ep}:{tr_acc:.3f}/{te_acc:.3f}")
        msg = f"  {mname:24s} (p={count_params(model):4d}, NFE={nfe:2d}): " + " | ".join(curve)
        if hasattr(model, "field_parameters"):
            ck = audit_trained_checkpoint(model, P_tree, X_te[:1])
            st = measure_perturbation_stability(model, P_tree, P_tree.shape[0], sigma=1e-2)
            msg += f" | d_eff={ck['d_eff_min']}, mu2_hat={ck['mu2_hat']}, pert={st['pert_ratio']}"
        print(msg, flush=True)

    # -----------------------------------------------------------------------
    # 2. Expanded Bottleneck_64 Replication at T=2.0 (12 train, 30 test, 5 seeds)
    # -----------------------------------------------------------------------
    print("\n[2] Expanded Bottleneck_64 Replication at T=2.0 (12 train graphs, 30 test graphs, 5 seeds):")
    tr_insts = [(generate_scaled_bottleneck(32, 0.15, 100 + i), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, 100 + i)[0], [4, 8, 12], 8, 100 + i)) for i in range(12)]
    te_insts = [(generate_scaled_bottleneck(32, 0.15, 200 + i), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, 200 + i)[0], [4, 8, 12], 8, 200 + i)) for i in range(30)]

    te_hop_counts = Counter(q["hop"] for _, qs in te_insts for q in qs if q["label"] == 1)
    te_lbl_counts = Counter(q["label"] for _, qs in te_insts for q in qs)
    print(f"  Test label counts: {dict(te_lbl_counts)}, Positive hop counts: {dict(sorted(te_hop_counts.items()))}")

    syn_specs = [
        ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(1, 16, 2, steps=16, horizon=2.0)),
        ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=True)),
        ("Unconstrained_Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=False)),
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(1, 8, 2, num_layers=6)),
    ]

    per_graph_seed_acc = {}
    for mname, nfe, make_fn in syn_specs:
        g_s_acc = np.zeros((30, 5))
        seed_losses, seed_h12 = [], []
        mu2_hats, pert_ratios = [], []
        for seed in range(5):
            torch.manual_seed(seed)
            model = make_fn()
            opt = torch.optim.Adam(model.parameters(), lr=5e-3)
            for ep in range(15):
                model.train()
                for (G, P), qs in tr_insts:
                    N = G.number_of_nodes()
                    x_in = torch.zeros(len(qs), N, 1)
                    for qi, q in enumerate(qs):
                        x_in[qi, q["source"], 0] = 1.0
                    tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                    lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                    opt.zero_grad()
                    loss = F.cross_entropy(model(P, x_in, tgts), lbls)
                    loss.backward(); opt.step()
            model.eval()
            tot_l, tot_n, h12_c, h12_n = 0.0, 0, 0, 0
            with torch.no_grad():
                for gi, ((G, P), qs) in enumerate(te_insts):
                    N = G.number_of_nodes()
                    x_in = torch.zeros(len(qs), N, 1)
                    for qi, q in enumerate(qs):
                        x_in[qi, q["source"], 0] = 1.0
                    tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                    lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                    logits = model(P, x_in, tgts)
                    tot_l += float(F.cross_entropy(logits, lbls, reduction="sum").item())
                    tot_n += len(qs)
                    preds = logits.argmax(dim=-1)
                    g_s_acc[gi, seed] = float((preds == lbls).float().mean().item())
                    for qi, q in enumerate(qs):
                        if q["label"] == 1 and q["hop"] == 12:
                            h12_c += int(preds[qi].item() == 1)
                            h12_n += 1
            seed_losses.append(tot_l / tot_n)
            seed_h12.append(h12_c / h12_n if h12_n > 0 else float("nan"))
            if hasattr(model, "field_parameters"):
                G0, P0 = te_insts[0][0]
                x0 = torch.zeros(1, G0.number_of_nodes(), 1); x0[0, 0, 0] = 1.0
                mu2_hats.append(audit_trained_checkpoint(model, P0, x0)["mu2_hat"])
                pert_ratios.append(measure_perturbation_stability(model, P0, G0.number_of_nodes(), sigma=1e-2)["pert_ratio"])

        per_graph_seed_acc[mname] = g_s_acc
        graph_means = g_s_acc.mean(axis=1)
        seed_means = g_s_acc.mean(axis=0)
        print(f"  {mname:28s} (p={count_params(make_fn()):4d}, NFE={nfe:2d}): acc={g_s_acc.mean():.4f} (SD_g={graph_means.std(ddof=1):.4f}, SD_s={seed_means.std(ddof=1):.4f}), h12_rec={np.mean(seed_h12):.4f}, loss={np.mean(seed_losses):.4f}", flush=True)
        if mu2_hats:
            print(f"    -> frozen mu2_hat={mu2_hats}, pert_ratio={pert_ratios}", flush=True)

    D = per_graph_seed_acc["Multiscale_ODE"] - per_graph_seed_acc["Baseline_Damped_ODE"]
    rng = np.random.default_rng(42)
    boot_deltas = []
    for _ in range(2000):
        g_idx = rng.integers(0, 30, size=30)
        s_idx = rng.integers(0, 5, size=5)
        boot_deltas.append(D[np.ix_(g_idx, s_idx)].mean())
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    print(f"\n  Paired Delta (Multiscale_ODE - Baseline_Damped_ODE, n_G=30, n_S=5): mean={D.mean():.4f}, two-way bootstrap 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]", flush=True)


if __name__ == "__main__":
    main()

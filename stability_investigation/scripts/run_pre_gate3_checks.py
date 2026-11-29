"""
Pre-Gate-3 Checks:
1. Bottleneck_64 at T=2.0 (12 train, 10 test graphs, 5 seeds):
   - Baseline_Damped_ODE (64 NFE), Multiscale_ODE (64 NFE), Unconstrained_Multiscale_ODE (64 NFE),
     and MixHop_Discrete (12 NFE, distinct compute budget).
   - Per-graph paired outcomes (10 test graphs x 5 seeds), graph-level & seed-level SDs,
     paired difference Delta (Multiscale_ODE - Baseline_Damped_ODE) with 95% graph-bootstrap CI.
   - Perturbation/stability metrics (initial-state perturbation ratio at sigma=1e-2, divergence count)
     and frozen-checkpoint analytical mu2_hat vs local autograd diagnostic.
2. Tree-NeighborsMatch (r=3, C=8, 1024 train / 256 test, zero signature overlap) with
   parameter-matched (~4,100 params) ODEs vs MixHop_Discrete, logging training curves at ep 30/60/90/120.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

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


def measure_perturbation_stability(model, P, N: int, sigma: float = 1e-2) -> dict:
    """Measure trajectory contraction/expansion ratio ||z1(T)-z2(T)|| / ||z1(0)-z2(0)|| under sigma perturbation."""
    if not hasattr(model, "vector_field"):
        return {"pert_ratio": None, "diverged": False}
    model.eval()
    with torch.no_grad():
        params = model.field_parameters()
        source = torch.zeros(1, N, model.node_dim)
        source[0, 0, 0] = 1.0
        field = model.vector_field(P, source, params)
        torch.manual_seed(999)
        z1 = source.clone()
        delta0 = sigma * torch.randn_like(z1)
        z2 = z1 + delta0
        d0 = float(torch.linalg.vector_norm(delta0).item())
        dt = model.horizon / model.steps
        from external_validation.src.models import explicit_rk4_step
        for k in range(model.steps):
            z1 = explicit_rk4_step(field, k * dt, z1, dt)
            z2 = explicit_rk4_step(field, k * dt, z2, dt)
        if not torch.isfinite(z1).all() or not torch.isfinite(z2).all():
            return {"pert_ratio": float("inf"), "diverged": True}
        dT = float(torch.linalg.vector_norm(z1 - z2).item())
        return {"pert_ratio": round(dT / (d0 + 1e-12), 6), "diverged": bool(dT > 1e3 * (d0 + 1e-12))}


def main():
    print("=== Pre-Gate-3 Checks ===")

    # -----------------------------------------------------------------------
    # Check 1: Bottleneck_64 at T=2.0 (12 train, 10 test graphs, 5 seeds)
    # -----------------------------------------------------------------------
    print("\n[Check 1] Bottleneck_64 at T=2.0 (12 train graphs, 10 test graphs, 5 seeds):")
    tr_insts = [(generate_scaled_bottleneck(32, 0.15, 100 + i), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, 100 + i)[0], [4, 8, 12], 8, 100 + i)) for i in range(12)]
    te_insts = [(generate_scaled_bottleneck(32, 0.15, 200 + i), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, 200 + i)[0], [4, 8, 12], 8, 200 + i)) for i in range(10)]

    specs = [
        ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(1, 16, 2, steps=16, horizon=2.0)),
        ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=True)),
        ("Unconstrained_Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=False)),
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(1, 8, 2, num_layers=6)),
    ]

    # Store per-graph x per-seed accuracies: [model][graph_idx, seed_idx]
    per_graph_seed_acc = {}
    per_graph_seed_h12 = {}

    for mname, nfe, make_fn in specs:
        g_s_acc = np.zeros((10, 5))
        g_s_h12 = np.full((10, 5), np.nan)
        seed_losses = []
        mu2_hats, local_eigs, pert_ratios, div_flags = [], [], [], []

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
            tot_l, tot_n = 0.0, 0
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
                    h12_mask = [qi for qi, q in enumerate(qs) if q["label"] == 1 and q["hop"] == 12]
                    if h12_mask:
                        g_s_h12[gi, seed] = float((preds[h12_mask] == 1).float().mean().item())
            seed_losses.append(tot_l / tot_n)

            if hasattr(model, "field_parameters"):
                G0, P0 = te_insts[0][0]
                x0 = torch.zeros(1, G0.number_of_nodes(), 1); x0[0, 0, 0] = 1.0
                ck = audit_trained_checkpoint(model, P0, x0)
                st = measure_perturbation_stability(model, P0, G0.number_of_nodes(), sigma=1e-2)
                mu2_hats.append(ck["mu2_hat"])
                local_eigs.append(ck["local_lambda_max"])
                pert_ratios.append(st["pert_ratio"])
                div_flags.append(st["diverged"])

        per_graph_seed_acc[mname] = g_s_acc
        per_graph_seed_h12[mname] = g_s_h12
        graph_means = g_s_acc.mean(axis=1)
        seed_means = g_s_acc.mean(axis=0)
        print(f"  {mname:28s} (p={count_params(make_fn()):4d}, NFE={nfe:2d}):")
        print(f"    overall_acc={g_s_acc.mean():.4f} | SD_graph={graph_means.std(ddof=1):.4f}, SD_seed={seed_means.std(ddof=1):.4f}, loss={np.mean(seed_losses):.4f}")
        print(f"    per-graph acc (mean over 5 seeds): {[round(float(x), 3) for x in graph_means]}")
        if mu2_hats:
            print(f"    frozen mu2_hat={mu2_hats}, local_lambda_max={local_eigs}, pert_ratio(sigma=1e-2)={pert_ratios}, diverged={any(div_flags)}")

    # Paired difference Delta = Multiscale_ODE - Baseline_Damped_ODE (graph-level & two-way bootstrap CI)
    D = per_graph_seed_acc["Multiscale_ODE"] - per_graph_seed_acc["Baseline_Damped_ODE"]
    rng = np.random.default_rng(42)
    boot_deltas = []
    for _ in range(2000):
        g_idx = rng.integers(0, 10, size=10)
        s_idx = rng.integers(0, 5, size=5)
        boot_deltas.append(D[np.ix_(g_idx, s_idx)].mean())
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    print(f"\n  Paired Delta (Multiscale_ODE - Baseline_Damped_ODE): mean={D.mean():.4f}, two-way bootstrap 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]")

    # -----------------------------------------------------------------------
    # Check 2: Parameter-Matched Tree-NeighborsMatch (r=3, ~4,100 params)
    # -----------------------------------------------------------------------
    print("\n[Check 2] Parameter-Matched Tree-NeighborsMatch r=3 (1024 train, 256 test, ep 30/60/90/120):")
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

    matched_tree_specs = [
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(16, 16, 8, num_layers=6)),
        ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(16, 40, 8, steps=16, horizon=4.0)),
        ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(16, 28, 8, steps=16, horizon=4.0, constrained=True)),
        ("Unconstrained_Multiscale_ODE", 64, lambda: PilotMultiscaleODE(16, 28, 8, steps=16, horizon=4.0, constrained=False)),
    ]
    for mname, nfe, make_fn in matched_tree_specs:
        torch.manual_seed(0)
        model = make_fn()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        curve = []
        for ep in range(1, 121):
            model.train()
            opt.zero_grad()
            logits = model(P_tree, X_tr, T_tr)
            loss = F.cross_entropy(logits, Y_tr)
            loss.backward(); opt.step()
            if ep in (30, 60, 90, 120):
                model.eval()
                with torch.no_grad():
                    tr_acc = float((model(P_tree, X_tr, T_tr).argmax(-1) == Y_tr).float().mean().item())
                    te_acc = float((model(P_tree, X_te, T_te).argmax(-1) == Y_te).float().mean().item())
                curve.append(f"ep{ep}:tr={tr_acc:.3f}/te={te_acc:.3f}")
        print(f"  {mname:28s} (p={count_params(model):4d}, NFE={nfe:2d}): " + " | ".join(curve), flush=True)


if __name__ == "__main__":
    main()

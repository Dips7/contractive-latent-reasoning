"""
Gate 1 Focused Diagnostics:
1. Audit & learnability check for canonical Tree-NeighborsMatch (r=3, C=8, chance=0.125)
   with explicit permutation-hash split isolation (zero train/test overlap) and scaled training set (1024 trees).
2. Replicate bottleneck_64 (hops {4, 8, 12}, T in {2.0, 4.0}) with 12 train / 10 test graphs and 5 seeds,
   logging exact per-hop query counts, class balance, per-seed outcomes, and frozen-checkpoint mu2_hat.
"""

import sys
from pathlib import Path
from collections import Counter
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


def main():
    print("=== Gate 1 Focused Diagnostics ===")

    # 1. Tree-NeighborsMatch r=3 Audit & Learnability Check
    print("\n[1] Tree-NeighborsMatch r=3 Audit (C=8, in_dim=16, chance=0.125):")
    seen_sigs = set()
    def make_disjoint_balanced_trees(per_class: int, base_seed: int):
        buckets = {c: [] for c in range(8)}
        s = base_seed
        while any(len(v) < per_class for v in buckets.values()):
            item = generate_tree_neighbors_match(3, seed=s)
            s += 1
            # Unique signature of (blue_counts_per_leaf, target_label)
            sig = (tuple(item["x"][7:, :8].argmax(dim=1).tolist()), item["label"])
            if sig in seen_sigs:
                continue
            lbl = item["label"]
            if len(buckets[lbl]) < per_class:
                seen_sigs.add(sig)
                buckets[lbl].append(item)
        return [x for c in range(8) for x in buckets[c]]

    train_trees = make_disjoint_balanced_trees(128, 10000)  # 1024 total
    test_trees = make_disjoint_balanced_trees(32, 50000)    # 256 total
    print(f"    Train={len(train_trees)} (128/class), Test={len(test_trees)} (32/class), Zero signature overlap=True")

    P_tree = train_trees[0]["operator_P"]
    X_tr = torch.stack([t["x"] for t in train_trees])
    Y_tr = torch.tensor([t["label"] for t in train_trees], dtype=torch.long)
    T_tr = torch.zeros(len(train_trees), dtype=torch.long)
    X_te = torch.stack([t["x"] for t in test_trees])
    Y_te = torch.tensor([t["label"] for t in test_trees], dtype=torch.long)
    T_te = torch.zeros(len(test_trees), dtype=torch.long)

    for mname, nfe, make_fn in [
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(16, 16, 8, num_layers=6)),
        ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(16, 16, 8, steps=16, horizon=4.0)),
        ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(16, 12, 8, steps=16, horizon=4.0, constrained=True)),
    ]:
        torch.manual_seed(0)
        model = make_fn()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for ep in range(120):
            model.train()
            opt.zero_grad()
            loss = F.cross_entropy(model(P_tree, X_tr, T_tr), Y_tr)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tr_logits = model(P_tree, X_tr, T_tr)
            te_logits = model(P_tree, X_te, T_te)
            tr_acc = float((tr_logits.argmax(-1) == Y_tr).float().mean().item())
            te_acc = float((te_logits.argmax(-1) == Y_te).float().mean().item())
            te_loss = float(F.cross_entropy(te_logits, Y_te).item())
        print(f"    {mname:22s} (params={count_params(make_fn()):4d}, NFE={nfe:2d}): train_acc={tr_acc:.3f}, test_acc={te_acc:.3f}, test_loss={te_loss:.3f}")

    # 2. Bottleneck_64 Replication (12 train / 10 test graphs, 5 seeds)
    print("\n[2] Bottleneck_64 Replication (12 train graphs, 10 test graphs, hops={4, 8, 12}, 5 seeds):")
    tr_insts = [(generate_scaled_bottleneck(32, 0.15, 100 + i), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, 100 + i)[0], [4, 8, 12], 8, 100 + i)) for i in range(12)]
    te_insts = [(generate_scaled_bottleneck(32, 0.15, 200 + i), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, 200 + i)[0], [4, 8, 12], 8, 200 + i)) for i in range(10)]

    te_hop_counts = Counter(q["hop"] for _, qs in te_insts for q in qs if q["label"] == 1)
    te_lbl_counts = Counter(q["label"] for _, qs in te_insts for q in qs)
    print(f"    Test label counts: {dict(te_lbl_counts)}, Positive hop counts: {dict(sorted(te_hop_counts.items()))}")

    for horizon in (2.0, 4.0):
        print(f"\n  --- Horizon T={horizon} ---")
        specs = [
            ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(1, 16, 2, steps=16, horizon=horizon)),
            ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=horizon, constrained=True)),
        ]
        if horizon == 4.0:
            specs.append(("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(1, 8, 2, num_layers=6)))

        for mname, nfe, make_fn in specs:
            seed_accs, seed_losses, seed_h12 = [], [], []
            ckpt_mu2s = []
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
                all_c, all_l, all_n = 0, 0.0, 0
                h12_c, h12_n = 0, 0
                with torch.no_grad():
                    for (G, P), qs in te_insts:
                        N = G.number_of_nodes()
                        x_in = torch.zeros(len(qs), N, 1)
                        for qi, q in enumerate(qs):
                            x_in[qi, q["source"], 0] = 1.0
                        tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                        lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                        logits = model(P, x_in, tgts)
                        all_l += float(F.cross_entropy(logits, lbls, reduction="sum").item())
                        preds = logits.argmax(dim=-1)
                        all_c += int((preds == lbls).sum().item())
                        all_n += len(qs)
                        for qi, q in enumerate(qs):
                            if q["label"] == 1 and q["hop"] == 12:
                                h12_c += int(preds[qi].item() == 1)
                                h12_n += 1
                seed_accs.append(round(all_c / all_n, 4))
                seed_losses.append(round(all_l / all_n, 4))
                seed_h12.append(round(h12_c / h12_n if h12_n > 0 else float("nan"), 4))
                if hasattr(model, "field_parameters"):
                    G0, P0 = te_insts[0][0]
                    x0 = torch.zeros(1, G0.number_of_nodes(), 1); x0[0, 0, 0] = 1.0
                    ckpt_mu2s.append(audit_trained_checkpoint(model, P0, x0)["mu2_hat"])
            print(f"    {mname:22s} (p={count_params(make_fn()):4d}, NFE={nfe:2d}): acc={np.mean(seed_accs):.3f} {seed_accs}, h12_rec={np.mean(seed_h12):.3f} {seed_h12}, loss={np.mean(seed_losses):.4f}")
            if ckpt_mu2s:
                print(f"      -> Frozen ckpt mu2_hat across 5 seeds: {ckpt_mu2s}")


if __name__ == "__main__":
    main()

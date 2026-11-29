"""
Fast Untrained Control & Odd-Hop (k in {5, 9, 15, 21}) Magnitude Decay Check
on bottleneck_128 (40 test graphs x 10 seeds, T=2.0). No training required (~5 seconds).
"""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from external_validation.src.models import explicit_rk4_step
from stability_investigation.scripts.run_gate3_bottleneck_study import FixedAlphaMultiscaleODE
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import generate_v2_bottleneck, sample_matched_queries
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import two_way_bootstrap_ci


def measure_untrained_slopes(g2: float, te_insts: list, hops: list, seeds: list):
    nG, nS = len(te_insts), len(seeds)
    slope_mat = np.full((nG, nS), np.nan)
    norms_by_hop = {h: [] for h in hops}

    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        model = FixedAlphaMultiscaleODE(1, 12, 2, gamma1=1.0 - g2, gamma2=g2, steps=16, horizon=2.0, constrained=True, readout_hidden=36)
        model.eval()
        with torch.no_grad():
            for g_idx, inst in enumerate(te_insts):
                P, qs, N = inst["operator_P"], inst["queries"], inst["num_nodes"]
                x_in = torch.zeros(len(qs), N, 1)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] = 1.0
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                source = model.enc(x_in)
                field = model.vector_field(P, source, model.field_parameters())
                z = source.clone()
                dt = model.horizon / model.steps
                for k in range(model.steps):
                    z = explicit_rk4_step(field, k * dt, z, dt)
                t_states = z[torch.arange(len(qs)), tgts]
                nrms = torch.linalg.vector_norm(t_states, dim=-1).numpy()

                pos_k, pos_logn = [], []
                for qi, q in enumerate(qs):
                    if q["label"] == 1:
                        h = q["hop"]
                        val = float(nrms[qi])
                        norms_by_hop[h].append(val)
                        if val > 0:
                            pos_k.append(h); pos_logn.append(np.log10(val))
                if len(pos_k) >= 2:
                    slope_mat[g_idx, s_idx] = float(np.polyfit(pos_k, pos_logn, 1)[0])

    sm, sci = two_way_bootstrap_ci(slope_mat)
    meds = {str(h): float(np.median(norms_by_hop[h])) for h in hops}
    return {"slope_mean": sm, "slope_95ci": sci, "median_norms": meds}


def main():
    te_even = []
    te_odd = []
    even_hops = [4, 8, 12, 16, 20, 24]
    odd_hops = [5, 9, 15, 21]
    for s in range(3000, 3040):
        G, P = generate_v2_bottleneck(128, edge_prob=0.08, max_span=4, seed=s)
        te_even.append({"seed": s, "operator_P": P, "num_nodes": 128, "queries": sample_matched_queries(G, even_hops, max_per_hop=6, seed=s)})
        te_odd.append({"seed": s, "operator_P": P, "num_nodes": 128, "queries": sample_matched_queries(G, odd_hops, max_per_hop=6, seed=s)})

    seeds = list(range(10))
    out = {"even_untrained": {}, "odd_untrained": {}}
    print("=== Untrained Control (40 test graphs x 10 seeds, bottleneck_128, T=2.0) ===")
    for label, insts, hops in [("even_untrained", te_even, even_hops), ("odd_untrained", te_odd, odd_hops)]:
        print(f"\n[{label}] hops={hops}:")
        for g2 in (0.0, 0.2, 0.4, 0.6):
            r = measure_untrained_slopes(g2, insts, hops, seeds)
            out[label][f"g2={g2:.1f}"] = r
            print(f"  g2={g2:.1f}: slope={r['slope_mean']:.4f} {r['slope_95ci']} | meds={ {k: f'{v:.2e}' for k,v in r['median_norms'].items()} }")

    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_untrained_and_odd_hops.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()

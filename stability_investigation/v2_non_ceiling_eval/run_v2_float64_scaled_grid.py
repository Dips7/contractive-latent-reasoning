"""
Float64 Scaled-Clamp Grid Completion (bottleneck_128, 40 test graphs x 10 seeds, T=2.0):
Runs s in {1.5, 2.0} at gamma2 in {0.0, 0.2} with d_eff = s^2 + 0.50 (alpha_min = 0.50),
verifying c_max <= s^2 across all 10 checkpoints.
"""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics, two_way_bootstrap_ci
from stability_investigation.v2_non_ceiling_eval.run_v2_float64_scaled_clamp import ScaledClampMultiscaleODE64


def run_grid_cell(name: str, g2: float, s: float, tr_insts, te_insts, hops, seeds):
    d_eff = s * s + 0.5
    nG, nS = len(te_insts), len(seeds)
    ba_long_mat = np.full((nG, nS), np.nan)
    slope_mat = np.full((nG, nS), np.nan)
    norms_by_hop = {h: [] for h in hops}
    c_vals = []

    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        model = ScaledClampMultiscaleODE64(
            1, 12, 2, gamma1=1.0 - g2, gamma2=g2, steps=16, horizon=2.0,
            constrained=True, clamp_s=s, d_val=d_eff, readout_hidden=36
        ).to(torch.float64)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        for ep in range(15):
            model.train()
            for inst in tr_insts:
                P = inst["operator_P"].to(torch.float64)
                qs, N = inst["queries"], inst["num_nodes"]
                x_in = torch.zeros(len(qs), N, 1, dtype=torch.float64)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] = 1.0
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                opt.zero_grad()
                F.cross_entropy(model(P, x_in, tgts), lbls).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            w11, w12, w21, w22, _ = model.field_parameters()
            s11 = float(torch.linalg.matrix_norm(w11, ord=2))
            s12 = float(torch.linalg.matrix_norm(w12, ord=2))
            s21 = float(torch.linalg.matrix_norm(w21, ord=2))
            s22 = float(torch.linalg.matrix_norm(w22, ord=2))
            c_vals.append(model.gamma1 * s11 * s12 + model.gamma2 * s21 * s22)

            for g_idx, inst in enumerate(te_insts):
                P = inst["operator_P"].to(torch.float64)
                qs, N = inst["queries"], inst["num_nodes"]
                x_in = torch.zeros(len(qs), N, 1, dtype=torch.float64)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] = 1.0
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                lbls_np = np.array([q["label"] for q in qs], dtype=int)
                hops_np = np.array([q["hop"] for q in qs], dtype=int)
                logits, nrms = model.forward_with_norms(P, x_in, tgts)
                probs = F.softmax(logits, dim=-1)[:, 1].numpy()
                nrms_np = nrms.numpy()

                long_bas, pos_k, pos_logn = [], [], []
                for h in hops:
                    mask = (hops_np == h)
                    ba_gh = compute_binary_metrics(lbls_np[mask], probs[mask])["ba"]
                    if h >= 12:
                        long_bas.append(ba_gh)
                    for val in nrms_np[mask & (lbls_np == 1)]:
                        norms_by_hop[h].append(float(val))
                        pos_k.append(h)
                        pos_logn.append(np.log10(val))
                ba_long_mat[g_idx, s_idx] = float(np.mean(long_bas))
                slope_mat[g_idx, s_idx] = float(np.polyfit(pos_k, pos_logn, 1)[0])

    long_m, long_ci = two_way_bootstrap_ci(ba_long_mat)
    slope_m, slope_ci = two_way_bootstrap_ci(slope_mat)
    med_norms = {str(h): float(np.median(norms_by_hop[h])) for h in hops}
    c_max = float(np.max(c_vals))
    assert c_max <= s * s + 1e-9, f"Certificate violated: c_max={c_max} > s^2={s*s}"
    res = {
        "long_BA_mean": long_m,
        "long_BA_95ci": long_ci,
        "decay_slope_log10_per_hop": {"mean": slope_m, "ci95": slope_ci},
        "median_norm_by_hop": med_norms,
        "c_mean": float(np.mean(c_vals)),
        "c_max": c_max,
    }
    print(f"  {name:34s}: long_BA={long_m:.4f} {long_ci} | slope={slope_m:.4f} {slope_ci} | c_mean={res['c_mean']:.3f} c_max={c_max:.3f} | k24={med_norms['24']:.2e}", flush=True)
    return res


def main():
    datasets, _ = build_datasets()
    tr, te = datasets["bottleneck_128"]["train"], datasets["bottleneck_128"]["test"]
    hops, seeds = [4, 8, 12, 16, 20, 24], list(range(10))
    print("=== Float64 Scaled-Clamp Grid (g2 in {0.0, 0.2}, s in {1.5, 2.0}) ===", flush=True)
    out = {"dtype": "float64"}
    for g2 in (0.0, 0.2):
        for s in (1.5, 2.0):
            key = f"ScaledClamp_g2={g2:.1f}_s={s:.1f}"
            out[key] = run_grid_cell(key, g2, s, tr, te, hops, seeds)

    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_float64_scaled_grid.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

"""
Float64 Extra Controls (bottleneck_128, 40 test graphs x 10 seeds, T=2.0):
1. Baseline_eps1e-12 (d=16, clamped, d_eff=1.5) -> fills in fp64 slope & medians
2. Unconstrained_g2=0.0 (d=12, g2=0.0, d_eff=0.0, unclamped) -> apples-to-apples for g2=0.0
3. Trained weight spectral norms & c for Unclamped d=1.5 and Unconstrained g2=0.4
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
from stability_investigation.v2_non_ceiling_eval.run_v2_float64_trained_and_deconfound import (
    FlexEpsBaselineODE64,
    NormMultiscaleODE64,
    run_full_model,
)


def measure_unclamped_norms(name: str, make_fn, tr_insts, seeds):
    specs = {"s11": [], "s12": [], "s21": [], "s22": [], "c": []}
    for seed in seeds:
        torch.manual_seed(seed)
        model = make_fn().to(torch.float64)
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
        with torch.no_grad():
            w11, w12, w21, w22, _ = model.field_parameters()
            s11 = float(torch.linalg.matrix_norm(w11, ord=2))
            s12 = float(torch.linalg.matrix_norm(w12, ord=2))
            s21 = float(torch.linalg.matrix_norm(w21, ord=2))
            s22 = float(torch.linalg.matrix_norm(w22, ord=2))
            specs["s11"].append(s11); specs["s12"].append(s12)
            specs["s21"].append(s21); specs["s22"].append(s22)
            specs["c"].append(model.gamma1 * s11 * s12 + model.gamma2 * s21 * s22)
    summary = {k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in specs.items()}
    print(f"  {name:30s}: s11={summary['s11']['mean']:.2f}, s12={summary['s12']['mean']:.2f}, s21={summary['s21']['mean']:.2f}, s22={summary['s22']['mean']:.2f}, c={summary['c']['mean']:.2f} (max {summary['c']['max']:.2f})", flush=True)
    return summary


def main():
    datasets, _ = build_datasets()
    tr, te = datasets["bottleneck_128"]["train"], datasets["bottleneck_128"]["test"]
    hops, seeds = [4, 8, 12, 16, 20, 24], list(range(10))

    print("=== Float64 Extra Controls ===", flush=True)
    out = {"dtype": "float64"}
    out["Baseline_eps1e-12"] = run_full_model("Baseline_eps1e-12 (d=16)", lambda: FlexEpsBaselineODE64(1, 16, 2, steps=16, horizon=2.0, eps=1e-12), tr, te, hops, seeds)
    out["Unconstrained_g2=0.0"] = run_full_model("Unconstrained (d=12, g2=0.0)", lambda: NormMultiscaleODE64(1, 12, 2, gamma1=1.0, gamma2=0.0, steps=16, horizon=2.0, constrained=False, d_val=0.0, clamp_weights=False, readout_hidden=36), tr, te, hops, seeds)
    out["weight_norms"] = {
        "Unconstrained_g2=0.0": measure_unclamped_norms("Unconstrained g2=0.0", lambda: NormMultiscaleODE64(1, 12, 2, gamma1=1.0, gamma2=0.0, steps=16, horizon=2.0, constrained=False, d_val=0.0, clamp_weights=False, readout_hidden=36), tr, seeds),
        "Unclamped_d1.5_g2=0.4": measure_unclamped_norms("Unclamped d=1.5 g2=0.4", lambda: NormMultiscaleODE64(1, 12, 2, gamma1=0.6, gamma2=0.4, steps=16, horizon=2.0, constrained=False, d_val=1.5, clamp_weights=False, readout_hidden=36), tr, seeds),
        "Unconstrained_g2=0.4": measure_unclamped_norms("Unconstrained g2=0.4", lambda: NormMultiscaleODE64(1, 12, 2, gamma1=0.6, gamma2=0.4, steps=16, horizon=2.0, constrained=False, d_val=0.0, clamp_weights=False, readout_hidden=36), tr, seeds),
    }

    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_float64_extra_controls.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

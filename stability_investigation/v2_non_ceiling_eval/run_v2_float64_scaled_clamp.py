"""
Float64 Scaled-Clamp Control (bottleneck_128, 40 test graphs x 10 seeds, T=2.0):
Clamps each weight matrix B_{m,1}, B_{m,2} to spectral norm <= s and sets
d_eff = s^2 + 0.50 so alpha_min = 0.50 remains certified across all s in {1.0, 1.5, 2.0}.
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

from external_validation.src.models import explicit_rk4_step, bounded_weight
from stability_investigation.scripts.run_gate3_bottleneck_study import FixedAlphaMultiscaleODE
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics, two_way_bootstrap_ci


def scaled_bounded_weight(W: torch.Tensor, s: float) -> torch.Tensor:
    return s * bounded_weight(W / s)


class ScaledClampMultiscaleODE64(FixedAlphaMultiscaleODE):
    def __init__(self, *args, clamp_s: float = 1.0, d_val: float = 1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.clamp_s = clamp_s
        self.d_val = d_val

    def field_parameters(self):
        dt = self.w11.weight.dtype
        dv = self.w11.weight.device
        d_fixed = torch.full((self.node_dim,), self.d_val, dtype=dt, device=dv)
        return (
            scaled_bounded_weight(self.w11.weight, self.clamp_s),
            scaled_bounded_weight(self.w12.weight, self.clamp_s),
            scaled_bounded_weight(self.w21.weight, self.clamp_s),
            scaled_bounded_weight(self.w22.weight, self.clamp_s),
            d_fixed,
        )

    def forward_with_norms(self, P, x_in, target_nodes):
        source = self.enc(x_in)
        field = self.vector_field(P, source, self.field_parameters())
        z = source.clone()
        dt = self.horizon / self.steps
        for k in range(self.steps):
            z = explicit_rk4_step(field, k * dt, z, dt)
        t_states = z[torch.arange(z.shape[0], device=z.device), target_nodes]
        norm = torch.linalg.vector_norm(t_states, dim=-1, keepdim=True)
        logits = self.readout(torch.cat([t_states, torch.log(norm + 1e-12)], dim=-1))
        return logits, norm.squeeze(-1)


def run_scaled(name: str, make_fn, tr_insts, te_insts, hops, seeds):
    nG, nS = len(te_insts), len(seeds)
    ba_long_mat = np.full((nG, nS), np.nan)
    ba_hop_mat = {h: np.full((nG, nS), np.nan) for h in hops}
    slope_mat = np.full((nG, nS), np.nan)
    norms_by_hop = {h: [] for h in hops}
    c_vals = []

    for s_idx, seed in enumerate(seeds):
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
                    ba_hop_mat[h][g_idx, s_idx] = ba_gh
                    if h >= 12:
                        long_bas.append(ba_gh)
                    pos_mask = mask & (lbls_np == 1)
                    for val in nrms_np[pos_mask]:
                        norms_by_hop[h].append(float(val))
                        pos_k.append(h)
                        pos_logn.append(np.log10(val))
                ba_long_mat[g_idx, s_idx] = float(np.mean(long_bas))
                slope_mat[g_idx, s_idx] = float(np.polyfit(pos_k, pos_logn, 1)[0])

    long_m, long_ci = two_way_bootstrap_ci(ba_long_mat)
    slope_m, slope_ci = two_way_bootstrap_ci(slope_mat)
    med_norms = {str(h): float(np.median(norms_by_hop[h])) for h in hops}
    res = {
        "long_BA_mean": long_m,
        "long_BA_95ci": long_ci,
        "decay_slope_log10_per_hop": {"mean": slope_m, "ci95": slope_ci},
        "median_norm_by_hop": med_norms,
        "c_mean": float(np.mean(c_vals)),
    }
    print(f"  {name:34s}: long_BA={long_m:.4f} {long_ci} | slope={slope_m:.4f} {slope_ci} | c_mean={res['c_mean']:.3f} | meds={ {int(k): f'{v:.2e}' for k,v in med_norms.items()} }", flush=True)
    return res


def main():
    datasets, _ = build_datasets()
    tr, te = datasets["bottleneck_128"]["train"], datasets["bottleneck_128"]["test"]
    hops, seeds = [4, 8, 12, 16, 20, 24], list(range(10))
    print("=== Float64 Scaled-Clamp Control (alpha_min=0.50, d=12, g2=0.4) ===", flush=True)
    out = {"dtype": "float64"}
    for s in (1.5, 2.0):
        d_eff = s * s + 0.5
        out[f"ScaledClamp_s={s:.1f}_d={d_eff:.2f}"] = run_scaled(
            f"ScaledClamp s={s:.1f} d={d_eff:.2f}",
            lambda sv=s, dv=d_eff: ScaledClampMultiscaleODE64(
                1, 12, 2, gamma1=0.6, gamma2=0.4, steps=16, horizon=2.0,
                constrained=True, clamp_s=sv, d_val=dv, readout_hidden=36
            ),
            tr, te, hops, seeds
        )
    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_float64_scaled_clamp.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

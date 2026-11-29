"""
Float64 Non-Zero Background Control (bottleneck_128, 40 test graphs x 10 seeds, T=2.0):
Adds uniform background X_bg = 0.02 to all nodes (so unreachable targets have non-zero norms).
Compares raw readout ln(||z_t(X)||_2 + 1e-12) vs differential readout ln(||z_t(X) - z_t(X_bg)||_2 + 1e-12)
for g2=0.0 (s=1.0), g2=0.4 (s=1.0), and g2=0.4 (s=2.0, d=4.50).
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

from external_validation.src.models import explicit_rk4_step
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics, two_way_bootstrap_ci
from stability_investigation.v2_non_ceiling_eval.run_v2_float64_scaled_clamp import ScaledClampMultiscaleODE64


class BgODE64(ScaledClampMultiscaleODE64):
    def forward_bg(self, P, x_in, target_nodes, x_bg=None):
        def _integrate(x):
            src = self.enc(x)
            fld = self.vector_field(P, src, self.field_parameters())
            z = src.clone()
            dt = self.horizon / self.steps
            for k in range(self.steps):
                z = explicit_rk4_step(fld, k * dt, z, dt)
            return z[torch.arange(z.shape[0], device=z.device), target_nodes]

        z_sig = _integrate(x_in)
        if x_bg is not None:
            z_bg = _integrate(x_bg)
            diff = z_sig - z_bg
            nrm = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
            logits = self.readout(torch.cat([diff, torch.log(nrm + 1e-12)], dim=-1))
            return logits, nrm.squeeze(-1)
        nrm = torch.linalg.vector_norm(z_sig, dim=-1, keepdim=True)
        logits = self.readout(torch.cat([z_sig, torch.log(nrm + 1e-12)], dim=-1))
        return logits, nrm.squeeze(-1)


def run_bg_mode(name: str, g2: float, s: float, differential: bool, tr_insts, te_insts, hops, seeds):
    d_eff = s * s + 0.5
    nG, nS = len(te_insts), len(seeds)
    ba_long_mat = np.full((nG, nS), np.nan)
    ba_hop_mat = {h: np.full((nG, nS), np.nan) for h in hops}
    neg_norms = []

    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        model = BgODE64(
            1, 12, 2, gamma1=1.0 - g2, gamma2=g2, steps=16, horizon=2.0,
            constrained=True, clamp_s=s, d_val=d_eff, readout_hidden=36
        ).to(torch.float64)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        for ep in range(15):
            model.train()
            for inst in tr_insts:
                P = inst["operator_P"].to(torch.float64)
                qs, N = inst["queries"], inst["num_nodes"]
                x_in = torch.full((len(qs), N, 1), 0.02, dtype=torch.float64)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] += 1.0
                x_bg = torch.full((1, N, 1), 0.02, dtype=torch.float64) if differential else None
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                opt.zero_grad()
                if differential:
                    x_bg_exp = x_bg.expand(len(qs), N, 1)
                    logits, _ = model.forward_bg(P, x_in, tgts, x_bg_exp)
                else:
                    logits, _ = model.forward_bg(P, x_in, tgts, None)
                F.cross_entropy(logits, lbls).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            for g_idx, inst in enumerate(te_insts):
                P = inst["operator_P"].to(torch.float64)
                qs, N = inst["queries"], inst["num_nodes"]
                x_in = torch.full((len(qs), N, 1), 0.02, dtype=torch.float64)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] += 1.0
                x_bg = torch.full((len(qs), N, 1), 0.02, dtype=torch.float64) if differential else None
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                lbls_np = np.array([q["label"] for q in qs], dtype=int)
                hops_np = np.array([q["hop"] for q in qs], dtype=int)
                logits, nrms = model.forward_bg(P, x_in, tgts, x_bg)
                probs = F.softmax(logits, dim=-1)[:, 1].numpy()
                nrms_np = nrms.numpy()
                long_bas = []
                for h in hops:
                    mask = (hops_np == h)
                    ba_gh = compute_binary_metrics(lbls_np[mask], probs[mask])["ba"]
                    ba_hop_mat[h][g_idx, s_idx] = ba_gh
                    if h >= 12:
                        long_bas.append(ba_gh)
                ba_long_mat[g_idx, s_idx] = float(np.mean(long_bas))
                for val in nrms_np[lbls_np == 0]:
                    neg_norms.append(float(val))

    long_m, long_ci = two_way_bootstrap_ci(ba_long_mat)
    hop_means = {str(h): two_way_bootstrap_ci(ba_hop_mat[h])[0] for h in hops}
    res = {
        "long_BA_mean": long_m,
        "long_BA_95ci": long_ci,
        "ba_by_hop": hop_means,
        "neg_median_norm": float(np.median(neg_norms)),
    }
    print(f"  {name:34s}: long_BA={long_m:.4f} {long_ci} | neg_med={res['neg_median_norm']:.2e} | hop_BA={ {int(k): round(v,3) for k,v in hop_means.items()} }", flush=True)
    return res


def main():
    datasets, _ = build_datasets()
    tr, te = datasets["bottleneck_128"]["train"], datasets["bottleneck_128"]["test"]
    hops, seeds = [4, 8, 12, 16, 20, 24], list(range(10))
    print("=== Float64 Non-Zero Background (X_bg=0.02, bottleneck_128, 40 graphs x 10 seeds) ===", flush=True)
    out = {"dtype": "float64", "x_bg": 0.02}
    for diff in (False, True):
        tag = "diff" if diff else "raw"
        for g2, s in [(0.0, 1.0), (0.4, 1.0), (0.4, 2.0)]:
            key = f"bg_{tag}_g2={g2:.1f}_s={s:.1f}"
            out[key] = run_bg_mode(key, g2, s, diff, tr, te, hops, seeds)

    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_float64_nonzero_bg.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

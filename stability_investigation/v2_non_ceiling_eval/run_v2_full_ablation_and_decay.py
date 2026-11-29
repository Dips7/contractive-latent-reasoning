"""
Full-Protocol (20 train / 40 test graphs x 10 seeds, bottleneck_128, T=2.0) Verification:
1. Same-d (d=12, readout=36) gamma2 sweep in {0.0, 0.2, 0.4, 0.6} with gamma2=0.4 as pipeline check
   against V2 Multiscale_ODE (long_BA=0.9386, k24=0.755).
2. Baseline_Damped_ODE (d=16, readout=32) at eps=1e-30 (float32) vs V2 eps=1e-12.
3. Direct magnitude decay measurement (log10 ||z_t(T)||_2 vs hop k) and per-hop decay slopes
   with two-way crossed bootstrap 95% CIs across all 40 test graphs x 10 seeds.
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
from stability_investigation.scripts.run_gate3_bottleneck_study import FixedAlphaBaselineODE, FixedAlphaMultiscaleODE
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics, two_way_bootstrap_ci


class FlexEpsBaselineODE(FixedAlphaBaselineODE):
    def __init__(self, *args, eps: float = 1e-12, **kwargs):
        super().__init__(*args, **kwargs)
        self.eps = eps

    def forward_with_norms(self, P, x_in, target_nodes):
        source = self.enc(x_in)
        field = self.vector_field(P, source, self.field_parameters())
        z = source.clone()
        dt = self.horizon / self.steps
        for k in range(self.steps):
            z = explicit_rk4_step(field, k * dt, z, dt)
        t_states = z[torch.arange(z.shape[0], device=z.device), target_nodes]
        norm = torch.linalg.vector_norm(t_states, dim=-1, keepdim=True)
        logits = self.readout(torch.cat([t_states, torch.log(norm + self.eps)], dim=-1))
        return logits, norm.squeeze(-1)

    def forward(self, P, x_in, target_nodes):
        logits, _ = self.forward_with_norms(P, x_in, target_nodes)
        return logits


class NormMultiscaleODE(FixedAlphaMultiscaleODE):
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


def run_full_model(name: str, make_fn, tr_insts, te_insts, hops, seeds):
    nG, nS = len(te_insts), len(seeds)
    ba_long_mat = np.full((nG, nS), np.nan)
    ba_hop_mat = {h: np.full((nG, nS), np.nan) for h in hops}
    slope_mat = np.full((nG, nS), np.nan)
    norms_by_hop = {h: [] for h in hops}
    neg_norms = []

    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        model = make_fn()
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        for ep in range(15):
            model.train()
            for inst in tr_insts:
                P, qs, N = inst["operator_P"], inst["queries"], inst["num_nodes"]
                x_in = torch.zeros(len(qs), N, 1)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] = 1.0
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                opt.zero_grad()
                F.cross_entropy(model(P, x_in, tgts), lbls).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            for g_idx, inst in enumerate(te_insts):
                P, qs, N = inst["operator_P"], inst["queries"], inst["num_nodes"]
                x_in = torch.zeros(len(qs), N, 1)
                for qi, q in enumerate(qs):
                    x_in[qi, q["source"], 0] = 1.0
                tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                lbls_np = np.array([q["label"] for q in qs], dtype=int)
                hops_np = np.array([q["hop"] for q in qs], dtype=int)
                logits, nrms = model.forward_with_norms(P, x_in, tgts)
                probs = F.softmax(logits, dim=-1)[:, 1].numpy()
                nrms_np = nrms.numpy()

                long_bas = []
                pos_k, pos_logn = [], []
                for h in hops:
                    mask = (hops_np == h)
                    ba_gh = compute_binary_metrics(lbls_np[mask], probs[mask])["ba"]
                    ba_hop_mat[h][g_idx, s_idx] = ba_gh
                    if h >= 12:
                        long_bas.append(ba_gh)
                    pos_mask = mask & (lbls_np == 1)
                    neg_mask = mask & (lbls_np == 0)
                    for val in nrms_np[pos_mask]:
                        norms_by_hop[h].append(float(val))
                        if val > 0:
                            pos_k.append(h); pos_logn.append(np.log10(val))
                    for val in nrms_np[neg_mask]:
                        neg_norms.append(float(val))
                ba_long_mat[g_idx, s_idx] = float(np.mean(long_bas))
                if len(pos_k) >= 2:
                    slope_mat[g_idx, s_idx] = float(np.polyfit(pos_k, pos_logn, 1)[0])

    long_m, long_ci = two_way_bootstrap_ci(ba_long_mat)
    slope_m, slope_ci = two_way_bootstrap_ci(slope_mat)
    hop_means = {str(h): two_way_bootstrap_ci(ba_hop_mat[h])[0] for h in hops}
    med_norms = {str(h): float(np.median(norms_by_hop[h])) for h in hops}
    res = {
        "long_BA_mean": long_m,
        "long_BA_95ci": long_ci,
        "ba_by_hop": hop_means,
        "decay_slope_log10_per_hop": {"mean": slope_m, "ci95": slope_ci},
        "median_norm_by_hop": med_norms,
        "neg_max_norm": float(max(neg_norms)),
    }
    print(f"  {name:30s}: long_BA={long_m:.4f} {long_ci} | slope={slope_m:.4f} {slope_ci} | hop_BA={ {int(k): round(v,3) for k,v in hop_means.items()} }", flush=True)
    print(f"    -> median ||z_t||: { {int(k): f'{v:.2e}' for k,v in med_norms.items()} } | neg_max={res['neg_max_norm']:.2e}", flush=True)
    return res


def main():
    datasets, _ = build_datasets()
    tr = datasets["bottleneck_128"]["train"]
    te = datasets["bottleneck_128"]["test"]
    hops = [4, 8, 12, 16, 20, 24]
    seeds = list(range(10))

    print("=== Full-Protocol (40 test graphs x 10 seeds, bottleneck_128, T=2.0) ===", flush=True)
    results = {}
    results["Baseline_eps1e-30"] = run_full_model("Baseline_eps1e-30 (d=16)", lambda: FlexEpsBaselineODE(1, 16, 2, steps=16, horizon=2.0, eps=1e-30), tr, te, hops, seeds)
    for g2 in (0.0, 0.2, 0.4, 0.6):
        results[f"Multiscale_d12_g2={g2:.1f}"] = run_full_model(f"Multiscale d=12 g2={g2:.1f}", lambda g=g2: NormMultiscaleODE(1, 12, 2, gamma1=1.0 - g, gamma2=g, steps=16, horizon=2.0, constrained=True, readout_hidden=36), tr, te, hops, seeds)
    results["Unconstrained_d12_g2=0.4"] = run_full_model("Unconstrained d=12 g2=0.4", lambda: NormMultiscaleODE(1, 12, 2, gamma1=0.6, gamma2=0.4, steps=16, horizon=2.0, constrained=False, readout_hidden=36), tr, te, hops, seeds)

    out_path = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_full_ablation_and_decay.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path} (SHA-256: {hashlib.sha256(out_path.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

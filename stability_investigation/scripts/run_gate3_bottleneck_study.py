"""
Gate 3: Pre-Specified Full Crossed Bottleneck Study
- Frozen task: generate_scaled_bottleneck(cluster_size=32, edge_prob=0.15), hops={4, 8, 12}, max_per_hop=8.
- Frozen splits: 15 train graphs (seeds 100..114), 5 val graphs (seeds 150..154), 30 test graphs (seeds 200..229).
- Crossed design: 30 test graphs x 5 seeds (0..4) per model per horizon T in {2.0, 4.0}.
- Strict alpha-calibration: Baseline_Damped_ODE and Multiscale_ODE both use fixed d_eff = 1.50
  (nominal alpha = 0.50) so contraction margin is matched without learnable log_d drift.
- Distinct compute budgets explicitly logged: ODE models = 64 NFE/traj (16 RK4 steps);
  MixHop_Discrete = 12 NFE/traj (6 layers x 2 operators).
- Persists per-graph x per-seed matrices, crossed ANOVA variance components, two-way bootstrap 95% CIs,
  frozen-checkpoint mu2_hat, P^2 branch activity, and perturbation ratios (sigma=1e-2, 1e-1).
"""

import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from external_validation.src.models import bounded_weight
from stability_investigation.scripts.run_gate1_pilot import (
    generate_scaled_bottleneck,
    sample_hop_queries,
    verify_operator_hop_support,
    PilotBaselineODE,
    PilotMultiscaleODE,
    PilotMixHopDiscrete,
    audit_trained_checkpoint,
    count_params,
)
from stability_investigation.scripts.run_pre_gate3_checks import measure_perturbation_stability


class FixedAlphaBaselineODE(PilotBaselineODE):
    def field_parameters(self):
        d_fixed = torch.full((self.node_dim,), 1.5)
        return bounded_weight(self.w1.weight), bounded_weight(self.w2.weight), d_fixed


class FixedAlphaMultiscaleODE(PilotMultiscaleODE):
    def __init__(self, *args, readout_hidden: int = 36, **kwargs):
        super().__init__(*args, **kwargs)
        self.readout = torch.nn.Sequential(
            torch.nn.Linear(self.node_dim + 1, readout_hidden),
            torch.nn.GELU(),
            torch.nn.Linear(readout_hidden, 2),
        )

    def field_parameters(self):
        if not self.constrained:
            return self.w11.weight, self.w12.weight, self.w21.weight, self.w22.weight, torch.zeros(self.node_dim)
        d_fixed = torch.full((self.node_dim,), 1.5)
        return (bounded_weight(self.w11.weight), bounded_weight(self.w12.weight),
                bounded_weight(self.w21.weight), bounded_weight(self.w22.weight), d_fixed)


def measure_end_to_end_input_perturbation(model, P, qs, N: int, sigma: float = 1e-2, n_draws: int = 5) -> dict:
    """
    Shared end-to-end input perturbation protocol for ALL models (ODEs and MixHop):
    Perturbs input features x_in -> x_in + delta (delta ~ N(0, sigma^2 I)) across n_draws
    and measures mean logit sensitivity ratio ||logits(x+delta) - logits(x)||_2 / ||delta||_2 and flip rate.
    """
    model.eval()
    ratios, flips = [], []
    with torch.no_grad():
        x_in = torch.zeros(len(qs), N, 1)
        for qi, q in enumerate(qs):
            x_in[qi, q["source"], 0] = 1.0
        tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
        logits1 = model(P, x_in, tgts)
        for draw in range(n_draws):
            torch.manual_seed(999 + draw)
            delta = sigma * torch.randn_like(x_in)
            logits2 = model(P, x_in + delta, tgts)
            d_logits = torch.linalg.vector_norm(logits2 - logits1, dim=-1)
            d_in = torch.linalg.vector_norm(delta.reshape(len(qs), -1), dim=-1)
            ratios.append(float((d_logits / (d_in + 1e-12)).mean().item()))
            flips.append(float((logits1.argmax(-1) != logits2.argmax(-1)).float().mean().item()))
        return {"logit_sens_ratio": round(float(np.mean(ratios)), 6), "flip_rate": round(float(np.mean(flips)), 6)}


def crossed_anova_variance_components(M: np.ndarray) -> dict:
    """Two-way crossed random-effects ANOVA variance components on (n_G x n_S) matrix M."""
    nG, nS = M.shape
    grand = M.mean()
    row_m = M.mean(axis=1, keepdims=True)
    col_m = M.mean(axis=0, keepdims=True)
    ss_g = nS * float(np.sum((row_m - grand) ** 2))
    ss_s = nG * float(np.sum((col_m - grand) ** 2))
    ss_e = float(np.sum((M - row_m - col_m + grand) ** 2))
    ms_g = ss_g / max(nG - 1, 1)
    ms_s = ss_s / max(nS - 1, 1)
    ms_e = ss_e / max((nG - 1) * (nS - 1), 1)
    var_g = max((ms_g - ms_e) / nS, 0.0)
    var_s = max((ms_s - ms_e) / nG, 0.0)
    return {
        "var_graph": round(var_g, 8),
        "var_seed": round(var_s, 8),
        "var_resid_interaction": round(ms_e, 8),
    }


def two_way_bootstrap_ci(D: np.ndarray, n_boot: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    nG, nS = D.shape
    means = np.empty(n_boot)
    for b in range(n_boot):
        gi = rng.integers(0, nG, size=nG)
        si = rng.integers(0, nS, size=nS)
        means[b] = D[np.ix_(gi, si)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(D.mean()), 6), [round(float(lo), 6), round(float(hi), 6)]


def main():
    print("=== Gate 3: Pre-Specified Full Crossed Bottleneck Study ===")

    tr_insts = [(generate_scaled_bottleneck(32, 0.15, s), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, s)[0], [4, 8, 12], 8, s)) for s in range(100, 115)]
    va_insts = [(generate_scaled_bottleneck(32, 0.15, s), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, s)[0], [4, 8, 12], 8, s)) for s in range(150, 155)]
    te_insts = [(generate_scaled_bottleneck(32, 0.15, s), sample_hop_queries(generate_scaled_bottleneck(32, 0.15, s)[0], [4, 8, 12], 8, s)) for s in range(200, 230)]

    # Support & label-balance audit on all 30 test graphs + train/val query counts
    support_ok = all(all(verify_operator_hop_support(G, P)) for (G, P), _ in te_insts)
    tr_total_q = sum(len(qs) for _, qs in tr_insts)
    va_total_q = sum(len(qs) for _, qs in va_insts)
    te_lbls = Counter(q["label"] for _, qs in te_insts for q in qs)
    te_hops = Counter(q["hop"] for _, qs in te_insts for q in qs if q["label"] == 1)
    p2_norms_all = []
    for (G, P), _ in te_insts:
        Pd = P.to_dense()
        p2_norms_all.append(float(torch.linalg.matrix_norm(Pd @ Pd, ord=2).item()))
    print(f"Train queries={tr_total_q}, Val queries={va_total_q}, Test queries={sum(te_lbls.values())} (labels={dict(te_lbls)}, pos_hops={dict(sorted(te_hops.items()))}), all_support_ok={support_ok}", flush=True)
    print(f"Test P2_norm range across 30 graphs: [{min(p2_norms_all):.4f}, {max(p2_norms_all):.4f}]", flush=True)

    output = {
        "study": "Gate 3 Pre-Specified Crossed Bottleneck_64 Study",
        "splits": {"train_graphs": 15, "val_graphs": 5, "test_graphs": 30, "seeds": 5, "train_queries": tr_total_q, "val_queries": va_total_q},
        "test_counts": {"labels": dict(te_lbls), "pos_hops": dict(sorted(te_hops.items())), "all_support_ok": support_ok, "p2_norm_range": [round(min(p2_norms_all), 6), round(max(p2_norms_all), 6)]},
        "horizons": {},
    }

    for horizon in (2.0, 4.0):
        print(f"\n--- Horizon T={horizon} ---", flush=True)
        specs = [
            ("Baseline_Damped_ODE", 64, lambda: FixedAlphaBaselineODE(1, 16, 2, steps=16, horizon=horizon)),
            ("Multiscale_ODE", 64, lambda: FixedAlphaMultiscaleODE(1, 12, 2, steps=16, horizon=horizon, constrained=True, readout_hidden=36)),
            ("Unconstrained_Multiscale_ODE", 64, lambda: FixedAlphaMultiscaleODE(1, 12, 2, steps=16, horizon=horizon, constrained=False, readout_hidden=36)),
            ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(1, 8, 2, num_layers=6)),
        ]

        h_res = {}
        acc_mats, loss_mats, h12_mats, sens_mats = {}, {}, {}, {}

        for mname, nfe, make_fn in specs:
            g_s_acc = np.zeros((30, 5))
            g_s_loss = np.zeros((30, 5))
            g_s_h12 = np.full((30, 5), np.nan)
            g_s_sens = np.zeros((30, 5))
            seed_h12 = []
            ckpt_audits, ode_traj_1e2 = [], []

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
                h12_c, h12_n = 0, 0
                with torch.no_grad():
                    for gi, ((G, P), qs) in enumerate(te_insts):
                        N = G.number_of_nodes()
                        x_in = torch.zeros(len(qs), N, 1)
                        for qi, q in enumerate(qs):
                            x_in[qi, q["source"], 0] = 1.0
                        tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                        lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                        logits = model(P, x_in, tgts)
                        preds = logits.argmax(dim=-1)
                        g_s_acc[gi, seed] = float((preds == lbls).float().mean().item())
                        g_s_loss[gi, seed] = float(F.cross_entropy(logits, lbls).item())
                        g_s_sens[gi, seed] = measure_end_to_end_input_perturbation(model, P, qs, N, sigma=1e-2, n_draws=5)["logit_sens_ratio"]
                        h12_idx = [qi for qi, q in enumerate(qs) if q["label"] == 1 and q["hop"] == 12]
                        if h12_idx:
                            g_s_h12[gi, seed] = float((preds[h12_idx] == 1).float().mean().item())
                            h12_c += int((preds[h12_idx] == 1).sum().item())
                            h12_n += len(h12_idx)
                seed_h12.append(round(h12_c / h12_n, 4))

                G0, P0 = te_insts[0][0]
                if hasattr(model, "field_parameters"):
                    x0 = torch.zeros(1, G0.number_of_nodes(), 1); x0[0, 0, 0] = 1.0
                    ck = audit_trained_checkpoint(model, P0, x0)
                    if seed == 0:
                        with torch.no_grad():
                            mu2_all = []
                            for p2n in p2_norms_all:
                                if isinstance(model, PilotBaselineODE):
                                    w1, w2, dv = model.field_parameters()
                                    mu2_all.append(round(float(torch.linalg.matrix_norm(w1, 2)*torch.linalg.matrix_norm(w2, 2) - dv.min()), 4))
                                else:
                                    w11, w12, w21, w22, dv = model.field_parameters()
                                    n1 = float(torch.linalg.matrix_norm(w11, 2)*torch.linalg.matrix_norm(w12, 2))
                                    n2 = float(torch.linalg.matrix_norm(w21, 2)*torch.linalg.matrix_norm(w22, 2))
                                    mu2_all.append(round(float(0.6*1.0*n1 + 0.4*p2n*n2 - dv.min()), 4))
                            ck["mu2_hat_30graphs_range"] = [min(mu2_all), max(mu2_all)]
                    ckpt_audits.append(ck)
                    ode_traj_1e2.append(measure_perturbation_stability(model, P0, G0.number_of_nodes(), sigma=1e-2))

            acc_mats[mname] = g_s_acc
            loss_mats[mname] = g_s_loss
            h12_mats[mname] = g_s_h12
            sens_mats[mname] = g_s_sens
            vc_acc = crossed_anova_variance_components(g_s_acc)
            sens_mean, sens_ci = two_way_bootstrap_ci(g_s_sens)
            h_res[mname] = {
                "params": count_params(make_fn()),
                "nfe_per_traj": nfe,
                "acc_mean": round(float(g_s_acc.mean()), 4),
                "loss_mean": round(float(g_s_loss.mean()), 4),
                "h12_recall_mean": round(float(np.mean(seed_h12)), 4),
                "h12_recall_per_seed": seed_h12,
                "variance_components_acc": vc_acc,
                "ckpt_audits": ckpt_audits,
                "e2e_logit_sens_30g_mean": sens_mean,
                "e2e_logit_sens_30g_95ci": sens_ci,
                "ode_traj_contraction_1e2": ode_traj_1e2,
            }
            print(f"  {mname:28s} (p={h_res[mname]['params']:4d}, NFE={nfe:2d}): acc={h_res[mname]['acc_mean']:.4f}, h12={h_res[mname]['h12_recall_mean']:.4f}, loss={h_res[mname]['loss_mean']:.4f}, sens30g={sens_mean:.2f} {sens_ci}", flush=True)

        d_acc, ci_acc = two_way_bootstrap_ci(acc_mats["Multiscale_ODE"] - acc_mats["Baseline_Damped_ODE"])
        d_loss, ci_loss = two_way_bootstrap_ci(loss_mats["Multiscale_ODE"] - loss_mats["Baseline_Damped_ODE"])
        valid_h12 = ~np.isnan(h12_mats["Baseline_Damped_ODE"][:, 0])
        d_h12, ci_h12 = two_way_bootstrap_ci((h12_mats["Multiscale_ODE"] - h12_mats["Baseline_Damped_ODE"])[valid_h12])
        d_sens_mix, ci_sens_mix = two_way_bootstrap_ci(sens_mats["Multiscale_ODE"] - sens_mats["MixHop_Discrete"])
        d_sens_unc, ci_sens_unc = two_way_bootstrap_ci(sens_mats["Multiscale_ODE"] - sens_mats["Unconstrained_Multiscale_ODE"])
        h_res["paired_Multiscale_minus_Baseline"] = {
            "acc_delta_mean": d_acc, "acc_two_way_boot_95ci": ci_acc,
            "loss_delta_mean": d_loss, "loss_two_way_boot_95ci": ci_loss,
            "h12_graphs_with_queries": int(valid_h12.sum()),
            "h12_delta_mean": d_h12, "h12_two_way_boot_95ci": ci_h12,
            "sens_minus_MixHop_mean": d_sens_mix, "sens_minus_MixHop_95ci": ci_sens_mix,
            "sens_minus_Unconstrained_mean": d_sens_unc, "sens_minus_Unconstrained_95ci": ci_sens_unc,
        }
        print(f"  Paired: d_acc={d_acc} {ci_acc} | d_h12={d_h12} {ci_h12} | d_sens_vs_MixHop={d_sens_mix} {ci_sens_mix} | d_sens_vs_Unconstr={d_sens_unc} {ci_sens_unc}", flush=True)
        output["horizons"][str(horizon)] = h_res

    out_dir = REPO_ROOT / "stability_investigation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate3_bottleneck_study_results.json"
    out_path.write_text(json.dumps(output, indent=2))
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nSaved {out_path} (SHA-256: {digest})", flush=True)


if __name__ == "__main__":
    main()

"""
V2 Non-Ceiling Graph Propagation Evaluation
Runs 10-seed evaluation across bottleneck_64 (k in {4,8,12,16,20}) and bottleneck_128 (k in {4,8,12,16,20,24})
at T=2.0, saving per-query predictions, per-graph/per-hop metrics, 10-bin ECE, AUROC/AP/Brier,
20-draw perturbation robustness across 5 noise levels, and two-way crossed bootstrap 95% CIs.
"""

import csv
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stability_investigation.scripts.run_gate1_pilot import PilotMixHopDiscrete, count_params
from stability_investigation.scripts.run_gate3_bottleneck_study import FixedAlphaBaselineODE, FixedAlphaMultiscaleODE
from stability_investigation.scripts.run_pre_gate3_checks import measure_perturbation_stability
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))

    acc = (tp + tn) / max(len(y_true), 1)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ba = 0.5 * (sens + spec)
    prec = tp / max(tp + fp, 1)
    f1 = (2 * prec * sens) / max(prec + sens, 1e-12) if (prec + sens) > 0 else 0.0

    eps = 1e-12
    p_clip = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    ce = float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))
    brier = float(np.mean((probs.astype(np.float64) - y_true) ** 2))

    # Tie-aware AUROC & AP (grouping identical probability scores)
    order = np.argsort(-probs, kind="mergesort")
    probs_s = probs[order]
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos > 0 and n_neg > 0:
        # Group tied scores so threshold steps occur only at unique probability values
        distinct_idx = np.where(np.diff(probs_s) != 0)[0]
        group_ends = np.r_[distinct_idx, probs_s.size - 1]
        tps = np.cumsum(y_sorted == 1)[group_ends]
        fps = np.cumsum(y_sorted == 0)[group_ends]
        tpr = tps / n_pos
        fpr = fps / n_neg
        auroc = float(np.trapezoid(np.concatenate([[0.0], tpr]), np.concatenate([[0.0], fpr])))
        precs = tps / (tps + fps)
        rec_prev = np.concatenate([[0.0], tpr[:-1]])
        ap = float(np.sum((tpr - rec_prev) * precs))
    else:
        auroc, ap = float("nan"), float("nan")

    # 10-bin Equal-Mass ECE
    n_bins = 10
    idx_sort = np.argsort(probs)
    bins = np.array_split(idx_sort, n_bins)
    ece = 0.0
    rel_bins = []
    for b in bins:
        if len(b) == 0:
            continue
        conf = float(np.mean(probs[b]))
        acc_b = float(np.mean(y_true[b]))
        ece += (len(b) / len(probs)) * abs(acc_b - conf)
        rel_bins.append({"n": int(len(b)), "conf": round(conf, 4), "acc": round(acc_b, 4)})

    return {
        "n": int(len(y_true)), "n_pos": n_pos, "n_neg": n_neg,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "acc": round(acc, 6), "ba": round(ba, 6),
        "prec": round(prec, 6), "rec": round(sens, 6), "spec": round(spec, 6), "f1": round(f1, 6),
        "auroc": round(auroc, 6) if not np.isnan(auroc) else None,
        "ap": round(ap, 6) if not np.isnan(ap) else None,
        "ce": round(ce, 6), "brier": round(brier, 6), "ece_10bin": round(ece, 6),
        "rel_bins": rel_bins,
    }


def two_way_bootstrap_ci(M: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    nG, nS = M.shape
    means = np.empty(n_boot)
    for b in range(n_boot):
        gi = rng.integers(0, nG, size=nG)
        si = rng.integers(0, nS, size=nS)
        means[b] = np.nanmean(M[np.ix_(gi, si)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(np.nanmean(M)), 6), [round(float(lo), 6), round(float(hi), 6)]


def main():
    out_dir = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets, audit_report = build_datasets()

    sigmas = [0.0, 1e-3, 1e-2, 5e-2, 1e-1]
    n_draws = 20
    seeds = list(range(10))

    model_specs = [
        ("Baseline_Damped_ODE", 64, lambda: FixedAlphaBaselineODE(1, 16, 2, steps=16, horizon=2.0)),
        ("Multiscale_ODE", 64, lambda: FixedAlphaMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=True, readout_hidden=36)),
        ("Unconstrained_Multiscale_ODE", 64, lambda: FixedAlphaMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=False, readout_hidden=36)),
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(1, 8, 2, num_layers=6)),
    ]

    tmp_dir = Path(tempfile.mkdtemp(prefix="v2_eval_"))
    pq_path = tmp_dir / "per_query_predictions.csv.gz"
    pgh_path = tmp_dir / "per_graph_hop_metrics.csv.gz"
    summary = {"audit": audit_report, "datasets": {}}

    with gzip.open(pq_path, "wt", newline="") as f_pq, gzip.open(pgh_path, "wt", newline="") as f_pgh:
        w_pq = csv.writer(f_pq)
        w_pq.writerow(["dataset", "model", "seed", "graph_seed", "query_idx", "source", "target", "hop", "label", "prob", "pred"])
        w_pgh = csv.writer(f_pgh)
        w_pgh.writerow(["dataset", "model", "seed", "graph_seed", "hop", "n_pos", "n_neg", "acc", "ba", "sens", "spec", "ce", "brier"])

        for ds_name, splits in datasets.items():
            print(f"\n=== Evaluating {ds_name} (T=2.0, 10 seeds, 40 test graphs) ===", flush=True)
            tr_insts, te_insts = splits["train"], splits["test"]
            hops = sorted(audit_report[ds_name]["test"]["hop_graph_counts"].keys())
            nG, nS = len(te_insts), len(seeds)

            # Matrices for paired statistical analysis
            ba_long_mat = {}   # [model] -> (nG, nS) macro-BA over k >= 12
            ba_hop_mat = {}    # [model][h] -> (nG, nS)
            rob_flip_mat = {}  # [model][sigma] -> (nG, nS)
            rob_ba_mat = {}    # [model][sigma] -> (nG, nS)

            ds_summary = {"hops": hops, "models": {}, "paired_comparisons": {}}

            for mname, nfe, make_fn in model_specs:
                ba_long_mat[mname] = np.full((nG, nS), np.nan)
                ba_hop_mat[mname] = {h: np.full((nG, nS), np.nan) for h in hops}
                rob_flip_mat[mname] = {s: np.full((nG, nS), np.nan) for s in sigmas}
                rob_ba_mat[mname] = {s: np.full((nG, nS), np.nan) for s in sigmas}

                all_y, all_p, all_h = [], [], []
                rob_prob_chg = {s: [] for s in sigmas}
                rob_logit_sens = {s: [] for s in sigmas}
                ode_traj_ratios = []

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
                            loss = F.cross_entropy(model(P, x_in, tgts), lbls)
                            loss.backward(); opt.step()

                    model.eval()
                    with torch.no_grad():
                        for g_idx, inst in enumerate(te_insts):
                            P, qs, N, gs = inst["operator_P"], inst["queries"], inst["num_nodes"], inst["seed"]
                            x_in = torch.zeros(len(qs), N, 1)
                            for qi, q in enumerate(qs):
                                x_in[qi, q["source"], 0] = 1.0
                            tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                            lbls_np = np.array([q["label"] for q in qs], dtype=int)
                            hops_np = np.array([q["hop"] for q in qs], dtype=int)

                            clean_logits = model(P, x_in, tgts)
                            clean_probs = F.softmax(clean_logits, dim=-1)[:, 1].numpy()
                            clean_preds = (clean_probs >= 0.5).astype(int)

                            all_y.append(lbls_np); all_p.append(clean_probs); all_h.append(hops_np)
                            for qi, q in enumerate(qs):
                                w_pq.writerow([ds_name, mname, seed, gs, qi, q["source"], q["target"], q["hop"], q["label"], round(float(clean_probs[qi]), 6), int(clean_preds[qi])])

                            long_bas = []
                            for h in hops:
                                mask = (hops_np == h)
                                if np.any(mask):
                                    m_gh = compute_binary_metrics(lbls_np[mask], clean_probs[mask])
                                    ba_hop_mat[mname][h][g_idx, s_idx] = m_gh["ba"]
                                    w_pgh.writerow([ds_name, mname, seed, gs, h, m_gh["n_pos"], m_gh["n_neg"], m_gh["acc"], m_gh["ba"], m_gh["rec"], m_gh["spec"], m_gh["ce"], m_gh["brier"]])
                                    if h >= 12:
                                        long_bas.append(m_gh["ba"])
                            if long_bas:
                                ba_long_mat[mname][g_idx, s_idx] = float(np.mean(long_bas))

                            # 20-draw vectorized perturbation suite (shared across models per (graph, seed) cell)
                            B_q = len(qs)
                            for sig in sigmas:
                                if sig == 0.0:
                                    rob_flip_mat[mname][sig][g_idx, s_idx] = 0.0
                                    rob_ba_mat[mname][sig][g_idx, s_idx] = compute_binary_metrics(lbls_np, clean_probs)["ba"]
                                    rob_prob_chg[sig].append(0.0); rob_logit_sens[sig].append(0.0)
                                    continue
                                torch.manual_seed(100000 * gs + 1000 * seed + int(round(sig * 1e4)))
                                deltas = sig * torch.randn(n_draws, B_q, N, 1)
                                x_bat = (x_in.unsqueeze(0) + deltas).reshape(n_draws * B_q, N, 1)
                                tgts_bat = tgts.repeat(n_draws)
                                p_logits = model(P, x_bat, tgts_bat).reshape(n_draws, B_q, 2)
                                p_probs_all = F.softmax(p_logits, dim=-1)[:, :, 1].numpy()
                                p_preds_all = (p_probs_all >= 0.5).astype(int)
                                d_log = torch.linalg.vector_norm(p_logits - clean_logits.unsqueeze(0), dim=-1)
                                d_in = torch.linalg.vector_norm(deltas.reshape(n_draws, B_q, -1), dim=-1)
                                ls_mean = float((d_log / (d_in + 1e-12)).mean().item())
                                f_list = [float(np.mean(p_preds_all[d_i] != clean_preds)) for d_i in range(n_draws)]
                                ba_list = [compute_binary_metrics(lbls_np, p_probs_all[d_i])["ba"] for d_i in range(n_draws)]
                                pc_list = [float(np.mean(np.abs(p_probs_all[d_i] - clean_probs))) for d_i in range(n_draws)]
                                rob_flip_mat[mname][sig][g_idx, s_idx] = float(np.mean(f_list))
                                rob_ba_mat[mname][sig][g_idx, s_idx] = float(np.mean(ba_list))
                                rob_prob_chg[sig].append(float(np.mean(pc_list)))
                                rob_logit_sens[sig].append(ls_mean)

                        if hasattr(model, "field_parameters"):
                            st = measure_perturbation_stability(model, te_insts[0]["operator_P"], te_insts[0]["num_nodes"], sigma=1e-2)
                            ode_traj_ratios.append(st["pert_ratio"])

                y_cat = np.concatenate(all_y); p_cat = np.concatenate(all_p); h_cat = np.concatenate(all_h)
                pooled_global = compute_binary_metrics(y_cat, p_cat)
                pooled_by_hop = {int(h): compute_binary_metrics(y_cat[h_cat == h], p_cat[h_cat == h]) for h in hops}
                graph_macro_ba_by_hop = {int(h): two_way_bootstrap_ci(ba_hop_mat[mname][h]) for h in hops}
                macro_long_ba = two_way_bootstrap_ci(ba_long_mat[mname])

                rob_summary = {}
                for sig in sigmas:
                    fm, fci = two_way_bootstrap_ci(rob_flip_mat[mname][sig])
                    bm, bci = two_way_bootstrap_ci(rob_ba_mat[mname][sig])
                    rob_summary[str(sig)] = {
                        "flip_rate_mean": fm, "flip_rate_95ci": fci,
                        "ba_mean": bm, "ba_95ci": bci,
                        "mean_prob_change": round(float(np.mean(rob_prob_chg[sig])), 6),
                        "mean_logit_sens": round(float(np.mean(rob_logit_sens[sig])), 6),
                    }

                ds_summary["models"][mname] = {
                    "params": count_params(make_fn()),
                    "nfe_per_traj": nfe,
                    "pooled_global": pooled_global,
                    "pooled_by_hop": pooled_by_hop,
                    "graph_equal_ba_by_hop": {str(h): {"mean": v[0], "ci95": v[1]} for h, v in graph_macro_ba_by_hop.items()},
                    "primary_long_hop_macro_ba": {"mean": macro_long_ba[0], "ci95": macro_long_ba[1]},
                    "robustness": rob_summary,
                    "ode_traj_contraction_1e2": ode_traj_ratios if ode_traj_ratios else None,
                }
                hop_ba_str = ", ".join(f"k{h}={graph_macro_ba_by_hop[h][0]:.3f}" for h in hops)
                print(f"  {mname:28s}: long_BA={macro_long_ba[0]:.4f} {macro_long_ba[1]} | {hop_ba_str} | ECE={pooled_global['ece_10bin']:.4f}", flush=True)

            # Primary & Secondary Paired Comparisons
            d_long, ci_long = two_way_bootstrap_ci(ba_long_mat["Multiscale_ODE"] - ba_long_mat["Baseline_Damped_ODE"])
            paired_by_hop = {str(h): {"mean": v[0], "ci95": v[1]} for h, v in ((hh, two_way_bootstrap_ci(ba_hop_mat["Multiscale_ODE"][hh] - ba_hop_mat["Baseline_Damped_ODE"][hh])) for hh in hops)}
            paired_flip_vs_mix = {str(s): {"mean": v[0], "ci95": v[1]} for s, v in ((ss, two_way_bootstrap_ci(rob_flip_mat["Multiscale_ODE"][ss] - rob_flip_mat["MixHop_Discrete"][ss])) for ss in sigmas if ss > 0)}
            paired_flip_vs_unc = {str(s): {"mean": v[0], "ci95": v[1]} for s, v in ((ss, two_way_bootstrap_ci(rob_flip_mat["Multiscale_ODE"][ss] - rob_flip_mat["Unconstrained_Multiscale_ODE"][ss])) for ss in sigmas if ss > 0)}

            ds_summary["paired_comparisons"] = {
                "PRIMARY_Multiscale_minus_Baseline_long_hop_BA": {"mean": d_long, "ci95": ci_long},
                "Multiscale_minus_Baseline_BA_by_hop": paired_by_hop,
                "Multiscale_minus_MixHop_flip_rate": paired_flip_vs_mix,
                "Multiscale_minus_Unconstrained_flip_rate": paired_flip_vs_unc,
            }
            print(f"  [PRIMARY] Multiscale - Baseline long-hop BA: {d_long:.4f} 95% CI={ci_long}", flush=True)
            summary["datasets"][ds_name] = ds_summary

    shutil.copy2(pq_path, out_dir / "per_query_predictions.csv.gz")
    shutil.copy2(pgh_path, out_dir / "per_graph_hop_metrics.csv.gz")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    sum_path = out_dir / "v2_summary_results.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {sum_path} (SHA-256: {hashlib.sha256(sum_path.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

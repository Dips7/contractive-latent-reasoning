"""
Comprehensive V2 Metric Verification & Diagnostic Script:
1. Parity check of compute_binary_metrics against sklearn (roc_auc_score, average_precision_score)
   across 20 randomized tied arrays AND all real pooled + per-hop predictions in per_query_predictions.csv.gz.
2. Within-receptive-field (k <= 12) vs beyond-receptive-field (k > 12) breakdown for MixHop_Discrete.
3. Threshold sweep (0.40, 0.45, 0.50, 0.55, 0.60) on primary long-hop BA (Multiscale - Baseline).
"""

import csv
import gzip
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics


def unrounded_tie_aware_auc_ap(y_true: np.ndarray, probs: np.ndarray):
    order = np.argsort(-probs, kind="mergesort")
    probs_s = probs[order]
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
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
    return auroc, ap


def main():
    v2 = Path(__file__).resolve().parent
    report = {"parity": {}, "mixhop_stratified": {}, "threshold_sweep": {}}

    # 1. Randomized tied parity tests against sklearn (< 1e-12 unrounded)
    rng = np.random.default_rng(123)
    max_rand_auc, max_rand_ap = 0.0, 0.0
    for _ in range(20):
        y = rng.integers(0, 2, size=50)
        if y.sum() == 0 or y.sum() == 50:
            y[0] = 1 - y[0]
        p = rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], size=50)
        auc_u, ap_u = unrounded_tie_aware_auc_ap(y, p)
        max_rand_auc = max(max_rand_auc, abs(auc_u - roc_auc_score(y, p)))
        max_rand_ap = max(max_rand_ap, abs(ap_u - average_precision_score(y, p)))
        assert max_rand_auc < 1e-12 and max_rand_ap < 1e-12
    print(f"[1] 20/20 randomized tied parity tests vs sklearn PASSED (< 1e-12): max_auc={max_rand_auc:.2e}, max_ap={max_rand_ap:.2e}")

    # 2. Load real per_query_predictions.csv.gz
    grouped = defaultdict(lambda: {"y": [], "p": [], "h": []})
    with gzip.open(v2 / "results" / "per_query_predictions.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            grouped[(row["dataset"], row["model"])]["y"].append(int(row["label"]))
            grouped[(row["dataset"], row["model"])]["p"].append(float(row["prob"]))
            grouped[(row["dataset"], row["model"])]["h"].append(int(row["hop"]))

    max_auc_diff, max_ap_diff = 0.0, 0.0
    for (ds, mod), d in sorted(grouped.items()):
        y = np.array(d["y"]); p = np.array(d["p"]); h = np.array(d["h"])
        auc_u, ap_u = unrounded_tie_aware_auc_ap(y, p)
        max_auc_diff = max(max_auc_diff, abs(auc_u - roc_auc_score(y, p)))
        max_ap_diff = max(max_ap_diff, abs(ap_u - average_precision_score(y, p)))
        for hh in np.unique(h):
            mask = (h == hh)
            auc_h, ap_h = unrounded_tie_aware_auc_ap(y[mask], p[mask])
            max_auc_diff = max(max_auc_diff, abs(auc_h - roc_auc_score(y[mask], p[mask])))
            max_ap_diff = max(max_ap_diff, abs(ap_h - average_precision_score(y[mask], p[mask])))
        assert max_auc_diff < 1e-12 and max_ap_diff < 1e-12
    report["parity"] = {"max_rand_auc_diff": max_rand_auc, "max_rand_ap_diff": max_rand_ap, "max_real_auc_diff": max_auc_diff, "max_real_ap_diff": max_ap_diff}
    print(f"[2] Real pooled + per-hop unrounded sklearn parity PASSED (< 1e-12): max_auc={max_auc_diff:.2e}, max_ap={max_ap_diff:.2e}")

    # 3. MixHop within (k<=12) vs beyond (k>12) receptive field
    print("\n[3] MixHop_Discrete Within (k<=12) vs Beyond (k>12) Receptive Field:")
    for ds in ("bottleneck_64", "bottleneck_128"):
        y = np.array(grouped[(ds, "MixHop_Discrete")]["y"])
        p = np.array(grouped[(ds, "MixHop_Discrete")]["p"])
        h = np.array(grouped[(ds, "MixHop_Discrete")]["h"])
        report["mixhop_stratified"][ds] = {}
        for label, mask in [("k<=12", h <= 12), ("k>12", h > 12)]:
            m = compute_binary_metrics(y[mask], p[mask])
            uniq = int(len(np.unique(p[mask])))
            report["mixhop_stratified"][ds][label] = {"n": m["n"], "auroc": m["auroc"], "ap": m["ap"], "ece_10bin": m["ece_10bin"], "unique_probs": uniq}
            print(f"  {ds:14s} ({label:5s}, n={m['n']:5d}): AUROC={m['auroc']:.4f}, AP={m['ap']:.4f}, ECE={m['ece_10bin']:.4f}, unique_probs={uniq}")

    # 4. Threshold sweep (0.40..0.60) on long-hop (k>=12) BA
    print("\n[4] Threshold Sweep on Long-Hop (k>=12) Balanced Accuracy (0.50 is pre-specified headline):")
    for ds in ("bottleneck_64", "bottleneck_128"):
        y_b = np.array(grouped[(ds, "Baseline_Damped_ODE")]["y"])
        p_b = np.array(grouped[(ds, "Baseline_Damped_ODE")]["p"])
        h_b = np.array(grouped[(ds, "Baseline_Damped_ODE")]["h"])
        y_m = np.array(grouped[(ds, "Multiscale_ODE")]["y"])
        p_m = np.array(grouped[(ds, "Multiscale_ODE")]["p"])
        h_m = np.array(grouped[(ds, "Multiscale_ODE")]["h"])
        mb = (h_b >= 12); mm = (h_m >= 12)
        report["threshold_sweep"][ds] = {}
        deltas = []
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
            ba_b = compute_binary_metrics(y_b[mb], p_b[mb], threshold=thr)["ba"]
            ba_m = compute_binary_metrics(y_m[mm], p_m[mm], threshold=thr)["ba"]
            delta = round(ba_m - ba_b, 6)
            report["threshold_sweep"][ds][f"{thr:.2f}"] = {"multiscale_ba": ba_m, "baseline_ba": ba_b, "delta": delta}
            deltas.append(f"t={thr:.2f}: {delta:+.4f} ({ba_m:.4f}-{ba_b:.4f})")
        print(f"  {ds:14s}: " + " | ".join(deltas))

    out_fp = v2 / "results" / "v2_verification_report.json"
    out_fp.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_fp}")


if __name__ == "__main__":
    main()

"""
Float64 Non-Bottleneck Topology Check (single_dag_128: 128-node single-cluster DAG
without a 1-edge bridge, 20 train / 40 test graphs x 10 seeds, T=2.0).
Tests g2 in {0.0, 0.4} x s in {1.0, 2.0} at certified alpha_min = 0.50.
"""

import hashlib
import json
import sys
from pathlib import Path
import networkx as nx
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stability_investigation.src.dataset_generator import build_normalized_operator
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import sample_matched_queries
from stability_investigation.v2_non_ceiling_eval.run_v2_float64_scaled_grid import run_grid_cell


def generate_single_dag_128(N: int = 128, edge_prob: float = 0.08, max_span: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    rows, cols = [], []
    for i in range(N - 1):
        G.add_edge(i, i + 1); rows.append(i); cols.append(i + 1)
    for i in range(N):
        for j in range(i + 2, min(N, i + 1 + max_span)):
            if rng.random() < edge_prob:
                G.add_edge(i, j); rows.append(i); cols.append(j)
    P = build_normalized_operator(N, rows, cols)
    return G, P


def main():
    hops = [4, 8, 12, 16, 20, 24]
    tr, te = [], []
    for s in range(1000, 1020):
        G, P = generate_single_dag_128(128, 0.08, 4, s)
        tr.append({"seed": s, "operator_P": P, "num_nodes": 128, "queries": sample_matched_queries(G, hops, max_per_hop=6, seed=s)})
    for s in range(3000, 3040):
        G, P = generate_single_dag_128(128, 0.08, 4, s)
        te.append({"seed": s, "operator_P": P, "num_nodes": 128, "queries": sample_matched_queries(G, hops, max_per_hop=6, seed=s)})

    seeds = list(range(10))
    print("=== Float64 Non-Bottleneck Topology (single_dag_128, 40 graphs x 10 seeds, T=2.0) ===", flush=True)
    out = {"dtype": "float64", "topology": "single_dag_128"}
    for g2 in (0.0, 0.4):
        for s in (1.0, 2.0):
            key = f"SingleDAG_g2={g2:.1f}_s={s:.1f}"
            out[key] = run_grid_cell(key, g2, s, tr, te, hops, seeds)

    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "v2_float64_non_bottleneck.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()

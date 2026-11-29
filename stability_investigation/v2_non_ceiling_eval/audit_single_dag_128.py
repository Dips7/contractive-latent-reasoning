"""
Independent BFS & Operator Hop-Support Audit for bridge-free single_dag_128
across all 20 train (seeds 1000..1019) and 40 test (seeds 3000..3039) graphs.
"""

import hashlib
import json
import sys
from pathlib import Path
import networkx as nx

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import sample_matched_queries
from stability_investigation.v2_non_ceiling_eval.run_v2_float64_non_bottleneck import generate_single_dag_128


def main():
    hops = [4, 8, 12, 16, 20, 24]
    seeds = list(range(1000, 1020)) + list(range(3000, 3040))
    bfs_err, sup_err, total_queries = 0, 0, 0

    for s in seeds:
        G, P = generate_single_dag_128(128, 0.08, 4, s)
        qs = sample_matched_queries(G, hops, max_per_hop=6, seed=s)
        total_queries += len(qs)
        for q in qs:
            has_path = nx.has_path(G, q["source"], q["target"])
            if int(has_path) != q["label"]:
                bfs_err += 1
            if has_path and nx.shortest_path_length(G, q["source"], q["target"]) != q["hop"]:
                bfs_err += 1

        Pd = P.to_dense()
        P2 = Pd @ Pd
        rows, cols = Pd.nonzero(as_tuple=True)
        for u, v in zip(cols.tolist(), rows.tolist()):
            if not G.has_edge(u, v):
                sup_err += 1
        r2, c2 = P2.nonzero(as_tuple=True)
        for u, v in zip(c2.tolist(), r2.tolist()):
            if nx.shortest_path_length(G, u, v) > 2:
                sup_err += 1

    out = {
        "topology": "single_dag_128",
        "num_graphs": len(seeds),
        "total_queries": total_queries,
        "bfs_err": bfs_err,
        "sup_err": sup_err,
    }
    fp = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval" / "results" / "single_dag_128_audit.json"
    fp.write_text(json.dumps(out, indent=2))
    print(f"single_dag_128 ({len(seeds)} graphs, {total_queries} queries): bfs_err={bfs_err}, sup_err={sup_err}")
    print(f"Saved {fp} (SHA-256: {hashlib.sha256(fp.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()

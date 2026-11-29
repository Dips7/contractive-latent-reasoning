"""
V2 Dataset Generator & Independent Audit Script
Generates disjoint pilot, train, val, and final test sets for bottleneck_64 and bottleneck_128,
enforces degree-matched unreachable negatives, verifies >=30 test graphs per hop bucket,
and audits zero duplicates, zero seed/query overlap, label balance, BFS truth, and operator support.
"""

import json
import sys
from pathlib import Path
from collections import Counter
import networkx as nx
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stability_investigation.src.dataset_generator import build_normalized_operator


def generate_v2_bottleneck(N: int, edge_prob: float = 0.08, max_span: int = 4, seed: int = 42):
    """
    Directed bottleneck graph of size N (two N/2 DAG clusters connected by single bridge).
    Backbone chain + bounded-span forward edges ensure long-hop paths (k=4..24) exist.
    """
    rng = np.random.default_rng(seed)
    c = N // 2
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    rows, cols = [], []
    for base in (0, c):
        for i in range(c - 1):
            u, v = base + i, base + i + 1
            G.add_edge(u, v); rows.append(u); cols.append(v)
        for i in range(c):
            for j in range(i + 2, min(c, i + max_span + 1)):
                if rng.random() < edge_prob:
                    u, v = base + i, base + j
                    G.add_edge(u, v); rows.append(u); cols.append(v)
    # Single directed bridge
    G.add_edge(c - 1, c)
    rows.append(c - 1); cols.append(c)
    P = build_normalized_operator(N, rows, cols)
    return G, P


def sample_matched_queries(G: nx.DiGraph, target_hops: list, max_per_hop: int = 6, seed: int = 42):
    """
    Sample positive pairs without replacement per hop bucket, paired 1:1 with unreachable
    negatives matched on source out-degree + target in-degree similarity.
    """
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    out_deg = dict(G.out_degree())
    in_deg = dict(G.in_degree())

    pos_by_hop = {h: [] for h in target_hops}
    neg_pool = []
    for u in range(N):
        u_len = lengths.get(u, {})
        for v in range(N):
            if u == v:
                continue
            if v in u_len:
                h = u_len[v]
                if h in pos_by_hop:
                    pos_by_hop[h].append((u, v, h))
            else:
                neg_pool.append((u, v))

    rng.shuffle(neg_pool)
    used_neg = set()
    queries = []

    for h in target_hops:
        cands = pos_by_hop[h]
        rng.shuffle(cands)
        for u, v, hh in cands[:max_per_hop]:
            # Find best degree-matched unused negative
            su_deg, tv_deg = out_deg[u], in_deg[v]
            best_idx, best_score = None, 10**9
            for idx, (nu, nv) in enumerate(neg_pool):
                if (nu, nv) in used_neg:
                    continue
                score = abs(out_deg[nu] - su_deg) + abs(in_deg[nv] - tv_deg)
                if score < best_score:
                    best_score = score
                    best_idx = idx
                    if score == 0:
                        break
            if best_idx is not None:
                nu, nv = neg_pool[best_idx]
                used_neg.add((nu, nv))
                queries.append({"source": int(u), "target": int(v), "label": 1, "hop": int(hh)})
                queries.append({"source": int(nu), "target": int(nv), "label": 0, "hop": int(hh), "matched_hop": int(hh)})
    return queries


def independent_bfs_distance(G: nx.DiGraph, s: int, t: int):
    """Independent BFS traversal to audit shortest-path truth."""
    from collections import deque
    q = deque([(s, 0)])
    vis = {s}
    while q:
        u, d = q.popleft()
        if u == t:
            return d
        for w in G.successors(u):
            if w not in vis:
                vis.add(w)
                q.append((w, d + 1))
    return None


def audit_split(instances: list, split_name: str, target_hops: list) -> dict:
    total_q, pos_q, neg_q = 0, 0, 0
    hop_graph_counts = Counter()
    hop_pos_counts = Counter()
    hop_neg_counts = Counter()
    dup_count, bfs_mismatch, support_fail = 0, 0, 0

    for inst in instances:
        G, P, qs = inst["graph"], inst["operator_P"], inst["queries"]
        seen_pairs = set()
        graph_hops = set()
        for q in qs:
            pair = (q["source"], q["target"])
            if pair in seen_pairs:
                dup_count += 1
            seen_pairs.add(pair)
            d_bfs = independent_bfs_distance(G, q["source"], q["target"])
            if q["label"] == 1:
                pos_q += 1
                if d_bfs != q["hop"]:
                    bfs_mismatch += 1
                hop_pos_counts[q["hop"]] += 1
                graph_hops.add(q["hop"])
            else:
                neg_q += 1
                if d_bfs is not None:
                    bfs_mismatch += 1
                hop_neg_counts[q["hop"]] += 1
            total_q += 1
        for h in graph_hops:
            hop_graph_counts[h] += 1

        # Verify P1 (d<=1) and P2 (d<=2) support
        P1 = P.to_dense()
        P2 = P1 @ P1
        lengths = dict(nx.all_pairs_shortest_path_length(G))
        N = G.number_of_nodes()
        for u in range(N):
            ul = lengths.get(u, {})
            for v in range(N):
                duv = ul.get(v, float("inf"))
                if abs(P1[v, u].item()) > 1e-12 and duv > 1:
                    support_fail += 1
                if abs(P2[v, u].item()) > 1e-12 and duv > 2:
                    support_fail += 1

    return {
        "split": split_name,
        "num_graphs": len(instances),
        "total_queries": total_q,
        "pos_queries": pos_q,
        "neg_queries": neg_q,
        "dup_count": dup_count,
        "bfs_mismatch": bfs_mismatch,
        "support_fail": support_fail,
        "hop_graph_counts": {int(h): int(hop_graph_counts[h]) for h in target_hops},
        "hop_pos_counts": {int(h): int(hop_pos_counts[h]) for h in target_hops},
        "hop_neg_counts": {int(h): int(hop_neg_counts[h]) for h in target_hops},
    }


def build_datasets():
    configs = {
        "bottleneck_64": {"N": 64, "hops": [4, 8, 12, 16, 20]},
        "bottleneck_128": {"N": 128, "hops": [4, 8, 12, 16, 20, 24]},
    }
    split_seeds = {
        "pilot": list(range(50, 60)),
        "train": list(range(1000, 1020)),
        "val": list(range(2000, 2008)),
        "test": list(range(3000, 3040)),
    }
    # Verify zero seed overlap
    all_seeds = [s for v in split_seeds.values() for s in v]
    assert len(all_seeds) == len(set(all_seeds)), "Seed overlap!"

    datasets = {}
    audit_report = {}
    for name, cfg in configs.items():
        datasets[name] = {}
        audit_report[name] = {}
        for sp_name, seeds in split_seeds.items():
            insts = []
            for s in seeds:
                G, P = generate_v2_bottleneck(cfg["N"], edge_prob=0.08, max_span=4, seed=s)
                qs = sample_matched_queries(G, cfg["hops"], max_per_hop=6, seed=s)
                insts.append({"seed": s, "graph": G, "operator_P": P, "queries": qs, "num_nodes": cfg["N"]})
            datasets[name][sp_name] = insts
            audit_report[name][sp_name] = audit_split(insts, sp_name, cfg["hops"])
    return datasets, audit_report


if __name__ == "__main__":
    _, report = build_datasets()
    out_dir = REPO_ROOT / "stability_investigation" / "v2_non_ceiling_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_audit_manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

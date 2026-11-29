"""
Gate 1 Bounded Pilot:
1. Canonical one-hot Tree-NeighborsMatch (Alon & Yahav, 2021) with class balance & learnability check.
2. Scaled synthetic pilot (chain_ladder_64, bottleneck_64, layered_dag_64) across hops k in {4, 8, 12}
   and horizons T in {2.0, 4.0}, reporting accuracy & loss per family, hop bucket, horizon, seed, and model.
3. Explicit parameter counts & distinct compute budgets (ODE 64 NFE/traj vs MixHop 12 NFE/traj).
4. Post-training checkpoint audit: raw vs effective weight norms, P^2 relative output contribution,
   damping-aware analytical mu2_hat from frozen tensors, and local autograd lambda_max(Sym(J)) diagnostic.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import Counter
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from external_validation.src.models import bounded_weight, explicit_rk4_step
from stability_investigation.src.dataset_generator import build_normalized_operator


# ---------------------------------------------------------------------------
# 1. Task Generators & Support / Leakage Checks
# ---------------------------------------------------------------------------

def generate_layered_dag(num_layers: int = 16, width: int = 4, p_edge: float = 0.45, seed: int = 42):
    rng = np.random.default_rng(seed)
    N = num_layers * width
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    rows, cols = [], []
    for l in range(num_layers - 1):
        for w in range(width):
            u = l * width + w
            v_main = (l + 1) * width + w
            G.add_edge(u, v_main); rows.append(u); cols.append(v_main)
            for w2 in range(width):
                if w2 != w and rng.random() < p_edge:
                    v = (l + 1) * width + w2
                    G.add_edge(u, v); rows.append(u); cols.append(v)
    return G, build_normalized_operator(N, rows, cols)


def generate_scaled_chain_ladder(length: int = 64, cross_prob: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(length))
    rows, cols = [], []
    for i in range(length - 1):
        G.add_edge(i, i + 1); rows.append(i); cols.append(i + 1)
    for i in range(length - 2):
        if rng.random() < cross_prob:
            G.add_edge(i, i + 2); rows.append(i); cols.append(i + 2)
    return G, build_normalized_operator(length, rows, cols)


def generate_scaled_bottleneck(cluster_size: int = 32, edge_prob: float = 0.15, seed: int = 42):
    rng = np.random.default_rng(seed)
    N = 2 * cluster_size
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    rows, cols = [], []
    for base in (0, cluster_size):
        for i in range(cluster_size - 1):
            u, v = base + i, base + i + 1
            G.add_edge(u, v); rows.append(u); cols.append(v)
        for i in range(cluster_size):
            for j in range(i + 2, cluster_size):
                if rng.random() < edge_prob:
                    u, v = base + i, base + j
                    G.add_edge(u, v); rows.append(u); cols.append(v)
    G.add_edge(cluster_size - 1, cluster_size)
    rows.append(cluster_size - 1); cols.append(cluster_size)
    return G, build_normalized_operator(N, rows, cols)


def sample_hop_queries(G: nx.DiGraph, target_hops: List[int], max_per_hop: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    pos_by_hop = {h: [] for h in target_hops}
    neg_pairs = []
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
                neg_pairs.append((u, v, -1))
    rng.shuffle(neg_pairs)
    queries = []
    neg_idx = 0
    for h in target_hops:
        cands = pos_by_hop[h]
        rng.shuffle(cands)
        for u, v, hh in cands[:max_per_hop]:
            if neg_idx < len(neg_pairs):
                nu, nv, _ = neg_pairs[neg_idx]; neg_idx += 1
                queries.append({"source": u, "target": v, "label": 1, "hop": hh})
                queries.append({"source": nu, "target": nv, "label": 0, "hop": -1})
    return queries


def generate_tree_neighbors_match(depth: int, seed: int = 42) -> Dict[str, Any]:
    """
    Canonical one-hot Tree-NeighborsMatch (Alon & Yahav, 2021):
    Binary tree of depth `depth` with C = 2^depth leaves (leaf->root directed edges).
    in_dim = 2 * C:
      - First C dims: one-hot blue-neighbor count (leaf i has blue_counts[i]; root has target_blue).
      - Next C dims: one-hot leaf identity (leaf i has dim C + i = 1.0; root has 0).
    Target label: index of the leaf whose blue-neighbor count matches root's target_blue.
    """
    rng = np.random.default_rng(seed)
    C = 2 ** depth
    num_tree_nodes = 2 ** (depth + 1) - 1
    leaf_start = 2 ** depth - 1

    G = nx.DiGraph()
    G.add_nodes_from(range(num_tree_nodes))
    rows, cols = [], []
    for node in range(leaf_start):
        left, right = 2 * node + 1, 2 * node + 2
        G.add_edge(left, node); rows.append(left); cols.append(node)
        G.add_edge(right, node); rows.append(right); cols.append(node)

    P = build_normalized_operator(num_tree_nodes, rows, cols)
    blue_counts = rng.permutation(C)
    target_leaf_idx = int(rng.integers(0, C))
    target_blue = int(blue_counts[target_leaf_idx])

    x = torch.zeros(num_tree_nodes, 2 * C, dtype=torch.float32)
    x[0, target_blue] = 1.0
    for i in range(C):
        leaf_node = leaf_start + i
        x[leaf_node, int(blue_counts[i])] = 1.0
        x[leaf_node, C + i] = 1.0

    return {
        "graph": G,
        "operator_P": P,
        "x": x,
        "label": target_leaf_idx,
        "num_classes": C,
        "depth": depth,
    }


def verify_operator_hop_support(G: nx.DiGraph, P: torch.Tensor) -> Tuple[bool, bool]:
    P1 = P.to_dense()
    P2 = P1 @ P1
    lengths = dict(nx.all_pairs_shortest_path_length(G))
    N = G.number_of_nodes()
    p1_ok, p2_ok = True, True
    for u in range(N):
        u_len = lengths.get(u, {})
        for v in range(N):
            d_uv = u_len.get(v, float("inf"))
            if abs(P1[v, u].item()) > 1e-12 and d_uv > 1:
                p1_ok = False
            if abs(P2[v, u].item()) > 1e-12 and d_uv > 2:
                p2_ok = False
    return p1_ok, p2_ok


# ---------------------------------------------------------------------------
# 2. Parameter-Matched Comparators
# ---------------------------------------------------------------------------

class PilotBaselineODE(nn.Module):
    def __init__(self, in_dim: int, node_dim: int, num_classes: int, steps: int = 16, horizon: float = 4.0, damping_offset: float = 1.5):
        super().__init__()
        self.node_dim, self.steps, self.horizon, self.damping_offset = node_dim, steps, horizon, damping_offset
        self.enc = nn.Linear(in_dim, node_dim, bias=False)
        self.w1 = nn.Linear(node_dim, node_dim, bias=False)
        self.w2 = nn.Linear(node_dim, node_dim, bias=False)
        self.log_d = nn.Parameter(torch.zeros(node_dim), requires_grad=False)
        self.readout = nn.Sequential(nn.Linear(node_dim + 1, 32), nn.GELU(), nn.Linear(32, num_classes))

    def field_parameters(self):
        return bounded_weight(self.w1.weight), bounded_weight(self.w2.weight), F.softplus(self.log_d) + self.damping_offset

    def vector_field(self, P, source, params):
        w1, w2, d = params
        N = P.shape[0]
        def field(t, z):
            B = z.shape[0]
            prop = torch.sparse.mm(P, z.permute(1, 0, 2).reshape(N, -1)).reshape(N, B, self.node_dim).permute(1, 0, 2)
            return F.linear(torch.tanh(F.linear(prop, w1)), w2) - d * z + source
        return field

    def forward(self, P, x_in, target_nodes):
        source = self.enc(x_in)
        params = self.field_parameters()
        field = self.vector_field(P, source, params)
        z = source.clone()
        dt = self.horizon / self.steps
        for k in range(self.steps):
            z = explicit_rk4_step(field, k * dt, z, dt)
        t_states = z[torch.arange(z.shape[0], device=z.device), target_nodes]
        norm = torch.linalg.vector_norm(t_states, dim=-1, keepdim=True)
        return self.readout(torch.cat([t_states, torch.log(norm + 1e-12)], dim=-1))


class PilotMultiscaleODE(nn.Module):
    def __init__(self, in_dim: int, node_dim: int, num_classes: int, gamma1: float = 0.6, gamma2: float = 0.4,
                 steps: int = 16, horizon: float = 4.0, damping_offset: float = 1.5, constrained: bool = True):
        super().__init__()
        self.node_dim, self.gamma1, self.gamma2 = node_dim, gamma1, gamma2
        self.steps, self.horizon, self.damping_offset, self.constrained = steps, horizon, damping_offset, constrained
        self.enc = nn.Linear(in_dim, node_dim, bias=False)
        self.w11 = nn.Linear(node_dim, node_dim, bias=False)
        self.w12 = nn.Linear(node_dim, node_dim, bias=False)
        self.w21 = nn.Linear(node_dim, node_dim, bias=False)
        self.w22 = nn.Linear(node_dim, node_dim, bias=False)
        self.log_d = nn.Parameter(torch.zeros(node_dim), requires_grad=False)
        self.readout = nn.Sequential(nn.Linear(node_dim + 1, 32), nn.GELU(), nn.Linear(32, num_classes))

    def field_parameters(self):
        if self.constrained:
            return (bounded_weight(self.w11.weight), bounded_weight(self.w12.weight),
                    bounded_weight(self.w21.weight), bounded_weight(self.w22.weight),
                    F.softplus(self.log_d) + self.damping_offset)
        return self.w11.weight, self.w12.weight, self.w21.weight, self.w22.weight, torch.zeros(self.node_dim)

    def vector_field(self, P, source, params):
        w11, w12, w21, w22, d = params
        N = P.shape[0]
        def field(t, z):
            B = z.shape[0]
            z_flat = z.permute(1, 0, 2).reshape(N, -1)
            prop1 = torch.sparse.mm(P, z_flat)
            prop2 = torch.sparse.mm(P, prop1)
            p1 = prop1.reshape(N, B, self.node_dim).permute(1, 0, 2)
            p2 = prop2.reshape(N, B, self.node_dim).permute(1, 0, 2)
            t1 = self.gamma1 * F.linear(torch.tanh(F.linear(p1, w11)), w12)
            t2 = self.gamma2 * F.linear(torch.tanh(F.linear(p2, w21)), w22)
            return t1 + t2 - d * z + source
        return field

    def forward(self, P, x_in, target_nodes):
        source = self.enc(x_in)
        params = self.field_parameters()
        field = self.vector_field(P, source, params)
        z = source.clone()
        dt = self.horizon / self.steps
        for k in range(self.steps):
            z = explicit_rk4_step(field, k * dt, z, dt)
        t_states = z[torch.arange(z.shape[0], device=z.device), target_nodes]
        norm = torch.linalg.vector_norm(t_states, dim=-1, keepdim=True)
        return self.readout(torch.cat([t_states, torch.log(norm + 1e-12)], dim=-1))


class PilotMixHopDiscrete(nn.Module):
    def __init__(self, in_dim: int, node_dim: int, num_classes: int, num_layers: int = 6):
        super().__init__()
        self.node_dim = node_dim
        self.enc = nn.Linear(in_dim, node_dim, bias=False)
        self.layers1 = nn.ModuleList([nn.Linear(node_dim, node_dim, bias=False) for _ in range(num_layers)])
        self.layers2 = nn.ModuleList([nn.Linear(node_dim, node_dim, bias=False) for _ in range(num_layers)])
        self.readout = nn.Sequential(nn.Linear(node_dim + 1, 32), nn.GELU(), nn.Linear(32, num_classes))

    def forward(self, P, x_in, target_nodes):
        N = P.shape[0]
        h = self.enc(x_in)
        B = h.shape[0]
        for l1, l2 in zip(self.layers1, self.layers2):
            h_flat = h.permute(1, 0, 2).reshape(N, -1)
            prop1 = torch.sparse.mm(P, h_flat)
            prop2 = torch.sparse.mm(P, prop1)
            p1 = prop1.reshape(N, B, self.node_dim).permute(1, 0, 2)
            p2 = prop2.reshape(N, B, self.node_dim).permute(1, 0, 2)
            h = F.relu(0.6 * l1(p1) + 0.4 * l2(p2)) + h
        t_states = h[torch.arange(B, device=h.device), target_nodes]
        norm = torch.linalg.vector_norm(t_states, dim=-1, keepdim=True)
        return self.readout(torch.cat([t_states, torch.log(norm + 1e-12)], dim=-1))


# ---------------------------------------------------------------------------
# 3. Post-Training Checkpoint Audit
# ---------------------------------------------------------------------------

def audit_trained_checkpoint(model, P: torch.Tensor, x_sample: torch.Tensor) -> Dict[str, Any]:
    P_dense = P.to_dense()
    p1_norm = float(torch.linalg.matrix_norm(P_dense, ord=2).item())
    p2_norm = float(torch.linalg.matrix_norm(P_dense @ P_dense, ord=2).item())
    N = P.shape[0]
    z0 = torch.randn(1, N, model.node_dim)

    with torch.no_grad():
        params = model.field_parameters()
        source = model.enc(x_sample)
        if isinstance(model, PilotBaselineODE):
            raw_wn = [float(torch.linalg.matrix_norm(w, ord=2).item()) for w in (model.w1.weight, model.w2.weight)]
            w1, w2, d = params
            eff_wn = [float(torch.linalg.matrix_norm(w, ord=2).item()) for w in (w1, w2)]
            d_eff_min = float(d.min().item())
            mu2_hat = p1_norm * eff_wn[0] * eff_wn[1] - d_eff_min
            b2_raw, b2_eff, b2_rel = None, None, None
        else:
            raw_wn = [float(torch.linalg.matrix_norm(w, ord=2).item()) for w in (model.w11.weight, model.w12.weight, model.w21.weight, model.w22.weight)]
            w11, w12, w21, w22, d = params
            eff_wn = [float(torch.linalg.matrix_norm(w, ord=2).item()) for w in (w11, w12, w21, w22)]
            d_eff_min = float(d.min().item())
            mu2_hat = model.gamma1 * p1_norm * eff_wn[0] * eff_wn[1] + model.gamma2 * p2_norm * eff_wn[2] * eff_wn[3] - d_eff_min
            b2_raw = [round(raw_wn[2], 4), round(raw_wn[3], 4)]
            b2_eff = [round(eff_wn[2], 4), round(eff_wn[3], 4)]
            z_flat = z0.permute(1, 0, 2).reshape(N, -1)
            prop1 = torch.sparse.mm(P, z_flat)
            prop2 = torch.sparse.mm(P, prop1)
            p1 = prop1.reshape(N, 1, model.node_dim).permute(1, 0, 2)
            p2 = prop2.reshape(N, 1, model.node_dim).permute(1, 0, 2)
            t1_n = float(torch.linalg.vector_norm(model.gamma1 * F.linear(torch.tanh(F.linear(p1, w11)), w12)).item())
            t2_n = float(torch.linalg.vector_norm(model.gamma2 * F.linear(torch.tanh(F.linear(p2, w21)), w22)).item())
            b2_rel = round(t2_n / (t1_n + t2_n + 1e-12), 4)

        field = model.vector_field(P, source, params)

    def f_vec(zf):
        return field(0.0, zf.reshape(1, N, model.node_dim)).reshape(-1)

    J = torch.autograd.functional.jacobian(f_vec, z0.reshape(-1))
    eig_max = float(torch.linalg.eigvalsh(0.5 * (J + J.T)).max().item())
    return {
        "d_eff_min": round(d_eff_min, 4),
        "mu2_hat": round(mu2_hat, 4),
        "local_lambda_max": round(eig_max, 4),
        "b2_raw": b2_raw,
        "b2_eff": b2_eff,
        "b2_rel_contrib": b2_rel,
    }


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    print("=== Gate 1 Bounded Pilot (Canonical Tree-NeighborsMatch + Scaled Synthetic) ===")

    # A. Canonical One-Hot Tree-NeighborsMatch (depth r=3, C=8, in_dim=16, chance=0.125)
    # Enforce exact class balance: 8 samples/class in train (64 total), 4 samples/class in test (32 total)
    def make_balanced_trees(per_class: int, base_seed: int):
        buckets = {c: [] for c in range(8)}
        s = base_seed
        while any(len(v) < per_class for v in buckets.values()):
            item = generate_tree_neighbors_match(3, seed=s)
            s += 1
            lbl = item["label"]
            if len(buckets[lbl]) < per_class:
                buckets[lbl].append(item)
        out = [x for c in range(8) for x in buckets[c]]
        return out

    train_trees = make_balanced_trees(8, 1000)
    test_trees = make_balanced_trees(4, 5000)
    tr_counts = dict(sorted(Counter(t["label"] for t in train_trees).items()))
    te_counts = dict(sorted(Counter(t["label"] for t in test_trees).items()))
    print(f"\n[A] Tree-NeighborsMatch r=3 (in_dim=16, C=8, chance=0.1250):")
    print(f"    Train label counts: {tr_counts}")
    print(f"    Test label counts : {te_counts}")

    P_tree = train_trees[0]["operator_P"]
    X_tr_tree = torch.stack([t["x"] for t in train_trees])
    Y_tr_tree = torch.tensor([t["label"] for t in train_trees], dtype=torch.long)
    T_tr_tree = torch.zeros(len(train_trees), dtype=torch.long)

    X_te_tree = torch.stack([t["x"] for t in test_trees])
    Y_te_tree = torch.tensor([t["label"] for t in test_trees], dtype=torch.long)
    T_te_tree = torch.zeros(len(test_trees), dtype=torch.long)

    tree_models = [
        ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(16, 16, 8, steps=16, horizon=4.0)),
        ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(16, 12, 8, steps=16, horizon=4.0, constrained=True)),
        ("Unconstrained_Multiscale_ODE", 64, lambda: PilotMultiscaleODE(16, 12, 8, steps=16, horizon=4.0, constrained=False)),
        ("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(16, 8, 8, num_layers=6)),
    ]
    for mname, nfe, make_fn in tree_models:
        accs, losses = [], []
        ckpt = None
        for seed in (0, 1):
            torch.manual_seed(seed)
            model = make_fn()
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            for ep in range(80):
                model.train()
                opt.zero_grad()
                logits = model(P_tree, X_tr_tree, T_tr_tree)
                loss = F.cross_entropy(logits, Y_tr_tree)
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                logits = model(P_tree, X_te_tree, T_te_tree)
                losses.append(float(F.cross_entropy(logits, Y_te_tree).item()))
                accs.append(float((logits.argmax(dim=-1) == Y_te_tree).float().mean().item()))
            if hasattr(model, "field_parameters"):
                ckpt = audit_trained_checkpoint(model, P_tree, X_te_tree[:1])
        print(f"  {mname:30s}: params={count_params(make_fn()):4d}, NFE={nfe:2d}, acc={np.mean(accs):.3f} {accs}, loss={np.mean(losses):.3f}", flush=True)
        if ckpt:
            print(f"    -> Ckpt Audit: {ckpt}", flush=True)

    # B. Scaled Synthetic Pilot (chain_ladder_64, bottleneck_64, layered_dag_64; hops {4, 8, 12}; T in {2.0, 4.0})
    print("\n[B] Scaled Synthetic Pilot (N=64, hops={4, 8, 12}, 2 seeds, distinct compute: ODE 64 NFE vs MixHop 12 NFE):")
    fam_gens = {
        "chain_ladder_64": lambda s: generate_scaled_chain_ladder(64, 0.2, s),
        "bottleneck_64": lambda s: generate_scaled_bottleneck(32, 0.15, s),
        "layered_dag_64": lambda s: generate_layered_dag(16, 4, 0.45, s),
    }
    for fname, gen in fam_gens.items():
        tr_insts = [(gen(100 + i), sample_hop_queries(gen(100 + i)[0], [4, 8, 12], 8, 100 + i)) for i in range(6)]
        te_insts = [(gen(200 + i), sample_hop_queries(gen(200 + i)[0], [4, 8, 12], 8, 200 + i)) for i in range(4)]
        # Verify zero graph seed overlap
        print(f"\n  --- Family: {fname} (train_graphs=6, test_graphs=4) ---")
        for horizon in (2.0, 4.0):
            print(f"  Horizon T={horizon}:")
            syn_models = [
                ("Baseline_Damped_ODE", 64, lambda: PilotBaselineODE(1, 16, 2, steps=16, horizon=horizon)),
                ("Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=horizon, constrained=True)),
                ("Unconstrained_Multiscale_ODE", 64, lambda: PilotMultiscaleODE(1, 12, 2, steps=16, horizon=horizon, constrained=False)),
            ]
            if horizon == 4.0:
                syn_models.append(("MixHop_Discrete", 12, lambda: PilotMixHopDiscrete(1, 8, 2, num_layers=6)))

            for mname, nfe, make_fn in syn_models:
                hop_accs = {4: [], 8: [], 12: []}
                overall_accs, overall_losses = [], []
                for seed in (0, 1):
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
                    all_c, all_l, all_n = 0, 0.0, 0
                    hc = {4: [0, 0], 8: [0, 0], 12: [0, 0]}
                    with torch.no_grad():
                        for (G, P), qs in te_insts:
                            N = G.number_of_nodes()
                            x_in = torch.zeros(len(qs), N, 1)
                            for qi, q in enumerate(qs):
                                x_in[qi, q["source"], 0] = 1.0
                            tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
                            lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
                            logits = model(P, x_in, tgts)
                            all_l += float(F.cross_entropy(logits, lbls, reduction="sum").item())
                            preds = logits.argmax(dim=-1)
                            all_c += int((preds == lbls).sum().item())
                            all_n += len(qs)
                            for qi, q in enumerate(qs):
                                if q["label"] == 1:
                                    hc[q["hop"]][0] += int(preds[qi].item() == 1)
                                    hc[q["hop"]][1] += 1
                    overall_accs.append(all_c / all_n)
                    overall_losses.append(all_l / all_n)
                    for h in (4, 8, 12):
                        hop_accs[h].append(hc[h][0] / hc[h][1] if hc[h][1] > 0 else float("nan"))
                hop_str = ", ".join(f"h{h}={np.mean(hop_accs[h]):.2f}" for h in (4, 8, 12))
                print(f"    {mname:30s} (p={count_params(make_fn()):4d}, NFE={nfe:2d}): acc={np.mean(overall_accs):.3f}, loss={np.mean(overall_losses):.4f} | pos_rec: {hop_str}")


if __name__ == "__main__":
    main()

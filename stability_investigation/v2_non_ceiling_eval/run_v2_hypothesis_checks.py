"""
Diagnostic Checks for Peer Review Priorities #1, #2, and Math Verification:
1. Check ||z_t(T)||_2 by hop for Baseline_Damped_ODE vs Multiscale_ODE on bottleneck_128 (T=2.0).
2. Test Baseline_Damped_ODE with eps=1e-30 (in float32 and float64) on bottleneck_128 to test
   whether the k=20/24 collapse is a 1e-12/float32 dynamic-range floor effect or genuine attenuation.
3. Clean same-d (d=12, readout=36) gamma2 sweep in {0.0, 0.2, 0.4, 0.6} on bottleneck_128 (seed=0).
4. Jacobian entry-for-entry check at actual d in {12, 16} and N=64.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from external_validation.src.models import bounded_weight, explicit_rk4_step
from stability_investigation.scripts.run_gate3_bottleneck_study import FixedAlphaBaselineODE, FixedAlphaMultiscaleODE
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics


class FlexEpsBaselineODE(FixedAlphaBaselineODE):
    def __init__(self, *args, eps: float = 1e-12, **kwargs):
        super().__init__(*args, **kwargs)
        self.eps = eps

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
        return self.readout(torch.cat([t_states, torch.log(norm + self.eps)], dim=-1)), norm.squeeze(-1)


def train_and_probe(model, tr_insts, te_insts, dtype=torch.float32, epochs=15):
    model = model.to(dtype)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for ep in range(epochs):
        model.train()
        for inst in tr_insts:
            P = inst["operator_P"].to(dtype)
            qs, N = inst["queries"], inst["num_nodes"]
            x_in = torch.zeros(len(qs), N, 1, dtype=dtype)
            for qi, q in enumerate(qs):
                x_in[qi, q["source"], 0] = 1.0
            tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
            lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
            opt.zero_grad()
            out = model(P, x_in, tgts)
            logits = out[0] if isinstance(out, tuple) else out
            F.cross_entropy(logits, lbls).backward()
            opt.step()

    model.eval()
    norms_by_hop = {h: [] for h in (4, 8, 12, 16, 20, 24)}
    neg_norms = []
    y_by_hop = {h: [] for h in (4, 8, 12, 16, 20, 24)}
    p_by_hop = {h: [] for h in (4, 8, 12, 16, 20, 24)}
    with torch.no_grad():
        for inst in te_insts:
            P = inst["operator_P"].to(dtype)
            qs, N = inst["queries"], inst["num_nodes"]
            x_in = torch.zeros(len(qs), N, 1, dtype=dtype)
            for qi, q in enumerate(qs):
                x_in[qi, q["source"], 0] = 1.0
            tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
            out = model(P, x_in, tgts)
            if isinstance(out, tuple):
                logits, nrms = out
                nrms = nrms.cpu().numpy()
            else:
                logits = out
                nrms = None
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            for qi, q in enumerate(qs):
                h = q["hop"]
                y_by_hop[h].append(q["label"])
                p_by_hop[h].append(float(probs[qi]))
                if nrms is not None:
                    if q["label"] == 1:
                        norms_by_hop[h].append(float(nrms[qi]))
                    else:
                        neg_norms.append(float(nrms[qi]))
    ba_by_hop = {h: compute_binary_metrics(np.array(y_by_hop[h]), np.array(p_by_hop[h]))["ba"] for h in (4, 8, 12, 16, 20, 24)}
    return ba_by_hop, norms_by_hop, neg_norms


def main():
    datasets, _ = build_datasets()
    tr = datasets["bottleneck_128"]["train"][:10]  # 10 train / 15 test for fast diagnostic
    te = datasets["bottleneck_128"]["test"][:15]

    print("=== [1] Priority #1: Dynamic-Range Floor Check (eps & float64) on bottleneck_128 ===")
    for label, eps, dt in [
        ("Baseline (f32, eps=1e-12)", 1e-12, torch.float32),
        ("Baseline (f32, eps=1e-30)", 1e-30, torch.float32),
        ("Baseline (f64, eps=1e-30)", 1e-30, torch.float64),
    ]:
        torch.manual_seed(0)
        m = FlexEpsBaselineODE(1, 16, 2, steps=16, horizon=2.0, eps=eps)
        ba, nb, neg_n = train_and_probe(m, tr, te, dtype=dt, epochs=15)
        med_norms = {h: f"{np.median(nb[h]):.2e}" for h in (4, 8, 12, 16, 20, 24)}
        print(f"  {label:28s}: BA={ {h: round(v,3) for h,v in ba.items()} }")
        print(f"    -> median ||z_t|| by hop: {med_norms} | neg max ||z_t||={max(neg_n):.2e}")

    print("\n=== [2] Priority #2: Same-d (d=12, readout=36) Gamma2 Sweep on bottleneck_128 ===")
    for g2 in (0.0, 0.2, 0.4, 0.6):
        torch.manual_seed(0)
        m = FixedAlphaMultiscaleODE(1, 12, 2, gamma1=1.0 - g2, gamma2=g2, steps=16, horizon=2.0, constrained=True, readout_hidden=36)
        ba, _, _ = train_and_probe(m, tr, te, dtype=torch.float32, epochs=15)
        long_ba = np.mean([ba[h] for h in (12, 16, 20, 24)])
        print(f"  gamma2={g2:.1f} (g1={1-g2:.1f}): long_BA={long_ba:.4f} | BA={ {h: round(v,3) for h,v in ba.items()} }")

    print("\n=== [3] Math Check: Jacobian at real d in {12, 16} and N=64 ===")
    G64 = datasets["bottleneck_64"]["test"][0]["graph"]
    P64 = datasets["bottleneck_64"]["test"][0]["operator_P"]
    P1 = P64.to_dense(); P2 = P1 @ P1; I_N = torch.eye(64)
    for d, m in [(16, FixedAlphaBaselineODE(1, 16, 2, steps=16, horizon=2.0)),
                 (12, FixedAlphaMultiscaleODE(1, 12, 2, steps=16, horizon=2.0, constrained=True, readout_hidden=36))]:
        Z0 = torch.randn(1, 64, d)
        src = torch.zeros(1, 64, d)
        params = m.field_parameters()
        f = m.vector_field(P64, src, params)
        J_auto = torch.autograd.functional.jacobian(lambda zc: f(0.0, zc.reshape(d, 64).T.unsqueeze(0)).squeeze(0).T.reshape(-1), Z0.squeeze(0).T.reshape(-1))
        if d == 16:
            w1, w2, dv = params
            D1 = torch.diag((1.0 - torch.tanh(P1 @ Z0.squeeze(0) @ w1.T)**2).T.reshape(-1))
            J_kron = torch.kron(w2, I_N) @ D1 @ torch.kron(w1, P1) - torch.kron(torch.diag(dv), I_N)
        else:
            w11, w12, w21, w22, dv = params
            D1 = torch.diag((1.0 - torch.tanh(P1 @ Z0.squeeze(0) @ w11.T)**2).T.reshape(-1))
            D2 = torch.diag((1.0 - torch.tanh(P2 @ Z0.squeeze(0) @ w21.T)**2).T.reshape(-1))
            J_kron = 0.6 * torch.kron(w12, I_N) @ D1 @ torch.kron(w11, P1) + 0.4 * torch.kron(w22, I_N) @ D2 @ torch.kron(w21, P2) - torch.kron(torch.diag(dv), I_N)
        err = (J_auto - J_kron).abs().max().item()
        print(f"  N=64, d={d}: max |J_auto - J_kron| = {err:.2e}")
        assert err < 1e-5


if __name__ == "__main__":
    main()

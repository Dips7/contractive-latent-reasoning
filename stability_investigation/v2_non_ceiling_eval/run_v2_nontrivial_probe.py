"""
30-second Probe: Does Multiscale_ODE still beat Baseline_Damped_ODE on bottleneck_128 (T=2.0)
when the 1e-12 log-norm floor and exact-zero negatives are removed?
Tests:
  A) Readout = z_t only (NO log-norm), float64.
  B) Small background input X[:, :, 0] += 0.02 on all nodes (negatives != 0), readout = z_t only, float64.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from external_validation.src.models import explicit_rk4_step
from stability_investigation.scripts.run_gate3_bottleneck_study import FixedAlphaBaselineODE, FixedAlphaMultiscaleODE
from stability_investigation.v2_non_ceiling_eval.generate_and_audit_v2 import build_datasets
from stability_investigation.v2_non_ceiling_eval.run_v2_evaluation import compute_binary_metrics


class NoLogNormBaseline(FixedAlphaBaselineODE):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.readout = nn.Sequential(nn.Linear(self.node_dim, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, P, x_in, target_nodes):
        source = self.enc(x_in)
        field = self.vector_field(P, source, self.field_parameters())
        z = source.clone()
        dt = self.horizon / self.steps
        for k in range(self.steps):
            z = explicit_rk4_step(field, k * dt, z, dt)
        return self.readout(z[torch.arange(z.shape[0], device=z.device), target_nodes])


class NoLogNormMultiscale(FixedAlphaMultiscaleODE):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.readout = nn.Sequential(nn.Linear(self.node_dim, 36), nn.GELU(), nn.Linear(36, 2))

    def forward(self, P, x_in, target_nodes):
        source = self.enc(x_in)
        field = self.vector_field(P, source, self.field_parameters())
        z = source.clone()
        dt = self.horizon / self.steps
        for k in range(self.steps):
            z = explicit_rk4_step(field, k * dt, z, dt)
        return self.readout(z[torch.arange(z.shape[0], device=z.device), target_nodes])


def run_probe(model, tr, te, bg: float = 0.0):
    model = model.to(torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for ep in range(15):
        model.train()
        for inst in tr:
            P = inst["operator_P"].to(torch.float64)
            qs, N = inst["queries"], inst["num_nodes"]
            x_in = torch.full((len(qs), N, 1), bg, dtype=torch.float64)
            for qi, q in enumerate(qs):
                x_in[qi, q["source"], 0] = 1.0
            tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
            lbls = torch.tensor([q["label"] for q in qs], dtype=torch.long)
            opt.zero_grad()
            F.cross_entropy(model(P, x_in, tgts), lbls).backward()
            opt.step()

    model.eval()
    yh, ph = {h: [] for h in (4, 8, 12, 16, 20, 24)}, {h: [] for h in (4, 8, 12, 16, 20, 24)}
    with torch.no_grad():
        for inst in te:
            P = inst["operator_P"].to(torch.float64)
            qs, N = inst["queries"], inst["num_nodes"]
            x_in = torch.full((len(qs), N, 1), bg, dtype=torch.float64)
            for qi, q in enumerate(qs):
                x_in[qi, q["source"], 0] = 1.0
            tgts = torch.tensor([q["target"] for q in qs], dtype=torch.long)
            probs = F.softmax(model(P, x_in, tgts), dim=-1)[:, 1].cpu().numpy()
            for qi, q in enumerate(qs):
                yh[q["hop"]].append(q["label"])
                ph[q["hop"]].append(float(probs[qi]))
    return {h: round(compute_binary_metrics(np.array(yh[h]), np.array(ph[h]))["ba"], 3) for h in (4, 8, 12, 16, 20, 24)}


def main():
    datasets, _ = build_datasets()
    tr = datasets["bottleneck_128"]["train"][:10]
    te = datasets["bottleneck_128"]["test"][:15]

    for cond, bg in [("Cond A: No log-norm, bg=0.0, float64", 0.0), ("Cond B: No log-norm, bg=0.02, float64", 0.02)]:
        print(f"\n=== {cond} ===")
        torch.manual_seed(0)
        ba_base = run_probe(NoLogNormBaseline(1, 16, 2, steps=16, horizon=2.0), tr, te, bg=bg)
        torch.manual_seed(0)
        ba_multi = run_probe(NoLogNormMultiscale(1, 12, 2, steps=16, horizon=2.0, constrained=True, readout_hidden=36), tr, te, bg=bg)
        print(f"  Baseline_Damped_ODE: {ba_base}")
        print(f"  Multiscale_ODE     : {ba_multi}")


if __name__ == "__main__":
    main()

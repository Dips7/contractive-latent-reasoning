# V2 Non-Ceiling Graph Propagation & Clamp-Scale Replication Package (`v2_non_ceiling_eval`)

Self-contained, versioned replication suite isolated from the original Gate 3 results. All `float64` scripts reproduce the tables in `stability_investigation/jcaes_submission/03_Manuscript.md`.

## Clean-Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 numpy==2.0.2 networkx==3.2.1 scikit-learn matplotlib
```

## Integrity Verification
Verify all tracked files against `MANIFEST_SHA256.json`:
```bash
cd stability_investigation/v2_non_ceiling_eval
python3 -c 'import json; [print(f"{v}  {k}") for k, v in json.load(open("MANIFEST_SHA256.json")).items()]' | shasum -a 256 -c
```

## Exact Replication Commands (from `contractive-latent-reasoning/`)
1. **Dataset Generation & Independent Audits (`bottleneck_64`, `bottleneck_128`, `single_dag_128`):**
   ```bash
   python3 stability_investigation/v2_non_ceiling_eval/generate_and_audit_v2.py
   python3 stability_investigation/v2_non_ceiling_eval/audit_single_dag_128.py
   ```
2. **Original `float32` V2 Evaluation & Sklearn Metric Parity:**
   ```bash
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_evaluation.py
   python3 stability_investigation/v2_non_ceiling_eval/verify_v2_metrics.py
   ```
3. **Full `float64` Trained Models, De-Confounding (`d=0` / Unclamped), & Untrained/Odd-Hop Controls:**
   ```bash
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_controls.py
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_trained_and_deconfound.py
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_extra_controls.py
   ```
4. **Scaled-Clamp $3 \times 3$ Grid ($s \in \{1.0, 1.5, 2.0\} \times \gamma_2 \in \{0.0, 0.2, 0.4\}$, $\alpha_{\min}=0.50$):**
   ```bash
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_scaled_clamp.py
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_scaled_grid.py
   ```
5. **Bridge-Free Topology (`single_dag_128`), Horizon Sweep ($T \in \{1, 4\}$), $\alpha_{\min}$ Sweep ($\{0.25, 1.00\}$), & Non-Zero Background ($X_{\text{bg}}=0.02$):**
   ```bash
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_non_bottleneck.py
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_horizon_sweep.py
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_alpha_sweep.py
   python3 stability_investigation/v2_non_ceiling_eval/run_v2_float64_nonzero_bg.py
   ```

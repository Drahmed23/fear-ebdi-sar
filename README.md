# Fear-EBDI: Prospect-Based Computational Fear for Multi-Agent SAR

Official implementation and experimental datasets for *"A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue"* (Dridi, 2026).

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing Paper Results

1. **Verify Theorems 1–4 & run 15-seed sanity check:**
```bash
python run_step3_verify.py
```

2. **Run full Monte Carlo experiments (2,090 episodes across Exp. 1A–1D & Exp. 2):**
```bash
python -m experiments.exp1_ablation
python -m experiments.exp1_coping_factorial
python -m experiments.exp2_contagion
```

3. **Generate statistical tables (Wilcoxon, Holm–Bonferroni, matched-pairs rank-biserial r) and publication figures:**
```bash
python -m experiments.stats_plots
```

4. **Launch interactive episode replay viewer:**
```bash
python replay_viewer.py
```
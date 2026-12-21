# Fear-EBDI: Prospect-Based Computational Fear for Multi-Agent SAR

[![Preprint DOI](https://img.shields.io/badge/Preprint_DOI-10.5281%2Fzenodo.25501317-blue)](https://doi.org/10.5281/zenodo.25501317)
[![Code DOI](https://img.shields.io/badge/Code_DOI-10.5281%2Fzenodo.25501935-teal)](https://doi.org/10.5281/zenodo.25501935)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0001--1619--2989-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0001-1619-2989)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Preprint:** *A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue* — Ahmed Dridi (2026). Full PDF available on Zenodo: https://doi.org/10.5281/zenodo.25501317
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
## Citation

If you use this architecture, code, or 2,090-episode SAR benchmark, please cite both the preprint and the software archive:

```bibtex
@misc{dridi2026fearebdi_preprint,
  author       = {Dridi, Ahmed},
  title        = {A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25501317},
  url          = {[https://doi.org/10.5281/zenodo.25501317](https://doi.org/10.5281/zenodo.25501317)}
}

@software{dridi2026fearebdi_code,
  author       = {Dridi, Ahmed},
  title        = {Fear-EBDI: Prospect-Based Computational Fear Architecture for Multi-Agent SAR},
  version      = {1.0.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25501935},
  url          = {[https://doi.org/10.5281/zenodo.25501935](https://doi.org/10.5281/zenodo.25501935)}
}
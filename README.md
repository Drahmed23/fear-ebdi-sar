# Fear-EBDI: Prospect-Based Computational Fear for Multi-Agent SAR

[![Preprint DOI](https://img.shields.io/badge/Preprint_DOI-10.5281%2Fzenodo.25494462-blue)](https://doi.org/10.5281/zenodo.25494462)
[![Code DOI](https://img.shields.io/badge/Code_DOI-10.5281%2Fzenodo.25501317-teal)](https://doi.org/10.5281/zenodo.25501317)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0001--1619--2989-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0001-1619-2989)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Preprint:** *A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue* — Ahmed Dridi (2026). Full PDF available on Zenodo: https://doi.org/10.5281/zenodo.25494462

Official implementation and experimental datasets for *"A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue"* (Dridi, 2026).

![One frame of the replay viewer: the map with fire, agents and victims on the left, and each agent's fear over time on the right](Figure_1.png)

The full model description, in the ODD format, is in [`docs/ODD.md`](docs/ODD.md).

## Setup

Requires Python 3.10 or later. Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

If those versions are not available for your Python, run `pip install numpy scipy matplotlib pandas` instead.

## Quick check (under a minute)

```bash
python run_step2_check.py     # same seed gives same result; stability guard; rational baseline
python run_step3_verify.py    # Theorems 1-4, then a 15-seed sanity benchmark
```

The sanity benchmark uses a lower fear sensitivity (alpha = 0.55) than Experiment 1A (alpha = 0.70), so its numbers differ from the paper's.

## Reproducing the paper's results

The 2,210 episodes take about 10 minutes of processor time in total. The scripts use all processor cores but one. Run everything from the main folder. Each script overwrites its own files in `results/`.

```bash
python -m experiments.exp1_ablation          # Exp. 1A, 1B, 1C: 1,420 episodes
python -m experiments.exp1_coping_factorial  # Exp. 1D: 240 episodes
python -m experiments.exp2_contagion         # Exp. 2: 550 episodes
python -m experiments.stats_plots            # all tables, tests and figures
```

Seeds are fixed, so the results should match the files in `results/`, apart from rounding in the last digit.

To see the tables and figures without running the simulations, run only the last command.

## Watching an episode

```bash
python replay_viewer.py
python replay_viewer.py --variant rational --seed 7
python replay_viewer.py --save-frame frame.png --tick 70   # no window needed
```

## Files

| Path | Contents |
|---|---|
| `src/config.py` | All parameters |
| `src/env/sar_env.py` | The world: grid, fire, victims, agent bodies |
| `src/agent/beliefs.py` | Beliefs, sensing and messages |
| `src/agent/appraisal.py` | Threat, coping, fear dynamics and modes |
| `src/agent/planner.py` | Risk-weighted path planning |
| `src/agent/bdi_core.py` | The agent and its five baselines |
| `src/simulation.py` | The episode loop shared by every script |
| `experiments/` | Experiments, statistics and figures |
| `results/` | Published data and figures |
| `docs/ODD.md` | Model description |

## Citation

If you use this architecture, code, or 2,210-episode SAR benchmark, please cite both the preprint and the software archive:

The archived version 1.0.0 holds 2,090 episodes. The other 120, for the Rational-BDI + Replan variant, are in this repository and will be archived with version 1.1.0.

```bibtex
@misc{dridi2026fearebdi_preprint,
  author       = {Dridi, Ahmed},
  title        = {A Prospect-Based Computational Fear Architecture for Emotional BDI Agents in Stochastic Multi-Agent Search and Rescue},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25494462},
  url          = {https://doi.org/10.5281/zenodo.25494462}
}

@software{dridi2026fearebdi_code,
  author       = {Dridi, Ahmed},
  title        = {Fear-EBDI: Prospect-Based Computational Fear Architecture for Multi-Agent SAR},
  version      = {1.0.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25501317},
  url          = {https://doi.org/10.5281/zenodo.25501317}
}
```

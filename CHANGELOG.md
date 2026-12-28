# Changelog

## 1.1.0 (unreleased)

The published results of the five original variants are unchanged. All 2,090 episodes
were rerun, and every value shared with the 1.0.0 data files agrees to within
floating-point rounding.

This version adds a sixth variant, Rational-BDI + Replan. In 1.0.0, Rational-BDI was the
only variant that did not replan when the next cells looked dangerous, and this was not
documented. The new variant separates the effect of fear from the effect of replanning.

### Fixed
- `run_step3_verify.py` stopped at the Theorem 4 check because of an outdated call.
- `run_step2_check.py` could not start because it imported a class that no longer exists.
- `experiments/exp1_ablation.py` silently skipped Experiment 1C when its results file
  already existed. It now always runs. Use `--skip-sweep` to skip it on purpose.
- `experiments/stats_plots.py` reads results at full precision, so rank-based p-values
  match the paper exactly.

### Added
- Variant `rational_replan` in Experiments 1A and 1B (120 new episodes, 2,210 in total).
  Family-wide p-values now cover 15 and 20 tests instead of 12 and 16.
- `docs/ODD.md`: model description following the ODD protocol.
- Holm-adjusted `p_H2` and `p_exp` values in the output of `stats_plots.py`.
- Options in `replay_viewer.py` to choose the episode and to save a single frame.
- Docstrings throughout, and tested package versions in `requirements.txt`.

### Changed
- One shared episode loop (`src/simulation.py`) replaces six copies.
- Long functions in the agent, environment and planner are split into smaller ones.
- `results/exp1_yerkes_dodson.csv` regenerated with the current columns. It gains
  `perished`, `abort_switches` and `short_abort_bursts`, and loses `agents_alive` and
  `burned_cells`, which nothing used.
- `Figure_1.png` replaced. The old image came from an earlier version with six victims.

## 1.0.0 (2026-12-21)

First public release.

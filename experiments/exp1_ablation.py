"""Experiments 1A-1C: five-variant ablation and fear-sensitivity sweep.

1A  six-agent team,   5 variants x 60 seeds  -> results/exp1_multi_ablation.csv
1B  single Responder, 5 variants x 60 seeds  -> results/exp1_single_ablation.csv
1C  alpha x lambda sweep, 28 cells x 25 seeds -> results/exp1_yerkes_dodson.csv

Run with: python -m experiments.exp1_ablation [--skip-sweep]
"""
from __future__ import annotations
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from src.config import FearParams
from src.simulation import (
    MULTI_AGENT_TEAM,
    SINGLE_AGENT_TEAM,
    build_episode,
    run_episode,
    summary_rates,
    ticks_in_mode,
)

VARIANTS = (
    "rational",
    "rule_threshold",
    "adaptive_rule",
    "fear_no_coping",
    "full_fear",
)
ABLATION_SEEDS = 60
SWEEP_SEEDS = 25
SWEEP_ALPHAS = (0.00, 0.30, 0.60, 0.90, 1.20, 1.50, 1.75)
SWEEP_LAMBDAS = (0.05, 0.10, 0.15, 0.25)


def _run_single_sim(args: tuple) -> dict:
    """Run one episode and return one row of results.

    `args` is (variant, seed, alpha, lambda, kappa, team_mode), where team_mode
    is "multi" or "single".
    """
    variant, seed, alpha, lam, kappa, team_mode = args
    params = FearParams(
        dt=0.5,
        alpha=0.0 if variant == "rational" else alpha,
        lam=lam,
        kappa=kappa,
    )
    team = SINGLE_AGENT_TEAM if team_mode == "single" else MULTI_AGENT_TEAM
    env, agents = build_episode(seed, params, variant=variant, team_caps=team)
    m = run_episode(env, agents)
    rescue, survival, f1 = summary_rates(m)
    all_fears = [f for ag in agents for f in ag.fear_history]

    return {
        "team_mode": team_mode,
        "variant": variant,
        "seed": seed,
        "alpha": alpha,
        "lam": lam,
        "kappa": kappa,
        "ticks": m["ticks"],
        "rescued": m["rescued"],
        "perished": m["perished"],
        "rescue_rate": rescue,
        "survival_rate": survival,
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": f1,
        "abort_ticks": ticks_in_mode(agents, "SELF_PRESERVE"),
        "vigilant_ticks": ticks_in_mode(agents, "VIGILANT"),
        "abort_switches": sum(ag.abort_switches for ag in agents),
        "short_abort_bursts": sum(
            ag.count_short_abort_bursts(min_dwell=6) for ag in agents
        ),
        "suppressions": sum(ag.suppress_count for ag in agents),
        "handoffs": sum(ag.handoff_count for ag in agents),
        "reconsiders": sum(ag.reconsider_count for ag in agents),
        "mean_fear": sum(all_fears) / max(1, len(all_fears)),
        "max_fear": max(all_fears) if all_fears else 0.0,
    }


def _run_and_save(label: str, tasks: list[tuple], out_csv: str, n_workers: int) -> None:
    """Run `tasks` in parallel and write one row per episode to `out_csv`."""
    t0 = time.perf_counter()
    print(f"Running {label} ({len(tasks)} episodes) on {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_run_single_sim, tasks))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    """Run experiments 1A, 1B and, unless skipped, 1C."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-sweep",
        action="store_true",
        help="keep the existing exp1_yerkes_dodson.csv instead of rerunning 1C",
    )
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 1)

    for team_mode in ("multi", "single"):
        tasks = [
            (v, seed, 0.70, 0.15, 0.0, team_mode)
            for v in VARIANTS
            for seed in range(ABLATION_SEEDS)
        ]
        out_csv = f"results/exp1_{team_mode}_ablation.csv"
        _run_and_save(f"Exp 1 ({team_mode})", tasks, out_csv, n_workers)

    if args.skip_sweep:
        print("Skipped Exp 1C at your request. Its results file was NOT regenerated.")
        return

    sweep_tasks = [
        ("full_fear", seed, alpha, lam, 0.0, "multi")
        for lam in SWEEP_LAMBDAS
        for alpha in SWEEP_ALPHAS
        if 0.5 * (lam + alpha) <= 1.0 + 1e-12  # Theorem 1 stability condition
        for seed in range(SWEEP_SEEDS)
    ]
    _run_and_save(
        "Exp 1C (alpha x lambda sweep)",
        sweep_tasks,
        "results/exp1_yerkes_dodson.csv",
        n_workers,
    )


if __name__ == "__main__":
    main()

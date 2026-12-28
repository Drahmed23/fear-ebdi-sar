"""Experiment 1D: 2 x 2 factorial that separates two parts of coping.

Factor 1 is fear attenuation (eta = 0 or 0.75). Factor 2 is active fire
suppression (off or on). Hand-off priority stays on in all four cells.
Each cell runs the same 60 seeds. Output: results/exp1_coping_factorial.csv

Run with: python -m experiments.exp1_coping_factorial
"""
from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from src.config import FearParams
from src.simulation import build_episode, run_episode, summary_rates, ticks_in_mode

# (cell name, eta, suppression enabled)
CELLS = (
    ("A_eta0_suppOff", 0.00, False),
    ("B_eta75_suppOff", 0.75, False),
    ("C_eta0_suppOn", 0.00, True),
    ("D_eta75_suppOn", 0.75, True),
)
NUM_SEEDS = 60


def _run_factorial_sim(args: tuple) -> dict:
    """Run one episode for (cell name, eta, suppression enabled, seed)."""
    cell_id, eta_val, supp_on, seed = args
    params = FearParams(dt=0.5, alpha=0.70, lam=0.15, kappa=0.0, eta=eta_val)
    env, agents = build_episode(
        seed,
        params,
        variant="full_fear",
        enable_suppression=supp_on,
        enable_handoffs=True,
    )
    m = run_episode(env, agents)
    rescue, survival, f1 = summary_rates(m)
    all_fears = [f for ag in agents for f in ag.fear_history]
    return {
        "cell": cell_id,
        "eta_on": eta_val > 0.0,
        "eta": eta_val,
        "supp_on": supp_on,
        "seed": seed,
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
        "mean_fear": sum(all_fears) / max(1, len(all_fears)),
    }


def main() -> None:
    """Run all four cells and save one row per episode."""
    os.makedirs("results", exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    tasks = [
        (cid, eta, supp, seed) for cid, eta, supp in CELLS for seed in range(NUM_SEEDS)
    ]

    t0 = time.perf_counter()
    print(
        f"Running Exp 1D 2x2 Coping Factorial ({len(tasks)} episodes) "
        f"on {n_workers} workers..."
    )
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_run_factorial_sim, tasks))

    out_csv = "results/exp1_coping_factorial.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

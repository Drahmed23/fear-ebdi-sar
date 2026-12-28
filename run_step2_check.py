"""Quick check: determinism, the stability guard and the rational baseline.

Run with: python run_step2_check.py
"""
from __future__ import annotations
import numpy as np

from src.config import FearParams
from src.simulation import build_episode, run_episode


def run_rational_episode(seed: int) -> dict:
    """Run one episode with a team that feels no fear (Rational-BDI)."""
    params = FearParams(alpha=0.0, kappa=0.0)
    env, agents = build_episode(seed, params, variant="rational")
    return run_episode(env, agents)


def main() -> None:
    """Run the three checks and print a short summary."""
    # 1. The same seed must give identical metrics.
    m1 = run_rational_episode(seed=42)
    m2 = run_rational_episode(seed=42)
    if m1 != m2:
        raise AssertionError(f"Non-deterministic run detected: {m1} vs {m2}")
    print("Determinism check PASSED:", m1)

    # 2. The guard must reject parameters that break the Theorem 1 condition.
    try:
        FearParams(dt=1.0, lam=0.2, alpha=0.6, kappa=0.5).validate_cfl()
    except ValueError as error:
        print("CFL guard check PASSED:", error)
    else:
        raise AssertionError("CFL guard failed to trigger")

    # 3. Ten-seed summary of the rational baseline.
    results = [run_rational_episode(seed=s) for s in range(10)]
    rescued = np.mean([r["rescued"] / r["total_victims"] for r in results])
    survival = np.mean([r["agents_alive"] / r["total_agents"] for r in results])
    ticks = np.mean([r["ticks"] for r in results])
    print(
        f"\nRational-BDI (10 seeds) -> "
        f"Rescue Rate: {rescued:.1%} | Agent Survival: {survival:.1%} | "
        f"Avg Ticks: {ticks:.1f}"
    )


if __name__ == "__main__":
    main()

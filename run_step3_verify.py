"""Numerical checks of Theorems 1-4, then a 15-seed sanity benchmark.

The benchmark uses alpha = 0.55 and leaves out Adaptive-Rule, so its numbers
differ from Experiment 1A (alpha = 0.70, 60 seeds) in the paper.

Run with: python run_step3_verify.py
"""
from __future__ import annotations
import math
import time
import numpy as np

from src.agent.appraisal import update_fear_ode, update_hysteresis_mode
from src.agent.beliefs import BeliefPacket
from src.config import FearParams
from src.simulation import build_episode, run_episode, ticks_in_mode


def verify_theorems() -> None:
    """Check each theorem on random or worst-case inputs; stop if one fails."""
    print("=== Numerical Verification of Theorems 1–4 ===")
    p = FearParams(dt=1.0, lam=0.10, alpha=0.40, kappa=0.40)
    p.validate_cfl()

    # Theorem 1: Strict Forward Invariance of [0, 1]^N without clipping
    rng = np.random.default_rng(0)
    f = np.array([0.0, 0.5, 1.0])
    for _ in range(1000):
        e = rng.uniform(0.0, 1.0, size=3)
        f_new = np.zeros(3)
        for i in range(3):
            pkts = [
                BeliefPacket(j, (0, j), float(f[j]), [], {})
                for j in range(3)
                if j != i
            ]
            f_new[i] = update_fear_ode(float(f[i]), float(e[i]), (0, i), pkts, p)
        assert np.all((f_new >= -1e-15) & (f_new <= 1.0 + 1e-15)), f"Thm 1 failed: {f_new}"
        f = f_new
    print("  [PASS] Theorem 1: Strict Forward Invariance on [0, 1]^N (1000 random steps)")

    # Theorem 2: Global Exponential Calm Recovery under E_i = 0
    f = np.array([0.95, 0.20, 0.60])
    m0 = float(np.max(f))
    for k in range(1, 60):
        f_new = np.zeros(3)
        for i in range(3):
            pkts = [
                BeliefPacket(j, (0, 0), float(f[j]), [], {})
                for j in range(3)
                if j != i
            ]
            f_new[i] = update_fear_ode(float(f[i]), 0.0, (0, 0), pkts, p)
        f = f_new
        bound = ((1.0 - p.dt * p.lam) ** k) * m0
        assert float(np.max(f)) <= bound + 1e-12
    assert float(np.max(f)) < 0.005
    print("  [PASS] Theorem 2: Exponential Calm Recovery bound verified")

    # Theorem 3: Exact Closed-Form Panic Contagion Phase Transition kappa_2^crit
    lam, alpha, theta = 0.10, 0.35, 0.70
    e1, e2 = 0.90, 0.25
    f1_star = (alpha * e1) / (lam + alpha * e1)
    kappa_crit = ((lam * theta / (1.0 - theta)) - alpha * e2) / (f1_star - theta)
    for delta, expect_above in [(-0.02, False), (+0.02, True)]:
        p3 = FearParams(dt=0.25, lam=lam, alpha=alpha, kappa=kappa_crit + delta, d0_comm=1e9)
        f2 = 0.0
        for _ in range(3000):
            f2 = update_fear_ode(f2, e2, (0, 0), [BeliefPacket(0, (0, 0), f1_star, [], {})], p3)
        assert (f2 > theta) == expect_above
    print(f"  [PASS] Theorem 3: Phase Transition exact at kappa_crit = {kappa_crit:.4f}")

    # Theorem 4: Minimum Dwell-Time (Anti-Thrashing)
    p4 = FearParams(dt=1.0, lam=0.10, alpha=0.35, kappa=0.0, theta_recover=0.45, theta_abort=0.70)
    k_min = math.ceil(
        math.log(p4.theta_recover / p4.theta_abort) / math.log(1.0 - p4.dt * p4.lam)
    )
    f_val = p4.theta_abort
    mode = update_hysteresis_mode("CALM", f_val, p4)
    dwell = 0
    while mode == "SELF_PRESERVE":
        dwell += 1
        f_val = update_fear_ode(f_val, 0.0, (0, 0), [], p4)
        mode = update_hysteresis_mode(mode, f_val, p4)
    assert dwell >= k_min
    print(f"  [PASS] Theorem 4: Min Dwell-Time (theory={k_min}, observed={dwell} ticks)")


def run_benchmark(num_seeds: int = 15) -> None:
    """Compare four variants on the same seeds and print one line for each."""
    print(f"\n=== 4-Variant Sanity Benchmark ({num_seeds} paired seeds, alpha=0.55) ===")
    t0 = time.perf_counter()

    for variant in ("rational", "rule_threshold", "fear_no_coping", "full_fear"):
        params = FearParams(alpha=0.0 if variant == "rational" else 0.55, kappa=0.0)
        rescues, survs, hps, aborts, supps, mf_s, mf_r = [], [], [], [], [], [], []
        for seed in range(num_seeds):
            env, agents = build_episode(seed, params, variant=variant)
            m = run_episode(env, agents)
            rescues.append(m["rescued"] / m["total_victims"])
            survs.append(m["agents_alive"] / m["total_agents"])
            hps.append(m["mean_hp_frac"])
            aborts.append(ticks_in_mode(agents, "SELF_PRESERVE"))
            supps.append(sum(a.suppress_count for a in agents))
            mf_s.append(np.mean([max(a.fear_history) for a in agents[:3]]))
            mf_r.append(np.mean([max(a.fear_history) for a in agents[3:]]))

        print(
            f"{variant:15s} | Rescue: {np.mean(rescues):5.1%} | Surv: {np.mean(survs):5.1%} | "
            f"MeanHP: {np.mean(hps):5.1%} | AbortTicks: {np.mean(aborts):5.1f} | "
            f"MaxF(S/R): {np.mean(mf_s):.2f}/{np.mean(mf_r):.2f} | Supps: {np.mean(supps):4.1f}"
        )
    print(f"Completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    verify_theorems()
    run_benchmark(num_seeds=15)

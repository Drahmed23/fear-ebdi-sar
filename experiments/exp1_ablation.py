from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import os
import time
import numpy as np
import pandas as pd

from src.agent.bdi_core import FearEBDIAgent
from src.agent.beliefs import BeliefPacket
from src.config import AgentCapabilities, EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


def _run_single_sim(args: tuple) -> dict:
    variant, seed, alpha, lam, kappa, team_mode = args
    cfg = EnvConfig()
    eff_alpha = 0.0 if variant == "rational" else alpha
    params = FearParams(alpha=eff_alpha, lam=lam, kappa=kappa)

    team_caps: list[AgentCapabilities] = (
        [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3
        if team_mode == "multi"
        else [RESPONDER_CAPS]
    )

    env = SAREnvironment(cfg, team_caps, seed=seed)
    agents = [
        FearEBDIAgent(i, caps, env.grid, env.base_cells, cfg, params, variant=variant)
        for i, caps in enumerate(team_caps)
    ]

    last_pkts: dict[int, BeliefPacket] = {}
    while not env.is_done():
        acts, new_pkts = {}, {}
        for i, ag in enumerate(agents):
            obs = env.get_observation(i)
            inbox = [last_pkts[j] for j in env.comm_neighbors(i) if j in last_pkts]
            acts[i], new_pkts[i] = ag.step(obs, inbox)
        env.step(acts)
        last_pkts = new_pkts

    m = env.metrics()
    rescue_rate = m["rescued"] / m["total_victims"]
    survival_rate = m["agents_alive"] / m["total_agents"]
    # Harmonic-style composite safety-mission score (0 if either rescue or survival = 0)
    composite_f1 = (
        2.0 * rescue_rate * survival_rate / (rescue_rate + survival_rate)
        if (rescue_rate + survival_rate) > 0
        else 0.0
    )

    abort_ticks = sum(a.mode_history.count("SELF_PRESERVE") for a in agents)
    vigilant_ticks = sum(a.mode_history.count("VIGILANT") for a in agents)
    suppressions = sum(a.suppress_count for a in agents)
    handoffs = sum(a.handoff_count for a in agents)
    reconsiders = sum(a.reconsider_count for a in agents)
    mean_fear = float(np.mean([np.mean(a.fear_history) for a in agents]))
    max_fear = float(np.max([np.max(a.fear_history) for a in agents]))

    return {
        "team_mode": team_mode,
        "variant": variant,
        "seed": seed,
        "alpha": eff_alpha,
        "lam": lam,
        "kappa": kappa,
        "ticks": m["ticks"],
        "rescued": m["rescued"],
        "rescue_rate": rescue_rate,
        "agents_alive": m["agents_alive"],
        "survival_rate": survival_rate,
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": composite_f1,
        "abort_ticks": abort_ticks,
        "vigilant_ticks": vigilant_ticks,
        "suppressions": suppressions,
        "handoffs": handoffs,
        "reconsiders": reconsiders,
        "mean_fear": mean_fear,
        "max_fear": max_fear,
        "burned_cells": m["burned_cells"],
    }


def main() -> None:
    os.makedirs("results", exist_ok=True)
    workers = max(1, (os.cpu_count() or 2) - 1)
    variants = ("rational", "rule_threshold", "fear_no_coping", "full_fear")

    # 1A & 1B: 60 paired seeds across all 4 variants (Multi-Agent + Single-Agent)
    t0 = time.perf_counter()
    tasks_ablation = []
    for team_mode in ("multi", "single"):
        for variant in variants:
            for seed in range(60):
                tasks_ablation.append((variant, seed, 0.70, 0.15, 0.0, team_mode))

    print(f"Running Exp 1A/1B ({len(tasks_ablation)} episodes) on {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run_single_sim, tasks_ablation))

    df_all = pd.DataFrame(rows)
    df_all[df_all["team_mode"] == "multi"].to_csv("results/exp1_multi_ablation.csv", index=False)
    df_all[df_all["team_mode"] == "single"].to_csv("results/exp1_single_ablation.csv", index=False)
    print(f"Exp 1A/1B saved in {time.perf_counter() - t0:.1f}s")

    # 1C: Yerkes-Dodson 2D parameter sweep over (alpha, lam) for Full Fear-EBDI
    t1 = time.perf_counter()
    alphas = [0.00, 0.30, 0.60, 0.90, 1.20, 1.50, 1.75]
    lams = [0.05, 0.10, 0.15, 0.25]
    tasks_yd = []
    for lam in lams:
     for alpha in alphas:
        if 0.5 * (lam + alpha) <= 1.0 + 1e-12:
            for seed in range(25):
                tasks_yd.append(("full_fear", seed, alpha, lam, 0.0, "multi"))
    
    print(f"Running Exp 1C Yerkes-Dodson sweep ({len(tasks_yd)} episodes)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows_yd = list(ex.map(_run_single_sim, tasks_yd))

    pd.DataFrame(rows_yd).to_csv("results/exp1_yerkes_dodson.csv", index=False)
    print(f"Exp 1C saved in {time.perf_counter() - t1:.1f}s")


if __name__ == "__main__":
    main()
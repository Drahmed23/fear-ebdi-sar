from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import os
import time
import numpy as np
import pandas as pd

from src.agent.bdi_core import FearEBDIAgent
from src.agent.beliefs import BeliefPacket
from src.config import EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


def _run_contagion_sim(args: tuple) -> dict:
    kappa, seed, share_beliefs = args
    cfg = EnvConfig()
    # alpha=0.45, lam=0.10 -> allows kappa in [0.0, 0.45] strictly inside CFL <= 1.0
    params = FearParams(dt=0.5, alpha=0.55, lam=0.15, kappa=kappa)
    team_caps = [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3

    env = SAREnvironment(cfg, team_caps, seed=seed)
    agents = [
        FearEBDIAgent(i, caps, env.grid, env.base_cells, cfg, params, variant="full_fear")
        for i, caps in enumerate(team_caps)
    ]

    last_pkts: dict[int, BeliefPacket] = {}
    while not env.is_done():
        acts, new_pkts = {}, {}
        for i, ag in enumerate(agents):
            obs = env.get_observation(i)
            inbox = (
                [last_pkts[j] for j in env.comm_neighbors(i) if j in last_pkts]
                if share_beliefs
                else []
            )
            acts[i], new_pkts[i] = ag.step(obs, inbox)
        env.step(acts)
        last_pkts = new_pkts

    m = env.metrics()
    rescue_rate = m["rescued"] / m["total_victims"]
    survival_rate = m["agents_alive"] / m["total_agents"]
    composite_f1 = (
        2.0 * rescue_rate * survival_rate / (rescue_rate + survival_rate)
        if (rescue_rate + survival_rate) > 0
        else 0.0
    )

    scouts = agents[:3]
    responders = agents[3:]
    scout_aborts = sum(a.mode_history.count("SELF_PRESERVE") for a in scouts)
    resp_aborts = sum(a.mode_history.count("SELF_PRESERVE") for a in responders)
    scout_mean_f = float(np.mean([np.mean(a.fear_history) for a in scouts]))
    resp_mean_f = float(np.mean([np.mean(a.fear_history) for a in responders]))
    # Collective panic ticks: ticks where >= 4 of 6 agents are simultaneously in SELF_PRESERVE
    t_len = min(len(a.mode_history) for a in agents)
    collective_panic_ticks = sum(
        1
        for t in range(t_len)
        if sum(1 for a in agents if a.mode_history[t] == "SELF_PRESERVE") >= 4
    )

    return {
        "condition": "no_comm" if not share_beliefs else f"kappa_{kappa:.2f}",
        "share_beliefs": share_beliefs,
        "kappa": kappa,
        "seed": seed,
        "rescue_rate": rescue_rate,
        "survival_rate": survival_rate,
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": composite_f1,
        "scout_abort_ticks": scout_aborts,
        "responder_abort_ticks": resp_aborts,
        "scout_mean_fear": scout_mean_f,
        "responder_mean_fear": resp_mean_f,
        "collective_panic_ticks": collective_panic_ticks,
        "suppressions": sum(a.suppress_count for a in agents),
        "handoffs": sum(a.handoff_count for a in agents),
    }


def main() -> None:
    os.makedirs("results", exist_ok=True)
    workers = max(1, (os.cpu_count() or 2) - 1)
    kappas = [0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.30]

    tasks = []
    # Isolated baseline (no communication at all)
    for seed in range(50):
        tasks.append((0.0, seed, False))
    # Full contagion sweep with belief sharing enabled
    for kap in kappas:
        for seed in range(50):
            tasks.append((kap, seed, True))

    t0 = time.perf_counter()
    print(f"Running Exp 2 Contagion Sweep ({len(tasks)} episodes) on {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run_contagion_sim, tasks))

    df = pd.DataFrame(rows)
    df.to_csv("results/exp2_contagion.csv", index=False)
    print(f"Exp 2 saved in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
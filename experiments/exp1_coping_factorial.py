from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from src.agent.bdi_core import FearEBDIAgent
from src.config import EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


def _run_factorial_sim(args: tuple) -> dict:
    cell_id, eta_val, supp_on, seed = args
    cfg = EnvConfig()
    team_caps = [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3
    params = FearParams(dt=0.5, alpha=0.70, lam=0.15, kappa=0.0, eta=eta_val)

    env = SAREnvironment(cfg, team_caps, seed=seed)
    agents = [
        FearEBDIAgent(
            i,
            caps,
            env.grid,
            env.base_cells,
            cfg,
            params,
            variant="full_fear",
            scout_ids={0, 1, 2},
            enable_suppression=supp_on,
            enable_handoffs=True,
        )
        for i, caps in enumerate(team_caps)
    ]

    last_packets = {}
    while not env.is_done():
        actions = {}
        new_packets = {}
        for i, ag in enumerate(agents):
            obs = env.get_observation(i)
            inbox = [last_packets[j] for j in env.comm_neighbors(i) if j in last_packets]
            actions[i], new_packets[i] = ag.step(obs, inbox)
        env.step(actions)
        last_packets = new_packets

    m = env.metrics()
    r = m["rescued"] / max(1, m["total_victims"])
    s = m["agents_alive"] / max(1, m["total_agents"])
    f1 = (2.0 * r * s / (r + s)) if (r + s) > 0 else 0.0

    all_fears = [f for ag in agents for f in ag.fear_history]
    return {
        "cell": cell_id,
        "eta_on": eta_val > 0.0,
        "eta": eta_val,
        "supp_on": supp_on,
        "seed": seed,
        "rescue_rate": r,
        "survival_rate": s,
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": f1,
        "abort_ticks": sum(ag.mode_history.count("SELF_PRESERVE") for ag in agents),
        "vigilant_ticks": sum(ag.mode_history.count("VIGILANT") for ag in agents),
        "abort_switches": sum(ag.abort_switches for ag in agents),
        "short_abort_bursts": sum(ag.count_short_abort_bursts(min_dwell=6) for ag in agents),
        "suppressions": sum(ag.suppress_count for ag in agents),
        "handoffs": sum(ag.handoff_count for ag in agents),
        "mean_fear": sum(all_fears) / max(1, len(all_fears)),
    }


def main() -> None:
    os.makedirs("results", exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 1)

    cells = [
        ("A_eta0_suppOff", 0.00, False),
        ("B_eta75_suppOff", 0.75, False),
        ("C_eta0_suppOn", 0.00, True),
        ("D_eta75_suppOn", 0.75, True),
    ]
    tasks = [
        (cid, eta, supp, seed)
        for cid, eta, supp in cells
        for seed in range(60)
    ]

    t0 = time.perf_counter()
    print(f"Running Exp 1D 2x2 Coping Factorial ({len(tasks)} episodes) on {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_run_factorial_sim, tasks))

    out_csv = "results/exp1_coping_factorial.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
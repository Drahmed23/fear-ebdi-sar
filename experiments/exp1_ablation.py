from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from src.agent.bdi_core import FearEBDIAgent
from src.config import EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


def _run_single_sim(args: tuple) -> dict:
    variant, seed, alpha, lam, kappa, team_mode = args
    cfg = EnvConfig()
    team_caps = (
        [RESPONDER_CAPS]
        if team_mode == "single"
        else [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3
    )
    scout_ids = set() if team_mode == "single" else {0, 1, 2}
    params = FearParams(
        dt=0.5,
        alpha=0.0 if variant == "rational" else alpha,
        lam=lam,
        kappa=kappa,
    )
    env = SAREnvironment(cfg, team_caps, seed=seed)
    agents = [
        FearEBDIAgent(
            i,
            caps,
            env.grid,
            env.base_cells,
            cfg,
            params,
            variant=variant,
            scout_ids=scout_ids,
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
    abort_ticks = sum(ag.mode_history.count("SELF_PRESERVE") for ag in agents)
    vigilant_ticks = sum(ag.mode_history.count("VIGILANT") for ag in agents)
    abort_switches = sum(ag.abort_switches for ag in agents)
    short_abort_bursts = sum(ag.count_short_abort_bursts(min_dwell=6) for ag in agents)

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
        "rescue_rate": r,
        "survival_rate": s,
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": f1,
        "abort_ticks": abort_ticks,
        "vigilant_ticks": vigilant_ticks,
        "abort_switches": abort_switches,
        "short_abort_bursts": short_abort_bursts,
        "suppressions": sum(ag.suppress_count for ag in agents),
        "handoffs": sum(ag.handoff_count for ag in agents),
        "reconsiders": sum(ag.reconsider_count for ag in agents),
        "mean_fear": sum(all_fears) / max(1, len(all_fears)),
        "max_fear": max(all_fears) if all_fears else 0.0,
    }


def main() -> None:
    os.makedirs("results", exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    variants = [
        "rational",
        "rule_threshold",
        "adaptive_rule",
        "fear_no_coping",
        "full_fear",
    ]

    # --- Exp 1A & 1B: 5-Variant Ablation (60 paired seeds each = 600 episodes) ---
    for team_mode, out_csv in [
        ("multi", "results/exp1_multi_ablation.csv"),
        ("single", "results/exp1_single_ablation.csv"),
    ]:
        t0 = time.perf_counter()
        tasks = [
            (v, seed, 0.70, 0.15, 0.0, team_mode)
            for v in variants
            for seed in range(60)
        ]
        print(
            f"Running Exp 1 ({team_mode}, {len(tasks)} episodes) on {n_workers} workers..."
        )
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            rows = list(ex.map(_run_single_sim, tasks))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Saved {out_csv} in {time.perf_counter() - t0:.1f}s")

    # --- Exp 1C: Yerkes-Dodson 2D Grid (reuse existing CSV if already generated) ---
    yd_csv = "results/exp1_yerkes_dodson.csv"
    if os.path.exists(yd_csv):
        print(f"Found existing {yd_csv} (unchanged by 5th baseline) — skipping rerun.")
    else:
        t0 = time.perf_counter()
        alphas = [0.00, 0.30, 0.60, 0.90, 1.20, 1.50, 1.75]
        lams = [0.05, 0.10, 0.15, 0.25]
        tasks_yd = [
            ("full_fear", seed, alpha, lam, 0.0, "multi")
            for lam in lams
            for alpha in alphas
            if 0.5 * (lam + alpha) <= 1.0 + 1e-12
            for seed in range(25)
        ]
        print(
            f"Running Exp 1C Yerkes-Dodson ({len(tasks_yd)} episodes) on {n_workers} workers..."
        )
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            rows_yd = list(ex.map(_run_single_sim, tasks_yd))
        pd.DataFrame(rows_yd).to_csv(yd_csv, index=False)
        print(f"Saved {yd_csv} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
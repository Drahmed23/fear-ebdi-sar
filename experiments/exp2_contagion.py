from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from src.agent.bdi_core import FearEBDIAgent
from src.config import EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


MODE_RANK = {"CALM": 0, "VIGILANT": 1, "SELF_PRESERVE": 2, "DEAD": -1}


def _run_contagion_sim(args: tuple) -> tuple[dict, list[dict]]:
    condition, share_beliefs, kappa, seed = args
    cfg = EnvConfig()
    team_caps = [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3
    params = FearParams(dt=0.5, alpha=0.55, lam=0.15, kappa=kappa)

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
        )
        for i, caps in enumerate(team_caps)
    ]

    # Causal early-warning trackers
    scout_alarm_tick: dict[int, int] = {}
    resp_last_sig_tick: dict[int, int] = {}
    resp_first_vig_tick: dict[int, int] = {}
    resp_first_abort_tick: dict[int, int] = {}

    causal_mode_shifts = 0
    causal_reroutes = 0
    causal_safer_reroutes = 0
    lag_alarm_to_sig: list[int] = []
    lag_sig_to_shift: list[int] = []
    lag_shift_to_reroute: list[int] = []
    event_rows: list[dict] = []

    last_packets = {}
    while not env.is_done():
        t = env.tick
        actions = {}
        new_packets = {}
        for i, ag in enumerate(agents):
            obs = env.get_observation(i)
            inbox = (
                [last_packets[j] for j in env.comm_neighbors(i) if j in last_packets]
                if share_beliefs
                else []
            )
            actions[i], new_packets[i] = ag.step(obs, inbox)

            if not obs["alive"]:
                continue

            if i < 3:
                if ag.prev_mode == "CALM" and ag.mode in ("VIGILANT", "SELF_PRESERVE"):
                    scout_alarm_tick[i] = t
            else:
                tel = ag.last_telemetry
                if float(tel["scout_contagion"]) > 0.01:
                    if i not in resp_last_sig_tick or (t - resp_last_sig_tick[i]) > 3:
                        src_scouts = tel["src_scouts"]
                        valid_lags = [
                            t - scout_alarm_tick[sid]
                            for sid in src_scouts
                            if sid in scout_alarm_tick and t >= scout_alarm_tick[sid]
                        ]
                        if valid_lags:
                            lag_val = int(min(valid_lags))
                            lag_alarm_to_sig.append(lag_val)
                            event_rows.append(
                                {
                                    "condition": condition,
                                    "kappa": kappa,
                                    "seed": seed,
                                    "event_type": "alarm_to_signal",
                                    "lag_ticks": lag_val,
                                }
                            )
                    resp_last_sig_tick[i] = t

                if ag.mode in ("VIGILANT", "SELF_PRESERVE") and i not in resp_first_vig_tick:
                    resp_first_vig_tick[i] = t
                if ag.mode == "SELF_PRESERVE" and i not in resp_first_abort_tick:
                    resp_first_abort_tick[i] = t

                # Counterfactual causal escalation: mode rose due to contagion, not local appraisal alone
                cf_mode = str(tel["counterfactual_mode"])
                if (
                    MODE_RANK[ag.mode] > MODE_RANK[ag.prev_mode]
                    and MODE_RANK[ag.mode] > MODE_RANK[cf_mode]
                ):
                    causal_mode_shifts += 1
                    if i in resp_last_sig_tick and t >= resp_last_sig_tick[i]:
                        s_lag = int(t - resp_last_sig_tick[i])
                        lag_sig_to_shift.append(s_lag)
                        event_rows.append(
                            {
                                "condition": condition,
                                "kappa": kappa,
                                "seed": seed,
                                "event_type": "signal_to_shift",
                                "lag_ticks": s_lag,
                            }
                        )
                    if bool(tel["rerouted"]):
                        causal_reroutes += 1
                        lag_shift_to_reroute.append(0)
                        if (
                            float(tel["new_path_surv"]) > float(tel["old_path_surv"]) + 1e-4
                            or ag.mode == "SELF_PRESERVE"
                        ):
                            causal_safer_reroutes += 1

        env.step(actions)
        last_packets = new_packets

    m = env.metrics()
    r = m["rescued"] / max(1, m["total_victims"])
    s = m["agents_alive"] / max(1, m["total_agents"])
    f1 = (2.0 * r * s / (r + s)) if (r + s) > 0 else 0.0

    scouts = agents[:3]
    responders = agents[3:]
    scout_surv = sum(1 for i in range(3) if env.bodies[i].alive) / 3.0
    resp_surv = sum(1 for i in range(3, 6) if env.bodies[i].alive) / 3.0

    min_len = min(len(ag.mode_history) for ag in agents)
    collective_panic_ticks = sum(
        1
        for t in range(min_len)
        if sum(1 for ag in agents if ag.mode_history[t] == "SELF_PRESERVE") >= 4
    )

    row = {
        "condition": condition,
        "share_beliefs": share_beliefs,
        "kappa": kappa,
        "seed": seed,
        "rescue_rate": r,
        "survival_rate": s,
        "scout_surv": scout_surv,
        "responder_surv": resp_surv,
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": f1,
        "scout_abort_ticks": sum(ag.mode_history.count("SELF_PRESERVE") for ag in scouts),
        "responder_abort_ticks": sum(
            ag.mode_history.count("SELF_PRESERVE") for ag in responders
        ),
        "scout_mean_fear": float(
            np.mean([f for ag in scouts for f in ag.fear_history])
        ),
        "responder_mean_fear": float(
            np.mean([f for ag in responders for f in ag.fear_history])
        ),
        "collective_panic_ticks": collective_panic_ticks,
        "suppressions": sum(ag.suppress_count for ag in agents),
        "handoffs": sum(ag.handoff_count for ag in agents),
        "first_resp_vig_tick": (
            float(np.mean(list(resp_first_vig_tick.values())))
            if resp_first_vig_tick
            else np.nan
        ),
        "first_resp_abort_tick": (
            float(np.mean(list(resp_first_abort_tick.values())))
            if resp_first_abort_tick
            else np.nan
        ),
        "causal_mode_shifts": causal_mode_shifts,
        "causal_reroutes": causal_reroutes,
        "causal_safer_reroutes": causal_safer_reroutes,
        "mean_lag_alarm_to_sig": (
            float(np.mean(lag_alarm_to_sig)) if lag_alarm_to_sig else np.nan
        ),
        "mean_lag_sig_to_shift": (
            float(np.mean(lag_sig_to_shift)) if lag_sig_to_shift else np.nan
        ),
    }
    return row, event_rows


def main() -> None:
    os.makedirs("results", exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 1)

    kappas = [0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.30]
    tasks = [("no_comm", False, 0.0, seed) for seed in range(50)]
    for kappa in kappas:
        for seed in range(50):
            tasks.append((f"kappa_{kappa:.2f}", True, kappa, seed))

    t0 = time.perf_counter()
    print(
        f"Running Exp 2 Contagion + Early-Warning Telemetry ({len(tasks)} episodes) on {n_workers} workers..."
    )
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_run_contagion_sim, tasks))

    rows = [r for r, _ in results]
    events = [ev for _, evs in results for ev in evs]

    pd.DataFrame(rows).to_csv("results/exp2_contagion.csv", index=False)
    pd.DataFrame(events).to_csv("results/exp2_early_warning_events.csv", index=False)
    print(
        f"Saved results/exp2_contagion.csv and results/exp2_early_warning_events.csv in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
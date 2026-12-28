"""Experiment 2: fear contagion and early warning.

Compares a team that shares nothing with teams that share beliefs at ten levels
of contagion susceptibility kappa, 50 seeds each. Besides the usual outcomes it
records when a Scout's alarm reaches a Responder, and whether that signal alone
raised the Responder's mode.

Outputs: results/exp2_contagion.csv (one row per episode) and
results/exp2_early_warning_events.csv (one row per event).

Run with: python -m experiments.exp2_contagion
"""
from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.agent.bdi_core import FearEBDIAgent
from src.config import FearParams
from src.simulation import build_episode, run_episode, summary_rates, ticks_in_mode

KAPPAS = (0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.30)
NUM_SEEDS = 50
NUM_SCOUTS = 3
MODE_RANK = {"CALM": 0, "VIGILANT": 1, "SELF_PRESERVE": 2, "DEAD": -1}
ALARMED_MODES = ("VIGILANT", "SELF_PRESERVE")
MIN_CONTAGION_SIGNAL = 0.01  # weaker Scout contagion is not counted as a signal
SIGNAL_GAP_TICKS = 3         # a signal is new after a gap longer than this
MIN_SURVIVAL_GAIN = 1e-4     # a reroute is safer if path survival rises by more
COLLECTIVE_PANIC_SIZE = 4    # agents in SELF_PRESERVE at the same tick


@dataclass
class EarlyWarningTracker:
    """Follows alarms from Scouts to Responders during one episode."""

    condition: str
    kappa: float
    seed: int
    scout_alarm_tick: dict[int, int] = field(default_factory=dict)
    last_signal_tick: dict[int, int] = field(default_factory=dict)
    first_vigilant_tick: dict[int, int] = field(default_factory=dict)
    first_abort_tick: dict[int, int] = field(default_factory=dict)
    mode_shifts: int = 0
    reroutes: int = 0
    safer_reroutes: int = 0
    lags_alarm_to_signal: list[int] = field(default_factory=list)
    lags_signal_to_shift: list[int] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    def observe(self, tick: int, aid: int, agent: FearEBDIAgent, obs: dict) -> None:
        """Hook for `run_episode`: update the tracker after one decision."""
        if not obs["alive"]:
            return
        if aid < NUM_SCOUTS:
            if agent.prev_mode == "CALM" and agent.mode in ALARMED_MODES:
                self.scout_alarm_tick[aid] = tick
            return
        self._record_signal(tick, aid, agent.last_telemetry)
        if agent.mode in ALARMED_MODES:
            self.first_vigilant_tick.setdefault(aid, tick)
        if agent.mode == "SELF_PRESERVE":
            self.first_abort_tick.setdefault(aid, tick)
        self._record_causal_shift(tick, aid, agent)

    def _add_event(self, event_type: str, lag: int) -> None:
        self.events.append(
            {
                "condition": self.condition,
                "kappa": self.kappa,
                "seed": self.seed,
                "event_type": event_type,
                "lag_ticks": lag,
            }
        )

    def _record_signal(self, tick: int, aid: int, telemetry: dict) -> None:
        """Record contagion that a Responder received from alarmed Scouts."""
        if float(telemetry["scout_contagion"]) <= MIN_CONTAGION_SIGNAL:
            return
        last = self.last_signal_tick.get(aid)
        if last is None or (tick - last) > SIGNAL_GAP_TICKS:
            lags = [
                tick - self.scout_alarm_tick[sid]
                for sid in telemetry["src_scouts"]
                if sid in self.scout_alarm_tick and tick >= self.scout_alarm_tick[sid]
            ]
            if lags:
                lag = int(min(lags))
                self.lags_alarm_to_signal.append(lag)
                self._add_event("alarm_to_signal", lag)
        self.last_signal_tick[aid] = tick

    def _record_causal_shift(self, tick: int, aid: int, agent: FearEBDIAgent) -> None:
        """Count a mode rise that would not have happened without contagion.

        The counterfactual mode comes from the same fear update with the
        contagion term removed for this one tick.
        """
        telemetry = agent.last_telemetry
        rank = MODE_RANK[agent.mode]
        counterfactual_rank = MODE_RANK[str(telemetry["counterfactual_mode"])]
        if rank <= MODE_RANK[agent.prev_mode] or rank <= counterfactual_rank:
            return
        self.mode_shifts += 1
        if aid in self.last_signal_tick:
            lag = int(tick - self.last_signal_tick[aid])
            self.lags_signal_to_shift.append(lag)
            self._add_event("signal_to_shift", lag)
        if bool(telemetry["rerouted"]):
            self.reroutes += 1
            gain = float(telemetry["new_path_surv"]) - float(telemetry["old_path_surv"])
            if gain > MIN_SURVIVAL_GAIN or agent.mode == "SELF_PRESERVE":
                self.safer_reroutes += 1


def _mean_or_nan(values: list) -> float:
    """Mean of `values`, or NaN if the event never happened."""
    return float(np.mean(values)) if values else np.nan


def _run_contagion_sim(args: tuple) -> tuple[dict, list[dict]]:
    """Run one episode for (condition, share_beliefs, kappa, seed)."""
    condition, share_beliefs, kappa, seed = args
    params = FearParams(dt=0.5, alpha=0.55, lam=0.15, kappa=kappa)
    env, agents = build_episode(seed, params, variant="full_fear")
    tracker = EarlyWarningTracker(condition, kappa, seed)
    m = run_episode(env, agents, share_beliefs, on_agent_step=tracker.observe)
    rescue, survival, f1 = summary_rates(m)

    scouts, responders = agents[:NUM_SCOUTS], agents[NUM_SCOUTS:]
    alive = [env.bodies[i].alive for i in range(len(agents))]
    modes_by_tick = zip(*(ag.mode_history for ag in agents), strict=True)
    collective_panic_ticks = sum(
        1
        for modes in modes_by_tick
        if modes.count("SELF_PRESERVE") >= COLLECTIVE_PANIC_SIZE
    )

    row = {
        "condition": condition,
        "share_beliefs": share_beliefs,
        "kappa": kappa,
        "seed": seed,
        "rescue_rate": rescue,
        "survival_rate": survival,
        "scout_surv": sum(alive[:NUM_SCOUTS]) / len(scouts),
        "responder_surv": sum(alive[NUM_SCOUTS:]) / len(responders),
        "mean_hp_frac": m["mean_hp_frac"],
        "composite_f1": f1,
        "scout_abort_ticks": ticks_in_mode(scouts, "SELF_PRESERVE"),
        "responder_abort_ticks": ticks_in_mode(responders, "SELF_PRESERVE"),
        "scout_mean_fear": _mean_or_nan([f for ag in scouts for f in ag.fear_history]),
        "responder_mean_fear": _mean_or_nan(
            [f for ag in responders for f in ag.fear_history]
        ),
        "collective_panic_ticks": collective_panic_ticks,
        "suppressions": sum(ag.suppress_count for ag in agents),
        "handoffs": sum(ag.handoff_count for ag in agents),
        "first_resp_vig_tick": _mean_or_nan(list(tracker.first_vigilant_tick.values())),
        "first_resp_abort_tick": _mean_or_nan(list(tracker.first_abort_tick.values())),
        "causal_mode_shifts": tracker.mode_shifts,
        "causal_reroutes": tracker.reroutes,
        "causal_safer_reroutes": tracker.safer_reroutes,
        "mean_lag_alarm_to_sig": _mean_or_nan(tracker.lags_alarm_to_signal),
        "mean_lag_sig_to_shift": _mean_or_nan(tracker.lags_signal_to_shift),
    }
    return row, tracker.events


def main() -> None:
    """Run the no-communication control and all contagion levels."""
    os.makedirs("results", exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 1)
    tasks = [("no_comm", False, 0.0, seed) for seed in range(NUM_SEEDS)]
    tasks += [
        (f"kappa_{kappa:.2f}", True, kappa, seed)
        for kappa in KAPPAS
        for seed in range(NUM_SEEDS)
    ]

    t0 = time.perf_counter()
    print(
        f"Running Exp 2 Contagion + Early-Warning Telemetry ({len(tasks)} episodes) "
        f"on {n_workers} workers..."
    )
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_run_contagion_sim, tasks))

    rows = [row for row, _ in results]
    events = [event for _, episode_events in results for event in episode_events]
    pd.DataFrame(rows).to_csv("results/exp2_contagion.csv", index=False)
    pd.DataFrame(events).to_csv("results/exp2_early_warning_events.csv", index=False)
    print(
        "Saved results/exp2_contagion.csv and results/exp2_early_warning_events.csv "
        f"in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()

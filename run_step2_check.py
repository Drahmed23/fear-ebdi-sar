from __future__ import annotations
import numpy as np

from src.agent.bdi_core import RationalBDIAgent
from src.agent.beliefs import BeliefPacket
from src.config import EnvConfig, FearParams, RESPONDER_CAPS, SCOUT_CAPS
from src.env.sar_env import SAREnvironment


def run_episode(seed: int) -> dict:
    cfg = EnvConfig()
    params = FearParams(alpha=0.0, kappa=0.0)  # Rational-BDI
    team_caps = [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3

    env = SAREnvironment(cfg, team_caps, seed=seed)
    agents = [
        RationalBDIAgent(i, caps, env.grid, env.base_cells, cfg, params)
        for i, caps in enumerate(team_caps)
    ]

    last_packets: dict[int, BeliefPacket] = {}
    while not env.is_done():
        actions = {}
        new_packets: dict[int, BeliefPacket] = {}
        for i, ag in enumerate(agents):
            obs = env.get_observation(i)
            nbs = env.comm_neighbors(i)
            inbox = [last_packets[j] for j in nbs if j in last_packets]
            act, out_pkt = ag.step(obs, incoming_packets=inbox)
            actions[i] = act
            new_packets[i] = out_pkt
        env.step(actions)
        last_packets = new_packets

    return env.metrics()


if __name__ == "__main__":
    # 1. Verify exact determinism (same seed -> identical metrics)
    m1 = run_episode(seed=42)
    m2 = run_episode(seed=42)
    assert m1 == m2, f"Non-deterministic run detected: {m1} vs {m2}"
    print("Determinism check PASSED:", m1)

    # 2. Verify CFL guard catches unstable parameters
    try:
        FearParams(dt=1.0, lam=0.2, alpha=0.6, kappa=0.5).validate_cfl()
        raise AssertionError("CFL guard failed to trigger!")
    except ValueError as e:
        print("CFL guard check PASSED:", e)

    # 3. 10-seed Rational-BDI baseline summary
    results = [run_episode(seed=s) for s in range(10)]
    rescued = np.mean([r["rescued"] / r["total_victims"] for r in results])
    survival = np.mean([r["agents_alive"] / r["total_agents"] for r in results])
    ticks = np.mean([r["ticks"] for r in results])
    print(
        f"\nRational-BDI (10 seeds) -> "
        f"Rescue Rate: {rescued:.1%} | Agent Survival: {survival:.1%} | Avg Ticks: {ticks:.1f}"
    )
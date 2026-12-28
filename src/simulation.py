"""Shared episode loop.

Every experiment, check and viewer in this repository runs episodes through
`run_episode`, so they all use the same order of observation, communication,
decision and environment update.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional

from src.agent.bdi_core import FearEBDIAgent
from src.agent.beliefs import BeliefPacket
from src.config import (
    AgentCapabilities,
    EnvConfig,
    FearParams,
    RESPONDER_CAPS,
    SCOUT_CAPS,
)
from src.env.sar_env import SAREnvironment

# Agents 0-2 are Scouts and agents 3-5 are Responders.
MULTI_AGENT_TEAM: List[AgentCapabilities] = [SCOUT_CAPS] * 3 + [RESPONDER_CAPS] * 3
SINGLE_AGENT_TEAM: List[AgentCapabilities] = [RESPONDER_CAPS]

AgentStepHook = Callable[[int, int, FearEBDIAgent, dict], None]
TickHook = Callable[[SAREnvironment, List[FearEBDIAgent]], None]


def build_episode(
    seed: int,
    params: FearParams,
    variant: str = "full_fear",
    team_caps: Optional[List[AgentCapabilities]] = None,
    cfg: Optional[EnvConfig] = None,
    **agent_kwargs: object,
) -> tuple[SAREnvironment, List[FearEBDIAgent]]:
    """Create the environment for `seed` and one agent per entry of `team_caps`.

    Extra keyword arguments (for example `enable_suppression`) are passed to
    every agent. The default team is three Scouts and three Responders.
    """
    cfg = cfg if cfg is not None else EnvConfig()
    team_caps = team_caps if team_caps is not None else MULTI_AGENT_TEAM
    scout_ids = {i for i, caps in enumerate(team_caps) if caps.role == "scout"}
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
            **agent_kwargs,
        )
        for i, caps in enumerate(team_caps)
    ]
    return env, agents


def run_episode(
    env: SAREnvironment,
    agents: List[FearEBDIAgent],
    share_beliefs: bool = True,
    on_agent_step: Optional[AgentStepHook] = None,
    on_tick: Optional[TickHook] = None,
) -> dict:
    """Run one episode to its end and return the environment metrics.

    Within a tick, agents observe and decide in order of their id, using the
    packets that teammates in range sent on the previous tick. The environment
    then applies all actions together.

    `on_agent_step(tick, agent_id, agent, observation)` is called after each
    decision, and `on_tick(env, agents)` after each environment update.
    """
    last_packets: Dict[int, BeliefPacket] = {}
    while not env.is_done():
        tick = env.tick
        actions = {}
        new_packets: Dict[int, BeliefPacket] = {}
        for i, agent in enumerate(agents):
            obs = env.get_observation(i)
            inbox = (
                [last_packets[j] for j in env.comm_neighbors(i) if j in last_packets]
                if share_beliefs
                else []
            )
            actions[i], new_packets[i] = agent.step(obs, inbox)
            if on_agent_step is not None:
                on_agent_step(tick, i, agent, obs)
        env.step(actions)
        last_packets = new_packets
        if on_tick is not None:
            on_tick(env, agents)
    return env.metrics()


def summary_rates(metrics: dict) -> tuple[float, float, float]:
    """Return (rescue rate, team survival rate, their harmonic mean F1)."""
    rescue = metrics["rescued"] / max(1, metrics["total_victims"])
    survival = metrics["agents_alive"] / max(1, metrics["total_agents"])
    total = rescue + survival
    f1 = (2.0 * rescue * survival / total) if total > 0 else 0.0
    return rescue, survival, f1


def ticks_in_mode(agents: List[FearEBDIAgent], mode: str) -> int:
    """Total agent-ticks that the given agents spent in `mode`."""
    return sum(agent.mode_history.count(mode) for agent in agents)

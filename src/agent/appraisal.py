from __future__ import annotations
from dataclasses import dataclass
from typing import List, Set
import math
import numpy as np

from src.agent.beliefs import BeliefBase, BeliefPacket
from src.agent.planner import risk_weighted_astar_fast
from src.config import AgentCapabilities, Coord, EnvConfig, FearParams


@dataclass
class AppraisalResult:
    a_self: float
    a_trap: float
    a_vic: float
    c_self: float
    c_trap: float
    c_vic: float
    stimulus_e: float
    s_escape: float


def appraise_threats_and_coping(
    obs: dict,
    caps: AgentCapabilities,
    beliefs: BeliefBase,
    p_tilde: np.ndarray,
    active_path: List[Coord],
    base_cells: Set[Coord],
    cfg: EnvConfig,
    params: FearParams,
    v_max: float = 2.0,
) -> AppraisalResult:
    """OCC Prospect Appraisal (Sec. 3.1) + Lazarus Coping Potential (Sec. 3.2)."""
    pos = obs["pos"]
    hp = max(1e-6, float(obs["hp"]))
    charges = int(obs["charges"])

    horizon_cells = active_path[: params.horizon_k + 1] if active_path else [pos]
    expected_dmg = sum(
        float(p_tilde[c]) * float(beliefs.est_intensity[c]) for c in horizon_cells
    )
    if pos not in horizon_cells:
        expected_dmg += float(p_tilde[pos]) * float(beliefs.est_intensity[pos])

    d_hat = ((1.0 - caps.armor) * cfg.dmg_rate / hp) * expected_dmg
    p_self = 1.0 - math.exp(-params.nu_dmg * d_hat)
    a_self = p_self * params.w_surv

    esc_res = risk_weighted_astar_fast(
        beliefs.grid_flat,
        beliefs.h,
        beliefs.w,
        pos,
        base_cells,
        p_tilde,
        params.beta_max,
        caps.armor,
    )
    s_esc = esc_res[1] if esc_res is not None else 0.0
    a_trap = (1.0 - s_esc) * params.w_trap

    a_vic = 0.0
    for _, (vpos, vtimer, t_obs) in beliefs.known_victims.items():
        rem_timer = max(0.0, vtimer - max(0, obs["tick"] - t_obs))
        t_arr = (abs(vpos[0] - pos[0]) + abs(vpos[1] - pos[1])) / max(1, caps.speed)
        z = max(-20.0, min(20.0, params.s_vic * (t_arr - rem_timer)))
        p_vic = 1.0 / (1.0 + math.exp(-z))
        a_vic = max(a_vic, p_vic * params.w_vic)

    r_supp_fire = (charges / caps.u_max) if caps.u_max > 0 else 0.0
    resilience = caps.armor * (hp / caps.h_max)
    escape_margin = s_esc * (caps.speed / max(1.0, v_max))

    c_self = (
        params.omega_1 * r_supp_fire
        + params.omega_2 * resilience
        + params.omega_3 * escape_margin
    )
    c_trap = c_self
    c_vic = params.omega_2 * resilience + params.omega_3 * escape_margin

    e_net = max(
        a_self * (1.0 - params.eta * c_self),
        a_trap * (1.0 - params.eta * c_trap),
        a_vic * (1.0 - params.eta * c_vic),
    )
    e_net = float(np.clip(e_net, 0.0, 1.0))

    return AppraisalResult(a_self, a_trap, a_vic, c_self, c_trap, c_vic, e_net, s_esc)


def update_fear_ode(
    fear_prev: float,
    stimulus_e: float,
    pos: Coord,
    incoming_packets: List[BeliefPacket],
    params: FearParams,
) -> float:
    """
    Self-saturating leaky integrator with upward-rectified contagion (Sec. 4.1).
    Weights are scaled by 1 / max(1, sum w_ij), strictly satisfying sum w_ij <= 1
    (preserving Theorems 1–3) without diluting a single alarmed teammate.
    """
    contagion = 0.0
    if params.kappa > 0.0 and incoming_packets:
        higher = [
            (
                pkt,
                math.exp(-math.hypot(pkt.pos[0] - pos[0], pkt.pos[1] - pos[1]) / params.d0_comm),
            )
            for pkt in incoming_packets
            if pkt.fear > fear_prev
        ]
        if higher:
            w_sum = sum(w for _, w in higher)
            scale = 1.0 / max(1.0, w_sum)
            for pkt, w in higher:
                contagion += (w * scale) * (pkt.fear - fear_prev)

    u_i = params.alpha * stimulus_e + params.kappa * contagion
    f_next = fear_prev + params.dt * (
        -params.lam * fear_prev + (1.0 - fear_prev) * u_i
    )
    return float(f_next)


def update_hysteresis_mode(
    prev_mode: str,
    fear: float,
    params: FearParams,
) -> str:
    """Purely fear-driven Schmitt-trigger hysteresis controller (Sec. 6.1 & Theorem 4)."""
    if fear >= params.theta_abort:
        return "SELF_PRESERVE"
    if prev_mode == "SELF_PRESERVE" and fear > params.theta_recover:
        return "SELF_PRESERVE"
    if fear >= params.theta_alert:
        return "VIGILANT"
    return "CALM"
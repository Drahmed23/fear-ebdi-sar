from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

Coord = Tuple[int, int]


@dataclass(frozen=True)
class EnvConfig:
    width: int = 25
    height: int = 25
    obstacle_density: float = 0.14
    num_initial_fires: int = 6
    num_victims: int = 10
    max_steps: int = 180
    p_spread: float = 0.08          # Percolation ignition coefficient p_sp
    h_init: float = 0.35            # Initial hazard intensity upon ignition
    growth_rate: float = 0.10       # Logistic fire growth rate g
    dmg_rate: float = 40.0          # Base damage per tick at h = 1.0
    victim_timer_min: float = 65.0
    victim_timer_max: float = 125.0
    mu_victim: float = 3.0          # Extra victim decay rate under fire
    eps_fp: float = 0.05            # Sensor false-positive rate
    eps_fn: float = 0.05            # Sensor false-negative rate
    r_comm: float = 9.0             # Teammate communication radius


@dataclass(frozen=True)
class AgentCapabilities:
    role: str
    speed: int                      # v_i: max cells moved per tick
    r_vis: float                    # r_i^vis: local sensor radius
    h_max: float                    # h_i^max: max integrity (HP)
    u_max: int                      # u_i^max: suppression charges
    armor: float                    # rho_i in [0, 1)
    suppression_power: float        # sigma_i >= 0


SCOUT_CAPS = AgentCapabilities(
    role="scout",
    speed=2,
    r_vis=6.0,
    h_max=65.0,
    u_max=0,
    armor=0.05,
    suppression_power=0.0,
)

RESPONDER_CAPS = AgentCapabilities(
    role="responder",
    speed=1,
    r_vis=4.0,
    h_max=130.0,
    u_max=8,
    armor=0.60,
    suppression_power=0.65,
)


@dataclass(frozen=True)
class FearParams:
    dt: float = 0.5                 # Sub-unit step allows alpha, kappa up to ~1.85 under CFL
    lam: float = 0.15               # Decay rate lambda_i
    alpha: float = 0.70             # Trait fear sensitivity alpha_i
    kappa: float = 0.0              # Social contagion susceptibility kappa_i
    eta: float = 0.75               # Coping fear-dampening factor eta_i
    zeta: float = 0.45              # Threat-bias exponent zeta
    theta_alert: float = 0.25
    theta_recover: float = 0.40
    theta_abort: float = 0.62
    theta_cope: float = 0.45
    beta_0: float = 0.5             # Low baseline risk aversion for Rational-BDI
    beta_max: float = 18.0
    hill_p: int = 3
    horizon_k: int = 6              # Look-ahead steps K on active plan
    nu_dmg: float = 3.0             # Damage sensitivity nu_dmg
    w_surv: float = 1.0             # Self-survival undesirability weight
    w_trap: float = 0.80            # Entrapment undesirability weight
    w_vic: float = 0.35             # Victim-loss undesirability weight
    s_vic: float = 0.10             # Logistic slope for victim urgency
    omega_1: float = 0.45           # Coping weight: suppression resources
    omega_2: float = 0.35           # Coping weight: armor/HP resilience
    omega_3: float = 0.20           # Coping weight: escape margin
    delta_shock: float = 0.18       # Sudden fear-spike reconsideration trigger
    theta_haz: float = 0.25         # Blocking hazard threshold on path
    s_min: float = 0.35             # Minimum path survival for vigilant rescue
    d0_comm: float = 7.0            # Contagion distance decay length d_0
    theta_rule: float = 0.35        # Binary cutoff for Rule-Threshold baseline

    def validate_cfl(self) -> None:
        lhs = self.dt * (self.lam + self.alpha + self.kappa)
        if lhs > 1.0 + 1e-12:
            raise ValueError(
                f"Theorem 1 CFL violated: dt*(lam+alpha+kappa) = {lhs:.4f} > 1.0"
            )
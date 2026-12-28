"""What an agent believes about the world, and the messages it sends."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import math
import numpy as np

from src.config import Coord, EnvConfig


@dataclass
class BeliefPacket:
    """Message that an agent broadcasts once per tick to teammates in range."""

    sender_id: int
    pos: Coord
    fear: float
    hazard_reports: List[Tuple[Coord, float, float, int]]  # (cell, prob, est_h, tick)
    victims: Dict[int, Tuple[Coord, float, int]]           # vid -> (pos, timer, tick)
    resolved_victims: Set[int] = field(default_factory=set)
    claimed_victim: Optional[int] = None
    handoff_victims: Set[int] = field(default_factory=set)


class BeliefBase:
    """Hazard map, known victims and teammates' claims, as one agent sees them.

    Fear never changes these beliefs. `threat_biased_probs` returns a distorted
    copy that is used only for appraisal and planning.
    """

    def __init__(self, grid: np.ndarray, cfg: EnvConfig) -> None:
        self.grid = grid
        self.grid_flat = grid.ravel().tolist()
        self.cfg = cfg
        self.h, self.w = grid.shape

        self.prob_hazard = np.full((self.h, self.w), 0.01, dtype=np.float64)
        self.prob_hazard[grid != 0] = 0.0

        self.est_intensity = np.full((self.h, self.w), cfg.h_init, dtype=np.float64)
        self.est_intensity[grid != 0] = 0.0

        self.last_obs_tick = np.full((self.h, self.w), -1, dtype=np.int32)
        self.visited = np.zeros((self.h, self.w), dtype=bool)
        self.known_victims: Dict[int, Tuple[Coord, float, int]] = {}
        self.resolved_victims: Set[int] = set()
        self.teammate_claims: Dict[int, int] = {}
        self.handoff_requests: Set[int] = set()

        self.llr_pos = math.log((1.0 - cfg.eps_fn) / cfg.eps_fp)
        self.llr_neg = math.log(cfg.eps_fn / (1.0 - cfg.eps_fp))

    def predict_propagate(self) -> None:
        """Mean-field predictive fire spread from cells with active hazard belief (> 0.15)."""
        p_prev = self.prob_hazard
        active = np.where(p_prev > 0.15, p_prev * self.est_intensity, 0.0)
        eff = 1.0 - self.cfg.p_spread * active

        prod = np.ones_like(p_prev)
        prod[1:, :] *= eff[:-1, :]
        prod[:-1, :] *= eff[1:, :]
        prod[:, 1:] *= eff[:, :-1]
        prod[:, :-1] *= eff[:, 1:]

        p_next = 1.0 - (1.0 - p_prev) * prod
        p_next = np.clip(p_next, 1e-6, 1.0 - 1e-6)
        p_next[self.grid != 0] = 0.0
        self.prob_hazard = p_next

    def update_from_observation(self, obs: dict) -> List[Tuple[Coord, float, float, int]]:
        """Bayesian log-odds sensor update; reports both confirmed hazards and cleared cells."""
        tick = obs["tick"]
        self.visited[obs["pos"]] = True
        fresh_reports: List[Tuple[Coord, float, float, int]] = []

        for (r, c), (z_obs, h_est) in obs["hazard_obs"].items():
            if self.grid[r, c] != 0:
                continue
            p = float(np.clip(self.prob_hazard[r, c], 1e-6, 1.0 - 1e-6))
            log_odds = math.log(p / (1.0 - p)) + (
                self.llr_pos if z_obs == 1 else self.llr_neg
            )
            log_odds = max(-14.0, min(14.0, log_odds))
            p_post = 1.0 / (1.0 + math.exp(-log_odds))
            self.prob_hazard[r, c] = p_post
            self.est_intensity[r, c] = (
                h_est if z_obs == 1 else max(0.05, 0.5 * self.est_intensity[r, c])
            )
            self.last_obs_tick[r, c] = tick
            self.visited[r, c] = True
            if p_post >= 0.30 or p_post <= 0.05:
                fresh_reports.append(((r, c), p_post, float(self.est_intensity[r, c]), tick))

        visible_ids = set()
        for vid, vpos, vtimer, _ in obs["visible_victims"]:
            self.resolved_victims.discard(vid)  # Re-activates if dropped by fallen carrier
            self.known_victims[vid] = (vpos, vtimer, tick)
            visible_ids.add(vid)

        for vid in list(self.known_victims.keys()):
            vpos, _, _ = self.known_victims[vid]
            if vpos in obs["hazard_obs"] and vid not in visible_ids:
                del self.known_victims[vid]
                self.resolved_victims.add(vid)
                self.handoff_requests.discard(vid)

        return fresh_reports

    def fuse_packets(self, packets: List[BeliefPacket]) -> None:
        """Timestamp-ordered belief fusion with resolved-victim tombstones & task claims."""
        self.teammate_claims.clear()
        for pkt in packets:
            self.resolved_victims.update(pkt.resolved_victims)
            for cell, p_j, h_j, t_j in pkt.hazard_reports:
                if t_j > self.last_obs_tick[cell]:
                    self.prob_hazard[cell] = p_j
                    self.est_intensity[cell] = h_j
                    self.last_obs_tick[cell] = t_j
            for vid, (vpos, vtimer, t_j) in pkt.victims.items():
                if vid in self.resolved_victims:
                    continue
                if vid not in self.known_victims or t_j > self.known_victims[vid][2]:
                    self.known_victims[vid] = (vpos, vtimer, t_j)
            if pkt.claimed_victim is not None:
                self.teammate_claims[pkt.claimed_victim] = pkt.sender_id
            self.handoff_requests.update(pkt.handoff_victims)

        for vid in list(self.known_victims.keys()):
            if vid in self.resolved_victims:
                del self.known_victims[vid]
                self.handoff_requests.discard(vid)

    def threat_biased_probs(self, fear: float, zeta: float) -> np.ndarray:
        """Affect-congruent probability distortion (Sec. 2.2)."""
        if fear <= 0.0 or zeta <= 0.0:
            return self.prob_hazard
        gamma = math.exp(-zeta * fear)
        return np.power(self.prob_hazard, gamma)

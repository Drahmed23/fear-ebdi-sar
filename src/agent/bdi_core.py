"""The Fear-EBDI agent and the five baselines it is compared with."""
from __future__ import annotations
from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from src.agent.appraisal import (
    AppraisalResult,
    appraise_threats_and_coping,
    update_fear_ode_diagnostics,
    update_hysteresis_mode,
)
from src.agent.beliefs import BeliefBase, BeliefPacket
from src.agent.planner import risk_weighted_astar_fast
from src.config import FREE, AgentCapabilities, Coord, EnvConfig, FearParams

Action = Tuple[str, object]  # (action name, payload), see SAREnvironment.step

VARIANTS = (
    "rational",
    "rational_replan",
    "rule_threshold",
    "adaptive_rule",
    "fear_no_coping",
    "full_fear",
)
FEARLESS_VARIANTS = ("rational", "rational_replan")


class FearEBDIAgent:
    """One agent: beliefs, fear, behavior mode and intention.

    `variant` selects the decision model:
        rational        no fear; constant low risk aversion; keeps its path until it is used up.
        rational_replan as rational, but replans when the next cells look dangerous.
        rule_threshold  retreats whenever a visible cell looks dangerous.
        adaptive_rule   same appraisal as Fear-EBDI, fixed cutoffs, no memory.
        fear_no_coping  fear dynamics without attenuation, suppression or hand-off priority.
        full_fear       the complete Fear-EBDI architecture.

    `enable_suppression` and `enable_handoffs` override the variant's default
    for one component. They are used in the coping factorial (Experiment 1D).
    """

    def __init__(
        self,
        aid: int,
        caps: AgentCapabilities,
        grid: np.ndarray,
        base_cells: Set[Coord],
        cfg: EnvConfig,
        params: FearParams,
        variant: str = "full_fear",
        scout_ids: Optional[Set[int]] = None,
        enable_suppression: Optional[bool] = None,
        enable_handoffs: Optional[bool] = None,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        params.validate_cfl()

        self.aid = aid
        self.caps = caps
        self.grid = grid
        self.base_cells = base_cells
        self.cfg = cfg
        self.params = params
        self.variant = variant
        self.scout_ids: Set[int] = scout_ids if scout_ids is not None else {0, 1, 2}

        # Explicit component toggles (None preserves exact default variant behavior)
        self.enable_suppression: bool = (
            enable_suppression
            if enable_suppression is not None
            else (variant in ("full_fear", "adaptive_rule"))
        )
        self.enable_handoff_priority: bool = (
            enable_handoffs
            if enable_handoffs is not None
            else (variant in ("full_fear", "adaptive_rule"))
        )
        self.defer_all_low_surv: bool = (
            False if enable_handoffs is not None else (variant == "fear_no_coping")
        )

        self.beliefs = BeliefBase(grid, cfg)
        self.fear: float = 0.0
        self.prev_fear: float = 0.0
        self.mode: str = "CALM"
        self.prev_mode: str = "CALM"
        self.intention_type: str = "EXPLORE"
        self.active_path: List[Coord] = []
        self.claimed_victim: Optional[int] = None
        self.last_appraisal: Optional[AppraisalResult] = None

        self.fear_history: List[float] = []
        self.mode_history: List[str] = []
        self.reconsider_count: int = 0
        self.suppress_count: int = 0
        self.handoff_count: int = 0
        self.abort_switches: int = 0
        self.last_telemetry: Dict[str, object] = {}

    def risk_aversion_beta(self) -> float:
        """Weight on danger in path planning; rises with fear (or with the mode)."""
        if self.variant in FEARLESS_VARIANTS:
            return self.params.beta_0
        if self.variant == "adaptive_rule":
            if self.mode == "SELF_PRESERVE":
                return self.params.beta_max
            if self.mode == "VIGILANT":
                return self.params.beta_0 + 0.5 * self.params.beta_max
            return self.params.beta_0
        f = self.fear
        p = self.params.hill_p
        th = self.params.theta_alert
        return self.params.beta_0 + self.params.beta_max * (f ** p) / (
            f ** p + th ** p + 1e-12
        )

    def _find_frontier_goal(self, pos: Coord) -> Optional[Coord]:
        """Nearest unseen free cell, pulled toward an anchor cell unique to the agent.

        The anchor makes teammates explore different parts of the grid.
        """
        unvisited = np.argwhere((self.grid == FREE) & (~self.beliefs.visited))
        if len(unvisited) == 0:
            return None
        h, w = self.grid.shape
        ar, ac = (self.aid * 7) % h, (self.aid * 11) % w
        dists = (
            np.abs(unvisited[:, 0] - pos[0])
            + np.abs(unvisited[:, 1] - pos[1])
            + 0.25 * (np.abs(unvisited[:, 0] - ar) + np.abs(unvisited[:, 1] - ac))
        )
        idx = int(np.argmin(dists))
        return (int(unvisited[idx, 0]), int(unvisited[idx, 1]))

    def _move_from_path(self, path: List[Coord]) -> Action:
        """Adopt `path` and move along it as far as the agent's speed allows."""
        self.active_path = path
        if len(path) <= 1:
            return ("WAIT", None)
        return ("MOVE", path[1 : 1 + self.caps.speed])

    def _plan_failed(self, pos: Coord) -> bool:
        """True if the path is used up or its next cells look dangerous.

        The plain rational variant does not look at the next cells.
        """
        if len(self.active_path) <= 1 or self.active_path[0] != pos:
            return True
        if self.variant != "rational":
            for cell in self.active_path[1 : 1 + self.caps.speed]:
                if self.beliefs.prob_hazard[cell] >= self.params.theta_haz:
                    return True
        return False

    def _factual_path_survival(self, path: List[Coord]) -> float:
        """Survival odds over the next K cells, using unbiased beliefs."""
        surv = 1.0
        for cell in path[1 : 1 + self.params.horizon_k]:
            surv *= 1.0 - float(self.beliefs.prob_hazard[cell])
        return surv

    def count_short_abort_bursts(self, min_dwell: int = 6) -> int:
        """Counts completed exits from SELF_PRESERVE back to CALM/VIGILANT lasting < min_dwell ticks."""
        bursts = 0
        run = 0
        for md in self.mode_history:
            if md == "SELF_PRESERVE":
                run += 1
            elif md in ("CALM", "VIGILANT"):
                if 0 < run < min_dwell:
                    bursts += 1
                run = 0
            else:
                run = 0
        return bursts

    def step(
        self,
        obs: dict,
        incoming_packets: Optional[List[BeliefPacket]] = None,
    ) -> Tuple[Action, BeliefPacket]:
        """One decision cycle: update beliefs, then fear and mode, then act.

        Returns the action and the packet to broadcast.
        """
        pos = obs["pos"]
        if not obs["alive"]:
            return self._step_dead(pos)

        packets = incoming_packets or []
        if self.active_path and pos in self.active_path:
            self.active_path = self.active_path[self.active_path.index(pos) :]
        old_path = list(self.active_path)

        self.beliefs.predict_propagate()
        fresh_reports = self.beliefs.update_from_observation(obs)
        if packets:
            self.beliefs.fuse_packets(packets)

        self.prev_fear = self.fear
        self.prev_mode = self.mode
        contagion = self._update_fear_and_mode(obs, packets)
        if (self.mode == "SELF_PRESERVE") != (self.prev_mode == "SELF_PRESERVE"):
            self.abort_switches += 1
        self.fear_history.append(self.fear)
        self.mode_history.append(self.mode)

        old_surv = self._factual_path_survival(old_path)
        handoffs: Set[int] = set()
        reconsider = self._should_reconsider(obs)
        if reconsider:
            self.reconsider_count += 1
            action, handoffs = self._deliberate_and_act(obs)
        else:
            action = self._move_from_path(self.active_path)

        self.last_telemetry = {
            **contagion,
            "old_path_surv": old_surv,
            "new_path_surv": self._factual_path_survival(self.active_path),
            "rerouted": (
                reconsider
                and len(old_path) > 1
                and self.active_path[1:5] != old_path[1:5]
            ),
        }
        return action, BeliefPacket(
            sender_id=self.aid,
            pos=pos,
            fear=self.fear,
            hazard_reports=fresh_reports,
            victims=dict(self.beliefs.known_victims),
            resolved_victims=set(self.beliefs.resolved_victims),
            claimed_victim=self.claimed_victim,
            handoff_victims=handoffs,
        )

    def _step_dead(self, pos: Coord) -> Tuple[Action, BeliefPacket]:
        """Keep the histories aligned for an agent that has died."""
        self.last_telemetry = {
            **self._no_contagion(),
            "old_path_surv": 1.0,
            "new_path_surv": 1.0,
            "rerouted": False,
        }
        self.fear_history.append(self.fear)
        self.mode_history.append("DEAD")
        packet = BeliefPacket(
            self.aid, pos, self.fear, [], {}, set(self.beliefs.resolved_victims)
        )
        return ("WAIT", None), packet

    def _no_contagion(self) -> Dict[str, object]:
        """Contagion telemetry for a tick on which contagion played no part."""
        return {
            "contagion": 0.0,
            "scout_contagion": 0.0,
            "src_scouts": [],
            "counterfactual_mode": self.mode,
        }

    def _update_fear_and_mode(
        self, obs: dict, packets: List[BeliefPacket]
    ) -> Dict[str, object]:
        """Update `fear` and `mode` for this variant; return contagion telemetry."""
        if self.variant in FEARLESS_VARIANTS:
            self.fear = 0.0
            self.mode = "CALM"
        elif self.variant == "rule_threshold":
            max_fov_p = max(
                (self.beliefs.prob_hazard[c] for c in obs["hazard_obs"]), default=0.0
            )
            self.fear = 1.0 if max_fov_p >= self.params.theta_rule else 0.0
            self.mode = "SELF_PRESERVE" if self.fear >= 0.5 else "CALM"
        elif self.variant == "adaptive_rule":
            self._apply_adaptive_rule(obs)
        else:
            return self._apply_fear_dynamics(obs, packets)
        return self._no_contagion()

    def _appraise(
        self, obs: dict, p_tilde: np.ndarray, params: FearParams
    ) -> AppraisalResult:
        """Appraise the current plan and store the result."""
        self.last_appraisal = appraise_threats_and_coping(
            obs,
            self.caps,
            self.beliefs,
            p_tilde,
            self.active_path,
            self.base_cells,
            self.cfg,
            params,
        )
        return self.last_appraisal

    def _apply_adaptive_rule(self, obs: dict) -> None:
        """Memoryless baseline: fixed cutoffs on health, escape odds and stimulus."""
        appr = self._appraise(obs, self.beliefs.prob_hazard, self.params)
        hp_frac = float(obs["hp"]) / self.caps.h_max
        self.fear = appr.stimulus_e
        if (
            hp_frac < 0.35
            or appr.s_escape < 0.45
            or appr.stimulus_e >= self.params.theta_abort
        ):
            self.mode = "SELF_PRESERVE"
        elif (
            appr.s_escape < 0.75
            or hp_frac < 0.70
            or appr.stimulus_e >= self.params.theta_alert
        ):
            self.mode = "VIGILANT"
        else:
            self.mode = "CALM"

    def _apply_fear_dynamics(
        self, obs: dict, packets: List[BeliefPacket]
    ) -> Dict[str, object]:
        """Fear-EBDI update: biased appraisal, fear equation, hysteresis modes."""
        params = (
            self.params
            if self.variant == "full_fear"
            else replace(self.params, eta=0.0)
        )
        p_tilde = self.beliefs.threat_biased_probs(self.fear, self.params.zeta)
        appr = self._appraise(obs, p_tilde, params)
        (
            self.fear,
            fear_without_contagion,
            contagion,
            scout_contagion,
            src_scouts,
        ) = update_fear_ode_diagnostics(
            self.fear,
            appr.stimulus_e,
            obs["pos"],
            packets,
            params,
            scout_ids=self.scout_ids,
        )
        self.mode = update_hysteresis_mode(self.prev_mode, self.fear, params)
        return {
            "contagion": contagion,
            "scout_contagion": scout_contagion,
            "src_scouts": src_scouts,
            "counterfactual_mode": update_hysteresis_mode(
                self.prev_mode, fear_without_contagion, params
            ),
        }

    def _should_reconsider(self, obs: dict) -> bool:
        """True if something changed enough to choose the intention again."""
        pos = obs["pos"]
        return (
            self._plan_failed(pos)
            or self.mode != self.prev_mode
            or (self.fear - self.prev_fear) > self.params.delta_shock
            or (obs["carrying"] is not None and self.intention_type != "RETURN_VICTIM")
            or any(vpos == pos for _, vpos, _, _ in obs["visible_victims"])
            or (self.intention_type == "EXPLORE" and bool(self.beliefs.known_victims))
            or (
                self.claimed_victim is not None
                and self.claimed_victim not in self.beliefs.known_victims
            )
        )

    def _deliberate_and_act(self, obs: dict) -> Tuple[Action, Set[int]]:
        """Choose a new intention; return its action and victims to hand off.

        Order of priority: deliver a carried victim at the base, retreat, carry a
        victim home, pick up a victim here, suppress fire, go to a victim,
        explore, wait.
        """
        pos = obs["pos"]
        self.claimed_victim = None
        p_tilde = (
            self.beliefs.prob_hazard
            if self.variant == "adaptive_rule"
            else self.beliefs.threat_biased_probs(self.fear, self.params.zeta)
        )
        beta = self.risk_aversion_beta()

        if obs["carrying"] is not None and pos in self.base_cells:
            self.active_path = []
            self.intention_type = "DROP"
            return ("DROP", None), set()
        if self.mode == "SELF_PRESERVE":
            return self._retreat(pos, p_tilde, beta), set()
        if obs["carrying"] is not None:
            return self._carry_home(pos, p_tilde, beta), set()

        for vid, vpos, _, _ in obs["visible_victims"]:
            if vpos == pos:
                self.beliefs.known_victims.pop(vid, None)
                self.beliefs.resolved_victims.add(vid)
                self.beliefs.handoff_requests.discard(vid)
                self.active_path = []
                self.intention_type = "PICKUP"
                return ("PICKUP", None), set()

        target = self._suppression_target(obs, p_tilde)
        if target is not None:
            self.intention_type = "SUPPRESS"
            self.suppress_count += 1
            self.active_path = []
            return ("SUPPRESS", target), set()

        path, vid, handoffs = self._choose_victim(obs, p_tilde, beta)
        if path is not None:
            self.claimed_victim = vid
            self.intention_type = "RESCUE"
            return self._move_from_path(path), handoffs
        return self._explore(pos, p_tilde, beta), handoffs

    def _plan(
        self, pos: Coord, goals: Set[Coord], p_tilde: np.ndarray, beta: float
    ) -> Optional[Tuple[List[Coord], float]]:
        """Risk-weighted path from `pos` to the best of `goals`, with its survival."""
        return risk_weighted_astar_fast(
            self.beliefs.grid_flat,
            self.beliefs.h,
            self.beliefs.w,
            pos,
            goals,
            p_tilde,
            beta,
            self.caps.armor,
        )

    def _retreat(self, pos: Coord, p_tilde: np.ndarray, beta: float) -> Action:
        """Return to the base by the safest route, or wait there."""
        self.intention_type = "RETREAT"
        if pos in self.base_cells:
            self.active_path = []
            return ("WAIT", None)
        res = self._plan(
            pos, self.base_cells, p_tilde, max(beta, self.params.beta_max)
        )
        return self._move_from_path(res[0]) if res is not None else ("WAIT", None)

    def _carry_home(self, pos: Coord, p_tilde: np.ndarray, beta: float) -> Action:
        """Bring the carried victim to the base."""
        res = self._plan(pos, self.base_cells, p_tilde, beta)
        if res is None:
            return ("WAIT", None)
        self.intention_type = "RETURN_VICTIM"
        return self._move_from_path(res[0])

    def _suppression_target(self, obs: dict, p_tilde: np.ndarray) -> Optional[Coord]:
        """Most dangerous burning cell in reach, if the agent can and should fight it."""
        if not (
            self.enable_suppression
            and self.mode == "VIGILANT"
            and self.last_appraisal is not None
            and self.last_appraisal.c_self >= self.params.theta_cope
            and obs["charges"] > 0
            and self.caps.suppression_power > 0.0
        ):
            return None
        r, c = obs["pos"]
        candidates = [
            (float(p_tilde[cell] * self.beliefs.est_intensity[cell]), cell)
            for cell in ((r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            if 0 <= cell[0] < self.beliefs.h
            and 0 <= cell[1] < self.beliefs.w
            and self.grid[cell] == FREE
            and p_tilde[cell] >= self.params.theta_haz
        ]
        return max(candidates)[1] if candidates else None

    def _choose_victim(
        self, obs: dict, p_tilde: np.ndarray, beta: float
    ) -> Tuple[Optional[List[Coord]], Optional[int], Set[int]]:
        """Pick the known victim with the best survival-to-time score.

        Skips victims claimed by a teammate with a lower id. A vigilant agent
        hands off victims whose path is too dangerous for it. Returns (path,
        victim id, victims handed off); path and id are None if none is chosen.
        """
        handoffs: Set[int] = set()
        best_path: Optional[List[Coord]] = None
        best_vid: Optional[int] = None
        best_score = -1.0
        defers_risky = self.mode == "VIGILANT" and (
            obs["charges"] == 0 or self.defer_all_low_surv
        )
        for vid, (vpos, vtimer, _) in self.beliefs.known_victims.items():
            claimer = self.beliefs.teammate_claims.get(vid)
            if claimer is not None and claimer < self.aid:
                continue
            res = self._plan(obs["pos"], {vpos}, p_tilde, beta)
            if res is None:
                continue
            path, surv = res
            if defers_risky and surv < self.params.s_min:
                handoffs.add(vid)
                self.handoff_count += 1
                continue
            score = surv / max(1.0, vtimer + len(path))
            if (
                self.enable_handoff_priority
                and obs["charges"] > 0
                and vid in self.beliefs.handoff_requests
            ):
                score *= 1.5
            if score > best_score:
                best_score, best_path, best_vid = score, path, vid
        return best_path, best_vid, handoffs

    def _explore(self, pos: Coord, p_tilde: np.ndarray, beta: float) -> Action:
        """Move toward unseen territory, or wait if nothing is left to explore."""
        frontier = self._find_frontier_goal(pos)
        res = (
            self._plan(pos, {frontier}, p_tilde, beta) if frontier is not None else None
        )
        if res is None:
            return ("WAIT", None)
        self.intention_type = "EXPLORE"
        return self._move_from_path(res[0])

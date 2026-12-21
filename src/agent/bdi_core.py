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
from src.config import AgentCapabilities, Coord, EnvConfig, FearParams


class FearEBDIAgent:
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
        valid_variants = (
            "rational",
            "rule_threshold",
            "adaptive_rule",
            "fear_no_coping",
            "full_fear",
        )
        if variant not in valid_variants:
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
        if self.variant == "rational":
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
        unvisited = np.argwhere((self.grid == 0) & (~self.beliefs.visited))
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

    def _move_from_path(self, path: List[Coord]) -> Tuple[str, object]:
        self.active_path = path
        if len(path) <= 1:
            return ("WAIT", None)
        return ("MOVE", path[1 : 1 + self.caps.speed])

    def _plan_failed(self, pos: Coord) -> bool:
        if len(self.active_path) <= 1 or self.active_path[0] != pos:
            return True
        if self.variant != "rational":
            for cell in self.active_path[1 : 1 + self.caps.speed]:
                if self.beliefs.prob_hazard[cell] >= self.params.theta_haz:
                    return True
        return False

    def _factual_path_survival(self, path: List[Coord]) -> float:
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
    ) -> Tuple[Tuple[str, object], BeliefPacket]:
        pos = obs["pos"]
        self.last_telemetry = {
            "contagion": 0.0,
            "scout_contagion": 0.0,
            "src_scouts": [],
            "counterfactual_mode": self.mode,
            "old_path_surv": 1.0,
            "new_path_surv": 1.0,
            "rerouted": False,
        }

        if not obs["alive"]:
            self.fear_history.append(self.fear)
            self.mode_history.append("DEAD")
            return ("WAIT", None), BeliefPacket(
                self.aid, pos, self.fear, [], {}, set(self.beliefs.resolved_victims)
            )

        if self.active_path and pos in self.active_path:
            self.active_path = self.active_path[self.active_path.index(pos) :]
        old_path = list(self.active_path)

        self.beliefs.predict_propagate()
        fresh_reports = self.beliefs.update_from_observation(obs)
        if incoming_packets:
            self.beliefs.fuse_packets(incoming_packets)

        self.prev_fear = self.fear
        self.prev_mode = self.mode
        p_tilde_prev = self.beliefs.threat_biased_probs(self.fear, self.params.zeta)

        contagion = 0.0
        scout_contagion = 0.0
        src_scouts: List[int] = []
        cf_mode = self.mode

        if self.variant == "rational":
            self.fear = 0.0
            self.mode = "CALM"
            cf_mode = "CALM"
            self.last_appraisal = None
        elif self.variant == "rule_threshold":
            max_fov_p = max(
                (self.beliefs.prob_hazard[c] for c in obs["hazard_obs"]), default=0.0
            )
            self.fear = 1.0 if max_fov_p >= self.params.theta_rule else 0.0
            self.mode = "SELF_PRESERVE" if self.fear >= 0.5 else "CALM"
            cf_mode = self.mode
            self.last_appraisal = None
        elif self.variant == "adaptive_rule":
            appr = appraise_threats_and_coping(
                obs,
                self.caps,
                self.beliefs,
                self.beliefs.prob_hazard,
                self.active_path,
                self.base_cells,
                self.cfg,
                self.params,
            )
            self.last_appraisal = appr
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
            cf_mode = self.mode
        else:
            eff_params = (
                self.params
                if self.variant == "full_fear"
                else replace(self.params, eta=0.0)
            )
            appr = appraise_threats_and_coping(
                obs,
                self.caps,
                self.beliefs,
                p_tilde_prev,
                self.active_path,
                self.base_cells,
                self.cfg,
                eff_params,
            )
            self.last_appraisal = appr
            (
                self.fear,
                f_no_cont,
                contagion,
                scout_contagion,
                src_scouts,
            ) = update_fear_ode_diagnostics(
                self.fear,
                appr.stimulus_e,
                pos,
                incoming_packets or [],
                eff_params,
                scout_ids=self.scout_ids,
            )
            self.mode = update_hysteresis_mode(self.mode, self.fear, eff_params)
            cf_mode = update_hysteresis_mode(self.prev_mode, f_no_cont, eff_params)

        if (self.mode == "SELF_PRESERVE") != (self.prev_mode == "SELF_PRESERVE"):
            self.abort_switches += 1

        self.fear_history.append(self.fear)
        self.mode_history.append(self.mode)

        p_tilde = (
            self.beliefs.prob_hazard
            if self.variant == "adaptive_rule"
            else self.beliefs.threat_biased_probs(self.fear, self.params.zeta)
        )
        beta = self.risk_aversion_beta()

        reconsider = (
            self._plan_failed(pos)
            or (self.mode != self.prev_mode)
            or ((self.fear - self.prev_fear) > self.params.delta_shock)
            or (obs["carrying"] is not None and self.intention_type != "RETURN_VICTIM")
            or any(vpos == pos for _, vpos, _, _ in obs["visible_victims"])
            or (self.intention_type == "EXPLORE" and len(self.beliefs.known_victims) > 0)
            or (
                self.claimed_victim is not None
                and self.claimed_victim not in self.beliefs.known_victims
            )
        )

        old_surv = self._factual_path_survival(old_path)
        handoffs: Set[int] = set()
        if reconsider:
            self.reconsider_count += 1
            action, handoffs = self._deliberate_and_act(obs, p_tilde, beta)
        else:
            action = self._move_from_path(self.active_path)

        new_surv = self._factual_path_survival(self.active_path)
        rerouted = reconsider and (len(old_path) > 1) and (self.active_path[1:5] != old_path[1:5])

        self.last_telemetry = {
            "contagion": contagion,
            "scout_contagion": scout_contagion,
            "src_scouts": src_scouts,
            "counterfactual_mode": cf_mode,
            "old_path_surv": old_surv,
            "new_path_surv": new_surv,
            "rerouted": rerouted,
        }

        out_pkt = BeliefPacket(
            sender_id=self.aid,
            pos=pos,
            fear=self.fear,
            hazard_reports=fresh_reports,
            victims=dict(self.beliefs.known_victims),
            resolved_victims=set(self.beliefs.resolved_victims),
            claimed_victim=self.claimed_victim,
            handoff_victims=handoffs,
        )
        return action, out_pkt

    def _deliberate_and_act(
        self, obs: dict, p_tilde: np.ndarray, beta: float
    ) -> Tuple[Tuple[str, object], Set[int]]:
        pos = obs["pos"]
        handoffs: Set[int] = set()
        gf, h, w = self.beliefs.grid_flat, self.beliefs.h, self.beliefs.w
        self.claimed_victim = None

        if obs["carrying"] is not None and pos in self.base_cells:
            self.active_path = []
            self.intention_type = "DROP"
            return ("DROP", None), handoffs

        if self.mode == "SELF_PRESERVE":
            self.intention_type = "RETREAT"
            if pos in self.base_cells:
                self.active_path = []
                return ("WAIT", None), handoffs
            res = risk_weighted_astar_fast(
                gf,
                h,
                w,
                pos,
                self.base_cells,
                p_tilde,
                max(beta, self.params.beta_max),
                self.caps.armor,
            )
            if res is not None:
                return self._move_from_path(res[0]), handoffs
            return ("WAIT", None), handoffs

        if obs["carrying"] is not None:
            res = risk_weighted_astar_fast(
                gf, h, w, pos, self.base_cells, p_tilde, beta, self.caps.armor
            )
            if res is not None:
                self.intention_type = "RETURN_VICTIM"
                return self._move_from_path(res[0]), handoffs
            return ("WAIT", None), handoffs

        for vid, vpos, _, _ in obs["visible_victims"]:
            if vpos == pos:
                self.beliefs.known_victims.pop(vid, None)
                self.beliefs.resolved_victims.add(vid)
                self.beliefs.handoff_requests.discard(vid)
                self.active_path = []
                self.intention_type = "PICKUP"
                return ("PICKUP", None), handoffs

        if (
            self.enable_suppression
            and self.mode == "VIGILANT"
            and self.last_appraisal is not None
            and self.last_appraisal.c_self >= self.params.theta_cope
            and obs["charges"] > 0
            and self.caps.suppression_power > 0.0
        ):
            r, c = pos
            adj_fires = []
            for nr, nc in ((r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (
                    0 <= nr < h
                    and 0 <= nc < w
                    and self.grid[nr, nc] == 0
                    and p_tilde[nr, nc] >= self.params.theta_haz
                ):
                    score_f = float(p_tilde[nr, nc] * self.beliefs.est_intensity[nr, nc])
                    adj_fires.append((score_f, (nr, nc)))
            if adj_fires:
                adj_fires.sort(reverse=True)
                self.intention_type = "SUPPRESS"
                self.suppress_count += 1
                self.active_path = []
                return ("SUPPRESS", adj_fires[0][1]), handoffs

        best_path: Optional[List[Coord]] = None
        best_score = -1.0
        best_vid: Optional[int] = None
        for vid, (vpos, vtimer, _) in self.beliefs.known_victims.items():
            claimer = self.beliefs.teammate_claims.get(vid)
            if claimer is not None and claimer != self.aid and claimer < self.aid:
                continue
            res = risk_weighted_astar_fast(
                gf, h, w, pos, {vpos}, p_tilde, beta, self.caps.armor
            )
            if res is not None:
                path, surv = res
                if (
                    self.variant in ("full_fear", "fear_no_coping", "adaptive_rule")
                    and self.mode == "VIGILANT"
                    and surv < self.params.s_min
                ):
                    if obs["charges"] == 0 or self.defer_all_low_surv:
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
                    best_score = score
                    best_path = path
                    best_vid = vid

        if best_path is not None:
            self.claimed_victim = best_vid
            self.intention_type = "RESCUE"
            return self._move_from_path(best_path), handoffs

        frontier = self._find_frontier_goal(pos)
        if frontier is not None:
            res = risk_weighted_astar_fast(
                gf, h, w, pos, {frontier}, p_tilde, beta, self.caps.armor
            )
            if res is not None:
                self.intention_type = "EXPLORE"
                return self._move_from_path(res[0]), handoffs

        return ("WAIT", None), handoffs
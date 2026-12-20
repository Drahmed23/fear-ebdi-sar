from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import math
import numpy as np

from src.config import AgentCapabilities, Coord, EnvConfig


@dataclass
class Victim:
    vid: int
    pos: Coord
    timer: float
    status: str = "waiting"   # waiting | carried | rescued | perished
    carrier_id: Optional[int] = None


@dataclass
class AgentBody:
    aid: int
    caps: AgentCapabilities
    pos: Coord
    hp: float
    charges: int
    carrying_victim: Optional[int] = None
    alive: bool = True


class SAREnvironment:
    def __init__(
        self,
        cfg: EnvConfig,
        team_caps: List[AgentCapabilities],
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.tick = 0

        # Grid encoding: 0 = free, 1 = obstacle, 2 = safe base
        self.grid = np.zeros((cfg.height, cfg.width), dtype=np.int8)
        self.hazard = np.zeros((cfg.height, cfg.width), dtype=np.float64)
        self.base_cells: Set[Coord] = {(0, 0), (0, 1), (1, 0), (1, 1)}
        for r, c in self.base_cells:
            self.grid[r, c] = 2

        self._generate_obstacles()
        self.victims: Dict[int, Victim] = {}
        self._spawn_victims()
        self._spawn_initial_fires()

        base_list = sorted(self.base_cells)
        self.bodies: Dict[int, AgentBody] = {}
        for i, caps in enumerate(team_caps):
            start_pos = base_list[i % len(base_list)]
            self.bodies[i] = AgentBody(
                aid=i,
                caps=caps,
                pos=start_pos,
                hp=caps.h_max,
                charges=caps.u_max,
            )

    def in_bounds(self, pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < self.cfg.height and 0 <= c < self.cfg.width

    def is_free(self, pos: Coord) -> bool:
        r, c = pos
        return self.in_bounds(pos) and self.grid[r, c] != 1

    def neighbors4(self, pos: Coord) -> List[Coord]:
        r, c = pos
        cand = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [p for p in cand if self.is_free(p)]

    def _generate_obstacles(self) -> None:
        for r in range(self.cfg.height):
            for c in range(self.cfg.width):
                if (r, c) in self.base_cells or (r <= 2 and c <= 2):
                    continue
                if self.rng.random() < self.cfg.obstacle_density:
                    self.grid[r, c] = 1

        # BFS connectivity check from base (0, 0); seal unreachable pockets
        visited: Set[Coord] = {(0, 0)}
        queue: List[Coord] = [(0, 0)]
        while queue:
            cur = queue.pop(0)
            for nb in self.neighbors4(cur):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        for r in range(self.cfg.height):
            for c in range(self.cfg.width):
                if self.grid[r, c] == 0 and (r, c) not in visited:
                    self.grid[r, c] = 1

    def _free_non_base_cells(self, min_dist: int) -> List[Coord]:
        return [
            (r, c)
            for r in range(self.cfg.height)
            for c in range(self.cfg.width)
            if self.grid[r, c] == 0 and (r + c) >= min_dist
        ]

    def _spawn_victims(self) -> None:
        candidates = self._free_non_base_cells(min_dist=7)
        n = min(self.cfg.num_victims, len(candidates))
        chosen = self.rng.choice(len(candidates), size=n, replace=False)
        for vid, idx in enumerate(chosen):
            pos = candidates[int(idx)]
            timer = float(
                self.rng.uniform(self.cfg.victim_timer_min, self.cfg.victim_timer_max)
            )
            self.victims[vid] = Victim(vid=vid, pos=pos, timer=timer)

    def _spawn_initial_fires(self) -> None:
        v_pos = {v.pos for v in self.victims.values()}
        candidates = [p for p in self._free_non_base_cells(min_dist=6) if p not in v_pos]
        n = min(self.cfg.num_initial_fires, len(candidates))
        chosen = self.rng.choice(len(candidates), size=n, replace=False)
        for idx in chosen:
            r, c = candidates[int(idx)]
            self.hazard[r, c] = self.cfg.h_init

    def comm_neighbors(self, aid: int) -> List[int]:
        body = self.bodies[aid]
        if not body.alive:
            return []
        r0, c0 = body.pos
        r_sq = self.cfg.r_comm ** 2
        result = []
        for other_id, other in self.bodies.items():
            if other_id == aid or not other.alive:
                continue
            dr = other.pos[0] - r0
            dc = other.pos[1] - c0
            if dr * dr + dc * dc <= r_sq:
                result.append(other_id)
        return result

    def get_observation(self, aid: int) -> dict:
        body = self.bodies[aid]
        r0, c0 = body.pos
        r_vis = body.caps.r_vis
        r_vis_sq = r_vis * r_vis

        hazard_obs: Dict[Coord, Tuple[int, float]] = {}
        visible_victims: List[Tuple[int, Coord, float, str]] = []

        r_min = max(0, int(r0 - math.ceil(r_vis)))
        r_max = min(self.cfg.height - 1, int(r0 + math.ceil(r_vis)))
        c_min = max(0, int(c0 - math.ceil(r_vis)))
        c_max = min(self.cfg.width - 1, int(c0 + math.ceil(r_vis)))

        for r in range(r_min, r_max + 1):
            for c in range(c_min, c_max + 1):
                if self.grid[r, c] == 1:
                    continue
                if (r - r0) ** 2 + (c - c0) ** 2 <= r_vis_sq:
                    true_h = self.hazard[r, c]
                    true_z = 1 if true_h > 0.0 else 0
                    if true_z == 1:
                        obs_z = 0 if self.rng.random() < self.cfg.eps_fn else 1
                    else:
                        obs_z = 1 if self.rng.random() < self.cfg.eps_fp else 0
                    est_h = (
                        float(true_h)
                        if (obs_z == 1 and true_z == 1)
                        else (self.cfg.h_init if obs_z == 1 else 0.0)
                    )
                    hazard_obs[(r, c)] = (obs_z, est_h)

        for v in self.victims.values():
            if v.status == "waiting":
                vr, vc = v.pos
                if (vr - r0) ** 2 + (vc - c0) ** 2 <= r_vis_sq:
                    visible_victims.append((v.vid, v.pos, v.timer, v.status))

        return {
            "tick": self.tick,
            "pos": body.pos,
            "hp": body.hp,
            "charges": body.charges,
            "carrying": body.carrying_victim,
            "alive": body.alive,
            "hazard_obs": hazard_obs,
            "visible_victims": visible_victims,
        }

    def _apply_damage(self, body: AgentBody, cell: Coord, fraction: float = 1.0) -> None:
        h_here = self.hazard[cell[0], cell[1]]
        if h_here <= 0.0 or not body.alive:
            return
        dmg = fraction * (1.0 - body.caps.armor) * self.cfg.dmg_rate * h_here
        body.hp = max(0.0, body.hp - dmg)
        if body.hp <= 0.0:
            body.alive = False
            if body.carrying_victim is not None:
                v = self.victims[body.carrying_victim]
                v.status = "waiting"
                v.carrier_id = None
                body.carrying_victim = None

    def step(self, actions: Dict[int, Tuple[str, object]]) -> None:
        self.tick += 1
        suppression_map: Dict[Coord, float] = {}
        traversed: Dict[int, List[Coord]] = {}

        # 1. Execute agent actions
        for aid, (act_type, payload) in actions.items():
            body = self.bodies[aid]
            if not body.alive:
                continue

            if act_type == "MOVE" and payload is not None:
                # Supports single Coord or list of up to speed adjacent Coords
                steps = [payload] if isinstance(payload, tuple) else list(payload)
                steps = steps[: body.caps.speed]
                path_taken: List[Coord] = []
                for nxt in steps:
                    if nxt in self.neighbors4(body.pos):
                        body.pos = nxt
                        path_taken.append(nxt)
                        if body.carrying_victim is not None:
                            self.victims[body.carrying_victim].pos = nxt
                    else:
                        break
                traversed[aid] = path_taken if path_taken else [body.pos]

            elif act_type == "SUPPRESS" and isinstance(payload, tuple):
                if body.charges > 0 and body.caps.suppression_power > 0.0:
                    dist = abs(payload[0] - body.pos[0]) + abs(payload[1] - body.pos[1])
                    if dist <= 1 and self.is_free(payload):
                        body.charges -= 1
                        suppression_map[payload] = (
                            suppression_map.get(payload, 0.0)
                            + body.caps.suppression_power
                        )
                traversed[aid] = [body.pos]

            elif act_type == "PICKUP":
                if body.carrying_victim is None:
                    for v in self.victims.values():
                        if v.status == "waiting" and v.pos == body.pos:
                            v.status = "carried"
                            v.carrier_id = aid
                            body.carrying_victim = v.vid
                            break
                traversed[aid] = [body.pos]

            elif act_type == "DROP":
                if body.carrying_victim is not None and body.pos in self.base_cells:
                    v = self.victims[body.carrying_victim]
                    v.status = "rescued"
                    v.carrier_id = None
                    body.carrying_victim = None
                traversed[aid] = [body.pos]
            else:
                traversed[aid] = [body.pos]

        # 2. Vectorized stochastic hazard field update (Sec. 1)
        h_cur = self.hazard
        eff = 1.0 - self.cfg.p_spread * h_cur
        prod = np.ones_like(h_cur)
        prod[1:, :] *= eff[:-1, :]
        prod[:-1, :] *= eff[1:, :]
        prod[:, 1:] *= eff[:, :-1]
        prod[:, :-1] *= eff[:, 1:]
        p_ign = 1.0 - prod

        unburned_free = (self.grid == 0) & (h_cur == 0.0)
        ignited = unburned_free & (p_ign > 0.0) & (self.rng.random(h_cur.shape) < p_ign)

        h_next = h_cur.copy()
        burning = (self.grid == 0) & (h_cur > 0.0)
        h_next[burning] = h_cur[burning] + self.cfg.growth_rate * h_cur[burning] * (
            1.0 - h_cur[burning]
        )
        h_next[ignited] = self.cfg.h_init
        for (sr, sc), supp in suppression_map.items():
            if h_next[sr, sc] > 0.0:
                h_next[sr, sc] -= supp
        self.hazard = np.clip(h_next, 0.0, 1.0)
        self.hazard[self.grid != 0] = 0.0

        # 3. Apply agent fire damage evenly across cells traversed this tick
        for aid, body in self.bodies.items():
            if not body.alive:
                continue
            cells = traversed.get(aid, [body.pos])
            frac = 1.0 / len(cells)
            for cell in cells:
                self._apply_damage(body, cell, fraction=frac)

        # 4. Update victim decay timers
        for v in self.victims.values():
            if v.status in ("waiting", "carried"):
                h_v = self.hazard[v.pos[0], v.pos[1]]
                v.timer = max(0.0, v.timer - (1.0 + self.cfg.mu_victim * h_v))
                if v.timer <= 0.0:
                    v.status = "perished"
                    if v.carrier_id is not None:
                        self.bodies[v.carrier_id].carrying_victim = None
                        v.carrier_id = None

    def is_done(self) -> bool:
        if self.tick >= self.cfg.max_steps:
            return True
        any_alive = any(b.alive for b in self.bodies.values())
        any_remaining = any(
            v.status in ("waiting", "carried") for v in self.victims.values()
        )
        return (not any_alive) or (not any_remaining)

    def metrics(self) -> dict:
        rescued = sum(1 for v in self.victims.values() if v.status == "rescued")
        perished = sum(1 for v in self.victims.values() if v.status == "perished")
        alive = sum(1 for b in self.bodies.values() if b.alive)
        mean_hp_frac = float(
            np.mean([b.hp / b.caps.h_max for b in self.bodies.values()])
        )
        return {
            "ticks": self.tick,
            "rescued": rescued,
            "perished": perished,
            "total_victims": len(self.victims),
            "agents_alive": alive,
            "total_agents": len(self.bodies),
            "mean_hp_frac": mean_hp_frac,
            "burned_cells": int(np.sum(self.hazard > 0.0)),
        }
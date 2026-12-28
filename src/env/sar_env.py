"""Stochastic search-and-rescue world: grid, fire, victims and agent bodies."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import math
import numpy as np

from src.config import BASE, FREE, OBSTACLE, AgentCapabilities, Coord, EnvConfig


@dataclass
class Victim:
    """A person to rescue. `timer` counts down to death."""

    vid: int
    pos: Coord
    timer: float
    status: str = "waiting"   # waiting | carried | rescued | perished
    carrier_id: Optional[int] = None


@dataclass
class AgentBody:
    """Physical state of one agent, separate from its beliefs and fear."""

    aid: int
    caps: AgentCapabilities
    pos: Coord
    hp: float
    charges: int
    carrying_victim: Optional[int] = None
    alive: bool = True


class SAREnvironment:
    """The true state of the world. One random generator drives every draw."""

    def __init__(
        self,
        cfg: EnvConfig,
        team_caps: List[AgentCapabilities],
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.tick = 0

        self.grid = np.zeros((cfg.height, cfg.width), dtype=np.int8)
        self.hazard = np.zeros((cfg.height, cfg.width), dtype=np.float64)
        self.base_cells: Set[Coord] = {(0, 0), (0, 1), (1, 0), (1, 1)}
        for r, c in self.base_cells:
            self.grid[r, c] = BASE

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
        """True if `pos` lies on the grid."""
        r, c = pos
        return 0 <= r < self.cfg.height and 0 <= c < self.cfg.width

    def is_free(self, pos: Coord) -> bool:
        """True if an agent can stand on `pos` (free cell or base)."""
        r, c = pos
        return self.in_bounds(pos) and self.grid[r, c] != OBSTACLE

    def neighbors4(self, pos: Coord) -> List[Coord]:
        """Passable cells directly above, below, left and right of `pos`."""
        r, c = pos
        cand = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [p for p in cand if self.is_free(p)]

    def _generate_obstacles(self) -> None:
        """Place random walls, then fill in free pockets cut off from the base."""
        cells = [(r, c) for r in range(self.cfg.height) for c in range(self.cfg.width)]
        for r, c in cells:
            if (r, c) in self.base_cells or (r <= 2 and c <= 2):
                continue
            if self.rng.random() < self.cfg.obstacle_density:
                self.grid[r, c] = OBSTACLE

        reachable = self._reachable_from((0, 0))
        for cell in cells:
            if self.grid[cell] == FREE and cell not in reachable:
                self.grid[cell] = OBSTACLE

    def _reachable_from(self, start: Coord) -> Set[Coord]:
        """All cells that can be reached from `start` (breadth-first search)."""
        visited: Set[Coord] = {start}
        queue = deque([start])
        while queue:
            for nb in self.neighbors4(queue.popleft()):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        return visited

    def _free_non_base_cells(self, min_dist: int) -> List[Coord]:
        """Free cells at least `min_dist` steps (Manhattan) from the corner (0, 0)."""
        return [
            (r, c)
            for r in range(self.cfg.height)
            for c in range(self.cfg.width)
            if self.grid[r, c] == FREE and (r + c) >= min_dist
        ]

    def _spawn_victims(self) -> None:
        """Place victims on distinct free cells away from the base."""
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
        """Ignite distinct free cells that hold no victim."""
        v_pos = {v.pos for v in self.victims.values()}
        candidates = [p for p in self._free_non_base_cells(min_dist=6) if p not in v_pos]
        n = min(self.cfg.num_initial_fires, len(candidates))
        chosen = self.rng.choice(len(candidates), size=n, replace=False)
        for idx in chosen:
            r, c = candidates[int(idx)]
            self.hazard[r, c] = self.cfg.h_init

    def comm_neighbors(self, aid: int) -> List[int]:
        """Living teammates within radio range of agent `aid`."""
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
        """Noisy local observation for agent `aid`.

        Every non-wall cell within the vision radius gets a fire reading that is
        wrong with probability eps_fn (missed fire) or eps_fp (false alarm).
        Victims within the radius are always seen correctly. Walls do not block
        the view.
        """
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
                if self.grid[r, c] == OBSTACLE:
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
        """Burn `body` for `fraction` of a tick on `cell`; a dying agent drops its victim."""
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
        """Advance one tick: agent actions, fire, damage to agents, victim timers.

        `actions` maps an agent id to (action name, payload): MOVE with a cell or
        a list of cells, SUPPRESS with a cell, PICKUP, DROP or WAIT.
        """
        self.tick += 1
        suppression: Dict[Coord, float] = {}
        traversed: Dict[int, List[Coord]] = {}
        for aid, (act_type, payload) in actions.items():
            body = self.bodies[aid]
            if body.alive:
                traversed[aid] = self._execute(body, act_type, payload, suppression)

        self._update_fire(suppression)

        # Damage is shared evenly over the cells an agent crossed this tick.
        for aid, body in self.bodies.items():
            if not body.alive:
                continue
            cells = traversed.get(aid, [body.pos])
            for cell in cells:
                self._apply_damage(body, cell, fraction=1.0 / len(cells))

        self._update_victim_timers()

    def _execute(
        self,
        body: AgentBody,
        act_type: str,
        payload: object,
        suppression: Dict[Coord, float],
    ) -> List[Coord]:
        """Carry out one action and return the cells occupied during the tick.

        Invalid actions have no effect. Suppression is added to `suppression`
        and takes effect in the fire update.
        """
        if act_type == "MOVE" and payload is not None:
            return self._move(body, payload) or [body.pos]
        if act_type == "SUPPRESS" and isinstance(payload, tuple):
            self._suppress(body, payload, suppression)
        elif act_type == "PICKUP":
            self._pick_up(body)
        elif act_type == "DROP":
            self._drop(body)
        return [body.pos]

    def _move(self, body: AgentBody, payload: object) -> List[Coord]:
        """Move along adjacent cells, up to the agent's speed, until blocked."""
        steps = [payload] if isinstance(payload, tuple) else list(payload)
        path_taken: List[Coord] = []
        for nxt in steps[: body.caps.speed]:
            if nxt not in self.neighbors4(body.pos):
                break
            body.pos = nxt
            path_taken.append(nxt)
            if body.carrying_victim is not None:
                self.victims[body.carrying_victim].pos = nxt
        return path_taken

    def _suppress(
        self, body: AgentBody, target: Coord, suppression: Dict[Coord, float]
    ) -> None:
        """Spend one charge on the agent's own cell or a neighboring cell."""
        if body.charges <= 0 or body.caps.suppression_power <= 0.0:
            return
        dist = abs(target[0] - body.pos[0]) + abs(target[1] - body.pos[1])
        if dist <= 1 and self.is_free(target):
            body.charges -= 1
            suppression[target] = (
                suppression.get(target, 0.0) + body.caps.suppression_power
            )

    def _pick_up(self, body: AgentBody) -> None:
        """Pick up the first waiting victim on the agent's cell."""
        if body.carrying_victim is not None:
            return
        for v in self.victims.values():
            if v.status == "waiting" and v.pos == body.pos:
                v.status = "carried"
                v.carrier_id = body.aid
                body.carrying_victim = v.vid
                return

    def _drop(self, body: AgentBody) -> None:
        """Deliver the carried victim if the agent stands in the base."""
        if body.carrying_victim is not None and body.pos in self.base_cells:
            v = self.victims[body.carrying_victim]
            v.status = "rescued"
            v.carrier_id = None
            body.carrying_victim = None

    def _update_fire(self, suppression: Dict[Coord, float]) -> None:
        """Spread fire to neighbors, grow burning cells, then apply suppression."""
        h_cur = self.hazard
        eff = 1.0 - self.cfg.p_spread * h_cur
        prod = np.ones_like(h_cur)
        prod[1:, :] *= eff[:-1, :]
        prod[:-1, :] *= eff[1:, :]
        prod[:, 1:] *= eff[:, :-1]
        prod[:, :-1] *= eff[:, 1:]
        p_ign = 1.0 - prod

        unburned_free = (self.grid == FREE) & (h_cur == 0.0)
        ignited = unburned_free & (p_ign > 0.0) & (self.rng.random(h_cur.shape) < p_ign)

        h_next = h_cur.copy()
        burning = (self.grid == FREE) & (h_cur > 0.0)
        h_next[burning] = h_cur[burning] + self.cfg.growth_rate * h_cur[burning] * (
            1.0 - h_cur[burning]
        )
        h_next[ignited] = self.cfg.h_init
        for cell, amount in suppression.items():
            if h_next[cell] > 0.0:
                h_next[cell] -= amount
        self.hazard = np.clip(h_next, 0.0, 1.0)
        self.hazard[self.grid != FREE] = 0.0

    def _update_victim_timers(self) -> None:
        """Count down victims' timers, faster on burning cells, and record deaths."""
        for v in self.victims.values():
            if v.status not in ("waiting", "carried"):
                continue
            v.timer = max(0.0, v.timer - (1.0 + self.cfg.mu_victim * self.hazard[v.pos]))
            if v.timer <= 0.0:
                v.status = "perished"
                if v.carrier_id is not None:
                    self.bodies[v.carrier_id].carrying_victim = None
                    v.carrier_id = None

    def is_done(self) -> bool:
        """True at the tick limit, or when no agent lives or no victim is left."""
        if self.tick >= self.cfg.max_steps:
            return True
        any_alive = any(b.alive for b in self.bodies.values())
        any_remaining = any(
            v.status in ("waiting", "carried") for v in self.victims.values()
        )
        return (not any_alive) or (not any_remaining)

    def metrics(self) -> dict:
        """Outcome counts for the episode so far."""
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

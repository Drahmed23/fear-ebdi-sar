from __future__ import annotations
from typing import List, Optional, Set, Tuple
import heapq
import numpy as np

from src.config import Coord


def risk_weighted_astar_fast(
    grid_flat: List[int],
    h: int,
    w: int,
    start: Coord,
    goals: Set[Coord],
    p_tilde: np.ndarray,
    beta_val: float,
    armor: float,
    eps: float = 1e-4,
) -> Optional[Tuple[List[Coord], float]]:
    """
    Fast integer-indexed Fear-A* (Proposition 1).
    Minimizes sum_v [1 + beta*(1 - armor)*(-ln(1 - P_tilde(v)))].
    """
    if not goals:
        return None
    if start in goals:
        return [start], 1.0

    start_idx = start[0] * w + start[1]
    goals_idx = {r * w + c for r, c in goals}
    goals_rc = list(goals)
    single_goal = len(goals_rc) == 1
    gr0, gc0 = goals_rc[0]

    p_clamped = np.minimum(p_tilde, 1.0 - eps)
    cost_grid = (
        1.0 + beta_val * (1.0 - armor) * (-np.log(1.0 - p_clamped))
    ).ravel().tolist()

    h0 = (
        abs(start[0] - gr0) + abs(start[1] - gc0)
        if single_goal
        else min(abs(start[0] - gr) + abs(start[1] - gc) for gr, gc in goals_rc)
    )

    open_heap = [(float(h0), 0.0, start_idx)]
    g_score = [1e18] * (h * w)
    came_from = [-1] * (h * w)
    g_score[start_idx] = 0.0
    heappop = heapq.heappop
    heappush = heapq.heappush

    while open_heap:
        _, g_cur, cur = heappop(open_heap)
        if g_cur > g_score[cur] + 1e-12:
            continue
        if cur in goals_idx:
            path_rc: List[Coord] = []
            c_idx = cur
            while c_idx != -1:
                path_rc.append(divmod(c_idx, w))
                c_idx = came_from[c_idx]
            path_rc.reverse()

            surv = 1.0
            for cell in path_rc[1:]:
                surv *= 1.0 - float(p_clamped[cell])
            return path_rc, surv

        r, c = divmod(cur, w)
        if r > 0:
            nxt = cur - w
            if grid_flat[nxt] != 1:
                tg = g_cur + cost_grid[nxt]
                if tg < g_score[nxt]:
                    g_score[nxt] = tg
                    came_from[nxt] = cur
                    hr = (
                        abs(r - 1 - gr0) + abs(c - gc0)
                        if single_goal
                        else min(abs(r - 1 - gr) + abs(c - gc) for gr, gc in goals_rc)
                    )
                    heappush(open_heap, (tg + hr, tg, nxt))
        if r + 1 < h:
            nxt = cur + w
            if grid_flat[nxt] != 1:
                tg = g_cur + cost_grid[nxt]
                if tg < g_score[nxt]:
                    g_score[nxt] = tg
                    came_from[nxt] = cur
                    hr = (
                        abs(r + 1 - gr0) + abs(c - gc0)
                        if single_goal
                        else min(abs(r + 1 - gr) + abs(c - gc) for gr, gc in goals_rc)
                    )
                    heappush(open_heap, (tg + hr, tg, nxt))
        if c > 0:
            nxt = cur - 1
            if grid_flat[nxt] != 1:
                tg = g_cur + cost_grid[nxt]
                if tg < g_score[nxt]:
                    g_score[nxt] = tg
                    came_from[nxt] = cur
                    hr = (
                        abs(r - gr0) + abs(c - 1 - gc0)
                        if single_goal
                        else min(abs(r - gr) + abs(c - 1 - gc) for gr, gc in goals_rc)
                    )
                    heappush(open_heap, (tg + hr, tg, nxt))
        if c + 1 < w:
            nxt = cur + 1
            if grid_flat[nxt] != 1:
                tg = g_cur + cost_grid[nxt]
                if tg < g_score[nxt]:
                    g_score[nxt] = tg
                    came_from[nxt] = cur
                    hr = (
                        abs(r - gr0) + abs(c + 1 - gc0)
                        if single_goal
                        else min(abs(r - gr) + abs(c + 1 - gc) for gr, gc in goals_rc)
                    )
                    heappush(open_heap, (tg + hr, tg, nxt))

    return None
"""Risk-weighted shortest paths on the grid (Fear-A*)."""
from __future__ import annotations
from typing import List, Optional, Set, Tuple
import heapq
import numpy as np

from src.config import OBSTACLE, Coord


def _reconstruct_path(
    came_from: List[int], goal_idx: int, w: int, p_clamped: np.ndarray
) -> Tuple[List[Coord], float]:
    """Walk back from the goal; return the path and its survival probability.

    Survival is the product of (1 - hazard probability) over every cell after
    the first, treating cells as independent.
    """
    path: List[Coord] = []
    idx = goal_idx
    while idx != -1:
        path.append(divmod(idx, w))
        idx = came_from[idx]
    path.reverse()

    survival = 1.0
    for cell in path[1:]:
        survival *= 1.0 - float(p_clamped[cell])
    return path, survival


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

    Args:
        grid_flat: grid codes in row-major order (see `src.config`).
        h, w: grid height and width.
        start: starting cell.
        goals: acceptable end cells; the cheapest one to reach is used.
        p_tilde: hazard probability per cell, possibly biased by fear.
        beta_val: risk aversion beta; 0 gives the plain shortest path.
        armor: share of fire damage that the agent's armor absorbs.
        eps: caps probabilities at 1 - eps so that the logarithm stays finite.

    Returns:
        (path including the start, path survival), or None if no goal can be
        reached.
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

    def heuristic(r: int, c: int) -> int:
        """Manhattan distance to the nearest goal (each step costs at least 1)."""
        if single_goal:
            return abs(r - gr0) + abs(c - gc0)
        return min(abs(r - gr) + abs(c - gc) for gr, gc in goals_rc)

    open_heap = [(float(heuristic(*start)), 0.0, start_idx)]
    g_score = [1e18] * (h * w)
    came_from = [-1] * (h * w)
    g_score[start_idx] = 0.0

    while open_heap:
        _, g_cur, cur = heapq.heappop(open_heap)
        if g_cur > g_score[cur] + 1e-12:
            continue
        if cur in goals_idx:
            return _reconstruct_path(came_from, cur, w, p_clamped)

        r, c = divmod(cur, w)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            nxt = nr * w + nc
            if grid_flat[nxt] == OBSTACLE:
                continue
            tentative = g_cur + cost_grid[nxt]
            if tentative < g_score[nxt]:
                g_score[nxt] = tentative
                came_from[nxt] = cur
                heapq.heappush(
                    open_heap, (tentative + heuristic(nr, nc), tentative, nxt)
                )

    return None

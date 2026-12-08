from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numba
import numpy as np

if TYPE_CHECKING:
    from coincam.toolpath import CutChain, OperationResult


CLOSED_LOOP_TOL_MM = 0.1


def is_closed_loop(points: np.ndarray, tol: float = CLOSED_LOOP_TOL_MM) -> bool:
    """Return True if polyline `points` (N, 3) forms a closed loop within `tol` mm."""
    if points is None or points.shape[0] < 4:
        return False
    dx = float(points[0, 0]) - float(points[-1, 0])
    dy = float(points[0, 1]) - float(points[-1, 1])
    dz = abs(float(points[0, 2]) - float(points[-1, 2]))
    return (dx * dx + dy * dy) <= (tol * tol) and dz <= tol


@dataclass
class OptimizableChain:
    """Serializable, self-contained chain representation for background TSP optimization."""

    points: np.ndarray  # (N, 3) float32 [x, y, z]
    role: str
    reversible: bool = True
    is_closed: bool = False
    priority: int = 0
    pass_group: int = 0
    decimate: bool = True
    exempt_stock_prune: bool = False

    @classmethod
    def from_cut_chain(cls, ch: CutChain) -> OptimizableChain:
        pts = ch.points
        return cls(
            points=pts,
            role=str(ch.role),
            reversible=bool(ch.reversible),
            is_closed=is_closed_loop(pts),
            priority=int(ch.priority),
            pass_group=int(ch.pass_group),
            decimate=bool(ch.decimate),
            exempt_stock_prune=bool(ch.exempt_stock_prune),
        )


@dataclass
class OptimizableGroup:
    """A safe-to-reorder group of chains within a single Z-level / pass group."""

    pass_group: int
    priority: int
    role: str
    chains: List[OptimizableChain]
    z_min: float = 0.0
    z_max: float = 0.0
    allow_reorder: bool = True


@dataclass
class OptimizablePlan:
    """
    Complete plan attached to `OperationResult.opt_plan` for non-blocking background
    TSP optimization without mutating cut geometry or final stock.
    """

    groups: List[OptimizableGroup]
    safe_z: float
    skim_clearance: float
    feed_xy: float
    feed_z: float
    rapid_feed: float = 2500.0
    lead_in: float = 0.0
    retract_mode: str = "skim"
    # Exact linker context (read-only snapshots)
    contact_z_before_op: Optional[np.ndarray] = None
    z_cl: Optional[np.ndarray] = None
    grid: Any = None
    blank: Any = None
    op: Any = None
    z_cl_interior: Optional[np.ndarray] = None
    rim_spec: Any = None
    tool_diameter: float = 0.0
    naive_cut_length_estimate: float = 0.0
    pre_relief_passes: int = 0
    mode: str = "relief"
    skim_z: float = 0.0


def build_optimizable_plan(
    chains: List[CutChain],
    contact_z_before_op: np.ndarray,
    z_cl: np.ndarray,
    grid: Any,
    blank: Any,
    op: Any,
    z_cl_interior: Optional[np.ndarray] = None,
    rim_spec: Any = None,
    tool_diameter: float = 0.0,
    naive_cut_length_estimate: float = 0.0,
    pre_relief_passes: int = 0,
    rapid_feed: float = 2500.0,
    min_group_chains: int = 4,
) -> Optional[OptimizablePlan]:
    """
    Partition `chains` into contiguous `OptimizableGroup`s by `(pass_group, priority, role)`
    and return an `OptimizablePlan` if at least one group has `>= min_group_chains` chains.
    """
    if not chains:
        return None

    groups: List[OptimizableGroup] = []
    cur_key: Optional[Tuple[int, int, str]] = None
    cur_list: List[OptimizableChain] = []

    def _flush() -> None:
        if not cur_list or cur_key is None:
            return
        pg, prio, role = cur_key
        z_min = min(float(c.points[:, 2].min()) for c in cur_list if c.points.shape[0] > 0)
        z_max = max(float(c.points[:, 2].max()) for c in cur_list if c.points.shape[0] > 0)
        groups.append(
            OptimizableGroup(
                pass_group=pg,
                priority=prio,
                role=role,
                chains=list(cur_list),
                z_min=z_min,
                z_max=z_max,
                allow_reorder=(len(cur_list) >= 2 and prio < 2),
            )
        )

    for ch in chains:
        if ch.points is None or ch.points.shape[0] == 0:
            continue
        key = (int(ch.pass_group), int(ch.priority), str(ch.role))
        if cur_key is not None and key != cur_key:
            _flush()
            cur_list = []
        cur_key = key
        cur_list.append(OptimizableChain.from_cut_chain(ch))
    _flush()

    if not groups:
        return None
    if not any(len(g.chains) >= min_group_chains for g in groups):
        return None

    return OptimizablePlan(
        groups=groups,
        safe_z=float(blank.safe_z),
        skim_clearance=float(blank.skim_clearance),
        feed_xy=float(op.feed_xy),
        feed_z=float(op.feed_z),
        rapid_feed=float(rapid_feed),
        lead_in=0.0,
        retract_mode="skim",
        contact_z_before_op=contact_z_before_op,
        z_cl=z_cl,
        grid=grid,
        blank=copy.copy(blank),
        op=copy.copy(op),
        z_cl_interior=z_cl_interior,
        rim_spec=rim_spec,
        tool_diameter=float(tool_diameter),
        naive_cut_length_estimate=float(naive_cut_length_estimate),
        pre_relief_passes=int(pre_relief_passes),
    )


# ---------------------------------------------------------------------------
# Numba-accelerated Multi-Start NN + 2-opt + Or-opt (1- and 2-chain blocks)
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _nn_from_start_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    reversible: np.ndarray,
    start_idx: int,
    start_flip: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    n = starts.shape[0]
    order = np.empty(n, dtype=np.int32)
    flips = np.zeros(n, dtype=np.bool_)
    used = np.zeros(n, dtype=np.uint8)

    order[0] = start_idx
    flips[0] = start_flip and bool(reversible[start_idx])
    used[start_idx] = 1
    if flips[0]:
        cx = float(starts[start_idx, 0])
        cy = float(starts[start_idx, 1])
    else:
        cx = float(ends[start_idx, 0])
        cy = float(ends[start_idx, 1])

    for step in range(1, n):
        best_d = 1e30
        best_idx = 0
        best_flip = False
        for i in range(n):
            if used[i] != 0:
                continue
            dx0 = float(starts[i, 0]) - cx
            dy0 = float(starts[i, 1]) - cy
            d0 = dx0 * dx0 + dy0 * dy0
            if d0 < best_d:
                best_d = d0
                best_idx = i
                best_flip = False
            if reversible[i]:
                dx1 = float(ends[i, 0]) - cx
                dy1 = float(ends[i, 1]) - cy
                d1 = dx1 * dx1 + dy1 * dy1
                if d1 < best_d:
                    best_d = d1
                    best_idx = i
                    best_flip = True
        used[best_idx] = 1
        order[step] = best_idx
        flips[step] = best_flip
        if best_flip:
            cx = float(starts[best_idx, 0])
            cy = float(starts[best_idx, 1])
        else:
            cx = float(ends[best_idx, 0])
            cy = float(ends[best_idx, 1])

    return order, flips


@numba.njit(cache=True)
def _tour_cost_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    order: np.ndarray,
    flips: np.ndarray,
    has_prev: bool,
    prev_x: float,
    prev_y: float,
) -> float:
    n = order.shape[0]
    if n == 0:
        return 0.0
    total = 0.0
    idx0 = order[0]
    if flips[0]:
        sx0 = float(ends[idx0, 0])
        sy0 = float(ends[idx0, 1])
        ex = float(starts[idx0, 0])
        ey = float(starts[idx0, 1])
    else:
        sx0 = float(starts[idx0, 0])
        sy0 = float(starts[idx0, 1])
        ex = float(ends[idx0, 0])
        ey = float(ends[idx0, 1])
    if has_prev:
        dx = sx0 - prev_x
        dy = sy0 - prev_y
        total += math.sqrt(dx * dx + dy * dy)

    for k in range(1, n):
        idx = order[k]
        if flips[k]:
            sx = float(ends[idx, 0])
            sy = float(ends[idx, 1])
            nex = float(starts[idx, 0])
            ney = float(starts[idx, 1])
        else:
            sx = float(starts[idx, 0])
            sy = float(starts[idx, 1])
            nex = float(ends[idx, 0])
            ney = float(ends[idx, 1])
        dx = sx - ex
        dy = sy - ey
        total += math.sqrt(dx * dx + dy * dy)
        ex = nex
        ey = ney
    return total


@numba.njit(cache=True)
def _deep_local_search_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    reversible: np.ndarray,
    order: np.ndarray,
    flips: np.ndarray,
    has_prev: bool,
    prev_x: float,
    prev_y: float,
    max_iters: int,
    max_window: int,
) -> float:
    """
    In-place local search combining:
      1. Single-chain reversible flips
      2. 2-opt segment reversals (for reversible sub-sequences)
      3. Or-opt-1 (relocate 1 chain, with optional flip if reversible)
      4. Or-opt-2 (relocate 2-chain block, with optional reversal+flip if both reversible)
    Returns final open-path rapid hop cost.
    """
    n = order.shape[0]
    if n <= 1:
        return _tour_cost_numba(starts, ends, order, flips, has_prev, prev_x, prev_y)

    sx = np.empty(n, dtype=np.float64)
    sy = np.empty(n, dtype=np.float64)
    ex = np.empty(n, dtype=np.float64)
    ey = np.empty(n, dtype=np.float64)
    rev = np.empty(n, dtype=np.bool_)
    nr_pref = np.empty(n + 1, dtype=np.int32)

    for k in range(n):
        idx = order[k]
        rev[k] = reversible[idx]
        if flips[k]:
            sx[k] = float(ends[idx, 0])
            sy[k] = float(ends[idx, 1])
            ex[k] = float(starts[idx, 0])
            ey[k] = float(starts[idx, 1])
        else:
            sx[k] = float(starts[idx, 0])
            sy[k] = float(starts[idx, 1])
            ex[k] = float(ends[idx, 0])
            ey[k] = float(ends[idx, 1])

    eps = 1e-6
    for _ in range(max_iters):
        improved = False

        # 1. Single-chain flips
        for k in range(n):
            if not rev[k]:
                continue
            old_c = 0.0
            new_c = 0.0
            if k > 0:
                dx0 = sx[k] - ex[k - 1]
                dy0 = sy[k] - ey[k - 1]
                old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                dx1 = ex[k] - ex[k - 1]
                dy1 = ey[k] - ey[k - 1]
                new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
            elif has_prev:
                dx0 = sx[0] - prev_x
                dy0 = sy[0] - prev_y
                old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                dx1 = ex[0] - prev_x
                dy1 = ey[0] - prev_y
                new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
            if k < n - 1:
                dx0 = sx[k + 1] - ex[k]
                dy0 = sy[k + 1] - ey[k]
                old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                dx1 = sx[k + 1] - sx[k]
                dy1 = sy[k + 1] - sy[k]
                new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
            if new_c + eps < old_c:
                flips[k] = not flips[k]
                tx = sx[k]
                ty = sy[k]
                sx[k] = ex[k]
                sy[k] = ey[k]
                ex[k] = tx
                ey[k] = ty
                improved = True

        # Prefix count of non-reversible chains
        nr_pref[0] = 0
        for k in range(n):
            nr_pref[k + 1] = nr_pref[k] + (0 if rev[k] else 1)

        # 2. 2-opt segment reversals
        for i in range(n - 1):
            j_end = i + max_window
            if j_end >= n:
                j_end = n - 1
            for j in range(i + 1, j_end + 1):
                if i == 0 and j == n - 1 and not has_prev:
                    continue
                if nr_pref[j + 1] - nr_pref[i] != 0:
                    break
                old_c = 0.0
                new_c = 0.0
                if i > 0:
                    dx0 = sx[i] - ex[i - 1]
                    dy0 = sy[i] - ey[i - 1]
                    old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    dx1 = ex[j] - ex[i - 1]
                    dy1 = ey[j] - ey[i - 1]
                    new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
                elif has_prev:
                    dx0 = sx[0] - prev_x
                    dy0 = sy[0] - prev_y
                    old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    dx1 = ex[j] - prev_x
                    dy1 = ey[j] - prev_y
                    new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
                if j < n - 1:
                    dx0 = sx[j + 1] - ex[j]
                    dy0 = sy[j + 1] - ey[j]
                    old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    dx1 = sx[j + 1] - sx[i]
                    dy1 = sy[j + 1] - sy[i]
                    new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
                if new_c + eps < old_c:
                    a = i
                    b = j
                    while a < b:
                        to = order[a]
                        order[a] = order[b]
                        order[b] = to
                        fa = not flips[a]
                        fb = not flips[b]
                        flips[a] = fb
                        flips[b] = fa
                        sxa = sx[a]
                        sya = sy[a]
                        exa = ex[a]
                        eya = ey[a]
                        sxb = sx[b]
                        syb = sy[b]
                        exb = ex[b]
                        eyb = ey[b]
                        sx[a] = exb
                        sy[a] = eyb
                        ex[a] = sxb
                        ey[a] = syb
                        sx[b] = exa
                        sy[b] = eya
                        ex[b] = sxa
                        ey[b] = sya
                        a += 1
                        b -= 1
                    if a == b:
                        flips[a] = not flips[a]
                        tx = sx[a]
                        ty = sy[a]
                        sx[a] = ex[a]
                        sy[a] = ey[a]
                        ex[a] = tx
                        ey[a] = ty
                    improved = True

        # 3. Or-opt-1: relocate single chain i (with optional flip if reversible)
        for i in range(n):
            rem_old = 0.0
            if i > 0:
                dx0 = sx[i] - ex[i - 1]
                dy0 = sy[i] - ey[i - 1]
                rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)
            elif has_prev:
                dx0 = sx[0] - prev_x
                dy0 = sy[0] - prev_y
                rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)
            if i < n - 1:
                dx0 = sx[i + 1] - ex[i]
                dy0 = sy[i + 1] - ey[i]
                rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)

            rem_new = 0.0
            if i > 0 and i < n - 1:
                dx0 = sx[i + 1] - ex[i - 1]
                dy0 = sy[i + 1] - ey[i - 1]
                rem_new = math.sqrt(dx0 * dx0 + dy0 * dy0)
            elif i == 0 and has_prev and n > 1:
                dx0 = sx[1] - prev_x
                dy0 = sy[1] - prev_y
                rem_new = math.sqrt(dx0 * dx0 + dy0 * dy0)
            rem_delta = rem_new - rem_old

            j_lo = i - max_window
            if j_lo < -1:
                j_lo = -1
            j_hi = i + max_window
            if j_hi >= n:
                j_hi = n - 1

            best_j = -2
            best_flip_i = False
            best_delta = -eps
            can_flip_i = rev[i]

            for j in range(j_lo, j_hi + 1):
                if j == i or j == i - 1:
                    continue
                ins_old = 0.0
                if j >= 0 and j < n - 1:
                    dx0 = sx[j + 1] - ex[j]
                    dy0 = sy[j + 1] - ey[j]
                    ins_old = math.sqrt(dx0 * dx0 + dy0 * dy0)
                elif j == -1 and has_prev:
                    dx0 = sx[0] - prev_x
                    dy0 = sy[0] - prev_y
                    ins_old = math.sqrt(dx0 * dx0 + dy0 * dy0)

                # Normal orientation
                ins_new = 0.0
                if j >= 0:
                    dx0 = sx[i] - ex[j]
                    dy0 = sy[i] - ey[j]
                    ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                elif has_prev:
                    dx0 = sx[i] - prev_x
                    dy0 = sy[i] - prev_y
                    ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                if j < n - 1:
                    dx0 = sx[j + 1] - ex[i]
                    dy0 = sy[j + 1] - ey[i]
                    ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                delta = rem_delta + ins_new - ins_old
                if delta < best_delta:
                    best_delta = delta
                    best_j = j
                    best_flip_i = False

                # Flipped orientation (if reversible)
                if can_flip_i:
                    ins_new_f = 0.0
                    if j >= 0:
                        dx0 = ex[i] - ex[j]
                        dy0 = ey[i] - ey[j]
                        ins_new_f += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    elif has_prev:
                        dx0 = ex[i] - prev_x
                        dy0 = ey[i] - prev_y
                        ins_new_f += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    if j < n - 1:
                        dx0 = sx[j + 1] - sx[i]
                        dy0 = sy[j + 1] - sy[i]
                        ins_new_f += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    delta_f = rem_delta + ins_new_f - ins_old
                    if delta_f < best_delta:
                        best_delta = delta_f
                        best_j = j
                        best_flip_i = True

            if best_j != -2:
                oi = order[i]
                fi = (not flips[i]) if best_flip_i else flips[i]
                ri = rev[i]
                if best_flip_i:
                    sxi = ex[i]
                    syi = ey[i]
                    exi = sx[i]
                    eyi = sy[i]
                else:
                    sxi = sx[i]
                    syi = sy[i]
                    exi = ex[i]
                    eyi = ey[i]
                if best_j < i - 1:
                    pos = best_j + 1
                    for k in range(i, pos, -1):
                        order[k] = order[k - 1]
                        flips[k] = flips[k - 1]
                        rev[k] = rev[k - 1]
                        sx[k] = sx[k - 1]
                        sy[k] = sy[k - 1]
                        ex[k] = ex[k - 1]
                        ey[k] = ey[k - 1]
                else:
                    pos = best_j
                    for k in range(i, pos):
                        order[k] = order[k + 1]
                        flips[k] = flips[k + 1]
                        rev[k] = rev[k + 1]
                        sx[k] = sx[k + 1]
                        sy[k] = sy[k + 1]
                        ex[k] = ex[k + 1]
                        ey[k] = ey[k + 1]
                order[pos] = oi
                flips[pos] = fi
                rev[pos] = ri
                sx[pos] = sxi
                sy[pos] = syi
                ex[pos] = exi
                ey[pos] = eyi
                improved = True

        # 4. Or-opt-2: relocate 2-chain block [i, i+1]
        if n >= 4:
            for i in range(n - 1):
                rem_old = 0.0
                if i > 0:
                    dx0 = sx[i] - ex[i - 1]
                    dy0 = sy[i] - ey[i - 1]
                    rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)
                elif has_prev:
                    dx0 = sx[0] - prev_x
                    dy0 = sy[0] - prev_y
                    rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)
                if i + 2 < n:
                    dx0 = sx[i + 2] - ex[i + 1]
                    dy0 = sy[i + 2] - ey[i + 1]
                    rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)

                rem_new = 0.0
                if i > 0 and i + 2 < n:
                    dx0 = sx[i + 2] - ex[i - 1]
                    dy0 = sy[i + 2] - ey[i - 1]
                    rem_new = math.sqrt(dx0 * dx0 + dy0 * dy0)
                elif i == 0 and has_prev and i + 2 < n:
                    dx0 = sx[2] - prev_x
                    dy0 = sy[2] - prev_y
                    rem_new = math.sqrt(dx0 * dx0 + dy0 * dy0)
                rem_delta = rem_new - rem_old

                j_lo = i - max_window
                if j_lo < -1:
                    j_lo = -1
                j_hi = i + max_window
                if j_hi >= n:
                    j_hi = n - 1

                best_j = -2
                best_rev_blk = False
                best_delta = -eps
                can_rev_blk = rev[i] and rev[i + 1]

                for j in range(j_lo, j_hi + 1):
                    if j == i - 1 or j == i or j == i + 1:
                        continue
                    ins_old = 0.0
                    if j >= 0 and j < n - 1:
                        dx0 = sx[j + 1] - ex[j]
                        dy0 = sy[j + 1] - ey[j]
                        ins_old = math.sqrt(dx0 * dx0 + dy0 * dy0)
                    elif j == -1 and has_prev:
                        dx0 = sx[0] - prev_x
                        dy0 = sy[0] - prev_y
                        ins_old = math.sqrt(dx0 * dx0 + dy0 * dy0)

                    # Normal block [i, i+1]
                    ins_new = 0.0
                    if j >= 0:
                        dx0 = sx[i] - ex[j]
                        dy0 = sy[i] - ey[j]
                        ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    elif has_prev:
                        dx0 = sx[i] - prev_x
                        dy0 = sy[i] - prev_y
                        ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    if j < n - 1:
                        dx0 = sx[j + 1] - ex[i + 1]
                        dy0 = sy[j + 1] - ey[i + 1]
                        ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    delta = rem_delta + ins_new - ins_old
                    if delta < best_delta:
                        best_delta = delta
                        best_j = j
                        best_rev_blk = False

                    # Reversed & flipped block [flip(i+1), flip(i)]
                    if can_rev_blk:
                        ins_new_r = 0.0
                        if j >= 0:
                            dx0 = ex[i + 1] - ex[j]
                            dy0 = ey[i + 1] - ey[j]
                            ins_new_r += math.sqrt(dx0 * dx0 + dy0 * dy0)
                        elif has_prev:
                            dx0 = ex[i + 1] - prev_x
                            dy0 = ey[i + 1] - prev_y
                            ins_new_r += math.sqrt(dx0 * dx0 + dy0 * dy0)
                        if j < n - 1:
                            dx0 = sx[j + 1] - sx[i]
                            dy0 = sy[j + 1] - sy[i]
                            ins_new_r += math.sqrt(dx0 * dx0 + dy0 * dy0)
                        delta_r = rem_delta + ins_new_r - ins_old
                        if delta_r < best_delta:
                            best_delta = delta_r
                            best_j = j
                            best_rev_blk = True

                if best_j != -2:
                    if best_rev_blk:
                        o0 = order[i + 1]
                        o1 = order[i]
                        f0 = not flips[i + 1]
                        f1 = not flips[i]
                        r0 = rev[i + 1]
                        r1 = rev[i]
                        sx0 = ex[i + 1]
                        sy0 = ey[i + 1]
                        ex0 = sx[i + 1]
                        ey0 = sy[i + 1]
                        sx1 = ex[i]
                        sy1 = ey[i]
                        ex1 = sx[i]
                        ey1 = sy[i]
                    else:
                        o0 = order[i]
                        o1 = order[i + 1]
                        f0 = flips[i]
                        f1 = flips[i + 1]
                        r0 = rev[i]
                        r1 = rev[i + 1]
                        sx0 = sx[i]
                        sy0 = sy[i]
                        ex0 = ex[i]
                        ey0 = ey[i]
                        sx1 = sx[i + 1]
                        sy1 = sy[i + 1]
                        ex1 = ex[i + 1]
                        ey1 = ey[i + 1]

                    if best_j < i - 1:
                        pos = best_j + 1
                        for k in range(i + 1, pos + 1, -1):
                            order[k] = order[k - 2]
                            flips[k] = flips[k - 2]
                            rev[k] = rev[k - 2]
                            sx[k] = sx[k - 2]
                            sy[k] = sy[k - 2]
                            ex[k] = ex[k - 2]
                            ey[k] = ey[k - 2]
                    else:
                        pos = best_j - 1
                        for k in range(i, pos):
                            order[k] = order[k + 2]
                            flips[k] = flips[k + 2]
                            rev[k] = rev[k + 2]
                            sx[k] = sx[k + 2]
                            sy[k] = sy[k + 2]
                            ex[k] = ex[k + 2]
                            ey[k] = ey[k + 2]
                    order[pos] = o0
                    flips[pos] = f0
                    rev[pos] = r0
                    sx[pos] = sx0
                    sy[pos] = sy0
                    ex[pos] = ex0
                    ey[pos] = ey0
                    order[pos + 1] = o1
                    flips[pos + 1] = f1
                    rev[pos + 1] = r1
                    sx[pos + 1] = sx1
                    sy[pos + 1] = sy1
                    ex[pos + 1] = ex1
                    ey[pos + 1] = ey1
                    improved = True

        if not improved:
            break

    total = 0.0
    if has_prev:
        dx = sx[0] - prev_x
        dy = sy[0] - prev_y
        total += math.sqrt(dx * dx + dy * dy)
    for k in range(n - 1):
        dx = sx[k + 1] - ex[k]
        dy = sy[k + 1] - ey[k]
        total += math.sqrt(dx * dx + dy * dy)
    return total


# ---------------------------------------------------------------------------
# Closed-loop seam rotation
# ---------------------------------------------------------------------------


def _rotate_closed_loop_points(
    pts: np.ndarray,
    prev_xy: Optional[Tuple[float, float]],
    next_xy: Optional[Tuple[float, float]],
) -> np.ndarray:
    """
    Rotate a closed polyline (`dist(p[0], p[-1]) <= 0.1`) so its start/end vertex
    minimizes incoming + outgoing rapid distance to `prev_xy` and `next_xy`.
    Does not reverse winding direction (preserves climb/conventional milling).
    """
    n = pts.shape[0]
    if n < 4 or (prev_xy is None and next_xy is None):
        return pts
    ring = pts[:-1]  # (n - 1, 3)
    rx = ring[:, 0].astype(np.float64)
    ry = ring[:, 1].astype(np.float64)

    cost = np.zeros(ring.shape[0], dtype=np.float64)
    if prev_xy is not None:
        dx = rx - prev_xy[0]
        dy = ry - prev_xy[1]
        cost += np.sqrt(dx * dx + dy * dy)
    if next_xy is not None:
        dx = rx - next_xy[0]
        dy = ry - next_xy[1]
        cost += np.sqrt(dx * dx + dy * dy)

    best_k = int(np.argmin(cost))
    if best_k == 0:
        return pts
    return np.ascontiguousarray(
        np.vstack((ring[best_k:], ring[:best_k], ring[best_k : best_k + 1])),
        dtype=np.float32,
    )


def _optimize_seams_in_sequence(
    chains: List[OptimizableChain],
    prev_xy: Optional[Tuple[float, float]],
) -> List[OptimizableChain]:
    n = len(chains)
    if n == 0:
        return chains
    out = list(chains)
    for k in range(n):
        ch = out[k]
        if not ch.is_closed or ch.points.shape[0] < 4:
            continue
        p_xy = prev_xy if k == 0 else (float(out[k - 1].points[-1, 0]), float(out[k - 1].points[-1, 1]))
        n_xy = (float(out[k + 1].points[0, 0]), float(out[k + 1].points[0, 1])) if (k + 1 < n) else None
        new_pts = _rotate_closed_loop_points(ch.points, p_xy, n_xy)
        if new_pts is not ch.points:
            out[k] = replace(ch, points=new_pts)
    return out


# ---------------------------------------------------------------------------
# Disjoint-pocket grouping across consecutive Z-levels
# ---------------------------------------------------------------------------


def _regroup_disjoint_pockets(
    groups: List[OptimizableGroup],
    tool_diameter: float,
    stepover: float,
    cancel_event: Optional[threading.Event] = None,
) -> List[OptimizableGroup]:
    """
    Identify spatially disjoint pockets across consecutive Z-level groups
    (same `role`, `priority <= 1`, multiple distinct `pass_group`s) whose expanded
    2D bounding boxes do not overlap by at least `max(tool_diameter, stepover, 0.5) + 0.3` mm.
    Within each disjoint pocket, strict top-to-bottom `(pass_group, -priority)` precedence
    is preserved so finishing pocket A's Z-levels before hopping to pocket B is 100% collision-safe.
    """
    n_g = len(groups)
    if n_g < 2:
        return groups

    half_margin = 0.5 * (max(float(tool_diameter), float(stepover), 0.5) + 0.3)
    out: List[OptimizableGroup] = []
    idx = 0
    while idx < n_g:
        if cancel_event is not None and cancel_event.is_set():
            return groups

        g0 = groups[idx]
        # Priority >= 2 (e.g. full-coin analytical rim rings) act as strict Z-level barriers
        if g0.priority >= 2 or g0.role not in ("rough_layer", "pre_relief", "rest_detail", "finish"):
            out.append(g0)
            idx += 1
            continue

        # Extend contiguous run with same role and priority <= 1
        end = idx + 1
        while end < n_g and groups[end].role == g0.role and groups[end].priority < 2:
            end += 1

        run = groups[idx:end]
        distinct_pgs = {g.pass_group for g in run}
        if len(distinct_pgs) < 2:
            out.extend(run)
            idx = end
            continue

        # Collect all chains in this multi-Z-level run with expanded 2D bounding boxes
        items: List[Tuple[OptimizableChain, float, float, float, float]] = []
        for g in run:
            for ch in g.chains:
                pts = ch.points
                if pts.shape[0] == 0:
                    continue
                xmin = float(pts[:, 0].min()) - half_margin
                xmax = float(pts[:, 0].max()) + half_margin
                ymin = float(pts[:, 1].min()) - half_margin
                ymax = float(pts[:, 1].max()) + half_margin
                items.append((ch, xmin, ymin, xmax, ymax))

        m = len(items)
        if m < 2:
            out.extend(run)
            idx = end
            continue

        # Union-Find with X-axis sort-and-sweep for O(M log M) overlap detection
        parent = list(range(m))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        order_x = sorted(range(m), key=lambda k: items[k][1])
        for a_pos in range(m):
            u = order_x[a_pos]
            _, _, u_ymin, u_xmax, u_ymax = items[u]
            for b_pos in range(a_pos + 1, m):
                v = order_x[b_pos]
                _, v_xmin, v_ymin, _, v_ymax = items[v]
                if v_xmin > u_xmax:
                    break
                if v_ymin <= u_ymax and u_ymin <= v_ymax:
                    _union(u, v)

        comp_map: Dict[int, List[OptimizableChain]] = {}
        for k in range(m):
            r = _find(k)
            comp_map.setdefault(r, []).append(items[k][0])

        if len(comp_map) <= 1:
            # All chains belong to a single connected pocket -> keep original Z-level groups
            out.extend(run)
            idx = end
            continue

        # Order disjoint pockets by centroid TSP so we hop to nearest pocket
        pockets = list(comp_map.values())
        k_p = len(pockets)
        centroids = np.empty((k_p, 2), dtype=np.float32)
        for pi, p_chains in enumerate(pockets):
            xs = [float(c.points[:, 0].mean()) for c in p_chains]
            ys = [float(c.points[:, 1].mean()) for c in p_chains]
            centroids[pi, 0] = sum(xs) / len(xs)
            centroids[pi, 1] = sum(ys) / len(ys)

        if k_p >= 3:
            p_rev = np.ones(k_p, dtype=np.bool_)
            p_order, p_flips = _nn_from_start_numba(centroids, centroids, p_rev, 0, False)
            _deep_local_search_numba(
                centroids, centroids, p_rev, p_order, p_flips, False, 0.0, 0.0, 20, k_p
            )
            ordered_pockets = [pockets[int(p_order[i])] for i in range(k_p)]
        else:
            ordered_pockets = pockets

        # Emit each pocket's chains in strict (pass_group ASC, priority DESC) order
        for p_chains in ordered_pockets:
            buckets: Dict[Tuple[int, int], List[OptimizableChain]] = {}
            for ch in p_chains:
                buckets.setdefault((ch.pass_group, -ch.priority), []).append(ch)
            for (pg, neg_prio) in sorted(buckets.keys()):
                b_chains = buckets[(pg, neg_prio)]
                prio = -neg_prio
                z_min = min(float(c.points[:, 2].min()) for c in b_chains)
                z_max = max(float(c.points[:, 2].max()) for c in b_chains)
                out.append(
                    OptimizableGroup(
                        pass_group=pg,
                        priority=prio,
                        role=g0.role,
                        chains=b_chains,
                        z_min=z_min,
                        z_max=z_max,
                        allow_reorder=(len(b_chains) >= 2 and prio < 2),
                    )
                )

        idx = end

    return out


# ---------------------------------------------------------------------------
# Single-group deep TSP optimizer (Multi-start NN + 2-opt + Or-opt + Seams)
# ---------------------------------------------------------------------------


def _optimize_single_group(
    chains: List[OptimizableChain],
    prev_xy: Optional[Tuple[float, float]],
    cancel_event: Optional[threading.Event],
    deadline: float,
) -> List[OptimizableChain]:
    n = len(chains)
    if n == 0:
        return chains
    if n == 1:
        ch = chains[0]
        if ch.is_closed and prev_xy is not None:
            new_pts = _rotate_closed_loop_points(ch.points, prev_xy, None)
            if new_pts is not ch.points:
                return [replace(ch, points=new_pts)]
        return chains

    has_prev = prev_xy is not None
    px = float(prev_xy[0]) if prev_xy is not None else 0.0
    py = float(prev_xy[1]) if prev_xy is not None else 0.0

    def _run_tsp_pass(cur_chains: List[OptimizableChain]) -> List[OptimizableChain]:
        starts = np.empty((n, 2), dtype=np.float32)
        ends = np.empty((n, 2), dtype=np.float32)
        reversible = np.empty(n, dtype=np.bool_)
        for i, c in enumerate(cur_chains):
            starts[i, 0] = c.points[0, 0]
            starts[i, 1] = c.points[0, 1]
            ends[i, 0] = c.points[-1, 0]
            ends[i, 1] = c.points[-1, 1]
            reversible[i] = c.reversible

        # Baseline: current order as-is
        best_order = np.arange(n, dtype=np.int32)
        best_flips = np.zeros(n, dtype=np.bool_)
        best_cost = _tour_cost_numba(starts, ends, best_order, best_flips, has_prev, px, py)

        max_iters = 30 if n <= 300 else (12 if n <= 1000 else 6)
        max_window = n if n <= 300 else 200

        # Polish current order first
        cur_order = best_order.copy()
        cur_flips = best_flips.copy()
        cur_cost = _deep_local_search_numba(
            starts, ends, reversible, cur_order, cur_flips, has_prev, px, py, max_iters, max_window
        )
        if cur_cost < best_cost - 1e-6:
            best_cost = cur_cost
            best_order = cur_order
            best_flips = cur_flips

        # Build candidate start indices for multi-start NN
        cand_starts: List[Tuple[int, bool]] = []
        if has_prev:
            d0 = (starts[:, 0] - px) ** 2 + (starts[:, 1] - py) ** 2
            d1 = (ends[:, 0] - px) ** 2 + (ends[:, 1] - py) ** 2
            best_s0 = int(np.argmin(d0))
            cand_starts.append((best_s0, False))
            if reversible[int(np.argmin(d1))]:
                cand_starts.append((int(np.argmin(d1)), True))

        max_starts = min(n, 16 if n <= 200 else (8 if n <= 600 else 4))
        step = max(1, n // max(1, max_starts))
        for s_idx in range(0, n, step):
            if len(cand_starts) >= max_starts + 2:
                break
            cand_starts.append((s_idx, False))

        seen_starts = set()
        for s_idx, s_flip in cand_starts:
            if (s_idx, s_flip) in seen_starts:
                continue
            seen_starts.add((s_idx, s_flip))
            if cancel_event is not None and cancel_event.is_set():
                break
            if time.perf_counter() >= deadline:
                break

            o, f = _nn_from_start_numba(starts, ends, reversible, s_idx, s_flip)
            c_val = _deep_local_search_numba(
                starts, ends, reversible, o, f, has_prev, px, py, max_iters, max_window
            )
            if c_val < best_cost - 1e-6:
                best_cost = c_val
                best_order = o
                best_flips = f

        result_chains: List[OptimizableChain] = []
        for k in range(n):
            ch = cur_chains[int(best_order[k])]
            if best_flips[k] and ch.reversible:
                ch = replace(ch, points=np.ascontiguousarray(ch.points[::-1], dtype=np.float32))
            result_chains.append(ch)
        return result_chains

    # Pass 1: TSP order + seam rotation
    opt_chains = _run_tsp_pass(chains)
    has_closed = any(c.is_closed for c in opt_chains)
    if has_closed:
        opt_chains = _optimize_seams_in_sequence(opt_chains, prev_xy)
        # Pass 2: quick re-polish with rotated seams if budget permits
        if (cancel_event is None or not cancel_event.is_set()) and time.perf_counter() < deadline:
            opt_chains = _run_tsp_pass(opt_chains)
            opt_chains = _optimize_seams_in_sequence(opt_chains, prev_xy)

    return opt_chains


# ---------------------------------------------------------------------------
# Public background optimizer entry point
# ---------------------------------------------------------------------------


def _link_anisotropic_chains_into_moves_soa(
    chains: List[CutChain],
    safe_z: float,
    skim_z: float,
    feed_xy: float,
    feed_z: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Lightweight skim-retract relinker for anisotropic micro-groove chains.
    Preserves `skim_z`, `safe_z`, `feed_xy`, `feed_z`, and `move_feed` 1:1 with
    `_generate_anisotropic_engrave`.
    """
    from coincam.toolpath import (
        CHAIN_ROLE_FINISH,
        MOVE_KIND_CUT,
        MOVE_KIND_PLUNGE,
        MOVE_KIND_RAPID,
        MOVE_KIND_SKIM,
    )

    valid_pts = [
        np.asarray(ch.points, dtype=np.float32)
        for ch in chains
        if ch.points is not None and ch.points.ndim == 2 and ch.points.shape[0] >= 2 and ch.points.shape[1] >= 3
    ]
    if not valid_pts:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
        )

    total_moves = sum(p.shape[0] + 2 for p in valid_pts) + 1
    move_xyz = np.empty((total_moves, 3), dtype=np.float32)
    move_kind = np.empty((total_moves,), dtype=np.uint8)
    move_role = np.full((total_moves,), CHAIN_ROLE_FINISH, dtype=np.uint8)
    move_feed = np.empty((total_moves,), dtype=np.float32)

    safe_z_f = np.float32(safe_z)
    skim_z_f = np.float32(skim_z)
    feed_xy_f = np.float32(feed_xy)
    feed_z_f = np.float32(feed_z)
    skim_feed_f = np.float32(1000.0)
    zero_f = np.float32(0.0)

    cursor = 0
    for c_idx, pts in enumerate(valid_pts):
        n_pts = pts.shape[0]
        x0 = pts[0, 0]
        y0 = pts[0, 1]
        z0 = pts[0, 2]

        # Rapid to groove start at safe_z (first groove) or skim_z (subsequent grooves)
        move_xyz[cursor, 0] = x0
        move_xyz[cursor, 1] = y0
        move_xyz[cursor, 2] = safe_z_f if c_idx == 0 else skim_z_f
        move_kind[cursor] = MOVE_KIND_RAPID
        move_feed[cursor] = zero_f
        cursor += 1

        # Plunge to groove start
        move_xyz[cursor, 0] = x0
        move_xyz[cursor, 1] = y0
        move_xyz[cursor, 2] = z0
        move_kind[cursor] = MOVE_KIND_PLUNGE
        move_feed[cursor] = feed_z_f
        cursor += 1

        # Cut along groove polyline
        n_cut = n_pts - 1
        move_xyz[cursor : cursor + n_cut, :3] = pts[1:, :3]
        move_kind[cursor : cursor + n_cut] = MOVE_KIND_CUT
        move_feed[cursor : cursor + n_cut] = feed_xy_f
        cursor += n_cut

        # Skim retract after groove
        move_xyz[cursor, 0] = pts[-1, 0]
        move_xyz[cursor, 1] = pts[-1, 1]
        move_xyz[cursor, 2] = skim_z_f
        move_kind[cursor] = MOVE_KIND_SKIM
        move_feed[cursor] = skim_feed_f
        cursor += 1

    # Final rapid retract to safe_z
    move_xyz[cursor, 0] = move_xyz[cursor - 1, 0]
    move_xyz[cursor, 1] = move_xyz[cursor - 1, 1]
    move_xyz[cursor, 2] = safe_z_f
    move_kind[cursor] = MOVE_KIND_RAPID
    move_feed[cursor] = zero_f
    cursor += 1

    return move_xyz[:cursor], move_kind[:cursor], move_role[:cursor], move_feed[:cursor]


def optimize_operation_result_deep(
    result: OperationResult,
    cancel_event: Optional[threading.Event] = None,
    time_budget_s: float = 2.5,
) -> Optional[Dict[str, Any]]:
    """
    Deep background TSP path optimizer for an `OperationResult` with `result.opt_plan`.

    Performs within safe Z-level dependencies:
      - Disjoint-pocket grouping across consecutive Z-levels
      - Multi-start NN + 2-opt + Or-opt (1- and 2-chain relocations + reversible flips)
      - Closed-loop seam rotation (`dist(p[0], p[-1]) <= 0.1`)

    Re-links using the exact same gouge-free linker as `coincam/toolpath.py` and recomputes
    stats. Returns `{"result": new_result, "saved_rapid_mm": float, "saved_time_sec": float}`
    if `saved_rapid_mm > 0.5`, else `None`.
    """
    plan: Optional[OptimizablePlan] = getattr(result, "opt_plan", None)
    if plan is None or not plan.groups:
        return None
    if cancel_event is not None and cancel_event.is_set():
        return None

    from coincam.toolpath import (
        CutChain,
        OperationResult,
        _compute_move_stats_numba,
        _link_chains_into_moves_soa,
    )

    t0 = time.perf_counter()
    deadline = t0 + max(0.05, float(time_budget_s))

    # 1. Disjoint-pocket grouping across consecutive Z-levels (skip for flat/draped anisotropic mode)
    is_anisotropic = str(getattr(plan, "mode", "relief")) == "anisotropic"
    if is_anisotropic:
        work_groups = list(plan.groups)
    else:
        stepover = float(getattr(plan.op, "stepover", 0.2)) if plan.op is not None else 0.2
        work_groups = _regroup_disjoint_pockets(
            plan.groups,
            tool_diameter=plan.tool_diameter,
            stepover=stepover,
            cancel_event=cancel_event,
        )
    if cancel_event is not None and cancel_event.is_set():
        return None

    # 2. Optimize each group sequentially, chaining exit point -> next group's entry bias
    optimized_chains: List[CutChain] = []
    prev_xy: Optional[Tuple[float, float]] = None

    # Distribute remaining budget proportionally across reorderable groups
    reorderable_indices = [i for i, g in enumerate(work_groups) if g.allow_reorder and len(g.chains) >= 2]
    total_weight = sum(max(1, len(work_groups[i].chains)) for i in reorderable_indices) or 1

    for gi, grp in enumerate(work_groups):
        if cancel_event is not None and cancel_event.is_set():
            return None

        if grp.allow_reorder and len(grp.chains) >= 2:
            rem_time = max(0.0, deadline - time.perf_counter())
            share = rem_time * (max(1, len(grp.chains)) / total_weight)
            grp_deadline = min(deadline, time.perf_counter() + max(0.05, share * 1.5))
            opt_grp_chains = _optimize_single_group(
                grp.chains,
                prev_xy=prev_xy,
                cancel_event=cancel_event,
                deadline=grp_deadline,
            )
            total_weight = max(1, total_weight - max(1, len(grp.chains)))
        else:
            opt_grp_chains = _optimize_seams_in_sequence(grp.chains, prev_xy)

        for oc in opt_grp_chains:
            optimized_chains.append(
                CutChain(
                    role=oc.role,  # type: ignore[arg-type]
                    points=oc.points,
                    reversible=oc.reversible,
                    decimate=oc.decimate,
                    priority=oc.priority,
                    pass_group=oc.pass_group,
                    exempt_stock_prune=oc.exempt_stock_prune,
                )
            )
            if oc.points.shape[0] > 0:
                prev_xy = (float(oc.points[-1, 0]), float(oc.points[-1, 1]))

    if cancel_event is not None and cancel_event.is_set():
        return None
    if not optimized_chains:
        return None

    # 3. Re-link with the appropriate linker for this operation mode
    move_feed: Optional[np.ndarray] = None
    if is_anisotropic:
        move_xyz, move_kind, move_role, move_feed = _link_anisotropic_chains_into_moves_soa(
            chains=optimized_chains,
            safe_z=float(plan.safe_z),
            skim_z=float(plan.skim_z),
            feed_xy=float(plan.feed_xy),
            feed_z=float(plan.feed_z),
        )
    else:
        move_xyz, move_kind, move_role, move_feed = _link_chains_into_moves_soa(
            chains=optimized_chains,
            contact_z_before_op=plan.contact_z_before_op,
            z_cl=plan.z_cl,
            grid=plan.grid,
            blank=plan.blank,
            op=plan.op,
            z_cl_interior=plan.z_cl_interior,
            rim_spec=plan.rim_spec,
        )

    if cancel_event is not None and cancel_event.is_set():
        return None

    # 4. Recompute exact stats
    if move_xyz.shape[0] >= 2:
        cut_dist, pre_cut_dist, main_cut_dist, plunge_dist, rapid_dist = _compute_move_stats_numba(
            move_xyz, move_kind, move_role
        )
    else:
        cut_dist = pre_cut_dist = main_cut_dist = plunge_dist = rapid_dist = 0.0

    est_minutes = (
        (cut_dist / max(plan.feed_xy, 1.0))
        + (plunge_dist / max(plan.feed_z, 1.0))
        + (rapid_dist / max(plan.rapid_feed, 1.0))
    )
    est_sec = est_minutes * 60.0 * 1.15

    old_rapid = float(result.stats.rapid_distance_mm)
    old_time = float(result.stats.estimated_time_sec)
    saved_rapid_mm = old_rapid - float(rapid_dist)
    saved_time_sec = old_time - float(est_sec)

    if saved_rapid_mm <= 0.5:
        return None

    if plan.naive_cut_length_estimate > 1.0 and cut_dist < plan.naive_cut_length_estimate:
        saved_pct = 100.0 * (1.0 - cut_dist / plan.naive_cut_length_estimate)
    else:
        saved_pct = float(result.stats.air_cut_saved_pct)

    new_stats = replace(
        result.stats,
        cut_distance_mm=round(float(cut_dist), 1),
        rapid_distance_mm=round(float(rapid_dist), 1),
        plunge_distance_mm=round(float(plunge_dist), 1),
        estimated_time_sec=round(float(est_sec), 1),
        pre_relief_cut_mm=round(float(pre_cut_dist), 1),
        main_cut_mm=round(float(main_cut_dist), 1),
        air_cut_saved_pct=round(max(0.0, float(saved_pct)), 1),
    )

    new_result = OperationResult(
        op_id=result.op_id,
        moves=None,
        chains=optimized_chains,
        stats=new_stats,
        stock_after=result.stock_after,
        rest_thickness=result.rest_thickness,
        move_xyz=move_xyz,
        move_kind=move_kind,
        move_role=move_role,
        move_feed=move_feed,
        opt_plan=None,
    )

    return {
        "result": new_result,
        "saved_rapid_mm": round(float(saved_rapid_mm), 2),
        "saved_time_sec": round(max(0.0, float(saved_time_sec)), 2),
    }

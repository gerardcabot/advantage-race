from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_BREAKPOINT_SAMPLES = 3
VALLEY_BLOCK_CELLS = 2_000_000


@dataclass(frozen=True)
class Breakpoint:
    frame: float
    level: float
    slope: float
    residual_sd: float
    n: int


@dataclass(frozen=True)
class Valley:
    arrival: float
    departure: float
    level: float
    approach_slope: float
    departure_slope: float
    residual_sd: float
    n: int


def _prefix(values: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(values)])


def _clean(frames: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(frames, dtype=float)
    y = np.asarray(values, dtype=float)
    keep = np.isfinite(t) & np.isfinite(y)
    order = np.argsort(t[keep], kind="stable")
    return t[keep][order], y[keep][order]


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)


def onset_breakpoint(frames: np.ndarray, values: np.ndarray) -> Breakpoint | None:
    t, y = _clean(frames, values)
    n = len(t)
    if n < MIN_BREAKPOINT_SAMPLES:
        return None
    t1, t2, y1, ty = _prefix(t), _prefix(t * t), _prefix(y), _prefix(t * y)
    candidate = np.arange(n - 1)
    tb = t[candidate]
    after = n - candidate - 1
    sum_t = t1[n] - t1[candidate + 1]
    sum_tt = t2[n] - t2[candidate + 1]
    sum_y_after = y1[n] - y1[candidate + 1]
    sum_ty = ty[n] - ty[candidate + 1]
    sb = sum_t - after * tb
    sbb = sum_tt - 2.0 * tb * sum_t + after * tb * tb
    sby = sum_ty - tb * sum_y_after
    total_y = y1[n]
    denominator = n * sbb - sb * sb
    valid = denominator > 0
    level = np.divide(total_y * sbb - sb * sby, denominator, out=np.full(len(tb), np.nan), where=valid)
    slope = np.divide(n * sby - sb * total_y, denominator, out=np.full(len(tb), np.nan), where=valid)
    sse = float(np.sum(y * y)) - (level * total_y + slope * sby)
    sse = np.where(valid & (slope > 0), sse, np.inf)
    best = int(np.argmin(sse))
    if not np.isfinite(sse[best]):
        return None
    return Breakpoint(float(tb[best]), float(level[best]), float(slope[best]), float(np.sqrt(max(sse[best], 0.0) / n)), n)


def _valley_block(
    rows: np.ndarray, t: np.ndarray, y: np.ndarray, sums: tuple[np.ndarray, ...], require_arrival: bool
) -> tuple[np.ndarray, ...]:
    t1, t2, y1, ty = sums
    n = len(t)
    i = rows[:, None]
    j = np.arange(n)[None, :]
    tb = t[i]
    te = t[j]
    before = i.astype(float)
    sa = before * tb - t1[i]
    saa = before * tb * tb - 2.0 * tb * t1[i] + t2[i]
    say = tb * y1[i] - ty[i]
    after = (n - j - 1).astype(float)
    tail_t = t1[n] - t1[j + 1]
    tail_y = y1[n] - y1[j + 1]
    sb = tail_t - after * te
    sbb = (t2[n] - t2[j + 1]) - 2.0 * te * tail_t + after * te * te
    sby = (ty[n] - ty[j + 1]) - te * tail_y
    total_y = y1[n]
    effective = n - _ratio(sa * sa, saa) - _ratio(sb * sb, sbb)
    rhs = total_y - _ratio(sa * say, saa) - _ratio(sb * sby, sbb)
    arrival_defined = saa > 0 if require_arrival else (saa > 0) | (i == 0)
    valid = (effective > 0) & (i <= j) & arrival_defined
    level = np.divide(rhs, effective, out=np.full(effective.shape, np.nan), where=valid)
    approach = _ratio(say - sa * level, saa)
    departure = _ratio(sby - sb * level, sbb)
    sse = float(np.sum(y * y)) - (level * total_y + approach * say + departure * sby)
    shape_ok = (approach > 0) & (departure >= 0) if require_arrival else (approach >= 0) & (departure > 0) & (sbb > 0)
    sse = np.where(valid & shape_ok, sse, np.inf)
    return sse, level, approach, departure


def valley_breakpoints(frames: np.ndarray, values: np.ndarray, require_arrival: bool = True) -> Valley | None:
    t, y = _clean(frames, values)
    n = len(t)
    if n < MIN_BREAKPOINT_SAMPLES:
        return None
    sums = (_prefix(t), _prefix(t * t), _prefix(y), _prefix(t * y))
    block = max(1, VALLEY_BLOCK_CELLS // n)
    best: tuple[float, float, float, float, float, float] | None = None
    for first in range(0, n, block):
        rows = np.arange(first, min(n, first + block))
        sse, level, approach, departure = _valley_block(rows, t, y, sums, require_arrival)
        flat = int(np.argmin(sse))
        if not np.isfinite(sse.flat[flat]):
            continue
        bi, bj = np.unravel_index(flat, sse.shape)
        if best is None or sse[bi, bj] < best[0]:
            best = (
                float(sse[bi, bj]),
                float(t[rows[bi]]),
                float(t[bj]),
                float(level[bi, bj]),
                float(approach[bi, bj]),
                float(departure[bi, bj]),
            )
    if best is None:
        return None
    sse_best, arrival, departure_frame, level_best, approach_best, departure_best = best
    return Valley(
        arrival=arrival,
        departure=departure_frame,
        level=level_best,
        approach_slope=approach_best,
        departure_slope=departure_best,
        residual_sd=float(np.sqrt(max(sse_best, 0.0) / n)),
        n=n,
    )

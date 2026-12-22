"""Check rates, U and RI for single-injection 1:1 kinetics."""

from decimal import Context, ROUND_HALF_UP
from functools import lru_cache
from itertools import combinations, product
from typing import NamedTuple
import math

import numpy as np
from numba import njit

from .controller import Clock, PreparedFit, _grids, _pair_into, phase_pair


def qc1_rates(p):
    """Return the worst per-column and joint 8K rate categories."""
    values = np.asarray(p, dtype=float)

    def severity(col, outer, inner):
        x = values[:, col]
        if not np.all((outer[0] < x) & (x < outer[1])):
            return 2
        return int(not np.all((inner[0] < x) & (x < inner[1])))

    a = severity(0, (316, 1e9), (3160, 3.16e6))
    d = severity(1, (1e-6, 0.79), (3.16e-6, 0.158))
    palette = ("green", "orange", "red")
    return {"ka_qc": palette[a], "kd_qc": palette[d], "qc1": palette[max(a, d)]}


def _ri_window(t, y):
    x = np.asarray(t, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or len(y) != len(x):
        return None
    start = int(np.argmin(np.abs(x - np.float32(110))))
    stop = int(np.argmin(np.abs(x - np.float32(115)))) + 1
    values = np.asarray(y[start:stop], dtype=float)
    usable = values[values < np.finfo(float).max]
    if not len(usable):
        return None, None
    # Keep the original sample order at the decision boundary.
    mean = float(np.cumsum(usable, dtype=float)[-1]) / len(usable)
    return mean, 1 + 0.1 * mean


def qc3_ri(curves, p, mode, contact_s=120, *, windows=None):
    """Use the samples nearest 110 s and 115 s inclusive, with earlier ties."""
    data = []
    if mode == "C":
        return {"qc3": "grey", "ri_details": data, "ri_diagnostic": "RI held constant"}
    ri = np.asarray(p, dtype=float)[:, 4]
    if mode == "G" and np.any(ri != ri[0]):
        return {
            "qc3": "unknown",
            "ri_details": data,
            "ri_diagnostic": "unequal shared RI",
        }
    if contact_s != 120:
        return {"qc3": "unknown", "ri_details": data, "ri_diagnostic": "expected 120 s"}
    for index, ((t, y, _), value) in enumerate(zip(curves, ri, strict=True), 1):
        window = _ri_window(t, y) if windows is None else windows[index - 1]
        if window is None:
            return {
                "qc3": "unknown",
                "ri_details": data,
                "ri_diagnostic": f"RI window outside usable trace {index}",
            }
        mean, limit = window
        margin = abs(float(value)) - limit if limit is not None else None
        data.append(
            {
                "index": index,
                "mean_RU": mean,
                "RI_RU": float(value),
                "threshold_RU": limit,
                "margin_RU": margin,
                "high": margin is not None and margin > 0,
            }
        )
    return {
        "qc3": "orange" if any(item["high"] for item in data) else "green",
        "ri_details": data,
    }


def u_colour(raw_fraction):
    """QC2 uses the unrounded fraction. For example, 0.15 means 15%."""
    if raw_fraction is None or not math.isfinite(raw_fraction) or raw_fraction < 0:
        return "unknown"
    if raw_fraction < 0.15:
        return "green"
    return "orange" if raw_fraction < 0.25 else "red"


def _directions():
    names = ("ka", "kd", "Rmax")
    for size in (1, 2):
        for slots in combinations(range(len(names)), size):
            yield "".join(names[j] for j in slots), tuple(
                tuple(zip(slots, signs)) for signs in product([-1, 1], repeat=size)
            )


_DIRECTIONS = tuple(_directions())


def u_grid(score, p, fast=None):
    """Measure sensitivity by perturbing ka, kd and Rmax against the baseline RSS."""
    p = np.asarray(p, dtype=float)
    reference = score(p)
    if reference is None or not math.isfinite(reference) or reference <= 0:
        raise ArithmeticError("U requires positive, finite residual energy")
    cutoff = 0.15 if fast is True else 0.25 if fast == "tier" else math.inf
    count = 0
    fraction = 0.005
    winner = _DIRECTIONS[0][0]
    for name, signs in _DIRECTIONS:
        survivors = signs
        while fraction < 0.9:
            accepted = []
            for direction in survivors:
                candidate = p.copy()
                for col, sign in direction:
                    candidate[:, col] *= 1 + sign * fraction
                current = score(candidate)
                if current is None or not math.isfinite(current):
                    raise ArithmeticError("nonfinite U trial")
                count += 1
                if current / reference <= 1.005:
                    accepted.append(direction)
            if not accepted:
                break
            survivors = accepted
            winner = name
            fraction *= 1.3
            if fraction >= cutoff:
                return {
                    "U": None,
                    "qc2": "red" if fraction >= 0.25 else "unknown",
                    "U_evaluations": count,
                    "U_lower_bound": int(fraction * 100 + 0.5),
                    "U_diagnostic": "early exit, no point estimate",
                }
        if fraction >= 0.9:
            break
    return {
        "U": int(fraction * 100 + 0.5),
        "U_raw": fraction,
        "U_group": winner,
        "U_evaluations": count,
        "qc2": u_colour(fraction),
    }


# Round to 15 significant digits, then four.
_INPUT = Context(prec=15, rounding=ROUND_HALF_UP)
_DISPLAY = Context(prec=4, rounding=ROUND_HALF_UP)


@lru_cache(maxsize=2048)
def _rounded(value):
    number = _INPUT.create_decimal_from_float(float(value))
    return float(_DISPLAY.create_decimal(number))


@njit(cache=True, nogil=True)
def _accumulate(t, y, on, off, a, b, first, second, ri, drift, omit, total):
    for i in range(len(t)):
        value = t[i] * drift
        if i >= b:
            value += off[i - b + second]
        elif i >= a:
            value += on[i - a + first] + ri
        residual = value - y[i]
        if omit[i] and math.isfinite(residual):
            continue
        total += residual * residual
    return total


def _exceptional_energy(clock, row, omit, total):
    # Preserve NumPy's overflow diagnostics and their order.
    predicted = clock.output(row)
    if not np.isfinite(predicted).all():
        raise ArithmeticError("nonfinite U response")
    residual = predicted - clock.y
    residual[omit] = 0.0
    return float(np.cumsum(np.r_[total, np.square(residual)])[-1])


def _clocks(curves, removed, budget):
    traces = []
    for t, y, c in curves:
        pre, end = np.searchsorted(t, [0, 120], side="right")
        if min(pre, end - pre, len(t) - end) < 2:
            raise ValueError("each U phase requires two or more samples")
        clock = Clock(t, y, _rounded(c), False, budget, chart=True)
        if removed:
            tick = np.rint(10 * t)
            omit = ((-7 <= tick) & (tick < 18)) | ((1193 <= tick) & (tick < 1218))
        else:
            omit = np.zeros(len(y), dtype=np.bool_)
        traces.append((clock, omit))

    return traces


@njit(cache=True, nogil=True)
def _score(rows, time, phases, concentrations, bounds, limits, meta, signals, mask, scratch):
    total = 0.0
    for i in range(len(rows)):
        row = rows[i]
        a, b, first, second, budget = meta[i]
        start, end = bounds[i], bounds[i + 1]
        l, m, r = limits[2*i], limits[2*i+1], limits[2*i+2]
        out = scratch[:r-l]
        if not _pair_into(row, concentrations[i], phases[l:m], phases[m:r], budget, out, np.int64(-1), np.int64(-1)):
            return np.nan
        total = _accumulate(time[start:end], signals[start:end], out[:m-l, 0], out[m-l:, 0],
                            a, b, first, second, row[4], row[5], mask[start:end], total)
        if not math.isfinite(total):
            return total
    return total


class _PreparedQC(NamedTuple):
    samples: tuple
    removed: bool
    budget: int
    windows: tuple
    traces: tuple
    common: tuple | None
    fit_grid: PreparedFit | None = None

    def matches(self, curves, removed, budget):
        return (
            self.removed == removed and self.budget == budget
            and len(curves) == len(self.samples)
            and all(t is t0 and y is y0 and c == c0
                    for (t, y, c), (t0, y0, c0) in zip(curves, self.samples))
        )


def prepare_qc(curves, *, removed=False, budget=32768):
    """Share clocks and RI windows while the channel's input arrays stay unchanged."""
    samples = tuple((np.asarray(t, float), np.asarray(y, float), float(c)) for t, y, c in curves)
    if not samples:
        return None
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            traces = tuple(_clocks(samples, removed, budget))
            windows = tuple(_ri_window(t, y) for t, y, _ in samples)
    except (ValueError, ArithmeticError):
        return None
    common = None
    grids = _grids([c for c, _ in traces])
    if grids is not None:
        signals = np.concatenate([c.y for c, _ in traces])
        mask = np.concatenate([omit for _, omit in traces])
        capacity = max(len(c.t1) + len(c.t2) for c, _ in traces)
        common = (grids, signals, mask, capacity)
    return _PreparedQC(samples, removed, budget, windows, traces, common,
                       PreparedFit(samples, removed, budget))


def _energy(curves, p, removed, budget, prepared=None):
    """Integrate full clocks; exclusion affects only residuals in this score."""
    rows = np.array([[_rounded(v) for v in line] for line in p])
    traces = prepared.traces if prepared else _clocks(curves, removed, budget)
    common = prepared.common if prepared else None
    if common is not None:
        grids, signals, mask, capacity = common
        args = (*grids, signals, mask, np.empty((capacity, 1)))

    def energy(trial):
        total = 0.0
        for row, x in zip(rows, trial, strict=True):
            # Only ka, kd and Rmax change between perturbations.
            row[0] = _rounded(x[0])
            row[1] = _rounded(x[1])
            row[2] = _rounded(x[2])
        if common is not None:
            score = _score(rows, *args)
            if math.isfinite(score):
                return score
        # Replay exceptional trials to retain the original diagnostics.
        for row, (clock, omit) in zip(rows, traces, strict=True):
            on, off = phase_pair(row, clock.c, clock.t1, clock.t2, 30.0 ** (1.0 / 3.0), budget)
            updated = _accumulate(clock.t, clock.y, on, off, clock.a, clock.b,
                                  clock._on, clock._off, row[4], row[5], omit, total)
            total = updated if math.isfinite(updated) else _exceptional_energy(clock, row, omit, total)
        return total

    return energy


def _fractions():
    f = .005
    while f < .9:
        yield f
        f *= 1.3
    yield f


_FRACTIONS = tuple(_fractions())
_FACTORS = (1.,) + tuple(1 + s*f for f in _FRACTIONS[:-1] for s in (-1, 1))
_SIGNS = np.zeros((len(_DIRECTIONS), 4, 3), dtype=np.int8)
for _j, (_, _dirs) in enumerate(_DIRECTIONS):
    for _k, _changes in enumerate(_dirs):
        for _col, _sign in _changes:
            _SIGNS[_j, _k, _col] = 1 if _sign < 0 else 2


# Integer powers here are exactly representable in a double.
_POW10 = np.array([10.0 ** i for i in range(23)])
_SCALES = np.asarray(_FACTORS)


@njit(cache=True, nogil=True)
def _scaled(p, factors, powers):
    table = np.empty((len(p), 3, len(factors)))
    fallback = False
    for i in range(len(p)):
        for j in range(3):
            for k in range(len(factors)):
                value = p[i, j] * factors[k]
                x = abs(value)
                if 1e-18 <= x < 1e22:
                    shift = 3 - int(math.floor(math.log10(x)))
                    scale = powers[abs(shift)]
                    y = x * scale if shift >= 0 else x / scale
                    # The 15-digit conversion can shift y by less than 1e-10.
                    if 1000 <= y < 10000 and abs(y - math.floor(y) - .5) > 1e-7:
                        n = math.floor(y + .5)
                        z = n / scale if shift >= 0 else n * scale
                        table[i, j, k] = math.copysign(z, value)
                        continue
                table[i, j, k] = np.nan
                fallback = True
    return table, fallback


def _lookup(p):
    table, fallback = _scaled(p, _SCALES, _POW10)
    if fallback:
        for i, j, k in np.argwhere(np.isnan(table)):
            table[i, j, k] = _rounded(float(p[i, j]) * _FACTORS[k])
    return table


@njit(cache=True, nogil=True)
def _grid(rows, lookup, signs, grids, signals, mask, scratch):
    ref = _score(rows, *grids, signals, mask, scratch)
    if ref <= 0. or not math.isfinite(ref):
        return -1, 0, 0
    level = count = best = 0
    for j in range(len(signs)):
        survivors = 3 if j < 3 else 15
        while survivors:
            passed = 0
            for k in range(4):
                if survivors & (1 << k):
                    for curve in range(len(rows)):
                        for col in range(3):
                            v = signs[j,k,col]
                            rows[curve,col] = lookup[curve,col,2*level+v if v else 0]
                    s = _score(rows, *grids, signals, mask, scratch)
                    if not math.isfinite(s):
                        return -1, 0, 0
                    count += 1
                    if s / ref <= 1.005:
                        passed |= 1 << k
            if passed:
                best = j
                level += 1
                if 2 * level + 1 >= lookup.shape[2]:
                    return level, best, count
            survivors = passed
    return level, best, count


def _prepared_grid(p, common):
    grids, signals, mask, capacity = common
    rows = np.array([[_rounded(v) for v in line] for line in p])
    lookup = _lookup(p)
    if not np.isfinite(lookup).all():
        return
    level, j, count = _grid(rows, lookup, _SIGNS, grids, signals, mask, np.empty((capacity, 1)))
    if level >= 0:
        fraction = _FRACTIONS[level]
        return dict(U=int(fraction * 100 + .5), U_raw=fraction, U_group=_DIRECTIONS[j][0],
                    U_evaluations=count, qc2=u_colour(fraction))


def _guidance(result, windows):
    level = low = high = advice = None
    if windows["qc3"] != "unknown":
        means = [r["mean_RU"] for r in windows["ri_details"] if r["mean_RU"] is not None]
        if windows["ri_details"] and not means:
            level = 1.0
        if means:
            total = float(np.cumsum(means, dtype=float)[-1])
            level = total / len(means) + float(np.median(means))
        if level is not None:
            if level < 50:
                low = 1 + 0.03 * level
            elif level < 300:
                low = 2.5 + 0.025 * (level - 50)
            else:
                low = 8.75 + 0.02 * (level - 300)
            high = low + math.sqrt(abs(level))
    if result.get("U_raw", 0) > 0.15:
        reason = result.get("U_group")
        if reason == "kakd" and level is not None and level > 100:
            advice = "reduce_ligand"
        elif reason == "kd":
            advice = "extend_dissociation"
        elif reason == "kaRmax":
            advice = "increase_analyte_concentration"
    result.update(
        signal_RU=level, residual_low_RU=low, residual_high_RU=high, advice=advice
    )


def evaluate(
    curves,
    terminal,
    modes,
    *,
    removed=False,
    contact_s=120,
    flow=30.0,
    fast=False,
    budget=32768,
    prepared_qc=None,
):
    """Compute quality flags at fixed terminal parameters."""
    modes = "".join(modes).upper()
    if len(modes) != 6 or not set(modes).issubset("GLC"):
        raise ValueError("six G/L/C letters required")
    if type(budget) is not int or budget < 1 or not math.isfinite(flow) or flow <= 0:
        raise ValueError("invalid flow or step budget")
    windows = None
    if prepared_qc and prepared_qc.matches(curves, removed, budget):
        samples, windows = prepared_qc.samples, prepared_qc.windows
    else:
        prepared_qc = None
        samples = []
        for t, y, c in curves:
            t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
            if (
                t.ndim != 1
                or not len(t)
                or t.shape != y.shape
                or not math.isfinite(c)
                or not np.isfinite(t).all()
                or not np.isfinite(y).all()
                or np.any(np.diff(t) <= 0)
            ):
                raise ValueError("invalid trace or concentration")
            samples.append((t, y, float(c)))
    p = np.asarray(terminal, dtype=float)
    if not samples or p.shape != (len(samples), 6) or not np.isfinite(p).all():
        raise ValueError("expected a finite six-column matrix with one row per trace")
    result = {"U": None, "qc2": "unknown", "strict_green": False, "summary": "unknown"}
    result.update(qc1_rates(p))
    result.update(qc3_ri(samples, p, modes[4], contact_s, windows=windows))
    if contact_s != 120 or flow != 30:
        result["U_diagnostic"] = "outside the 120 s, 30 µL/min profile"
        return result
    if fast is True and (result["qc1"] != "green" or result["qc3"] != "green"):
        result["U_diagnostic"] = "strict green already excluded"
        return result
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            grid = None
            if fast is False and prepared_qc and prepared_qc.common is not None:
                try:
                    grid = _prepared_grid(p, prepared_qc.common)
                except ArithmeticError:
                    pass
            result.update(grid or u_grid(_energy(samples, p, removed, budget, prepared_qc), p, fast))
    except (ValueError, ArithmeticError) as exc:
        result.update(U_error=True, U_diagnostic=str(exc))
    colours = (result["qc1"], result["qc2"], result["qc3"])
    result["strict_green"] = all(x == "green" for x in colours)
    if "U_lower_bound" not in result or result["qc2"] != "unknown":
        result["summary"] = next(
            (x for x in ("red", "orange", "green") if x in colours), "unknown"
        )
    levels = result if modes[4] != "C" else qc3_ri(samples, p, "L", contact_s, windows=windows)
    _guidance(result, levels)
    return result

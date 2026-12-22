"""Single-injection 1:1 kinetics with mass transport and fit diagnostics."""

import math
import numpy as np

from .controller import Clock, replay
from .quality import evaluate

__version__ = "1.0"
PARAMETERS = ("ka", "kd", "Rmax", "tc", "RI", "Drift")
START = (1e5, 0.001, 0.0, 1e8, 0.0, 0.0)


def layout(modes, n):
    """Resolve global, local and fixed parameters into ordered free columns."""
    if isinstance(modes, str):
        name = modes.upper()
        if len(name) != 6 or not set(name) <= set("GLC"):
            raise ValueError("expected six G/L/C letters")
        return name, [
            (i, j)
            for i, m in enumerate(name)
            for j in ((None,) if m == "G" else range(n) if m == "L" else ())
        ]
    positions = list(map(tuple, modes))
    name = ["C"] * 6
    for i, j in positions:
        for k, bound in [(i, 6)] + ([] if j is None else [(j, n)]):
            if (
                isinstance(k, (bool, np.bool_))
                or not isinstance(k, (int, np.integer))
                or not 0 <= k < bound
            ):
                raise ValueError("invalid free column")
        name[i] = "G" if j is None else "L"
    check = layout("".join(name), n)
    if positions != check[1]:
        raise ValueError("ordered global or complete local parameter groups required")
    return check


def _table(parameters, n):
    a = np.array(parameters, float, copy=True)
    if a.shape == (6,):
        a = np.tile(a, (n, 1))
    if not 1 <= n <= 64 or a.shape != (n, 6) or not np.isfinite(a).all():
        raise ValueError("expected six finite parameters for each of 1 to 64 curves")
    return a


def automatic(curves, parameters=START, removed=False, ri_auto=False):
    """Apply per-trace Ymax, optionally Ymax/5, after the time mask."""
    curves = list(curves)
    p = _table(parameters, len(curves))
    p[:, 2] = [np.max(Clock(*curve, removed).y) for curve in curves]
    if ri_auto:
        p[:, 4] = p[:, 2] / 5.0
    return p


def response(curves, parameters, removed=False, *, budget=32768):
    """Evaluate with the fit clock. Each return value covers the selected times."""
    curves = list(curves)
    p = _table(parameters, len(curves))
    return [Clock(*curve, removed, budget).output(row) for curve, row in zip(curves, p)]


def _derived(result, rows, modes):
    def ratio(a, b):
        if a > 0 and b > 0:
            q = float(a) / float(b)
            if math.isfinite(q):
                return q
        return None

    ks = [ratio(r[1], r[0]) for r in rows]
    halves = [ratio(math.log(2.0), r[1]) for r in rows]
    result.update(KD_by_curve=ks, half_by_curve=halves)
    if modes[1] != "L" and np.all(rows[:, 1] == rows[0, 1]):
        if halves[0] is not None:
            result["half"] = halves[0]
        if modes[0] != "L" and np.all(rows[:, 0] == rows[0, 0]) and ks[0] is not None:
            result["KD"] = ks[0]


def fit(
    curves,
    parameters=None,
    modes="GGGGGC",
    removed=False,
    compute_u=True,
    *,
    budget=32768,
    limits=(180, 400),
    positive_rmax=False,
    prepared_qc=None,
):
    """Fit (time_s, RU, mol/L) traces using G/L/C for ka, kd, Rmax, tc, RI and Drift. Set positive_rmax to constrain capacity."""
    curves = [
        (np.asarray(t, float), np.asarray(y, float), float(c)) for t, y, c in curves
    ]
    n = len(curves)
    p = (
        automatic(curves, removed=removed, ri_auto=True)
        if parameters is None
        else _table(parameters, n)
    )
    if type(positive_rmax) is not bool:
        raise ValueError("positive_rmax must be boolean")
    if positive_rmax and np.any(p[:, 2] < 0):
        raise ValueError("positive_rmax requires nonnegative initial capacity")
    p[:, [0, 1, 3]] = np.maximum(p[:, [0, 1, 3]], 0.0)
    modes, ids = layout(modes, n)
    if len(ids) > 323:
        raise ValueError("too many free parameters")
    try:
        answer = replay(curves, p, ids, removed, budget=budget, limits=limits,
                        positive_rmax=positive_rmax, prepared=prepared_qc.fit_grid
                        if prepared_qc and prepared_qc.matches(curves, removed, budget) else None)
    except ArithmeticError as exc:
        from .controller import integration_failure
        return dict(state="breakdown", reason=str(exc), stages=[],
                    integration_failure=integration_failure(exc), positive_rmax=positive_rmax)
    if positive_rmax:
        answer["positive_rmax"] = True
    if answer["state"] not in ("fixed", "numeric"):
        return answer
    for (i, j), value in zip(ids, answer["x"]):
        p[slice(None) if j is None else j, i] = value
    se = answer["se"]
    ts = np.divide(answer["x"], se, out=np.full_like(se, np.nan), where=se > 0.0)
    answer.update(
        modes=modes,
        terminal=p,
        T_signed=ts,
        T=np.abs(ts),
        zero_capacity=modes[2] == "C" and not np.any(p[:, 2]),
    )
    # Exclude the final convergence check from the iteration count.
    answer["iterations"] = sum(
        stage["n"] + int(stage["code"] != 8) for stage in answer["stages"]
    )
    if not ids:
        answer.update(fixed_residual_ms=answer["chi"], chi=-1.0)
    _derived(answer, p, modes)
    if compute_u:
        answer.update(evaluate(curves, p, modes, removed=removed, budget=budget, prepared_qc=prepared_qc))
        if answer.get("U_raw") is not None:
            answer["nonunique_candidate"] = answer["U_raw"] >= 0.25
    return answer

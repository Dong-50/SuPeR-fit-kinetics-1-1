"""Rank completed 1:1 fits by quality and unrounded KD."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
from time import perf_counter
from queue import SimpleQueue

import numpy as np

from . import automatic, fit
from .controller import Clock
from .quality import prepare_qc
from .kd_starts import (allocate, complete_qc, coverage_starts,
                        drift_intervals, drift_plan, minima,
                        refine, rescue, simple_alternative)

DEFAULT = (1e5, 1e-3, "Ymax", 1e8, "Ymax/5", 0.0)
# Cover both free rates and each single fixed rate first.
_TAILS = tuple(
    dict.fromkeys(
        ["GGGC", "GCLC", "GGLC", "GCGC", "LGLC", "GCLG", "GGLG", "LGGC", "GLGC", "CCGC"]
        + ["".join(x) for x in product("GLC", "GLC", "GL", "CGL")]
    )
)
MODES = tuple(head + tail for tail in _TAILS for head in ("GG", "GC", "CG"))
_COLOURS = ("qc1", "qc2", "qc3")


def _clean(x):
    """Return plain JSON values, representing non-finite diagnostics by null."""
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, np.generic):
        return _clean(x.item())
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _observations(curves, removed):
    data, selected = [], []
    for t, y, c in curves:
        clock = Clock(t, y, c, removed)
        x = np.asarray(t, dtype=float)
        ticks = np.rint(x * 10)
        if (
            np.max(abs(10 * x - ticks)) > 0.001
            or not np.all(np.diff(ticks) == 1)
            or x[0] > -0.15
            or x[-1] < 120.25
            or clock.c <= 0
        ):
            raise ValueError(
                "need complete 10 Hz series with baseline, dissociation and positive concentrations"
            )
        data.append((x, np.asarray(y, dtype=float), clock.c))
        selected.append((clock.t, clock.y, clock.c))
    if not 2 <= len(data) <= 64 or len({c for _, _, c in data}) < 2:
        raise ValueError("provide 2 to 64 curves spanning at least two concentrations")
    return data, selected


def _profile(selected):
    """Estimate starting rates after removing RI and drift."""
    traces = []
    for t, y, c in selected:
        idx = np.unique(np.linspace(0, len(t) - 1, min(160, len(t)), dtype=int))
        time = t[idx]
        on = ((time > 0) & (time <= 120.05)).astype(float)
        basis = np.linalg.qr(np.column_stack([on, time]), mode="reduced")[0]
        r = y[idx] - basis @ (basis.T @ y[idx])
        traces.append((np.clip(time, 0, 120), np.maximum(time - 120, 0), c, basis, r))

    def project(log_a, log_d):
        a, d = (10.0 ** v.ravel() for v in np.meshgrid(log_a, log_d))
        xx = np.zeros_like(a)
        xy = np.zeros_like(a)
        for on, off, c, q, y in traces:
            rate = a * c + d
            response = (
                (-a * c / rate)[:, None]
                * np.expm1(-np.outer(rate, on))
                * np.exp(-np.outer(d, off))
            )
            # Reductions over thin matrices avoid launching multi-threaded BLAS.
            nuisance = np.einsum("ij,jk->ik", response, q)
            response -= np.einsum("ik,jk->ij", nuisance, q)
            xx += np.einsum("ij,ij->i", response, response)
            xy += np.einsum("ij,j->i", response, y)
        cap = xy / np.maximum(xx, 1.0e-40)
        score = np.where((cap > 0) & (cap < 1.0e7), xy * cap, -np.inf)
        i = int(np.argmax(score))
        if not np.isfinite(score[i]):
            return None
        return a[i], d[i], cap[i]

    coarse = project(np.linspace(3.51, 6.49, 18), np.linspace(-5.45, -0.82, 21))
    if coarse is None:
        peak = max(0.05, max(float(y.max()) for _, y, _ in selected))
        return 1.0e5, 1.0e-3, peak
    a, d, _ = coarse
    return (
        project(
            np.log10(a) + np.linspace(-0.16, 0.16, 9),
            np.log10(d) + np.linspace(-0.2, 0.2, 11),
        )
        or coarse
    )


def _matrix(initial, auto):
    p = auto.copy()
    for j, v in enumerate(initial):
        if not isinstance(v, str):
            p[:, j] = v
    return p


def _sig(x, digits=2):
    return float(format(float(x), f".{digits}g"))


def _starts(rows, profile, index):
    """One deterministic B batch, updated only between batches."""
    a, d, capacity = profile
    # Seed with and without transport.
    probes = [
        ("GGGCLC", (a, d, capacity, 1.0e10, 0.0, 0.0)),
        ("GGGGLC", (a, d, capacity, 1.0e8, 0.0, 0.0)),
        ("GGGGGC", (a, d, "Ymax", 1.0e8, 0.0, 0.0)),
    ]
    leaders = sorted(
        (
            r
            for r in rows
            if r["state"] == "numeric"
            and not r["rank_exclusion"]
            and r["modes"].startswith("GG")
        ),
        key=lambda r: (not r["strict_green"], r["chi"], r["KD"]),
    )
    best_by_mode = {}
    for row in leaders:
        best_by_mode.setdefault(row["modes"], row)
    centres = list(best_by_mode.values())
    if not index:
        for m, v in probes:
            yield m, v, "profile"
    for j in range(index, index + 4):
        tail = _TAILS[j % len(_TAILS)]
        if centres:
            parent = centres[j % min(len(centres), 4)]
            p = np.asarray(parent["terminal"])
            # Transfer only parameter estimates.
            center = (p[0, 0], p[0, 1], max(p[:, 2]), np.median(p[:, 3]), 0.0, 0.0)
            yield "GG" + tail, center, "transfer"
        if j % 2 == 0:
            h = capacity * a / np.cbrt(30.0)
            yield "GG" + tail, (a, d, "Ymax", h, 0.0, 0.0), "scale"
        # Keep fixed rates at template values.
        u, v, w, z = ((j + 1) * np.sqrt([2.0, 3.0, 5.0, 7.0])) % 1
        rates = ("GG", "GC", "GG", "CG")[j % 4]
        yield rates + tail, (
            10 ** (3.55 + 2.9 * u),
            10 ** (-5.4 + 4.5 * v),
            capacity * 10 ** (1.5 * z - 0.5),
            10 ** (5.5 + 5.5 * w),
            0.0 if j % 3 else "Ymax/5",
            0.0,
        ), "explore"


def _simple(m, values, source):
    digits = 3 if source in ("profile", "coverage") or source.startswith("kd-") else 2
    return _bounded(m, [_sig(x, digits) if not isinstance(x, str) else x for x in values])


def _bounded(m, values):
    v = list(values)
    for j, (lo, hi) in enumerate(
        ((3200.0, 3.15e6), (3.2e-6, 0.157), (0.01, 1.0e7), (1.0e5, 1.0e12))
    ):
        if not isinstance(v[j], str):
            v[j] = min(hi, max(lo, v[j]))
        if j < 2 and m[j] == "C":
            v[j] = DEFAULT[j]
    return tuple(v)


def _alternate(row, auto):
    """Compare free starts after the solver averages shared parameters."""
    start = np.asarray(row["start"])
    for j, kind in enumerate(row["modes"]):
        if kind == "C":
            continue
        a, b = start[:, j], auto[:, j]
        if kind == "G":
            a, b = np.cumsum(a)[-1] / len(a), np.cumsum(b)[-1] / len(b)
        if not np.allclose(a, b, rtol=1e-12, atol=0):
            return True
    return False


def _exclude(r):
    """Reject only unusable outputs, unsupported modes and non-ranking QC."""
    m = r["modes"]
    if m not in MODES:
        return "unsupported_rates"
    if r["state"] != "numeric":
        return "incomplete"
    if not (
        r.get("KD") is not None
        and 0 < r["KD"] < math.inf
        and r.get("chi") is not None
        and 0 <= r["chi"] < math.inf
        and r.get("terminal") is not None
        and len(r["terminal"])
    ):
        return "invalid_result"
    for p in r["terminal"]:
        if len(p) != 6 or any(x is None or not math.isfinite(x) for x in p):
            return "invalid_result"
    if any(r.get(k) not in ("green", "orange") for k in _COLOURS) or not complete_qc(r):
        return "quality"
    return None


def _local_warnings(r):
    """Advisory codes only. Never use this list in ranking or proposal selection."""
    if r["rank_exclusion"] not in (None, "quality"):
        return []
    warnings = [key for key in ("zero_capacity", "degenerate") if r.get(key)]
    if r["modes"][5] == "C" and r["initial"][5] != DEFAULT[5]:
        warnings.append("fixed_drift")
    if any(min(p[:2]) <= 0 for p in r["terminal"]):
        warnings.append("nonpositive_rate")
    for col, code in ((2, "nonpositive_Rmax"), (3, "nonpositive_tc")):
        if any(p[col] <= 0 for p in r["terminal"]):
            warnings.append(code)
    # Rate parameters are always first in the solver's free-column vector.
    nrates = r["modes"][:2].count("G")
    values = r.get("T_signed")
    if values is None or len(values) < nrates or any(
        t is None or not math.isfinite(t) or abs(t) < 1 for t in values[:nrates]
    ):
        warnings.append("unresolved_rate")
    if r.get("flat_chi") is None:
        warnings.append("flat_unavailable")
    elif r["chi"] >= r["flat_chi"]:
        warnings.append("no_gain_over_flat")
    return warnings


def _sort_key(r):
    # Orange is a single tier irrespective of the number of warnings.
    return (
        not r["strict_green"],
        r["KD"],
        -r["modes"][:2].count("G"),
        r["chi"],
        sum(len(format(x, ".12g")) for x in r["initial"] if not isinstance(x, str)),
        r["modes"],
        r["id"],
    )


def _rank(rows, normal):
    eligible = [
        r
        for r in rows
        if not r["rank_exclusion"] and (not normal or r["modes"].startswith("GG"))
    ]
    return sorted(eligible, key=_sort_key)[:30]


def _one(job, data, removed, limits, step_budget, timeout_s, flat, qc):
    number, phase, mode, initial, start, source = job
    r = dict(
        id=number,
        phase=phase,
        modes=mode,
        initial=list(initial),
        start=start.tolist(),
        source=source,
        strict_green=False,
    )
    began = perf_counter()
    try:
        w = fit(
            data,
            start,
            mode,
            removed=removed,
            compute_u=True,
            prepared_qc=qc,
            budget=step_budget,
            limits=limits,
        )
        elapsed = perf_counter() - began
        if timeout_s is not None and elapsed > timeout_s:
            raise TimeoutError("time limit")
        if w["state"] == "local_limit":
            reason = w.get("reason")
            integration = (w.get("diagnostic") or ())[1:2] in ((-1,), [-1])
            slow = (
                reason
                in ("iteration limit", "trial limit", "time limit", "damping limit")
                or integration
            )
            r.update(
                state="skipped_slow" if slow else "guard",
                reason=reason,
                stopped=w.get("stopped"),
            )
        elif w["state"] != "numeric":
            r.update(state=w["state"], reason=w.get("reason", w["state"]))
            if w.get("integration_failure"):
                r["integration_failure"] = _clean(w["integration_failure"])
                r["stopped"] = w.get("stopped")
        elif w.get("U_skipped_slow"):
            r.update(state="skipped_slow", reason="U time limit")
        else:
            r.update(_clean(w))
            r["strict_green"] = all(r.get(k) == "green" for k in _COLOURS)
            n, sse = flat
            df = n - (mode.count("G") + mode.count("L") * len(data))
            r["flat_chi"] = sse / df if df > 0 and math.isfinite(sse) else None
            if w.get("U_error"):
                r.update(state="qc_error", reason=w.get("U_diagnostic", "U"))
    except TimeoutError as exc:
        r.update(state="skipped_slow", reason=str(exc))
    except (ArithmeticError, ValueError) as exc:
        r.update(state="failed", reason=str(exc))
    r["sec"] = perf_counter() - began
    r["rank_exclusion"] = _exclude(r)
    r["local_warnings"] = _local_warnings(r)
    return r


def _draws(seed, modes, profile, count):
    from random import Random

    rng = Random(seed)
    for _ in range(count):
        m = rng.choice(modes)
        a = 10 ** rng.uniform(math.log10(3200), math.log10(3.15e6))
        d = 10 ** rng.uniform(math.log10(3.2e-6), math.log10(.157))
        cap = profile[2] * 2 ** rng.uniform(-1, 1)
        tc = 10 ** rng.uniform(6, 10)
        yield m, (a, d, cap, tc, rng.choice((0., "Ymax/5")), 0.), "audit"


def _completed(row):
    return (row["state"] == "numeric" and row["rank_exclusion"] in (None, "quality")
            and complete_qc(row, allow_red=True) and all(row.get(k) in ("green", "orange", "red") for k in _COLOURS))


def _miss_bound(n, unknown):
    """One-sided 95% binomial lower bound. Unresolved draws count against it."""
    if unknown == n:
        return 0
    if not unknown:
        return int(100 * .05 ** (1 / n))
    left, right = 0., 1.
    terms = [math.comb(n, j) for j in range(unknown + 1)]
    for _ in range(48):
        p = (left + right) / 2
        tail = sum(c * (1 - p) ** j * p ** (n - j) for j, c in enumerate(terms))
        if tail < .05:
            left = p
        else:
            right = p
    return int(100 * left)


def _absence(rows, ranks, audit):
    notes = {}
    for policy, green in ranks.items():
        if green:
            continue
        if policy == "default":
            trials = [r for r in rows if r["phase"] == "A" and r["modes"].startswith("GG")]
            missing = sum(not _completed(r) for r in trials)
            if missing:
                headline = f"未找到全绿，{missing} 种组合没能判定。"
            elif len(trials) == len(_TAILS):
                headline = f"{len(trials)} 种默认组合都没全绿。"
            else:
                headline = f"已试 {len(trials)} 种默认组合，没找到全绿。"
            notes[policy] = headline + "\n仅限默认初值和本次选择的曲线。"
            continue
        sample = [r for r in rows if r["source"] == "audit"
                  and (policy == "fixed" or r["modes"].startswith("GG"))]
        n = len(sample)
        unknown = sum(not _completed(r) or r["strict_green"] for r in sample)
        if not n or not audit or not audit["complete"] or n == unknown:
            notes[policy] = "没找到全绿，暂时无法估计概率。\n当前结果不能排除还有全绿组合。"
            continue
        pct = _miss_bound(n, unknown)
        audit[policy] = dict(draws=n, unresolved=unknown, lower_pct=pct)
        headline = (f"估计再随机试一次，至少有 {pct}% 的可能还是没全绿。" if pct
                    else "没找到全绿，暂时无法估计概率。")
        notes[policy] = (headline + f"\n随机试了 {n} 次，其中 {unknown} 次未确认。"
                         "只估计同样随机起点下的下一次，漂移初值为零。取 95% 单侧置信下限，不能排除还有全绿组合。")
    return notes


def _cost(job):
    mode = job[2]
    return (mode[3] == "L", mode.count("L"), mode[2] != "C", mode[5] == "L")


class _Schedule:
    """Run independent coverage fits in idle slots between feedback batches."""
    def __init__(self, run, workers, early):
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.limit = workers
        self.early = sorted(early, key=_cost)
        self.run = run
        self.ready = {}
        self.active = set()
        self.sent = set()
        self.done = SimpleQueue()

    def _send(self, job):
        key = job[2], job[4].tobytes()
        if key not in self.sent:
            self.sent.add(key)
            self.active.add(key)
            self.pool.submit(self.run, job).add_done_callback(
                lambda future: self.done.put((key, future))
            )
        return key

    def add_early(self, jobs):
        self.early = sorted(self.early + jobs, key=_cost)
        self._fill()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _fill(self):
        while self.early and len(self.active) < self.limit:
            self._send(self.early.pop())

    def batch(self, jobs, advance):
        for job in sorted(jobs, key=_cost, reverse=True):
            self._send(job)
        order = [(j[2], j[4].tobytes()) for j in jobs]
        needed = set(order) - self.ready.keys()
        self._fill()
        if len(needed) < len(jobs):
            advance(len(jobs) - len(needed))
        while needed:
            key, future = self.done.get()
            self.ready[key] = future.result()
            self.active.remove(key)
            if key in needed:
                needed.remove(key)
                advance(len(jobs) - len(needed))
            self._fill()
        for job, key in zip(jobs, order, strict=True):
            row = self.ready.pop(key)
            row.update(id=job[0], phase=job[1], source=job[5], initial=list(job[3]))
            yield row


def search(
    curves,
    *,
    removed=False,
    a_budget=12,
    budget=12,
    full=False,
    workers=1,
    limits=(180, 400),
    step_budget=32768,
    timeout_s=None,
    strategy="kd",
    progress=None,
    cover=False,
    refine_budget=None,
    export="all",
    audit_seed=None,
):
    """Rank starts. Optional layout coverage runs after the search budget."""
    began = perf_counter()
    if strategy not in ("baseline", "kd"):
        raise ValueError("strategy must be baseline or kd")
    if type(a_budget) is not int or not 1 <= a_budget <= len(MODES):
        raise ValueError("a_budget must be between 1 and 162")
    if type(budget) is not int or not 0 <= budget <= 4096:
        raise ValueError("budget must be between 0 and 4096")
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be between 1 and 64")
    if (
        type(step_budget) is not int
        or step_budget <= 0
        or not isinstance(limits, (list, tuple))
        or len(limits) != 2
        or any(type(v) is not int or v < 1 for v in limits)
    ):
        raise ValueError("positive integer step, iteration and trial budgets required")
    if timeout_s is not None and (not np.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError("positive finite wall time required")
    if type(full) is not bool or type(removed) is not bool:
        raise ValueError("full and removed must be booleans")
    if type(cover) is not bool:
        raise ValueError("cover must be boolean")
    if export not in ("all", "default", "free", "fixed"):
        raise ValueError("unknown export mode")
    if audit_seed is not None and (type(audit_seed) is not int or audit_seed < 0):
        raise ValueError("audit_seed must be a nonnegative integer")
    modes = MODES
    if export == "default":
        modes = tuple(m for m in MODES if m.startswith("GG"))
        full, cover, budget, refine_budget = True, False, 0, 0
    if refine_budget is None:
        refine_budget = 48 if cover and strategy == "kd" and budget else 0
    if type(refine_budget) is not int or not 0 <= refine_budget <= 320:
        raise ValueError("refine_budget must be between 0 and 320")
    if refine_budget and not cover:
        raise ValueError("refinement requires full coverage")
    full = full or cover
    count_a = len(modes) if full else a_budget
    planned = count_a + budget + (len(MODES) if cover else 0) + refine_budget
    if progress is not None:
        progress(0, planned)
    data, selected = _observations(curves, removed)
    qc = prepare_qc(data, removed=removed, budget=step_budget)
    auto = automatic(data, removed=removed, ri_auto=True)
    n_points = sum(len(y) for _, y, _ in selected)
    # A missing diagnostic baseline cannot invalidate a completed fit.
    with np.errstate(over="ignore", invalid="ignore"):
        sse = sum(float(np.sum(np.square(y - np.mean(y)))) for _, y, _ in selected)
    rows = []
    seen = {}
    skipped_duplicates = 0

    def run(job):
        return _one(job, data, removed, limits, step_budget, timeout_s, (n_points, sse), qc)

    def submit(proposals, phase, count):
        nonlocal skipped_duplicates
        jobs = []
        for m, v, source in proposals:
            if phase == "A":
                initial = DEFAULT
            elif refining:
                initial = _bounded(m, v)
            else:
                initial = _simple(m, v, source)
            start = _matrix(initial, auto)
            key = m, start.tobytes()
            number = len(rows) + len(jobs) + 1
            if refine_budget and phase == "B" and not refining:
                original = _bounded(m, v)
                if original != initial:
                    raw.setdefault(seen.get(key, number), {})[original] = None
            if key in seen:
                skipped_duplicates += 1
                continue
            seen[key] = number
            jobs.append((number, phase, m, initial, start, source))
            if len(jobs) == count:
                break

        offset = len(rows)

        def advance(n):
            if progress is not None:
                progress(offset + n, planned)

        if pool:
            rows.extend(pool.batch(jobs, advance))
        else:
            for i, job in enumerate(jobs, 1):
                rows.append(run(job))
                advance(i)
        return len(jobs)

    rescue_info = audit = None
    refining = False
    raw = {}
    profile = _profile(selected) if cover else None
    early_modes = [m for m in reversed(MODES) if not m.startswith("GG")][:96]
    early = []
    early_set = set(early_modes)
    if workers > 1 and refine_budget:
        for m, v, source in coverage_starts(early_modes, profile, DEFAULT):
            v = _simple(m, v, source)
            early.append((0, "B", m, v, _matrix(v, auto), source))
    waiting = early[refine_budget:]
    pool = _Schedule(run, workers, early[:refine_budget]) if workers > 1 else None
    try:
        submit(((m, DEFAULT, "default") for m in modes), "A", count_a)
        end_a = perf_counter()
        if budget or cover:
            if profile is None:
                profile = _profile(selected)
            remaining = budget
            pos = 0
            while remaining > 0:
                proposals = _starts(rows, profile, pos)
                if strategy == "kd":
                    proposals = allocate(rows, profile, pos // 4, proposals, DEFAULT)
                added = submit(proposals, "B", min(8, remaining))
                if not added:
                    break
                remaining -= added
                pos += 4
                if pool and waiting:
                    # Reserve a slot for every possible overlap with later proposals.
                    used = early_set.intersection(r["modes"] for r in rows[count_a:])
                    if len(used) + remaining <= refine_budget:
                        pool.add_early([job for job in waiting if job[2] not in used])
                        waiting.clear()
        if cover:
            alternatives = [r for r in rows[count_a:] if _alternate(r, auto)]
            covered = {r["modes"] for r in alternatives}
            missing = [m for m in MODES if m not in covered]
            start = len(rows)
            planned = start + len(missing) + refine_budget
            if progress is not None and planned != count_a + budget + len(MODES) + refine_budget:
                progress(start, planned)
            if missing:
                submit(coverage_starts(missing, profile, DEFAULT), "B", len(missing))
            prefix = len(rows)
            if refine_budget:
                extra = [m for m in early_modes if m in covered]
                if extra:
                    submit(coverage_starts(extra, profile, DEFAULT), "B", min(len(extra), refine_budget))
                refining = True

                def continuation(left):
                    index = pos
                    while left > 0:
                        proposed = _starts(rows, profile, index)
                        n = submit(proposed, "B", min(8, left))
                        if not n:
                            break
                        left -= n
                        index += 4

                primary = min(120, refine_budget)
                refine(rows, DEFAULT, raw, primary - (len(rows) - prefix), submit, continuation)
                if refine_budget > 120:
                    rescue_info = rescue(rows, modes, profile, DEFAULT, refine_budget - primary,
                                         submit, continuation)
                    if refine_budget == 320 and rescue_info["untried"]:
                        raise RuntimeError("深度复试缺少约束组合。")
                ordinary_end = len(rows)
                if refine_budget >= 48:
                    deep = refine_budget == 320
                    probes = drift_plan(rows[:prefix + 48], rows, DEFAULT, modes, deep)
                    if probes:
                        planned += len(probes)
                        submit(probes, "B", len(probes))
                        if deep:
                            planned += 36
                            for _ in range(2):
                                if not submit(drift_intervals(rows), "B", 16):
                                    break
                            ranked = sorted((r for r in rows[ordinary_end:]
                                             if r["strict_green"] and not r["rank_exclusion"]), key=_sort_key)
                            submit(((r["modes"], [_sig(x, 3) for x in r["initial"]], "short-drift")
                                    for r in ranked), "B", 4)
                drift_end = len(rows)
                found = [r for r in rows if r["strict_green"] and not r["rank_exclusion"]]
                free_missing = not any(r["modes"].startswith("GG") for r in found)
                if (refine_budget >= 48 and free_missing
                        and any(_completed(r) for r in rows)):
                    from secrets import randbits

                    sample_modes = tuple(m for m in modes if not found or m.startswith("GG"))
                    count = 324 if refine_budget == 320 else 36
                    seed = randbits(53) if audit_seed is None else audit_seed
                    planned += count
                    added = submit(_draws(seed, sample_modes, profile, count), "B", count)
                    audit = dict(seed=seed, draws=added, layouts=len(sample_modes),
                                 complete=added == count and timeout_s is None)
            alternatives.extend(r for r in rows[start:] if _alternate(r, auto))
            if len({r["modes"] for r in alternatives}) != len(MODES):
                raise RuntimeError("未能为每种布局提供有效的替代初值。")
    finally:
        if pool:
            pool.close()
    if progress is not None and len(rows) < planned:
        progress(len(rows), len(rows))

    def view(normal):
        return {"A": _rank(rows[:count_a], normal), "B": _rank(rows, normal)}

    normal = view(True)
    extreme = view(False)
    # Store all green IDs before limiting the display.
    green = sorted((r for r in rows if r["strict_green"] and not r["rank_exclusion"]), key=_sort_key)
    free = [r for r in green if r["modes"].startswith("GG")]
    green_ranks = {
        "default": [r["id"] for r in free if r["phase"] == "A"],
        "free": [r["id"] for r in free],
        "fixed": [r["id"] for r in green],
    }
    states = Counter(r["state"] for r in rows)
    ended = perf_counter()
    result = dict(
        settings=dict(
            removed=removed,
            a_budget=count_a,
            budget=budget,
            full=full,
            workers=workers,
            limits=list(limits),
            step_budget=step_budget,
            timeout_s=timeout_s,
            strategy=strategy,
            policy="default starts, free starts, and up to one fixed rate with free starts",
            rank="three green flags first, then orange references, by unrounded KD. Local warnings are advisory only.",
            batch=8,
            default=list(DEFAULT),
        ),
        points=n_points,
        concentrations_M=[c for _, _, c in data],
        normal=normal,
        extreme=extreme,
        qualified_KD=minima(normal, extreme),
        green_ranks=green_ranks,
        trials=rows,
        counts=dict(
            A_tried=count_a,
            B_extra=len(rows) - count_a,
            states=dict(states),
            skipped_slow=states["skipped_slow"],
            failed=sum(states[k] for k in ("failed", "qc_error", "breakdown")),
            deduplicated=skipped_duplicates,
            excluded=dict(
                Counter(r["rank_exclusion"] for r in rows if r["rank_exclusion"])
            ),
            local_warnings=dict(
                Counter(code for r in rows for code in r["local_warnings"])
            ),
        ),
        elapsed_s=ended - began,
        A_s=end_a - began,
        B_extra_s=ended - end_a,
    )
    if export != "all":
        result["settings"]["export"] = export
        for name in ("green_ranks", "qualified_KD"):
            result[name] = {export: result[name][export]}
        for policy, view, key in (("default", normal, "A"), ("free", normal, "B"),
                                  ("fixed", extreme, "B")):
            if policy != export:
                view[key] = []
        extreme["A"] = []
    result["absence_notes"] = _absence(rows, result["green_ranks"], audit)
    if audit:
        result["counts"]["audit"] = audit
    if rescue_info:
        result["counts"]["rescue"] = rescue_info
    if refine_budget and drift_end > ordinary_end:
        extra = rows[ordinary_end:drift_end]
        minimum = min((r["chi"] for r in rows if r["state"] == "numeric"
                       and r.get("chi") is not None and r["chi"] >= 0), default=None)
        if minimum:
            for r in extra:
                if r["strict_green"] and not r["rank_exclusion"]:
                    ratio = r["chi"] / minimum
                    if math.isfinite(ratio):
                        r["chi_ratio"] = ratio
        result["counts"]["drift"] = dict(attempted=len(extra), green=sum(
            r["strict_green"] and not r["rank_exclusion"] for r in extra))
    if cover:
        result["settings"]["cover"] = True
        result["counts"]["coverage"] = dict(
            legal=len(MODES),
            B_before=len(covered),
            B_added=prefix - start,
            B_covered=len({r["modes"] for r in alternatives}),
            B_successful=len({r["modes"] for r in alternatives if r["state"] == "numeric"}),
            attempted_layouts=len({r["modes"] for r in rows}),
            successful_layouts=len({r["modes"] for r in rows if r["state"] == "numeric"}),
            green_layouts=len({r["modes"] for r in green}),
            incomplete_layouts=sorted(set(MODES) - {r["modes"] for r in rows if _completed(r)}),
        )
        if refine_budget:
            result["settings"]["refine_budget"] = refine_budget
            result["counts"]["refinement"] = dict(
                previous=prefix, attempted=ordinary_end - prefix,
                sources=dict(Counter(r["source"] for r in rows[prefix:ordinary_end])),
                green=sum(r["strict_green"] and not r["rank_exclusion"] for r in rows[prefix:ordinary_end]),
            )
            choices = {}
            for name, ids in result["green_ranks"].items():
                if not ids:
                    continue
                first = rows[ids[0] - 1]
                for i in ids[1:]:
                    row = rows[i - 1]
                    if row["KD"] > first["KD"] * 1.005:
                        break
                    if simple_alternative(first, row):
                        choices[name] = i
                        break
            result["simple_choices"] = choices
    return result

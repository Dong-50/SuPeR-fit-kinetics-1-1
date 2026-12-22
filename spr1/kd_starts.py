"""Propose additional initial values from completed three-green fits."""

from itertools import chain, islice
from math import isfinite

from .quality import u_colour


def complete_qc(r, *, allow_red=False):
    """Check that U is complete. A rounded U of 15 can still be green."""
    return (
        not r.get("U_error")
        and not r.get("U_skipped_slow")
        and r.get("U_lower_bound") is None
        and r.get("U") is not None
        and isfinite(r["U"])
        and (r.get("qc2") in ("green", "orange") or (allow_red and r.get("qc2") == "red"))
        and u_colour(r.get("U_raw")) == r["qc2"]
    )


def qualified(r):
    """Only complete, three-green candidates can win. Local warnings are advisory."""
    return (
        r["state"] == "numeric"
        and r["modes"][:2] in ("GG", "CG", "GC")
        and r.get("rank_exclusion") is None
        and all(r.get(k) == "green" for k in ("qc1", "qc2", "qc3"))
        and complete_qc(r)
        and r.get("KD") is not None
        and 0 < r["KD"]
        and isfinite(r["KD"])
    )


def simple_alternative(winner, row):
    """Only show a nearby, independently evaluated short entry."""
    if not winner or not row or not qualified(winner) or not qualified(row):
        return False
    if winner["modes"] != row["modes"] or not winner["KD"] <= row["KD"] <= winner["KD"] * 1.005:
        return False
    changed = False
    for x, y in zip(winner["initial"], row["initial"], strict=True):
        if isinstance(x, str) or isinstance(y, str):
            if x != y:
                return False
        elif y != float(format(y, ".3g")) or abs(x - y) > abs(x) * 0.005:
            return False
        elif x != float(format(x, ".3g")):
            changed = True
    return changed and winner["id"] != row["id"]


def minima(normal, extreme):
    """Keep the full precision ratio and links to the source trial, or null."""
    def first(ranked):
        r = next((r for r in ranked if qualified(r)), None)
        if r is None:
            return None
        return dict(id=r["id"], KD=r["KD"], modes=r["modes"], initial=r["initial"])

    return {
        "default": first(normal["A"]),
        "free": first(normal["B"]),
        "fixed": first(extreme["B"]),
    }


def _probes(prefix, parent, profile, step):
    a, k, cap = profile
    if parent:
        m = prefix + parent["modes"][2:]
        a, k, capacity, tc, ri, drift = parent["initial"]
        end = parent["terminal"]
        cap = max(row[2] for row in end)
    else:
        m = prefix + "GCLG"
        capacity, tc, ri, drift = "Ymax", 1e8, 0.0, 0.0
    # Where a kinetic rate is fixed, _simple always restores its template.
    # Try both directions, because the starting ratio need not predict the fit.
    for f in (step, 1.0 / step):
        yield m, (a * f, k / f, capacity, tc, ri, drift), "kd-rates"
        yield m[:2] + "C" + m[3:], (a, k, cap * f, tc, ri, drift), "kd-capacity"
        yield m[:3] + "C" + m[4:], (a, k, capacity, tc * f, ri, drift), "kd-transport"
        yield m, (a * f, k, capacity, tc, ri, drift), "kd-rates"
        yield m, (a, k / f, capacity, tc, ri, drift), "kd-rates"
    for tail in ("CLGC", "GCGL", "CCGL", "LCLL", "GGLG", "GLGC"):
        yield prefix + tail, (a, k, cap, tc, 0.0, 0.0), "kd-transfer"


def allocate(rows, profile, batch, original, default):
    """Interleave the existing broad starts with per-family KD candidates."""
    broad = iter(original)
    if not batch:
        yield from islice(broad, 2)
    good = sorted((r for r in rows if qualified(r)), key=lambda r: (r["KD"], r["id"]))
    best = good[0]["KD"] if good else float("inf")
    # Bounds hold only for the 8K green rate interval and the fixed template.
    # Do not prune existing trials, the general stream, or the ranked pages.
    floors = {"CG": 3.16e-6 / default[0], "GC": default[1] / 3.16e6}
    families = ["GG"] + [p for p in floors if best > floors[p]]
    step = (1.25, 1.12, 1.06, 1.03, 1.015)[min(batch, 4)]
    streams = {}
    for p in families:
        parent = next((r for r in good if r["modes"].startswith(p)), None)
        streams[p] = _probes(p, parent, profile, step)
    # The executor deduplicates actual starts after expression evaluation.
    order = ["GG", *families[1:], "GG", "GG"]
    for i, p in enumerate(order):
        if i in (1, 3):
            yield from islice(broad, 1)
        yield from islice(streams[p], 1)
    yield from broad
    for stream in streams.values():
        yield from stream


def _distance(r):
    """Relative distance to the three green intervals, for proposing starts only."""
    if not r.get("KD") or not r.get("terminal") or not complete_qc(r):
        return float("inf")
    a, d = r["terminal"][0][:2]
    if a <= 0 or d <= 0:
        return float("inf")
    gap = max(0, 3160 / a - 1, a / 3.16e6 - 1, 3.16e-6 / d - 1, d / 0.158 - 1,
              r["U_raw"] / 0.15 - 1)
    for item in r.get("ri_details", ()):
        margin = item.get("margin_RU")
        if margin is not None:
            gap = max(gap, margin / max(1, abs(item["threshold_RU"])))
    return gap


def _score(r):
    return not qualified(r), _distance(r), r.get("KD") or float("inf"), r["id"]


def _short(x):
    return float(format(x, ".3g"))


def _bound(x, lo, hi):
    return max(lo, min(hi, x))


def _seeds(rows, default):
    by_mode = {}
    for r in sorted((r for r in rows if isfinite(_distance(r))), key=_score):
        m = r["modes"]
        if m[2] != "C" or r["initial"][2] == "Ymax":
            by_mode.setdefault(m[:3] + "C" + m[4:], r)
    for family in ("GGC", "GGL", "GGG", "GCC", "CGC", "GCL", "CGL", "GCG", "CGG"):
        for m, r in by_mode.items():
            if m.startswith(family):
                t = r["terminal"]
                scale = t[0][0] * max(p[2] for p in t) / (30 ** (1 / 3))
                if r["modes"][3] == "G" and scale / 8 < t[0][3] < 25 * scale:
                    scale = t[0][3]
                scale = _bound(scale, 2e6, 2e9)
                for factor in (0.45, 2.0):
                    yield m, (*default[:3], _short(scale * factor), *default[4:]), "probe-tc"
                break

    # A fitted global capacity supplies a physical centre for a fixed capacity sweep.
    for mode in ("GGGGLL", "GGGCLL", "GGGLGL", "GGGGLG", "CGGCLL", "GCGCLL"):
        pool = [r for r in rows if r["modes"] == mode and r.get("KD")
                and r.get("terminal") and 0.01 <= r["terminal"][0][2] <= 1e7]
        if not pool:
            continue
        t = min(pool, key=lambda r: r["chi"])["terminal"][0]
        for f in (1., 0.8, 1.25):
            v = tuple(map(_short, (t[0], t[1], t[2] * f, t[3]))) + (0., 0.)
            yield mode[:2] + "C" + mode[3:], v, "probe-cap"


def _crossing(good, bad):
    """Estimate a step toward a rate or RI boundary, then run the full fit."""
    fractions = []
    if bad.get("terminal") and bad.get("KD") and bad["KD"] < good["KD"]:
        for j, lo, hi in ((0, 3160, 3.16e6), (1, 3.16e-6, .158)):
            x, y = good["terminal"][0][j], bad["terminal"][0][j]
            if y > 0 and not lo < y < hi and 1 / x != 1 / y:
                limit = lo if y <= lo else hi
                fractions.append((1 / limit - 1 / x) / (1 / y - 1 / x))
        for a, b in zip(good.get("ri_details", ()), bad.get("ri_details", ())):
            x, y = a.get("margin_RU"), b.get("margin_RU")
            if x is not None and y is not None and y > 0:
                fractions.append(x / (x - y))
    return _bound(min(fractions) * .95, .1, .9) if fractions else .5


def _line_steps(rows):
    """Compare neighbours only when all other starting values match."""
    lines = {}
    for r in rows:
        m, v = r["modes"], tuple(r["initial"])
        for j in (2, 3):
            if m[j] == "C" and not isinstance(v[j], str) and v[j] > 0:
                key = m, j, v[:j] + v[j + 1:]
                lines.setdefault(key, {})[v[j]] = r
    steps = []
    for (m, j, _), points in lines.items():
        if len(points) < 2:
            continue
        best = min((r for r in points.values() if qualified(r)), key=lambda r: r["KD"], default=None)
        if not best:
            continue
        v = best["initial"]
        x = v[j]
        for sign in (-1, 1):
            side = [a for a in points if (a - x) * sign > 0]
            if side:
                z = min(side, key=lambda a: abs(a - x))
                other = points[z]
                y = x * (z / x) ** _crossing(best, other)
                if abs(y / x - 1) < 1e-5:
                    continue
                priority = .75 if not qualified(other) else 1.3
                if other.get("KD") and other["KD"] < best["KD"]:
                    priority = .48
            else:
                y = x * ((1.25 if j == 2 else 2.5) ** sign)
                priority = .83
            center = next(iter(points))
            lo, hi = (center / 2, center * 2) if j == 2 else (5e5, 1e10)
            if not lo <= y <= hi:
                continue
            start = list(v)
            start[j] = _short(y) if abs(y / x - 1) >= .012 else y
            if start[j] in points:
                start[j] = y
            steps.append((priority * best["KD"], m, start, "refine-cap" if j == 2 else "refine-tc"))
    steps.sort(key=lambda t: t[0])
    first, rest, seen = [], [], set()
    for _, m, v, source in steps:
        (rest if m in seen else first).append((m, v, source))
        seen.add(m)
    for prefix, count in (("GG", 4), ("GC", 1), ("CG", 1)):
        yield from islice((s for s in first if s[0].startswith(prefix)), count)
    yield from first[:8]
    yield from rest
    yield from first[8:]


def _nearby(rows):
    for r in sorted((r for r in rows if isfinite(_distance(r))), key=_score)[:24]:
        m = r["modes"]
        for scale in (1.25, .8):
            v = list(r["initial"])
            for j in (0, 1):
                if m[j] != "C":
                    v[j] = _short(v[j] * scale ** (1 if j == 0 else -1))
            yield m, v, "probe-rates"


def _round_trials(rows):
    for r in sorted((r for r in rows if qualified(r)), key=lambda r: r["KD"]):
        v = tuple(x if isinstance(x, str) else _short(x) for x in r["initial"])
        if tuple(r["initial"]) != v:
            yield r["modes"], v, "short"


def _revisit(rows, raw):
    ordered = sorted((r for r in rows if r["id"] in raw), key=_score)
    for accepted in (True, False):
        used = set()
        for row in ordered:
            mode = row["modes"]
            if mode in used or qualified(row) != accepted:
                continue
            used.add(mode)
            yield mode, next(iter(raw[row["id"]])), "unrounded"
            if len(used) == 2:
                break
    for row in ordered:
        for start in raw[row["id"]]:
            yield row["modes"], start, "unrounded"


def refine(rows, default, raw, budget, submit, continuation):
    """Append independently evaluated trials without replacing previous rows."""
    seeds = list(_seeds(rows, default))
    transport = (s for s in seeds if s[2] == "probe-tc")
    capacity = (s for s in seeds if s[2] == "probe-cap")
    pool = rows[:]
    revisit = _revisit(pool, raw)
    neighbours = _nearby(pool)
    first = chain(islice(revisit, 4), islice(neighbours, 2), islice(transport, 10),
                  islice(capacity, 6), islice(neighbours, 2), transport, capacity)
    for batch in range(24):
        if not budget:
            break
        if batch == 0:
            proposals = chain(islice(first, 24), neighbours)
            count = 24
        else:
            short = list(islice(_round_trials(rows), 2))
            nearby = _nearby(rows)
            sweep = _line_steps(rows)
            proposals = chain(short, islice(nearby, 2), islice(sweep, 12),
                              islice(first, 4), islice(revisit, 2), sweep, nearby)
            count = 12
        added = submit(proposals, "B", min(count, budget))
        if not added:
            break
        budget -= added
    if budget:
        continuation(budget)


def drift_candidates(rows, default, sweep=None, modes=()):
    """Probe a bounded drift only when RI blocks otherwise green fits."""
    gg = [r for r in rows if r["modes"][:2] == "GG" and r["state"] == "numeric"
          and r.get("qc1") == r.get("qc2") == "green" and r.get("ri_details")
          and r.get("terminal") and r.get("KD") and r.get("chi") is not None]
    if not gg or any(qualified(r) for r in rows if r["modes"][:2] == "GG"):
        return
    anchors = [r for r in gg if r["modes"][2] == "G" and .01 < r["terminal"][0][2] < 1e7]
    if not anchors:
        return
    best = min(anchors, key=lambda r: r["chi"])
    a, d, cap = best["terminal"][0][:3]
    worst = max((v for v in best["ri_details"] if v.get("margin_RU") is not None),
                key=lambda v: v["margin_RU"], default=None)
    if not worst or worst["margin_RU"] <= 0:
        return
    direction = 1 if worst["RI_RU"] > 0 else -1
    if sweep:
        for fraction in (.18, .19):
            rate = direction * fraction * cap / 120
            for g in (1.5, 1.75):
                v = (a, d, cap * g, default[3], 0., rate)
                yield "GGCCGC", tuple(map(_short, v)), "rescue-drift"
            for m in ("GGGCGC", "GGGLGC", "GGGCLC", "GGGGGC", "GGLCLC", "GGLCGC"):
                v = (a, d, cap, default[3], 0., rate)
                yield m, tuple(map(_short, v)), "rescue-drift"
        if sweep == "deep":
            for fraction in (.025, .05, .08, .1, .12, .15, .18, .19):
                v = (a, d, cap, default[3], 0., direction * fraction * cap / 120)
                for m in modes:
                    if m[:2] == "GG" and m[-1] == "C":
                        yield m, tuple(map(_short, v)), "rescue-drift"
                for g in (.75, 1.25, 1.5, 1.75):
                    yield "GGCCGC", tuple(map(_short, (a, d, cap * g, *v[3:]))), "rescue-drift"
        return
    envelope = max((direction * p[5] for r in gg if r["modes"][5] != "C"
                    for p in r["terminal"] if p[5] is not None and isfinite(p[5])), default=0.)
    drift = direction * min(max(envelope, 0.), .2 * cap / 120.)
    if drift:
        for f in (1., .9):
            for g in (1., 1.25, 1.5, 1.75):
                v = (a, d, cap * g, default[3], 0., drift * f)
                yield "GGCCGC", tuple(map(_short, v)), "rescue-drift"


def drift_plan(core, rows, default, modes, deep):
    """Use both the original and the later capacity estimate."""
    if any(qualified(r) for r in core if r["modes"].startswith("GG")):
        return []
    plans = {}
    for pool in (core, rows) if deep else (core,):
        for sweep in (None, "deep" if deep else "short"):
            for trial in drift_candidates(pool, default, sweep, modes):
                plans.setdefault(trial, None)
    return list(plans)


def drift_intervals(rows):
    """Bisect cells where changes in capacity or drift switch a QC flag."""
    pts = {}
    for r in rows:
        if (r["modes"] != "GGCCGC" or r["source"] not in ("rescue-drift", "refine-drift")
                or not r.get("KD") or not complete_qc(r, allow_red=True)):
            continue
        v = r["initial"]
        pts.setdefault(tuple(v[:2] + v[3:5]), {})[v[2], v[5]] = r
    candidates = []
    for key, grid in pts.items():
        for j in (0, 1):
            lines = {}
            for point in grid:
                lines.setdefault(point[1-j], []).append(point)
            for line in lines.values():
                line.sort()
                for lo, hi in zip(line, line[1:]):
                    l, h = grid[lo], grid[hi]
                    flags = ("qc1", "qc2", "qc3")
                    if all(l[k] == h[k] for k in flags):
                        continue
                    x, y = ((a + b) / 2 for a, b in zip(lo, hi))
                    v = (*key[:2], x, *key[2:], y)
                    score = min(_distance(l), _distance(h)), min(l["KD"], h["KD"])
                    candidates.append((score, v))
    for _, v in sorted(candidates):
        yield "GGCCGC", v, "refine-drift"


def _retry(rows, modes, profile, default, stage):
    """Try a new rate start in each layout still missing a green fit."""
    solutions = sorted((r for r in rows if r.get("terminal") and r.get("KD")
                        and all(x is not None for p in r["terminal"] for x in p)), key=_score)
    by_mode = {}
    starts = {}
    for r in solutions:
        by_mode.setdefault(r["modes"], r)
    for r in rows:
        starts.setdefault(r["modes"], set()).add(tuple(r["initial"][:2]))
    donors = list(by_mode.values())
    pending = [m for m in modes if m not in by_mode or not qualified(by_mode[m])]
    pending.sort(key=lambda m: _score(by_mode[m]) if m in by_mode else (True, float("inf")))
    for m in pending:
        def distance(r):
            other = r["modes"]
            return (not qualified(r), other[:2] != m[:2],
                    sum(a != b for a, b in zip(other[2:], m[2:])), _score(r))

        donor = min((r for r in donors if r["modes"] != m), key=distance, default=None)
        a, k, cap = profile
        tc = default[3]
        if donor and stage == 0:
            t = donor["terminal"]
            a, k = t[0][:2]
            cap = max(x[2] for x in t)
            tc = max(x[3] for x in t)
        if not (0.01 <= cap <= 1e7):
            cap = profile[2]
        values = [default[0], default[1], _short(cap), _short(_bound(tc, 1e5, 1e12)), 0., 0.]
        if m[2] == "C" and stage == 0:
            values[2] = default[2]
        if m[3] == "C":
            values[3] = default[3] if stage == 0 else _short(_bound(a * cap / (30 ** (1 / 3)), 5e5, 1e10))
        if stage % 2:
            values[4] = default[4]
        for i in range(32):
            f = 1.35 ** (((i + stage) // 2 + 1) * (1 if (i + stage) % 2 == 0 else -1))
            if m[0] == "G":
                values[0] = _short(_bound(a * f, 3200., 3.15e6))
            if m[1] == "G":
                values[1] = _short(_bound(k / f, 3.2e-6, .157))
            if tuple(values[:2]) not in starts[m]:
                yield m, tuple(values), "retry-layout"
                break
            if i == 7:
                a, k = default[:2]
        else:
            j = m.index("G")
            step = 0
            while tuple(values[:2]) in starts[m]:
                step += 1
                values[j] = default[j] * (1 + step / 10000)
            yield m, tuple(values), "retry-layout"


def rescue(rows, modes, profile, default, budget, submit, continuation):
    def green_modes():
        return {r["modes"] for r in rows if qualified(r)}

    start = len(rows)
    before = green_modes()
    for stage in range(3):
        if not budget:
            break
        retries = _retry(rows, modes, profile, default, stage)
        if stage:
            retries = chain(_round_trials(rows), islice(_line_steps(rows), 12), retries)
        count = budget if not stage else min(32, budget)
        used = submit(retries, "B", count)
        budget -= used
    while budget:
        trials = chain(_round_trials(rows), _line_steps(rows), _nearby(rows))
        used = submit(trials, "B", min(12, budget))
        if not used:
            continuation(budget)
            break
        budget -= used
    after = green_modes()
    tried = {r["modes"] for r in rows[start:] if r["source"] == "retry-layout"}
    missing = sorted(set(modes) - before - tried)
    return dict(pending=len(modes) - len(before), untried=missing, attempted=len(rows) - start, gained=len(after - before),
                remaining=len(modes) - len(after),
                retried=len(tried))


def coverage_starts(modes, profile, default):
    """One alternative per missing layout, with fixed values kept at template."""
    a, d, capacity = profile
    for mode in modes:
        rates = [a, d]
        free = [i for i in (0, 1) if mode[i] == "G"]
        if all(abs(rates[i] / default[i] - 1) < 0.01 for i in free):
            rates[free[0]] *= 1.12
        for i in (0, 1):
            if mode[i] == "C":
                rates[i] = default[i]
        cap = capacity if mode[2] == "G" else default[2]
        yield mode, (*rates, cap, default[3], 0.0, default[5]), "coverage"

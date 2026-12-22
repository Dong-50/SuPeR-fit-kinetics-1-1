"""Two-stage trust-region fit with shared and per-curve parameters."""

import math
import numpy as np
from numba import njit
from .kernel import march


@njit(cache=True, nogil=True)
def phase_pair(p, c, t1, t2, K, budget):
    if len(t1) < 2 or len(t2) < 2:
        raise ValueError("integration needs two times per phase")
    a = np.empty((len(t1), 1))
    b = np.empty((len(t2), 1))
    initial = np.zeros(3)
    switch = np.empty(3)
    initial[1] = p[2]
    log = np.empty((0, 9))
    m = march(p[0], p[1], p[3] * K, c, t1, initial, budget, a, log, switch, np.int64(-1))
    if m[0]:
        raise ArithmeticError("integration:association", m[0], m[1], m[4],
                              m[7], m[3], m[5], t1[m[4]], c, p[2])
    n = march(p[0], p[1], p[3] * K, 0.0, t2, switch, budget, b, log, initial, np.int64(-1))
    if n[0]:
        raise ArithmeticError("integration:dissociation", n[0], n[1], n[4],
                              n[7], n[3], n[5], t2[n[4]], c, p[2])
    return a[:, 0], b[:, 0]


class Clock:
    _last = None  # Other protocol clocks may set up their own time grids.

    def __init__(self, t, y, c, removed=False, budget=32768, *, chart=False):
        t, y, c = np.asarray(t, dtype=float), np.asarray(y, dtype=float), float(c)
        if (
            t.ndim != 1
            or not len(t)
            or t.shape != y.shape
            or not math.isfinite(c)
            or not np.isfinite(t).all()
            or not np.isfinite(y).all()
            or not np.all(np.diff(t) > 0)
        ):
            raise ValueError(
                "finite time and observations with strictly increasing time required"
            )
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid step limit")
        if np.any(y == np.finfo(float).max):
            raise ValueError("missing response marker in trace")
        self.budget = budget
        self._last = None
        s, h = np.searchsorted(t, [0.05, 120.05])
        self.c = c
        if s < 1 or h - s < 2 or len(t) - h < 2:
            raise ValueError("incomplete baseline, association or dissociation")
        if removed:
            ticks = np.rint(t * 10).astype(int)
            pre = ticks < -7
            on = (ticks >= 18) & (ticks <= 1192)
            off = ticks >= 1218
            if not np.any(on) or not np.any(off):
                raise ValueError("empty phase after automatic exclusion")
            keep = pre | on | off
            self.t, self.y = t[keep], y[keep]
            start, stop = t[s - 1], t[h - 1]
        else:
            self.t, self.y = t, y
            start, stop = (0.0, 120.0) if chart else (0.05, 120.05)
        self.trim = removed
        # Assign switch samples to the earlier phase. Bridge gaps over 0.11 s.
        x = self.t
        a, b = np.searchsorted(x, [start, stop], side="right")
        if a == b or b == len(x):
            raise ValueError("empty phase at switch")
        self.a, self.b = a, b
        self.t1, self.t2 = x[a:b], x[b:]
        self._on = int(x[a] - start > 0.11)
        self._off = int(x[b] - stop > 0.11)
        if self._on:
            self.t1 = np.r_[start, self.t1]
        if stop - x[b - 1] > 0.11:
            self.t1 = np.r_[self.t1, stop]
        if self._off:
            self.t2 = np.r_[stop, self.t2]

    def output(self, p, *, remember=False):
        # Cache successful kinetic traces across RI and drift perturbations.
        p = np.asarray(p, dtype=float)
        if p.shape != (6,):
            raise ValueError("expected six parameters")
        if remember:
            key = (p[:4].tobytes(), self.c, self.budget)
            if self._last is None or self._last[0] != key:
                self._last = (
                    key,
                    phase_pair(
                        p, self.c, self.t1, self.t2, 30.0 ** (1.0 / 3.0), self.budget
                    ),
                )
            a, b = self._last[1]
        else:
            a, b = phase_pair(
                p, self.c, self.t1, self.t2, 30.0 ** (1.0 / 3.0), self.budget
            )
        z = self.t * p[5]
        z[self.a : self.b] += a[self._on : self._on + self.b - self.a] + p[4]
        z[self.b :] += b[self._off :]
        return z


@njit(cache=True, nogil=True)
def squared_error(e, cuts):
    total = 0.0
    for m in range(len(cuts) - 1):
        ss = 0.0
        for k in range(cuts[m], cuts[m + 1]):
            ss += e[k] * e[k]
        total += ss
    return total


@njit(cache=True, nogil=True)
def _full_moments(e, J, cuts, active, columns=0, ss=-1.0):
    # A local derivative vanishes on all other curves. Compute only active pairs.
    n = columns or len(J)
    g = np.zeros(n)
    H = np.zeros((n, n))
    for m in range(len(cuts) - 1):
        l, r = cuts[m], cuts[m + 1]
        for a in range(active.shape[1]):
            i = active[m, a]
            row = a if columns else i

            v = g[i]
            diag = 0.0
            for k in range(l, r):
                u = J[row, k]
                v += np.float64(np.float32(u * e[k]))
                diag += u * u
            g[i] = v
            H[i, i] += np.float64(np.float32(diag))
            for b in range(0, a-1, 2):
                j, h = active[m, b], active[m, b+1]
                left = b if columns else j
                right = b+1 if columns else h
                first = second = 0.0
                for k in range(l, r):
                    u = J[row, k]
                    first += u * J[left, k]
                    second += u * J[right, k]
                H[i, j] += np.float64(np.float32(first))
                H[i, h] += np.float64(np.float32(second))
                H[j, i] = H[i, j]
                H[h, i] = H[i, h]
            if a % 2:
                b = a-1
                j = active[m, b]
                col = b if columns else j
                tmp = 0.0
                for k in range(l, r):
                    tmp += J[row, k] * J[col, k]
                H[i, j] += np.float64(np.float32(tmp))
                H[j, i] = H[i, j]
    return squared_error(e, cuts) if ss < 0 else ss, g, H


@njit(cache=True, nogil=True)
def moments(e, J, cuts, active, columns=0, ss=-1.0):
    # Accumulate one sparse Jacobian row in one pass, preserving the sum order.
    n = columns or len(J)
    if not columns or active.shape[1] > 6:
        return _full_moments(e, J, cuts, active, columns, ss)
    g = np.zeros(n)
    H = np.zeros((n, n))
    for m in range(len(cuts) - 1):
        l, r = cuts[m], cuts[m + 1]
        for a in range(active.shape[1]):
            i = active[m, a]
            row = a

            v = g[i]
            diag = s0 = s1 = s2 = s3 = s4 = 0.0
            if a == 0:
                for k in range(l, r):
                    u = J[row, k]
                    v += np.float64(np.float32(u * e[k]))
                    diag += u * u
            elif a == 1:
                for k in range(l, r):
                    u = J[row, k]
                    v += np.float64(np.float32(u * e[k]))
                    diag += u * u
                    s0 += u * J[0, k]
            elif a == 2:
                for k in range(l, r):
                    u = J[row, k]
                    v += np.float64(np.float32(u * e[k]))
                    diag += u * u
                    s0 += u * J[0, k]
                    s1 += u * J[1, k]
            elif a == 3:
                for k in range(l, r):
                    u = J[row, k]
                    v += np.float64(np.float32(u * e[k]))
                    diag += u * u
                    s0 += u * J[0, k]
                    s1 += u * J[1, k]
                    s2 += u * J[2, k]
            elif a == 4:
                for k in range(l, r):
                    u = J[row, k]
                    v += np.float64(np.float32(u * e[k]))
                    diag += u * u
                    s0 += u * J[0, k]
                    s1 += u * J[1, k]
                    s2 += u * J[2, k]
                    s3 += u * J[3, k]
            elif a == 5:
                for k in range(l, r):
                    u = J[row, k]
                    v += np.float64(np.float32(u * e[k]))
                    diag += u * u
                    s0 += u * J[0, k]
                    s1 += u * J[1, k]
                    s2 += u * J[2, k]
                    s3 += u * J[3, k]
                    s4 += u * J[4, k]
            g[i] = v
            H[i, i] += np.float64(np.float32(diag))
            terms = s0, s1, s2, s3, s4
            for b in range(a):
                j = active[m, b]
                H[i, j] += np.float64(np.float32(terms[b]))
                H[j, i] = H[i, j]
    return squared_error(e, cuts) if ss < 0 else ss, g, H


_MIN_NORMAL = float(np.finfo(np.float32).tiny)
_FLOW = 30.0 ** (1.0 / 3.0)


def _grids(cs):
    if any(type(c) is not Clock or min(len(c.t1), len(c.t2)) < 2 for c in cs):
        return None
    bounds = np.cumsum([0] + [len(c.t) for c in cs])
    phases = [t for c in cs for t in (c.t1, c.t2)]
    limits = np.cumsum([0] + list(map(len, phases)))
    meta = np.array([[c.a, c.b, c._on, c._off, c.budget] for c in cs], np.int64)
    inputs = (np.concatenate([c.t for c in cs]), np.concatenate(phases),
              np.array([c.c for c in cs]), bounds, limits, meta)
    return inputs


def _workspace(cs, inputs=None):
    inputs = _grids(cs) if inputs is None else inputs
    if inputs is None:
        return None
    return (inputs, np.full((len(cs), 5), np.nan), np.empty((len(inputs[1]), 1)),
            np.empty((max(len(c.t1) + len(c.t2) for c in cs), 1)))


@njit(cache=True)
def _pair_into(p, c, t1, t2, limit, dest, first=-1, second=-1):
    state = np.zeros(3)
    state[1] = p[2]
    switch = np.empty(3)
    log = np.empty((0, 9))
    rate = p[3] * _FLOW
    m = march(p[0], p[1], rate, c, t1, state, limit, dest[:len(t1)], log, switch, first)
    if m[0]:
        return False
    n = march(p[0], p[1], rate, 0.0, t2, switch, limit, dest[len(t1):], log, state, second)
    return n[0] == 0


@njit(inline="always")
def _response_at(p, t, k, start, stop, on, off, samples):
    value = t[k] * p[5]
    if k >= stop:
        value += samples[k + off, 0]
    elif k >= start:
        value += samples[k + on, 0] + p[4]
    return value


@njit(cache=True)
def _trace(p, t, start, stop, on, off, samples, stride, ref, out, inv, sparse=False):
    valid = True
    shift_on = on - start
    shift_off = off - stop
    if stride != 1:
        # Monotone times bound drift. Three terms up to 2**1020 cannot overflow.
        bounded = (abs(p[4]) <= 2.0**1020 and abs(p[5]) <= 2.0**510
                   and abs(t[0]) <= 2.0**510 and abs(t[-1]) <= 2.0**510)
        if sparse:
            if not bounded:
                return False
        else:
            for k in range(len(samples)):
                bounded &= abs(samples[k, 0]) <= 2.0**1020
        if not bounded:
            for k in range(len(t)):
                if not math.isfinite(_response_at(p, t, k, start, stop, shift_on, shift_off, samples)):
                    return False
        for j in range(len(out)):
            value = _response_at(p, t, j * stride, start, stop, shift_on, shift_off, samples)
            if inv:
                value = (value - ref[j]) * inv
                valid &= math.isfinite(value)
            out[j] = value
        return valid

    for k in range(start):
        out[k] = t[k] * p[5]
    for k in range(start, stop):
        out[k] = t[k] * p[5] + (samples[k + shift_on, 0] + p[4])
    for k in range(stop, len(t)):
        out[k] = t[k] * p[5] + samples[k + shift_off, 0]
    if inv:
        for k in range(len(t)):
            out[k] = (out[k] - ref[k]) * inv
    for k in range(len(t)):
        valid &= math.isfinite(out[k])
    return valid



@njit(cache=True, nogil=True)
def _system(work, template, x, active, fields, cuts, stride, y, z, J, derivatives):
    (time, phases, concentrations, bounds, limits, meta), last, base, temp = work
    p = np.empty(6)
    ss = 0.0
    for k in range(len(template)):
        for field in range(6):
            p[field] = template[k, field]
        for i in active[k]:
            p[fields[i]] = x[i]
        start, stop, on, off, budget = meta[k]
        i0, i1, i2 = limits[2*k], limits[2*k+1], limits[2*k+2]
        t1, t2 = phases[i0:i1], phases[i1:i2]
        t = time[bounds[k]:bounds[k+1]]
        c = concentrations[k]
        sparse = stride == 10 and last.shape[1] > 4
        first = (on - start) % 10 if sparse else -1
        second = (off - stop) % 10 if sparse else -1
        if last.shape[1] > 4 and last[k, 4] != stride:
            last[k, 4] = stride
            last[k, 0] = np.nan
        off += i1 - i0
        raw = base[i0:i2]
        # A successful trial often becomes the next linearization point.
        for f in range(4):
            if np.float64(last[k, f]).view(np.int64) != np.float64(p[f]).view(np.int64):
                last[k, 0] = np.nan
                if not _pair_into(p, c, t1, t2, budget, raw, first, second):
                    return -1.0
                for a in range(4):
                    last[k, a] = p[a]
                break
        l, r = cuts[k], cuts[k+1]
        ref = z[l:r]
        if not _trace(p, t, start, stop, on, off, raw, stride, ref, ref, 0.0, sparse):
            return -1.0
        if derivatives:
            for row, i in enumerate(active[k]):
                field = fields[i]
                h = abs(x[i]) * 0.001 if abs(x[i]) > _MIN_NORMAL else 0.001
                p[field] = x[i] + h
                if not math.isfinite(p[field]):
                    return -1.0
                buf = raw
                if field < 4:
                    buf = temp[:i2-i0]
                    if not _pair_into(p, c, t1, t2, budget, buf, first, second):
                        return -1.0
                if not _trace(p, t, start, stop, on, off, buf, stride, ref, J[row, l:r], 1.0 / h, sparse):
                    return -1.0
                p[field] = x[i]
        err = 0.0
        for j in range(l, r):
            z[j] -= y[j]
            err += z[j] * z[j]
        ss += err
    return ss


class Loss:
    def __init__(self, cs, p, ids, k, work=None, grid=None):
        self.cs = cs
        self.p = p
        self.ids = ids
        self.d = len(ids)
        self.fields = np.array([i for i, _ in ids], dtype=np.int64)
        self.k = k
        self.active = np.array(
            [
                [r for r, (_, j) in enumerate(ids) if j is None or j == m]
                for m in range(len(cs))
            ],
            dtype=np.int64,
        )
        self.cuts, self.y = grid if grid is not None else _sample_grid(cs, k)
        self.df = len(self.y) - self.d
        self.work = work if work is not None else _workspace(cs)
        self.z = np.empty_like(self.y)
        self.J = np.empty((self.active.shape[1], len(self.y)))

    def curves(self, x):
        p = self.p.copy()
        for v, (i, j) in zip(x, self.ids):
            p[slice(None) if j is None else j, i] = v
        return p, [c.output(v, remember=True)[:: self.k] for c, v in zip(self.cs, p)]

    def system(self, x, derivatives):
        if self.work is not None and len(x) == self.d:
            try:
                ss = _system(self.work, self.p, x, self.active, self.fields, self.cuts,
                             self.k, self.y, self.z, self.J, derivatives)
                if ss >= 0 and math.isfinite(ss):
                    return ss
            except ArithmeticError:
                pass
        return None

    def cost(self, x):
        ss = self.system(x, False)
        if ss is not None:
            return ss
        _, z = self.curves(x)
        return squared_error(np.concatenate(z) - self.y, self.cuts)

    def jac(self, x):
        ss = self.system(x, True)
        if ss is not None:
            return moments(self.z, self.J, self.cuts, self.active, self.d, ss)
        # Replay exceptions in parameter order for the original diagnostic.
        p, parts = self.curves(x)
        z = np.concatenate(parts)
        J = self.J
        rows = [0] * len(p)
        for i, (a, j) in enumerate(self.ids):
            h = abs(x[i]) * 0.001 if abs(x[i]) > _MIN_NORMAL else 0.001
            for k in range(len(p)) if j is None else (j,):
                q = p[k].copy()
                q[a] += h
                J[rows[k], self.cuts[k] : self.cuts[k + 1]] = (
                    self.cs[k].output(q, remember=a >= 4)[:: self.k] - parts[k]
                ) * (1.0 / h)
                rows[k] += 1
        return moments(z - self.y, J, self.cuts, self.active, self.d)


@njit(cache=True, nogil=True)
def factor(H, s, mu, repair=True):
    """Modified Cholesky factor of the damped normal matrix."""
    size = len(s)
    largest = 0.0
    for j in range(size):
        largest = max(largest, abs(H[j, j] + mu * s[j] * s[j]))
    if not 0 < largest < math.inf:
        raise ArithmeticError("invalid normal matrix")
    scale = math.sqrt(largest)
    floor = math.sqrt(np.finfo(np.float64).eps) * scale
    L = np.zeros((size, size))
    for j in range(size):
        diagonal = H[j, j] + mu * s[j] * s[j]
        for k in range(j):
            diagonal -= L[j, k] * L[j, k]
        # Bound the multipliers in this column before division.
        peak = 0.0
        for i in range(j + 1, size):
            entry = H[i, j]
            for k in range(j):
                entry -= L[i, k] * L[j, k]
            L[i, j] = entry
            peak = max(peak, abs(entry))
        lower = peak / scale
        if diagonal > lower * lower:
            L[j, j] = math.sqrt(diagonal)
        elif repair:
            L[j, j] = max(floor, lower)
        elif diagonal > 0.0:
            L[j, j] = math.sqrt(diagonal)
        else:
            raise ArithmeticError("normal")
        for i in range(j + 1, size):
            L[i, j] /= L[j, j]
    return L


@njit(cache=True, nogil=True)
def left(L, b):
    z = b.copy()
    for i in range(len(b)):
        for j in range(i):
            z[i] -= L[i, j] * z[j]
        z[i] /= L[i, i]
    return z


@njit(cache=True, nogil=True)
def solve(L, b):
    z = left(L, b)
    for i in range(len(b) - 1, -1, -1):
        for j in range(i + 1, len(b)):
            z[i] -= L[j, i] * z[j]
        z[i] /= L[i, i]
    return z


@njit(cache=True, nogil=True)
def dot(a, b):
    v = 0.0
    for i in range(len(a)):
        v += a[i] * b[i]
    return v


@njit(cache=True, nogil=True)
def norm(p, s):
    q = p * s
    return math.sqrt(dot(q, q))


@njit(cache=True, nogil=True)
def slope(L, p, s, n):
    z = left(L, s * s * p)
    u = math.sqrt(dot(z, z))
    return u * u / n


@njit(cache=True, nogil=True)
def cauchy(L, g, s):
    a = b = 0.0
    for i in range(len(g)):
        t = g[i] / s[i]
        a += t * t
        w = 0.0
        for j in range(i, len(g)):
            w += L[j, i] * g[j] / (s[j] * s[j])
        b += w * w
    z = math.sqrt(a)
    return z * z * z / b


@njit(cache=True, nogil=True)
def hook(H, g, s, R, p, n, phip, mu, delta, oldR, der):
    if n < 1.5 * R:
        return p, 0.0, 0.0, True
    if mu > 0 and der < 0:
        mu -= (delta + oldR) / R * ((oldR - R) + delta) / der
    else:
        mu = 0.0
    low = (n - R) / phip
    high = 0.0
    for i in range(len(g)):
        high += (g[i] / s[i]) ** 2
    high = math.sqrt(high) / R
    # Relative tolerance for the damping interval.
    for i in range(65):
        if not low <= mu <= high or mu <= 0:
            mu = max(math.sqrt(low * high), high * 0.001)
        L = factor(H, s, mu)
        v = solve(L, -g)
        d = norm(v, s)
        der = -slope(L, v, s, d)
        if (
            0.75 * R <= d <= 1.5 * R
            or high - low <= 3.0e-7 * low
            or not der < 0
            or i == 64
        ):
            return v, mu, der, False
        phi = d - R
        low = max(low, mu - phi / der)
        if phi < 0:
            high = min(high, mu)
        mu -= d / R * (phi / der)
    raise ArithmeticError("hook")


# Trial limits include expansions and retries.
MAX_ITERATIONS = 180
MAX_TRIALS = 400
MIN_RADIUS = 0.0


class LocalLimit(ArithmeticError):
    pass


@njit(cache=True, nogil=True)
def _stage(q, x, history, refresh, repair, data, fields, k, df, positive_rmax,
           nmax, cmax, costs, status):
    scale = np.where(np.abs(x) <= _MIN_NORMAL, 1.0, np.abs(x))
    s = 1.0 / scale
    bound = 1000.0 * max(norm(x, s), math.sqrt(dot(s, s)))
    delta = oldR = mu = der = stored = 0.0
    phip = status[0]
    R = 0.0
    calls = 0
    prevH = np.empty((0, 0))
    for it in range(nmax + 1):
        status[1] = it
        if q is None:
            work, params, active, cuts, y, z, J = data
            S = _system(work, params, x, active, fields, cuts, k, y, z, J, np.bool_(True))
            if S < 0 or not math.isfinite(S):
                return x, S, prevH, stored, mu, s, it, -1
            S, g, H = moments(z, J, cuts, active, len(x), S)
        else:
            S, g, H = q.jac(x)
        if it or k == 10:
            for j in range(9):
                costs[j] = costs[j+1]
            costs[9] = S / df
        if not np.isfinite(S) or not np.isfinite(H).all() or not np.isfinite(g).all():
            raise ArithmeticError("nonfinite least squares system")
        diagonal = np.diag(H)
        status[3] = np.any(diagonal == 0)
        if status[3] and diagonal.max() == 0.0:
            raise ArithmeticError("no parameter influences the predicted traces")
        if S == 0.0 or not np.any(g):
            return x, S, H, stored, mu, s, it, 0
        if it and abs(costs[0] - costs[9]) < 1.0e-6:
            return x, S, prevH, stored, mu, s, it, 8
        if it == nmax:
            raise LocalLimit("iteration limit")
        for j in range(len(x)):
            if fields[j] < 4 and x[j] > 1e70:
                raise LocalLimit("parameter magnitude")
        L = factor(H, s, 0.0, repair)
        gn = solve(L, -g)
        n = norm(gn, s)
        if it == 0:
            R = cauchy(L, g, s)
        # Use the same bounded radius as the trial step below.
        if refresh or not phip or n >= 1.5 * min(R, bound):
            phip = slope(L, gn, s, n)
            status[0] = phip
        sub = 0
        best = -1.0
        win = x
        while True:
            if not math.isfinite(R):
                raise ArithmeticError("nonfinite trust radius")
            if R <= MIN_RADIUS:
                raise LocalLimit("trust radius floor")
            if calls >= cmax:
                raise LocalLimit("trial limit")
            R = min(R, bound)
            calls += 1
            status[2] = calls
            p, mu, der, full = hook(H, g, s, R, gn, n, phip, mu, delta, oldR, der)
            length = norm(p, s)
            delta, oldR = length - R, R
            if full:
                R = min(length, R)
            cand = x + p
            if q is None and not np.isfinite(cand).all():
                return x, S, H, stored, mu, s, it, -1
            for j, field in enumerate(fields):
                if field in (0, 1, 3) or (field == 2 and positive_rmax):
                    cand[j] = abs(cand[j])
            if q is None:
                B = _system(work, params, cand, active, fields, cuts, k, y, z, J, np.bool_(False))
                if B < 0 or not math.isfinite(B):
                    return x, S, H, stored, mu, s, it, -1
            else:
                B = q.cost(cand)
            gain = S - B
            sl = -dot(g, p)
            if sl <= 0:
                raise ArithmeticError("slope")
            good = gain > 0.0001 * sl
            if history is not None:
                history.append((k, it, R, mu, S, B, good, cand))
            if best >= 0 and (not good or B >= best):
                cand = win
                R *= 0.5
            elif not good:
                if (
                    -gain / S < 0.005
                    or np.max(np.abs(p / np.maximum(cand, scale))) < 0.005
                ):
                    return x, S, H, stored, mu, s, it, 1
                R = min(0.5 * R, max(0.1 * R, length * sl / (2 * sl - 2 * gain)))
                sub = 2
                continue
            elif sub != 2 and not full and gain >= sl and R < bound:
                best = B
                win = cand
                R *= 2.0
                sub = 3
                continue
            elif gain < 0.05 * (sl + mu * length * length):
                R *= 0.5
            elif gain >= 0.375 * (sl + mu * length * length):
                R *= 2.0
            x = cand
            stored = mu
            prevH = H
            break
    raise LocalLimit("iteration limit")


def fit_stage(q, x, history, refresh, repair):
    limits = getattr(q, "limits", (MAX_ITERATIONS, MAX_TRIALS))
    positive = getattr(q, "positive_rmax", False)
    status = np.array([q.slope_start, 0., 0., 0.])
    costs = np.full(10, np.nan)
    if q.chi_history:
        tail = q.chi_history[-10:]
        costs[-len(tail):] = tail
    fields = q.fields if hasattr(q, "fields") else np.array([i for i, _ in q.ids])
    args = fields, q.k, q.df, positive, limits[0], limits[1]
    try:
        if history is None and type(q) is Loss and q.work is not None and q.df > 0 and hasattr(_stage, 'py_func'):
            data = q.work, q.p, q.active, q.cuts, q.y, q.z, q.J
            tmp = costs.copy()
            try:
                result = _stage(None, x, None, refresh, repair, data, *args, tmp, status)
                if result[-1] >= 0:
                    costs = tmp
                    return result
            except LocalLimit:
                raise
            except ArithmeticError:
                pass
            status[:] = (q.slope_start, 0., 0., 0.)
        # Keep traced and exceptional runs on the same iteration logic.
        return getattr(_stage, "py_func", _stage)(q, x, history, refresh, repair, None, *args, costs, status)
    finally:
        q.slope_start, q.iteration = float(status[0]), int(status[1])
        q.trial_count, q.singular = int(status[2]), bool(status[3])
        q.chi_history[:] = [float(v) for v in costs if not math.isnan(v)]


def integration_failure(exc):
    """Report the interrupted trial, never promote an intermediate value to a fit."""
    a = exc.args
    if len(a) != 10 or not str(a[0]).startswith("integration:"):
        return {}
    phase, code, steps, out, t, retries, peak, target, c, rmax = a
    kind = {-1: "step_limit", -3: "error_test", -4: "nonlinear_convergence"}
    return dict(phase=phase.split(":")[1], cause=kind.get(code, "integration_failure"),
                code=code, steps=steps, next_index=out, time_s=t, target_s=target,
                convergence_failures=retries, peak_interval_steps=peak,
                concentration_M=c, trial_Rmax_RU=rmax, negative_capacity=rmax < 0)


class PreparedFit:
    """Shared read-only sample grids. Residuals and derivatives stay local to a fit."""
    def __init__(self, curves, removed, budget):
        self.clocks = tuple(Clock(*c, removed, budget) for c in curves)
        self.grids = _grids(self.clocks)
        self.samples = {k: _sample_grid(self.clocks, k) for k in (10, 1)}

    def workspace(self):
        if self.grids is None:
            return None
        return _workspace(self.clocks, self.grids)


def _sample_grid(cs, stride):
    parts = [c.y[::stride] for c in cs]
    return np.cumsum([0] + list(map(len, parts))), np.concatenate(parts)


def replay(
    curves,
    parameters,
    ids,
    removed=False,
    history=None,
    refresh=False,
    repair=True,
    budget=32768,
    *,
    limits=None,
    positive_rmax=False,
    prepared=None,
):
    """Fit traces using (parameter, curve) indices. A None curve index denotes a global parameter."""
    # Average curve-specific starts once.
    if limits is not None:
        if len(limits) != 2 or any(type(v) is not int or v <= 0 for v in limits):
            raise ValueError("expected positive integer iteration and trial limits")
    p = np.asarray(parameters, dtype=float)
    x = np.array(
        [np.cumsum(p[:, i])[-1] / len(p) if j is None else p[j, i] for i, j in ids]
    )
    if not ids:
        clocks = [Clock(*c, removed, budget) for c in curves]
        q = Loss(clocks, p, ids, 1)
        return dict(
            state="fixed", x=x, se=x.copy(), T=x.copy(), chi=q.cost(x) / q.df, stages=[]
        )
    if prepared is None:
        clocks = [Clock(*c, removed, budget) for c in curves]
    else:
        from copy import copy
        clocks = [copy(c) for c in prepared.clocks]
    stages = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            # Both grids share convergence history and the last radius derivative.
            chi_history = []
            slope_start = 0.0
            work = prepared.workspace() if prepared else _workspace(clocks)
            for k in (10, 1):
                q = Loss(clocks, p, ids, k, work, prepared.samples[k] if prepared else None)
                q.positive_rmax = positive_rmax
                q.chi_history, q.slope_start = chi_history, slope_start
                if limits is not None:
                    q.limits = limits
                q.iteration = q.trial_count = 0
                x, S, H, stored, trial, s, n, code = fit_stage(
                    q, x, history, refresh, repair
                )
                slope_start = q.slope_start
                stages.append(
                    dict(
                        n=n,
                        x=x,
                        S=S,
                        code=code,
                        stored=stored,
                        trial=trial,
                        calls=q.trial_count,
                    )
                )
            mu = stored if n else stages[0]["trial"]
            L = factor(H, s, mu)
            a = []
            for e in np.eye(len(x)):
                u = left(L, e)
                a.append(dot(u, u))
            se = np.sqrt(np.array(a) * S / q.df)
            return dict(
                state="numeric",
                stages=stages,
                x=x,
                chi=S / q.df,
                degenerate=bool(q.singular or S == 0.0),
                se=se,
                mu=mu,
            )
    except ArithmeticError as e:
        # -1 means the local per-interval integrator step budget was hit.
        guarded = isinstance(e, LocalLimit) or (
            len(e.args) > 1
            and str(e.args[0]).startswith("integration:")
            and e.args[1] == -1
        )
        failure = integration_failure(e)
        return dict(
            state="local_limit" if guarded else "breakdown",
            stages=stages,
            reason=str(e),
            diagnostic=e.args[:4] if failure else e.args,
            integration_failure=failure,
            stopped=dict(stride=k, n=q.iteration, calls=q.trial_count),
        )

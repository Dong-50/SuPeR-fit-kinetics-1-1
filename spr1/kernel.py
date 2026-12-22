"""Three-state BDF integration up to order five. Relative tolerance 1e-8, absolute tolerance 1e-10."""

import math
import numpy as np
from numba import njit
from .adaptive import positive_power as powfun


@njit(cache=True)
def rhs(y, a, b, K, c, out):
    out[2] = a * y[0] * y[1] - b * y[2]
    out[1] = -out[2]
    out[0] = K * (c - y[0]) - out[2]


@njit(cache=True)
def choose_h(a, b, K, c, y, f, t0, t1):
    lo = 100.0 * (2.220446049250313e-16 * max(abs(t0), abs(t1)))
    hi = 0.1 * abs(t1 - t0)
    rates = 0.0
    weights = np.empty(3)
    for j in range(3):
        weights[j] = 1.0 / (abs(y[j]) * 1.0e-8 + 1.0e-10)
        rates = max(rates, abs(f[j]) / (0.1 * abs(y[j]) + 1.0 / weights[j]))
    if hi * rates > 1.0:
        hi = 1.0 / rates
    g = math.sqrt(lo * hi)
    if hi < lo:
        return g
    temp = np.empty(3)
    vel = np.empty(3)
    for step in range(3):
        for j in range(3):
            temp[j] = y[j] + g * f[j]
        rhs(temp, a, b, K, c, vel)
        z = 0.0
        for j in range(3):
            w = ((vel[j] - f[j]) * (1.0 / g)) * weights[j]
            z += w * w
        A = math.sqrt(z / 3.0)
        h = math.sqrt(2.0 / A) if A * hi * hi > 2.0 else math.sqrt(g * hi)
        if 0.5 < h / g < 2.0:
            g = h
            break
        if step > 0 and h / g > 2.0:
            break
        g = h
    return min(hi, max(lo, 0.5 * g))


@njit(cache=True)
def lu3(A, piv):
    for m in range(3):
        k = m
        for i in range(m + 1, 3):
            if abs(A[i, m]) > abs(A[k, m]):
                k = i
        piv[m] = k
        for j in range(3):
            A[m, j], A[k, j] = A[k, j], A[m, j]
        if A[m, m] == 0.0:
            return False
        d = 1.0 / A[m, m]
        for i in range(m + 1, 3):
            A[i, m] *= d
            for j in range(m + 1, 3):
                A[i, j] -= A[i, m] * A[m, j]
    return True


@njit(cache=True)
def solve(A, piv, r):
    for j in range(3):
        r[j], r[piv[j]] = r[piv[j]], r[j]
    for j in range(3):
        for i in range(j + 1, 3):
            r[i] -= A[i, j] * r[j]
    for j in range(2, -1, -1):
        r[j] /= A[j, j]
        for i in range(j):
            r[i] -= A[i, j] * r[j]


@njit(cache=True)
def norm3(v, weights):
    w = 0.0
    for j in range(3):
        s = v[j] * weights[j]
        w += s * s
    return math.sqrt(w / 3.0)


@njit(cache=True)
def adjust(Z, m, direction, steps, delta, h):
    # Matching consecutive history polynomials when the degree changes.
    u = np.zeros(7)
    u[2] = 1.0
    if direction < 0:
        d = 0.0
        for j in range(1, m - 1):
            d += steps[j]
            ratio = d / h
            for k in range(j + 2, 1, -1):
                u[k] = ratio * u[k] + u[k - 1]
        for k in range(2, m):
            for i in range(3):
                Z[k, i] -= u[k] * Z[m, i]
    else:
        s = steps[1]
        factor = 1.0
        last = 1.0
        A = 1.0
        B = 1.0
        for j in range(1, m):
            s += steps[j + 1]
            v = s / steps[1]
            factor *= v
            A += 1.0 / (j + 1)
            B += 1.0 / v
            for k in range(j + 2, 1, -1):
                u[k] = last * u[k] + u[k - 1]
            last = v
        for i in range(3):
            Z[m + 1, i] = ((A - B) / factor) * delta[i]
            for k in range(2, m + 1):
                Z[k, i] += u[k] * Z[m + 1, i]


@njit(cache=True)
def polynomial(m, h, steps, L, wait):
    L[0] = 1.0
    L[1] = 1.0
    for i in range(2, 6):
        L[i] = 0.0
    s = h
    alpha = -1.0
    beta = -1.0
    v = 1.0
    u = 1.0
    for j in range(2, m + 1):
        s += steps[j - 1]
        v = h / s
        alpha -= 1.0 / j
        if j == m:
            u = -L[1] - alpha
            beta = -L[1] - v
        else:
            u = v
        for k in range(j, 0, -1):
            L[k] += u * L[k - 1]
    A = 1.0 - beta + alpha
    B = 1.0 + m * A
    err = abs(A / (alpha * B))
    saved = abs(B * u / (L[m] * v))
    left = 1.0
    right = 1.0
    if wait == 1:
        if m > 1:
            v0 = alpha + 1.0 / m
            v1 = beta + v
            left = abs((u / L[m]) * ((1.0 - v1 + v0) / v0))
        z = h / (s + steps[m])
        v2 = alpha - 1.0 / (m + 1)
        v3 = beta - z
        right = abs(((1.0 - v3 + v2) / B) / (z * (m + 2) * v2))
    return err, saved, left, right


@njit(inline="always")
def _interpolate(Z, m, s, i):
    val = Z[m, i]
    if m >= 5:
        val = Z[4, i] + s * val
    if m >= 4:
        val = Z[3, i] + s * val
    if m >= 3:
        val = Z[2, i] + s * val
    if m >= 2:
        val = Z[1, i] + s * val
    return Z[0, i] + s * val


# A root >= 11/16 cannot reach the minimum growth factor of 1.5.
_GROWTH_FLOOR = tuple(11**d / 16**d for d in range(7))


@njit(inline="always")
def _growth(x, degree):
    if _GROWTH_FLOOR[degree] <= x <= 1024.0:
        return 1.0
    return 1.0 / (powfun(x, 1.0 / degree) + 1.0e-6)


@njit(cache=True, nogil=True)
def march(a, b, K, c, times, init, limit, samples, logdata, terminal=None, residue=-1):
    Z = np.zeros((6, 3))
    if terminal is None:
        samples[0, :] = init
    else:
        samples[0, 0] = init[2]
    Z[0, :] = init
    rhs(init, a, b, K, c, Z[1])
    h = choose_h(a, b, K, c, init, Z[1], times[0], times[1])
    for j in range(3):
        Z[1, j] *= h
    out = 1
    if residue >= 0:
        if not (abs(times[0]) <= 2.0**40 and abs(times[-1]) <= 2.0**40 and abs(init[2]) <= 2.0**128):
            return -9, 0, 0, 0, 0, 0, 0, 0.0
        out = min(residue or 10, len(times)-1)
    last = 0
    peak = 0
    at = 0
    t0 = times[0]
    matrices = np.empty((2, 3, 3))
    M, J = matrices[0], matrices[1]
    piv = np.empty(3, np.int64)
    work = np.empty((7, 3))
    w, u, f = work[0], work[1], work[2]
    fd, r, p, b0 = work[3], work[4], work[5], work[6]
    steps = np.zeros(7)
    L = np.zeros(6)
    n = 0
    t = t0
    m = 1
    lastJ = -60
    lastM = -20
    wait = 2
    past = 0.0
    prevgamma = h
    crate = 1.0
    retries = 0
    conv = 0
    hits = 0
    refactor = False
    failures = 0
    steady = 0
    bounds_ready = False
    coeff = scale = low = high = rate = gamma = 0.0
    while out < len(times) and n - last < limit:
        if not (retries or conv):
            for i in range(3):
                w[i] = 1.0 / (1.0e-10 + 1.0e-8 * abs(Z[0, i]))
        # Descending BDF prediction, unrolled for orders 1 through 5.
        for k in range(m):
            if m >= 5:
                for i in range(3):
                    Z[4, i] += Z[5, i]
            if m >= 4 and k < 4:
                for i in range(3):
                    Z[3, i] += Z[4, i]
            if m >= 3 and k < 3:
                for i in range(3):
                    Z[2, i] += Z[3, i]
            if m >= 2 and k < 2:
                for i in range(3):
                    Z[1, i] += Z[2, i]
            if k == 0:
                for i in range(3):
                    Z[0, i] += Z[1, i]
        # Equal steps at fixed order give identical coefficients after m shifts.
        if steady <= m or (wait == 1 and not bounds_ready):
            coeff, scale, low, high = polynomial(m, h, steps, L, wait)
            bounds_ready = steady >= m and wait == 1
            rate = 1.0 / L[1]
            gamma = h * rate
        gap = gamma / prevgamma
        if n == 0:
            gap = 1.0
        good = False
        for attempt in range(2):
            for i in range(3):
                u[i] = Z[0, i]
                p[i] = 0.0
            rhs(u, a, b, K, c, f)
            fresh = False
            if (
                n == 0
                or n >= lastM + 20
                or abs(gap - 1.0) > 0.3
                or retries
                or conv
                or attempt
            ):
                if n == 0 or n > lastJ + 50 or refactor or attempt:
                    mi = 1000.0 * h * 2.220446049250313e-16 * 3.0 * norm3(f, w)
                    if mi == 0.0:
                        mi = 1.0
                    for j in range(3):
                        base = u[j]
                        step = max(abs(base) * 1.4901161193847656e-8, mi / w[j])
                        u[j] = base + step
                        rhs(u, a, b, K, c, fd)
                        u[j] = base
                        for i in range(3):
                            J[i, j] = (fd[i] - f[i]) * (1.0 / step)
                    lastJ = n
                    fresh = True
                for i in range(3):
                    for j in range(3):
                        M[i, j] = (1.0 if i == j else 0.0) - gamma * J[i, j]
                # Retry on a zero pivot.
                if not lu3(M, piv):
                    break
                lastM = n
                prevgamma = gamma
                crate = 1.0
                gap = 1.0
            dprev = 0.0
            for it in range(3):
                for i in range(3):
                    r[i] = gamma * f[i] - (rate * Z[1, i] + p[i])
                solve(M, piv, r)
                if gap != 1.0:
                    for i in range(3):
                        r[i] *= 2.0 / (1.0 + gap)
                mag = norm3(r, w)
                if it > 0:
                    crate = max(0.3 * crate, mag / dprev)
                for i in range(3):
                    p[i] += r[i]
                if mag * min(1.0, crate) <= 0.1 / coeff:
                    good = True
                    break
                if it > 0 and mag > 2.0 * dprev:
                    break
                dprev = mag
                for i in range(3):
                    u[i] = Z[0, i] + p[i]
                rhs(u, a, b, K, c, f)
            if good or fresh:
                break
        refactor = not good
        # After one correction p and r have the same weighted norm.
        e = (mag if good and it == 0 else norm3(p, w)) * coeff
        if e > 1.0 or not good:
            eta = 1.0 / (powfun(6.0 * e, 1.0 / (m + 1)) + 1.0e-6)
            steady = 0
            for k in range(m):
                for j in range(m - 1, k - 1, -1):
                    for i in range(3):
                        Z[j, i] -= Z[j + 1, i]
            if not good:
                failures += 1
                conv += 1
                z = 0.25
                if conv >= 10:
                    return -4, n, hits, failures, out, peak, at, t
            else:
                hits += 1
                retries += 1
                z = max(0.1, eta)
                if retries >= 7:
                    return -3, n, hits, failures, out, peak, at, t
                if retries >= 2:
                    z = min(0.2, z)
                if retries >= 4:
                    z = 0.1
                    if m > 1:
                        adjust(Z, m, -1, steps, p, h)
                        m -= 1
                        wait = m + 1
                    else:
                        h *= z
                        wait = 10
                        rhs(Z[0], a, b, K, c, f)
                        for i in range(3):
                            Z[1, i] = h * f[i]
                        continue
            fac = z
            for k in range(1, m + 1):
                for i in range(3):
                    Z[k, i] *= fac
                fac *= z
            h *= z
            continue
        for j in range(m + 1):
            for i in range(3):
                Z[j, i] += L[j] * p[i]
        n += 1
        t += h
        if n <= len(logdata):
            logdata[n - 1, 0] = h
            logdata[n - 1, 1] = m
            logdata[n - 1, 2] = e
            for i in range(3):
                logdata[n - 1, i + 3] = Z[0, i]
            logdata[n - 1, 6] = hits
            logdata[n - 1, 7] = failures
            logdata[n - 1, 8] = t
        if n - last > peak:
            peak = n - last
            at = out
        if terminal is None:
            while out < len(times) and t >= times[out]:
                s = (times[out] - t) / h
                for i in range(3):
                    samples[out, i] = _interpolate(Z, m, s, i)
                out += 1
                last = n
        else:
            # The coarse fit needs only every tenth response. Fall back if
            # interpolation could overflow, or if the coarse step limit is hit.
            if residue >= 0:
                if not (h >= 2.0**-130 and abs(t) <= 2.0**40 and
                        abs(Z[0, 2]) <= 2.0**128 and abs(Z[1, 2]) <= 2.0**128 and
                        abs(Z[2, 2]) <= 2.0**128 and abs(Z[3, 2]) <= 2.0**128 and
                        abs(Z[4, 2]) <= 2.0**128 and abs(Z[5, 2]) <= 2.0**128):
                    return -9, n, hits, failures, out, peak, at, t
                while out < len(times) and t >= times[out]:
                    s = (times[out] - t) / h
                    samples[out, 0] = _interpolate(Z, m, s, 2)
                    out = min(out + 10, len(times) - 1) if out + 1 < len(times) else out + 1
                    last = n
            else:
                while out < len(times) and t >= times[out]:
                    s = (times[out] - t) / h
                    samples[out, 0] = _interpolate(Z, m, s, 2)
                    out += 1
                    last = n
            if out == len(times):
                for i in range(2):
                    terminal[i] = _interpolate(Z, m, s, i)
                terminal[2] = samples[out - 1, 0]
        if out == len(times):
            return 0, n, hits, failures, out, peak, at, t
        if steady < max(2, m):
            for i in range(max(2, m), 1, -1):
                steps[i] = steps[i - 1]
            steps[1] = h
        wait -= 1
        if wait == 1 and m < 5:
            for i in range(3):
                b0[i] = p[i]
            past = scale
        z = _growth(6.0 * e, m + 1)
        dn = m
        if retries or conv:
            wait = max(wait, 2)
            z = 1.0
        elif wait == 0:
            wait = 2
            if m > 1:
                cand = _growth(6.0 * (norm3(Z[m], w) * low), m)
                if cand > z:
                    z = cand
                    dn = m - 1
            if m < 5 and past != 0.0:
                rel = 1.0
                for j in range(m + 1):
                    rel *= h / steps[2]
                cc = (scale / past) * rel
                for i in range(3):
                    r[i] = p[i] - cc * b0[i]
                cand = _growth(10.0 * (norm3(r, w) * high), m + 2)
                if cand > z:
                    z = cand
                    dn = m + 1
        retries = 0
        conv = 0
        if z < 1.5:
            steady += 1
            continue
        steady = 0
        if dn != m:
            adjust(Z, m, dn - m, steps, p, h)
            m = dn
            wait = dn + 1
        z = min(z, 10.0 if n > 1 else 10000.0)
        fac = z
        for j in range(1, m + 1):
            for i in range(3):
                Z[j, i] *= fac
            fac *= z
        h *= z
    return -1, n, hits, failures, out, peak, at, t


flow = 30.0 ** (1.0 / 3.0)


def integrate(t, c, y0, a, b, K, limit=500, log=0):
    times = np.ascontiguousarray(t, dtype=float)
    state = np.ascontiguousarray(y0, dtype=float)
    if len(times) < 2 or state.shape != (3,) or not np.all(np.diff(times) > 0.0):
        raise ValueError(
            "Expected a strictly increasing clock and a three-value initial state"
        )
    samples = np.empty((len(t), 3))
    data = np.empty((log, 9))
    flag, n, hits, fails, stop, peak, at, tstop = march(
        float(a), float(b), float(K), float(c), times, state, int(limit), samples, data
    )
    return (
        samples[:stop],
        dict(
            flag=flag,
            n=n,
            retries=hits,
            conv=fails,
            stop=stop,
            peak=peak,
            at=at,
            tstop=tstop,
        ),
        data[: min(log, n)],
    )

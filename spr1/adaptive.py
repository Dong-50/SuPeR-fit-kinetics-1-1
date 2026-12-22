"""Positive powers for BDF step control. Ported from AMD win-libm with an extra log term.
Copyright (c) 2002-2019 Advanced Micro Devices, Inc. MIT, see LICENSE_AMD.txt."""

from numba import types
from numba.extending import intrinsic
import math
import numpy as np
from numba import njit
from .constants import ih, it, lh, lt, eh, et, ln, tl, k64, L64, T64


@intrinsic
def fma(typingctx, a, b, c):
    """A single binary64 rounding, including on non-Windows hosts."""
    f = types.float64
    if not (a == b == c == f):
        return None

    def emit(context, builder, signature, values):
        return builder.fma(*values)

    return f(f, f, f), emit


@njit(inline="always")
def split_head(x):
    return np.uint64(
        np.float64(x).view(np.uint64) & np.uint64(0xFFFFFFFFF8000000)
    ).view(np.float64)


@njit(cache=True)
def positive_power(x, y):
    if x <= 0.0:
        return 0.0
    if x == 1.0 or not math.isfinite(x):
        return x
    # x = 2**m * (2*Y). Approximate the normalized mantissa by bin F.
    Y, e = math.frexp(x)
    m = float(e - 1)
    j = int(512.0 * Y + 0.5) - 256
    F = 0.5 + j / 512.0
    q = F - Y
    if abs(x - 1.0) >= 0.125:
        # r approximates (F-Y)/F.  -log(1-r)=r+r**2/2+... .
        # Use Horner evaluation for the nonlinear part with full compensation.
        r1 = q * ih[j]
        r2 = q * it[j]
        r = r1 + r2
        lost = (r1 - r) + r2
        p = fma(1.0 / 7.0, r, 1.0 / 6.0)
        p = fma(p, r, 1.0 / 5.0)
        p = fma(p, r, 0.25)
        p = fma(p, r, 1.0 / 3.0)
        p = fma(p, r, 0.5)
        p = fma(p, r * r, lost)
        tail = fma(tl, m, -p) + lt[j]
        small = tail - r
    else:
        # Published near-one path with cancellation protection.
        inv = ih[j] + it[j]
        r1 = split_head(q * inv)
        r2 = fma(-r1, F, q) * inv
        a = r1 + r2
        z = a * a
        hi = fma(fma(1.0 / 7.0, a, 1.0 / 6.0), a, 0.2) * a * (z * z)
        lo = fma(0.25, a, 1.0 / 3.0) * a * z
        r = r1 + 0.5 * (r1 * r1)
        lost = (r1 - r) + 0.5 * (r1 * r1)
        rem = fma(r1, r2, 0.5 * (r2 * r2)) + r2
        p = (lo + (hi + lost)) + rem
        tail = fma(tl, m, lt[j]) - p
        small = tail - r
    head = fma(m, ln, lh[j])
    dt = tail - (r + small)
    total = head + small
    wh = split_head(total)
    wt = (((head - total) + small) + dt) + (total - wh)
    # Split product y*log(x) and reduce the exponential argument.
    yh = split_head(y)
    yt = y - yh
    ph = wh * yh
    pt = (wt * yt + yt * wh) + wt * yh
    v = ph + pt
    delta = (ph - v) + pt
    n = round(v * k64)
    idx = n % 64
    u = (fma(-float(n), L64, v) + n * T64) + delta
    a = fma(1.0 / 720.0, u, 1.0 / 120.0)
    b = fma(a, u, 1.0 / 24.0)
    c = fma(b, u, 1.0 / 6.0)
    t = fma(fma(c, u, 0.5), u, 1.0) * u
    s = t * eh[idx] + (t * et[idx] + et[idx])
    return math.ldexp(s + eh[idx], n // 64)

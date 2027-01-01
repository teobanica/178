"""Hydrostatic pressure contrast and the single-line loss test in liquid oxygen.

Run python3 -B pressure.py next to capture.py and switching.py (Python 3.9+,
standard library). Virial jumps for equal contacts are in units of their
common exchange derivative. Fields are in T, J/k_B and T in K. The calculation
concerns a Debye line present also at zero field with a field independent strength conversion,
and a resolved, reversible process as specified in the paper. All comparisons
use rational bounds, not the rounded numbers printed below.
"""
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

from capture import W
from oxygen import check
from switching import Box, thermal, transition

D = (0, 1, 3)  # s(s+1)/2


def sudden_moments():
    """Unfiltered sudden switch of two equivalent contacts, input spins 0,s."""
    for s, d in enumerate(D):
        mean = second = F(0)
        for u, v in product(range(3), repeat=2):
            weight = W[s][u][v]
            jump = D[u] + D[v] - d
            if weight:
                check((jump == 0) == (u == 0 or v == 0), "neutral channels")
            mean += weight*jump
            second += weight*jump**2
        check(mean == 4-d, "sudden mean")
        check(second == (4-d)*(F(16, 3)-d), "sudden second moment")
        print("s, mean jump, mean square", s, mean, second)


class Data(NamedTuple):
    z: Box
    H: tuple  # raw symmetric matrix, stored as (00,01,11)
    G: tuple  # normalized by total success weight Q = H[0]


def data(field, j, c):
    weights, z, _ = thermal(field, j, 77)
    H = tuple(sum(p*w*d**k for p, w, d in zip(c, weights, D))
              for k in range(3))
    G = tuple(x/H[0] for x in H)
    check((H[0]*H[2]).lo > H[1].square().hi, "positive definite matrix")
    return Data(z, H, G)


def larger(scale, left, right):
    """Certify scale * left - right positive definite by Sylvester's test.

    The off-diagonal difference may be signed. Bound its square by the
    larger squared endpoint without using nonnegative Box subtraction.
    """
    a, b, d = [(scale*x.lo-y.hi, scale*x.hi-y.lo)
               for x, y in zip(left, right)]
    return a[0] > 0 and d[0] > 0 and a[0]*d[0] > max(b[0]**2, b[1]**2)


def indefinite(scale, left, right):
    """A negative determinant certifies a strict interior eigenvalue test."""
    a, b, d = [(scale*x.lo-y.hi, scale*x.hi-y.lo)
               for x, y in zip(left, right)]
    min_square = 0 if b[0] <= 0 <= b[1] else min(b[0]**2, b[1]**2)
    return max(x*y for x in a for y in d) < min_square


def central(rows):
    a, b = rows[-41]
    for field, row in zip((55, 90), (a, b)):
        print("G entries at", field, *(x.decimal(9) for x in row.G))
    for lo, hi in ((".893986", ".893988"), ("1.417442", "1.417443")):
        x, y = F(lo), F(hi)
        if y < 1:
            check(larger(1/x, b.G, a.G) and indefinite(y, a.G, b.G),
                  "lower generalized eigenvalue")
        else:
            check(indefinite(x, a.G, b.G) and larger(y, a.G, b.G),
                  "upper generalized eigenvalue")
        print("generalized eigenvalue between", lo, "and", hi)
    time = (b.z/a.z).square()*(a.H[0]/b.H[0])
    fitted = (thermal(90, -15, 77)[2]/thermal(55, -15, 77)[2]).square()
    print("j = -41, time ratio and fitted mass ratio",
          time.decimal(9), fitted.decimal(9))
    check(fitted.lo > F("2.2387"), "fitted mass ratio")
    check(time.hi*F("1.417443") < F("2.834"), "fixed exchange loss ceiling")


def uniform(rows):
    """Enclose the continuum by monotonicity of ratios of raw sums.

    For each fixed x, x^t H90 x / (x^t H55 x) is increasing in j: increasing
    j tilts the weights toward larger spins with larger character ratios.
    The same argument applies to Z90/Z55 and Q90/Q55. Thus R=Q55/Q90
    decreases, while D2=(Z90/Z55)^2 and the raw Rayleigh ratios increase.
    """
    nodes = sorted(rows)
    R = {j: a.H[0]/b.H[0] for j, (a, b) in rows.items()}
    D2 = {j: (b.z/a.z).square() for j, (a, b) in rows.items()}
    ceiling = F("1.430")
    for l, r in zip(nodes, nodes[1:]):
        low = R[r]*D2[l]
        high = R[l]*D2[r]
        check(low.lo > F("1.769") and high.hi < F("2.182"), "tagged time")
        a, b = rows[r]
        check(larger(ceiling/R[l].hi, a.H, b.H), "tagged mass")
        print("j interval and time bounds (rounded)", l, r,
              low.decimal(8), high.decimal(8))
    check(D2[nodes[0]].lo > 1 and D2[nodes[-1]].hi < F("2.524"),
          "double singlet time")
    check(ceiling*F("2.182") < F("3.121"), "tagged loss")
    print("Uniform tagged bounds: time (1.769, 2.182), mass < 1.430, loss < 3.121")
    print("Double singlet time ceiling at -35.9:", D2[nodes[-1]].decimal(10))
    print("These ratios refer to the line itself, before reference subtraction.")


def main():
    sudden_moments()
    c = [transition(s, F(4), 160)[0] for s in range(3)]
    nodes = list(range(-49, -35)) + [F("-35.9")]
    rows = {j: (data(55, j, c), data(90, j, c)) for j in nodes}
    central(rows)
    uniform(rows)


if __name__ == "__main__":
    main()

"""Finite-time exchange of four spin-one molecules.

Run python3 switching.py beside the other scripts, Python 3.9+ (standard library).
The initial pair 12 and the final pair 13 must be singlets. Pair 24 is unrestricted.
The spin calculation uses integer Taylor coefficients and a unitary residual bound.
All subsequent estimates use rational intervals. Only decimal rendering rounds
to nearest. The comparisons use graph readings and the manuscript's specified
tolerances, which are not confidence regions.
"""

from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt
from typing import NamedTuple

from optics import INK, SWEEP, obsrows
from oxygen import check
from rearrange import zbox

GAMMA = Q("1.343428")            # g mu_B / k_B, K per tesla
HBAR = Q("7.63823")              # hbar / k_B, ps K
J = -41                         # J / k_B of the two incoming contacts, K
ETA = Q("4.23")                 # ps between attempts, distinct from transit time
MASS_SCALE = Q("0.000209228")   # s/m, multiplying m(B,-15)^2
GRID = 10**30


class Box(NamedTuple):
    """Intervals used below are nonnegative, with rational endpoints."""
    lo: Q
    hi: Q

    def __add__(self, other):
        y = point(other)
        return enclose(self.lo + y.lo, self.hi + y.hi)

    __radd__ = __add__

    def __sub__(self, other):
        y = point(other)
        return enclose(self.lo - y.hi, self.hi - y.lo)

    def __mul__(self, other):
        y = point(other)
        return enclose(self.lo * y.lo, self.hi * y.hi)

    __rmul__ = __mul__

    def __truediv__(self, other):
        y = point(other)
        check(y.lo > 0, "positive divisor required")
        return enclose(self.lo / y.hi, self.hi / y.lo)

    def square(self):
        return self * self

    def decimal(self, places):
        """Check that the entire enclosure rounds to the printed decimal."""
        scale = 10**places
        val = round(self.lo * scale)
        check(val == round(self.hi * scale), "insufficient precision")
        return f"{val // scale}.{val % scale:0{places}d}"


def point(x):
    if isinstance(x, Box):
        return x
    check(isinstance(x, (int, Q)) and x >= 0, "exact nonnegative number required")
    return Box(Q(x), Q(x))


def enclose(lo, hi):
    check(0 <= lo <= hi, "nonnegative endpoints required")
    return Box(Q((lo * GRID) // 1, GRID), Q(-((-hi * GRID) // 1), GRID))


class Block(NamedTuple):
    weights: tuple       # squared coordinate scale, W
    old6: tuple          # diagonal of 6 A_s
    new6: tuple          # 6 D_s in scaled coordinates
    final6: tuple        # 6 times the scaled final amplitude functional


# A physical column is diag(sqrt(W)) v. The Hamiltonian in v-coordinates is
# A_s + u(D_s-A_s), 0 <= u <= 1, Hermitian for the W-weighted inner product.
# For s=1,2 the initial and final projections each supply 1/sqrt(2),
# already included in final6. The final row is NOT a second spin test.
BLOCKS = (
    Block((1, 3, 5), (-24, -12, 12),
          ((0, -24, 0), (-8, -6, -10), (0, -6, -18)), (2, 6, 10)),
    Block((1, 5), (-18, 0), ((-8, -20), (-4, -10)), (2, 5)),
    Block((1, 6, 14), (-6, -12, 12),
          ((0, 24, 0), (4, 3, -7), (0, -3, -9)), (2, -3, 7)),
)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def check_block(s, block):
    w, d, b, f = block
    n = len(w)
    check(all(w[i]*b[i][j] == w[j]*b[j][i]
              for i in range(n) for j in range(n)), "weighted Hermiticity")
    check(all(sum(f[i]*b[i][j] for i in range(n)) == d[0]*f[j]
              for j in range(n)), "outgoing eigenvector")
    check(sum(Q(z*z, 36*x) for x, z in zip(w, f)) == (1 if s == 0 else Q(1,4)),
          "outgoing projection norm")


def norm_bound(w, re, im):
    """Integer upper bound for the weighted norm of a Gaussian integer vector."""
    n = sum(x*(a*a + b*b) for x, a, b in zip(w, re, im))
    return 0 if n == 0 else isqrt(n-1) + 1


def transition(s, lam, degree):
    """Return a certified probability and a bound on the final state error.

    Write lam = a/c, h = 6c, v(u) = sum p_k u^k/(k! h^k). For
    i v' = lam (A+u(D-A))v the recurrence for the Gaussian integers is
    p_{k+1} = -i a [6 A p_k + k h 6(D-A) p_{k-1}].
    """
    w, d, b, f = block = BLOCKS[s]
    check_block(s, block)
    a, h = lam.numerator, 6*lam.denominator
    check(a >= 0 and degree >= 1, "bad expansion parameters")

    def change(v):
        return [dot(row, v) - z*x for row, z, x in zip(b, d, v)]

    def step(v, prev, k):
        return [a*(z*x + k*h*y) for z, x, y in zip(d, v, change(prev))]

    # Sum vectors have the current common denominator k! h^k.
    re = [1] + [0]*(len(w)-1)
    im = prev_re = prev_im = [0]*len(w)
    total_re, total_im, den = re, im, 1
    for k in range(degree + 1):
        next_re = step(im, prev_im, k)
        next_im = [-v for v in step(re, prev_re, k)]
        if k == degree:
            break
        prev_re, prev_im, re, im = re, im, next_re, next_im
        factor = (k+1)*h
        den *= factor
        total_re = [factor*t + x for t, x in zip(total_re, re)]
        total_im = [factor*t + y for t, y in zip(total_im, im)]

    # The defect of the polynomial solution has only powers N and N+1.
    # Integrate each norm on [0,1]. Unitarity bounds the final state error
    # by that integral. The projected exact amplitude has modulus at most 1.
    defect = (Q(norm_bound(w, next_re, next_im), (degree+1)*h*den)
              + Q(a*norm_bound(w, change(re), change(im)), (degree+2)*h*den))
    prob = Q(dot(f, total_re)**2 + dot(f, total_im)**2, (6*den)**2)
    radius = defect*(2 + defect)
    return enclose(max(0, prob-radius), min(1, prob+radius)), defect


@lru_cache(None)
def exponential(x):
    """Taylor bounds for exp(x) followed by outward rounding."""
    if x < 0:
        return point(1) / exponential(-x)
    check(x < 10, "Taylor range")
    term = total = Q(1)
    for k in range(1, 51):
        term *= x/k
        total += term
    return enclose(total, total + term*x/51/(1-x/52))


def pi_box():
    def atan_inv(m):
        v = sum(Q((-1)**i, (2*i+1)*m**(2*i+1)) for i in range(24))
        return enclose(v, v+Q(1, 49*m**49))
    return 16*atan_inv(5) - 4*atan_inv(239)


@lru_cache(None)
def thermal(field, j, temp):
    """Nine sublevels, grouped by the dimer spin. Return Z and polarization."""
    weights = []
    numerator = point(0)
    for s in range(3):
        def weight(m):
            return exponential((s*(s+1)*j + GAMMA*field*m)/temp)
        weights.append(sum(weight(m) for m in range(-s, s+1)))
        if field:
            for m in range(1, s+1):
                numerator += m*(weight(m) - weight(-m))
    z = sum(weights)
    lo, hi = zbox(field, j, temp)
    check(z.lo <= lo <= hi <= z.hi, "cross-check with dimer partition bounds")
    return weights, z, numerator/(2*z)


def predict(field, probabilities, pi):
    """Times in ps, mass in s/m, h dimensionless and A in 10^-15 s^2/m."""
    weights, z, _ = thermal(field, J, 77)
    rate_weight = dot(probabilities, weights)
    time = ETA*z.square()/rate_weight
    intensity = thermal(0, J, 79)[1]/thermal(field, J, 79)[1]
    mass = MASS_SCALE*thermal(field, -15, 77)[2].square()
    omega = Q("0.000076")*pi
    d = 1000*mass/(1+(omega*time).square())
    drop = d/(1+d)
    loss = 11 + 4*pi.square()*time*d
    conditional = rate_weight/z
    both = probabilities[0]/rate_weight
    return time, intensity, drop, loss, conditional, both, rate_weight


def compare(probabilities):
    pi = pi_box()
    print("B   t77(ps)      I79         100h        A         q77        both/success")
    rows = {}
    for field in [b for b, _, _ in SWEEP] + [45, 120, 138, 140]:
        rows[field] = predict(field, probabilities, pi)
        time, intensity, drop, loss, conditional, both, _ = rows[field]
        print(f"{field:3d}", *(x.decimal(7) for x in
                              (time, intensity, 100*drop, loss, conditional, both)))

    max_h = max_i = Q(0)
    margins = []
    for (field, h, _), optical_rows in zip(SWEEP, obsrows):
        _, intensity, drop, loss, *_ = rows[field]
        # All comparisons are against unrounded intervals, including at 55 T.
        if field == 90:
            lower, upper = Q(185), Q(230)
        else:
            lower, upper = [(Q("423.5")-r)/Q("1.246") for r in reversed(INK[field])]
        margins.extend((loss.lo-lower, upper-loss.hi))
        h0 = Q(str(h))
        max_h = max(max_h, drop.hi-h0, h0-drop.lo)
        for u, v in optical_rows[:2]:
            center = Q(553-u-v, 268)
            max_i = max(max_i, intensity.hi-center, center-intensity.lo)
    check(len(margins) == 16 and min(margins) > 0, "loss intervals")
    check(max_h < Q(".00152"), "velocity drop")
    check(max_i < Q(".086"), "blue optical midpoints")
    check(min(margins) > Q(".3526"), "minimum loss margin")
    print("All 8 fields pass: errors in 100h < .152 and I < .086, loss margin > .3526")
    # At common temperature t I^2 is proportional to the inverse rate weight.
    ratio = rows[55][-1] / rows[90][-1]
    print("Matched t I^2 ratio 90/55 at 77 K", ratio.decimal(12))
    check(ratio.hi < Q(".87564") and Q(".87564")*Q(1011,989)**6 < 1,
          "fixed predictions separated at relative error .011")
    check(all(rows[b][5].hi < Q(3,4) for b,_,_ in SWEEP),
          "over a quarter of successes lack the other singlet")


def main():
    print("Linear exchange pulse, lambda=4, degree 160")
    c = []
    for s in range(3):
        p, err = transition(s, Q(4), 160)
        check(err < Q(1, 10**21), "insufficient Taylor degree")
        sudden, _ = transition(s, Q(0), 1)
        check(sudden.lo <= Q(1, 9) <= sudden.hi, "sudden switch")
        print("s", s, "C", p.decimal(18), "state error < 1e-21")
        c.append(p)
    print("Transit duration at K=82 K (ps)", point(4*HBAR/82).decimal(9))
    compare(c)
    print("K=100 K, duration in ps, C0 (degree 480)")
    for duration in ("0", ".08", ".16", ".25", ".30", ".40", ".55", "1"):
        p, err = transition(0, 100*Q(duration)/HBAR, 480)
        check(err < Q(1, 10**21), "duration series precision")
        print(duration, p.decimal(12))


if __name__ == "__main__":
    main()

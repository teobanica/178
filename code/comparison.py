"""One or two new singlets under two interpretations of the acoustic graph.

Run python3 -B comparison.py next to switching.py and the companion scripts.
Python 3.9+ standard library only. The graph intervals are deterministic
sensitivity tests. The fits share J, the strength law and optical readings
within each convention. The two conventions use different calibrations.
All inequalities use outward rational enclosures before decimal display.
"""

from fractions import Fraction as Q

from optics import INK, SWEEP, obsrows
from oxygen import check
from switching import dot, pi_box, point, thermal, transition

J = -41                 # J/k_B in K for the kinetic and optical pairs
J_FAST = -15            # J/k_B in K for the fast pairs
PI = pi_box()
OMEGA = Q("0.000076") * PI   # 38 MHz, radians per ps
FACTOR = 4 * PI.square()
# Convention, amplitude coefficient in s/m, single eta and double theta in ps.
# For double selection, theta includes division by the conversion probability.
CASES = (
    ("velocity", Q(".000209228"), Q("4.23"), Q("3.08")),
    ("phase", Q(".000193"), Q("4.56"), Q("3.31")),
)


def loss_bounds(field):
    if field == 90:
        return Q(185), Q(230)
    return tuple((Q("423.5") - r) / Q("1.246") for r in reversed(INK[field]))


def data_time(h, loss, mode):
    """Time from the measured excess assuming no separate fast increment."""
    h = Q(str(h))
    d = h / (1-h) if mode == "velocity" else h
    return point(loss-11) / (FACTOR*d)


def acoustic(t, mass, mode):
    """Return the graph coordinate and loss in units of 10^-15 s^2/m."""
    d = 1000*mass / (1 + (OMEGA*t).square())
    h = d / (1+d) if mode == "velocity" else d
    return h, 11 + FACTOR*t*d


def compare(c, mode, scale, eta, theta):
    t1, t2 = [data_time(h, loss, mode)
              for _, h, loss in (SWEEP[0], SWEEP[-1])]
    print(mode, "nominal inferred times (ps), 55 and 90 T, and their ratio")
    print(t1.decimal(8), t2.decimal(8), (t2/t1).decimal(8))
    print("B   I79     t_one   t_both  100h_one 100h_both   A_one    A_both")
    max_h, max_i, margins = [], [], []
    check(len(SWEEP) == len(obsrows) == 8, "eight graph rows")
    for (field, h0, _), optical_rows in zip(SWEEP, obsrows):
        weights, z, _ = thermal(field, J, 77)
        intensity = thermal(0, J, 79)[1] / thermal(field, J, 79)[1]
        mass = scale * thermal(field, J_FAST, 77)[2].square()
        times = eta*z.square()/dot(c, weights), theta*z.square()
        drops, losses = zip(*(acoustic(t, mass, mode) for t in times))
        print(f"{field:2d}", *(v.decimal(5).rjust(9) for v in
                            (intensity, *times, 100*drops[0], 100*drops[1], *losses)))
        h0 = Q(str(h0))
        for h in drops:
            max_h.append(max(h.hi-h0, h0-h.lo))
        lo, hi = loss_bounds(field)
        for loss in losses:
            margins.append(min(loss.lo-lo, hi-loss.hi))
        for u, v in optical_rows[:2]:
            center = Q(553-u-v, 268)
            max_i.append(max(intensity.hi-center, center-intensity.lo))
    check(len(max_i) == 16 and max(max_i) < Q(".086"), "blue midpoints")
    h_limit, margin = ((".00152", ".3526") if mode == "velocity"
                       else (".00157", ".59"))
    check(max(max_h) < Q(h_limit), "acoustic graph coordinate")
    check(min(margins) > Q(margin), "attenuation trace including 55 T")
    print("Certified errors in h <", h_limit, "and I < .086, loss margin >", margin)


def one_pair_threshold():
    """Critical tolerance on h with the tight losses and blue midpoints.

    The largest allowed j is fixed by the lower limit for the blue up-sweep
    at 80 T. At that j the lower time at 85 T divided by Z85 meets the upper
    time at 55 T divided by Z55. The 85/55 partition ratio increases with j.
    Certify both scalar roots by bracketing and all slack inequalities over
    the resulting rectangle. No statistical confidence level is assumed.
    """
    jl, jr = Q("-39.01570909"), Q("-39.01570908")
    el, er = Q(".00476274"), Q(".00476275")

    def interval(field, nominal, eps, j):
        lo, hi = loss_bounds(field)
        z = thermal(field, j, 77)[1]
        h = Q(str(nominal))
        return (data_time(h+eps, lo, "velocity")/z,
                data_time(h-eps, hi, "velocity")/z)

    def optical(b, j):
        return thermal(0, j, 79)[1]/thermal(b, j, 79)[1]

    def extrema(eps, j):
        return {b: interval(b, h, eps, j) for b, h, _ in SWEEP}

    for (b, _, _), optical_rows in zip(SWEEP, obsrows):
        low, high = optical(b, jr), optical(b, jl)
        for k, (u, v) in enumerate(optical_rows[:2]):
            center = Q(553-u-v, 268)
            a, d = center-Q(".10"), center+Q(".10")
            if b == 80 and k == 0:
                check(low.hi < a < high.lo and high.hi < d, "active optical root")
            else:
                check(a < low.lo and high.hi < d, "other optical bounds")
    # At el the acoustic ratio is too high even for jr. At er it is
    # already small enough for jl, bracketing the crossing at the true j.
    left, right = extrema(el, jr), extrema(er, jl)
    check(left[85][0].lo > left[55][1].hi, "epsilon lower bound")
    check(right[85][0].hi < right[55][1].lo, "epsilon upper bound")
    # The upper time at 55 divided by Z increases with eps, decreases with j.
    tl, tr = left[55][1].lo, right[55][1].hi
    check(Q("10.2562") < tl < tr < Q("10.2563"), "critical spacing")
    tight = extrema(el, jl)
    for b in tight:
        if b != 85:
            check(tight[b][0].hi < tl, "slack lower constraint")
        if b != 55:
            check(left[b][1].lo > tr, "slack upper constraint")
    print("Midpoints, tight losses: one-pair critical tolerance in", float(el), float(er))
    for (field, h, _), optical_rows in zip(SWEEP, obsrows):
        a, b = interval(field, h, Q(".003"), J)
        if field == 55:
            b = data_time(Q(str(h))-Q(".003"), 60, "velocity")/thermal(field, J, 77)[1]
        check(a.hi < Q("11.24") < b.lo, "wider 55 T upper bound")



def main():
    c = [transition(s, Q(4), 160)[0] for s in range(3)]
    for case in CASES:
        compare(c, *case)
    one_pair_threshold()


if __name__ == "__main__":
    main()

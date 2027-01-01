"""Fast elasticity and the two-frequency tests of Section 12.

Run python3 -B elasticity.py beside switching.py (Python 3.9+, stdlib).
Use unrounded model predictions at matched temperature, not observed data.
Times are in ps and angular frequencies in radians per ps. A is normalized
loss in 10^-15 s^2/m. Computations use outward rational interval bounds or
exact fractions. Numbers in the table are rounded only for display.
"""

from fractions import Fraction as Q

from optics import SWEEP
from oxygen import check
from switching import J, pi_box, point, predict, thermal, transition


def readings():
    pi = pi_box()
    probabilities = [transition(s, Q(4), 160)[0] for s in range(3)]
    rows = []
    for field, _, _ in SWEEP:
        t, _, drop, loss, _, _, weight = predict(field, probabilities, pi)
        intensity = thermal(0, J, 77)[1] / thermal(field, J, 77)[1]
        rows.append((field, t*intensity.square(), weight, t, loss-11,
                     drop/(point(1)-drop)/1000))
    check(len(rows) == 8 and rows[0][0] == 55 and rows[-1][0] == 90, "fields")
    check(all(a[1].lo > b[1].hi for a, b in zip(rows, rows[1:])), "decreasing")
    print("B   t* I77^2 (ps)   Q55/QB       minimum fast fraction (%)")
    for field, product, weight, *_ in rows:
        ratio = rows[0][2]/weight
        other = product/rows[0][1]
        check(ratio.hi >= other.lo and ratio.lo <= other.hi, "ratio identity")
        fraction = point(0) if field == 55 else point(1) - ratio
        print(field, product.decimal(7), ratio.decimal(8), (100*fraction).decimal(4))
    y = rows[0][2]/rows[-1][2]
    check(Q(".124360") < 1-y.hi < 1-y.lo < Q(".124361"), "fast fraction")
    print("Minimum instantaneous increment at 90 T (s/m)", ((point(1)-y)*rows[-1][5]).decimal(12))
    check((Q(1011, 989)**6)*y.hi < 1, "1.1 percent test, no fast increment")
    return y, rows[-1][3], rows[-1][4]


def bands():
    y, t, excess = readings()
    T = t/y
    pi = pi_box()
    omega = Q(".000076")*pi
    freq = point(1000)/(2*pi*T)
    print("t*90 (ps), T (ps), probe frequency (GHz)",
          t.decimal(8), T.decimal(8), freq.decimal(9))
    check(freq.decimal(3) == "2.629" and T.decimal(2) == "60.54", "probe")
    r2 = (omega*T).square()
    cap = (1+r2)/2
    tagged = (1+(omega*t).square())/(1+y.square())
    print("At probe, lossless fast cap and single line", cap.decimal(9), tagged.decimal(9))
    check(cap.hi < Q(".50011") and tagged.decimal(5) == "0.56610", "probe ratios")
    other = Q(".000420")*pi
    check((other*T).hi < 1, "low branch")
    factors = [(1+(omega*u).square())/(1+(other*u).square()) for u in (T, t)]
    print("At 210 MHz", *(z.decimal(9) for z in factors))
    check([z.decimal(5) for z in factors] == ["0.99387", "0.99529"], "210 MHz")
    c = point(1)/T
    one = point(1)
    q = ((one-y)*c/(1+c.square())+(y-c)/2)/(y*(one-c))
    limit = r2+(one-r2)*q
    gap = (tagged-limit)*excess
    length = point(10)/freq.square()   # 1/(100*10^-15*f_Hz^2) in micrometers
    check(Q(103, 97)**2 < Q(".56610")/Q(".50130") < tagged.lo/limit.hi,
          "three percent discrimination with fixed inputs")
    print("1 ps fast cap, gap in loss units, 100-unit decay length in micrometers",
          limit.decimal(9), gap.decimal(5), length.decimal(6))
    check(limit.hi < Q(".50130") and gap.decimal(2) == "12.65"
          and length.decimal(2) == "1.45", "fast cap, gap and length")


def moment_examples():
    """Recover the transformed moments for one and two lines exactly."""
    r, F = Q(1, 6), Q(3, 10)
    for lines in (((Q(2), Q(3)),), ((Q(1, 3), Q(4)), (Q(3), Q(2)))):
        def observed(x):
            # Variables (u, mass) with u = Omega*tau. Return D and Omega*L.
            return [F*(k == 0) + sum(m*u**k/(1+x*x*u*u) for u, m in lines)
                    for k in (0, 1)]
        d, l = observed(r)
        D, L = observed(Q(1))
        b = 1-r*r
        h, m1, m2, m3 = (D-r*r*d)/b, (L-r*r*l)/b, (d-D)/b, (l-L)/b
        expected = [sum(m*u**k/((1+r*r*u*u)*(1+u*u)) for u, m in lines)
                    for k in range(4)]
        check(expected == [h-F, m1, m2, m3], "moment transform")
        H, delta = h-m1*m1/m2, m1*m3-m2*m2
        if len(lines) == 1:
            check(delta == 0 and H == F and m2/m1 == lines[0][0], "single atom")
        else:
            check(delta > 0 and 0 <= F < H, "two distinct positive atoms")
    print("One- and two-line moment examples verified.")


if __name__ == "__main__":
    bands()
    moment_examples()

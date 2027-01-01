"""Temperature and lower-field checks for liquid oxygen, Python 3.9+.

Run python3 -B temperature.py beside switching.py and the companion scripts.
Graph readings are deterministic test inputs, not confidence intervals.
The optional argument is an RGB rendering (1187 x 1536) of arXiv:2109.05189
page 4, for checking the row extraction only. This option needs Pillow.
"""
import sys
from fractions import Fraction as Q
from math import isqrt

from oxygen import check
from switching import (Box, ETA, J, MASS_SCALE, dot, pi_box, point, thermal,
                       transition)

# Fig. 3(a). Approximate speeds read near the left ends of the curves.
SPEED = {55: 1182, 62: 1130, 66: 1102, 71: 1060, 77: 1000, 84: 957, 89: 915}

# Fig. 4, B in T, row counts and sums in zero-based screen coordinates.
# Magenta 210 MHz for B <= 40, blue 132 MHz otherwise.
ROWS = {20: (9, 3537), 25: (9, 3519), 30: (9, 3492), 35: (9, 3450),
        40: (13, 4914), 45: (10, 3699), 50: (11, 3963)}


def extract(path):
    """Report the same statistics for another rendering, if provided."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    check(im.size == (1187, 1536), "expected screenshot of 1187 x 1536")
    for field in ROWS:
        x = round(Q("197.5")+Q("3.49")*field)
        rows = []
        for i in range(x-1, x+2):
            for y in range(330, 407):
                red, green, blue = im.getpixel((i, y))
                magenta = red-green > 70 and blue-green > 60
                cyan = blue-red > 60 and green-red > 25
                if (magenta if field <= 40 else cyan):
                    rows.append(y)
        print("Raster", field, "count and sum", len(rows), sum(rows),
              "stored", ROWS[field])


def law(temp, j):
    _, z, m = thermal(55, j, temp)
    return m.square() if j == -15 else m.square()/z


def temperature():
    L, U = Q(34, 966), Q(45, 955)
    print("B = 55 T, T in K, zero-frequency predictions 100h")
    print("T", *SPEED)
    for j in (-15, -48):
        values = {t: v*law(t, j) for t, v in SPEED.items()}
        d = [Q(1, 24)*v/values[77] for v in values.values()]
        print("J/k_B", j, *( (100*x/(1+x)).decimal(2) for x in d))
        C = values[89]/values[55]
        print("C", C.decimal(9))
        # Velocity reading, two cold frequency pairs; then linear phase.
        for k, R in ((6, U/L), (2, U/L), (6, Q(45, 34))):
            e = point(1) - C*((k*k-1)*R/(k*k-R))
            check(1 < R < k and 0 < e.lo < e.hi < (k-R)/(k-1), "sharp case")
            print("k, R", k, R, "infimum", e.decimal(9),
                  "coupling ratio", (point(1)/(point(1)-e)).decimal(8))


def square_root(x):
    def lower(q):
        return isqrt(q.numerator*10**40//q.denominator)
    return Box(Q(lower(x.lo), 10**20), Q(lower(x.hi)+1, 10**20))


def low_field():
    pi = pi_box()
    probabilities = [transition(s, Q(4), 160)[0] for s in range(3)]
    s1 = s2 = gap = point(0)
    # Alternative digitization supplied with the report, higher magnification.
    alt = [Q(t) for t in ("14.8", "16.4", "19.0", "22.4", "27.0", "33.6", "41.9")]
    alt_gap = point(0)
    print("B (T), f (MHz), graph, one singlet, double singlet")
    for b, (count, total) in ROWS.items():
        f = 210 if b <= 40 else 132
        reading = (Q("410.5")-Q(total, count))/Q("1.208")
        a = round(reading, 1)
        weights, z, _ = thermal(b, J, 77)
        times = ETA*z.square()/dot(weights, probabilities), Q("3.08")*z.square()
        mass = MASS_SCALE*thermal(b, -15, 77)[2].square()

        def value(t, freq):
            return 11 + 4000*pi.square()*mass*t/(1+(2*pi*t*Q(freq, 10**6)).square())

        x, y = [value(t, f) for t in times]
        print(b, f, point(a).decimal(1), x.decimal(6), y.decimal(6))
        check(x.lo > y.hi and y.lo > a, "ordering on these seven readings")
        for t in times:
            check((value(t, 38)-value(t, f)).hi < Q(".017"), "frequency change")
        s1 += (x-a).square()
        s2 += (y-a).square()
        gap += x-y
        alt_gap += (x-y)*(x+y-2*alt[(b-20)//5])
    rms = [square_root(s/len(ROWS)) for s in (s1, s2)]
    tie = (s1-s2)/(2*gap)
    print("Root mean square errors", *(r.decimal(8) for r in rms))
    print("First tie at tolerance", tie.decimal(8),
          "second digitization", (alt_gap/(2*gap)).decimal(8))
    check(tie.lo > Q("2.32") and tie.hi < Q("2.34"), "tie")
    check(Q("33.6")-Q("1.5") > (Q("423.5")-384)/Q("1.246"), "45 T discrepancy")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(sys.argv[1])
    temperature()
    low_field()


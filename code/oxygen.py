"""Numerical examples for On acoustic properties of liquid oxygen in magnetic fields.

Run with Python 3.9 or later, standard library only. All data below are explicit
illustrative inputs. Source: T. Nomura et al., Phys. Rev. B 104 (2021), 224423,
Figs. 3 and 4 and Tables I and II. The field sweep uses coarse graph readings.
See the manuscript for the references and conditions of each comparison.
The speed/loss pairing and hypothetical error intervals are model assumptions.
No data are downloaded. The formulas use amplitude, not intensity, attenuation.
"""
from fractions import Fraction as F
from math import asinh, cosh, exp, hypot, log, pi, sinh, sqrt


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def close(x, y, tol=1e-9):
    check(abs(x - y) <= tol * max(abs(x), abs(y), 1e-20), (x, y))


def K(t):
    return 1 / (1 - 1j * t)


def hyper(r):
    return (r + 1 / r) / 2, (r - 1 / r) / 2


def factor(d, p, q):
    return exp(2 * asinh(hypot(d, q - p) / (2 * sqrt(p * q))))


def single(d, p, q):
    """Single matched pair from the disk boundary, in scaled times."""
    r = factor(d, p, q)
    u = (q - p / r) / d
    t = r * u
    mass = p / K(t).imag
    close(mass * K(t).imag, p)
    close(mass * K(u).imag, q)
    close(mass * (K(u) - K(t)).real, d)
    return r, t, u, mass


def minimum(d, p, q, r):
    """Unmatched mass and normal vector for r below full matching."""
    check(d > q - p > 0 and 1 <= r < factor(d, p, q), "outside hypotheses")
    c, s = hyper(r)
    if q >= c * p:
        g = (d * d + p * p + q * q - 2 * c * p * q) / (d + s * p)
        a = (d - g / 2) / (s * p + g / 2)
        h = (q - c * p) / (s * p + g / 2)
    else:
        z = sqrt(2 * c * p * q - p * p - q * q)
        g, a, h = d - z, z / (s * p), (q - c * p) / (s * p)
    close(a * a + h * h, 1)
    k = (1 + complex(a, h)) / 2 if h >= 0 else 1.0
    m = (1 + a) / 2 if h >= 0 else a
    close(a * d + h * q, (s + c * h) * p + m * g)
    u = (1 + h) / a if r > 1 else 1.0
    t = r * u
    check(t >= 1 - 1e-12, "initial time")
    mass = p / K(t).imag
    final = mass * K(u) + g * k
    close(final.real - mass * K(t).real, d)
    close(final.imag, q, tol=1e-8)
    return g


def interval_check():
    """Exact rational comparisons in Section 5, using the printed bounds on pi."""
    pi_lo, pi_hi = F(31415926, 10**7), F(31415927, 10**7)
    freq = F(38, 10**9)
    P = freq * 13 / (2 * pi_lo)
    Q = freq * 230 / (2 * pi_lo)
    Plo = freq * 13 / (2 * pi_hi)
    Qlo = freq * 230 / (2 * pi_hi)

    def gain(x, y):
        return F(8, 101000) - max((F(210, 38) - F(38, 210)) * x,
                                   (F(38, 20) - F(20, 38)) * y) / 2

    low, high = gain(P, Q), gain(Plo, Qlo)
    check(low > F(78252, 10**9), "increase lower bound")
    ratio = F(13, 230) + F(230, 13)
    check(low**2 / (P * Q) + ratio > 56008 + F(1, 56008), "lower factor")
    check(high**2 / (Plo * Qlo) + ratio < 56009 + F(1, 56009), "upper factor")
    a = low - F(752, 10**7)
    check(a > 0 and a**2 > (100 + F(1, 100)) * P * Q - P**2 - Q**2,
          "unmatched lower bound")
    print("Rational comparisons passed. Minimum d in s/m >=", float(low))


def stability_check():
    """Check both branches and the change of exponent on synthetic spectra."""
    from math import atan2, cos, sin
    r, p, d, x = 4.0, 1.0, 5.0, 2.0
    c, s = hyper(r)
    for q in (1.5, c, 3.0):
        g = minimum(d, p, q, r)
        if q >= c:
            theta = atan2(q - c, d - g / 2)
        else:
            theta = atan2(q - c, d - g)
        costs = []
        for dz in (0.001, 0.0005):
            phi = theta - dz
            u = (1 + sin(phi)) / cos(phi)
            t = r * u
            m = p / K(t).imag
            b = x - p / t
            residual = complex(x + d, q) - b - m * K(u)
            v = residual.imag / residual.real
            check(v > 0 and b >= 0, "positive construction")
            G = abs(residual)**2 / residual.real
            close(b + m * K(t), complex(x, p))
            close(b + m * K(u) + G * K(v), complex(x + d, q))
            costs.append(G - g)
        exponent = log(costs[0] / costs[1]) / log(2)
        check(abs(exponent - (1 if q < c else 2)) < 0.02, "perturbation")
        print("Synthetic loss ratio", q, "cost exponent in angular displacement", exponent)


def relaxed_check():
    """Section 5, including both branches of the constrained gain calculation."""
    bound = F(10, 9579) - F(1, 980)
    check(bound > F(235, 10**7), "equilibrium lower bound")
    print("Conservative equilibrium lower bound, s/m", float(bound))
    x, p, R = 2., 1., 4.
    for C in (2., 4., 8.):
        a = R*p/C
        eta = 1e-8
        if a >= 1:
            law = [(a, 1.)]
            phi = a*a/(1+a*a)
        else:
            law = [(eta, (1-a)/(1-eta)), (1., (a-eta)/(1-eta))]
            phi = a/2
        lines = [(R/U, C*w/(1-K(R/U).real)) for U, w in law]
        z = sum(m*K(t) for t,m in lines)
        b = x-z.real
        check(b >= 0, "relaxed construction background")
        close(z.imag, p)
        close(b+sum(m for t,m in lines), x+C)
        gain = sum(m*(K(t/R)-K(t)).real for t,m in lines)
        close(gain, C*(1-R**-2)*phi, tol=1e-7)
        print("Scaled mean and real gain", a, gain)


# Deliberately rounded scenarios from the 77 K curves, Figs. 3 and 4 of [N].
# Field (T), fractional speed drop, normalized attenuation in 1e-15 s^2/m.
# 55 is a working ordinate at 55 T. 45 to 60 is the illustrative sensitivity range.
SWEEP = [(55,.040,55), (60,.045,65), (65,.052,78), (70,.058,97),
         (75,.065,118), (80,.072,143), (85,.079,174), (90,.085,205)]
SCALE = 38e-9/(2*pi)
REAL = 1/915-1/1000


def physical(B, h, A):
    # Quadratic density EXTRAPOLATION normalized to Eq. (4) discussion in [N].
    rho_ratio = 1-.028*(B/90)**2
    correction = rho_ratio*(1-h)**3
    return rho_ratio*(1-h)**2, 11/correction, A*correction/11


def transport():
    # Nomura Table II. Viscosities in mPa s, kappa and cp in SI units.
    low = (.282, .279, 1.678, .167, 1670)
    high = (.245, .212, 1.687, .163, 1680)
    f = (77-75.4)/(80.1-75.4)
    shear, bulk, gamma, k, cp = (s+f*(t-s) for s,t in zip(low,high))
    terms = [4*shear/3, bulk, 1e3*(gamma-1)*k/cp]
    total = sum(terms)
    # Stewart, Jacobsen and Wagner (1991), Table 10, saturated liquid.
    rho = 37.644*31.9988
    print('Zero field density, dissipative terms, sum',rho,terms,total)
    print('A from interpolated data at v=1011 and 1000',
          [1e12*2*pi**2*total/(rho*v**3) for v in [1011,1000]])
    print('Mechanical rate in inverse seconds',rho*1011**2*1e3/sum(terms[:2]))
    shares = [e/total for e in terms]
    print('Dissipative fractions', shares)
    close(sum(shares), 1)
    # Nomura et al. (2019), Fig. 4, 50 T. The density is extrapolated.
    shear_ratio = .971**2/.991
    print('Shear ratio, predicted total ratio if only shear varies',
          shear_ratio,1+shares[0]*(shear_ratio-1))
    for B,h,A in [(50,.03,40),(50,.03,50),(55,.04,45),(55,.04,50),(55,.04,55),
                  (55,.04,60),(90,.085,205)]:
        M, fixed, H = physical(B,h,A)
        shear_change = shear_ratio if B == 50 else 1
        apparent_bulk = (H-shares[0]*shear_change-shares[2])/shares[1]
        print('B, A, M/M0, fixed A, H/H0, bulk proxy, share from prefactor',
              B,A,M,fixed,H,apparent_bulk,(fixed-11)/(A-11))
        close(fixed*H,A)


def zeeman(B,T=77):
    # [N], Eqs. (8)-(9), with g=2. mu_B/k_B rounded in K/T.
    return 2*sinh(.671714*B/T)**2


def depleted(B,J=-15,T=77):
    a = exp(2*J/T)
    y = zeeman(B,T)
    Z0,C,D = 1+3*a+5*a**3, 2*a+10*a**3, 4*a**3
    E = (C+D*y)*y
    # Compare with the direct sum over total spin 0,1,2.
    Z = sum(a**(S*(S+1)//2)*exp(2*.671714*B*m/T)
            for S in range(3) for m in range(-S,S+1))
    close(Z,Z0+E)
    check(C*C-D*Z0>0, 'concavity')
    return E/(Z0+E)


def magnetic():
    ratio = zeeman(90)/zeeman(55)
    line = depleted(90)/depleted(55)
    print('Dimer ceiling and single exchange ratio',ratio,line)
    for B in (55,70,80,90):
        print('Field, Zeeman coordinate, singlet depletion',B,zeeman(B),depleted(B))
    for J in (-500,-100,-50,-15,0,20):
        check(depleted(90,J)/depleted(55,J)<ratio,'singlet bound')
    for A0 in (45,50,55,60):
        for A1 in (185,205):
            raw = (A1-11)/(A0-11)
            eff = (physical(90,.085,A1)[2]-1)/(physical(55,.04,A0)[2]-1)
            print('A55, A90, raw and corrected ratios, raw residual share, required coupling ratio',
                  A0,A1,raw,eff,1-ratio/raw,raw/line)
    for a0 in (11, 19.04):
        e90 = physical(90, .085, a0 + 194)[2]*11/a0 - 1
        e55 = physical(55, .040, a0 + 44)[2]*11/a0 - 1
        print('A0(38), ratio of corrected excesses', a0, e90/e55)
    loss = .005*38e6**2*1e-15
    p55, p90 = exp(-loss*44), exp(-loss*194)
    delta = (ratio*log(p55)-log(p90))/(1+ratio)
    close(delta,loss*(194-44*ratio)/(1+ratio))
    close(p90*exp(delta), (p55*exp(-delta))**ratio)
    print('P55, P90, singlet P90 limit, log amplitude error threshold',
          p55,p90,p55**ratio,delta)
    print('Raw A90 ceiling with A55<=60', 11+49*ratio)
    for B,h,A in SWEEP[:-1]:
        raw = 194/(A-11)
        print('B to 90 T: ratio, ceiling, A(B) required at equality',
              B,raw,zeeman(90)/zeeman(B),11+194*zeeman(B)/zeeman(90))
    print('Three-field slopes in y',
          (97-55)/(zeeman(70)-zeeman(55)),(205-97)/(zeeman(90)-zeeman(70)))
    print('Equal-temperature ceiling at 75, 77, 80 K',
          [zeeman(90,T)/zeeman(55,T) for T in (75,77,80)])


def sweep():
    print('Field, drop, A, phase delay in us, amplitude ratio, tau in ps, GHz, R/1000')
    for B,h,A in SWEEP:
        d = h/(1000*(1-h))
        tau = (A-11)*1e-15/(4*pi**2*d)
        shift = factor(d,SCALE*11,SCALE*A)
        print(B,h,A,d*5000,exp(-.005*38e6**2*(A-11)*1e-15),tau*1e12,
              1e-9/(2*pi*tau),shift/1000)
        close((1/1000+d)*1000*(1-h),1)
    for A in [45,50,55,60]:
        tau55 = (A-11)*1e-15/(4*pi**2*(1/960-1/1000))
        tau_late = (205-A)*1e-15/(4*pi**2*(1/915-1/960))
        print('A55, first and last interval mean in ps, late GHz',
              A,tau55*1e12,tau_late*1e12,1e-9/(2*pi*tau_late))
    tau = 194e-15/(4*pi**2*REAL)
    print('Fast modes: time ps, share of excess, absolute A contribution, total fraction bound')
    for ps in (.16,.2,.5,.8,1,10):
        frac = ps*1e-12/tau
        print(ps,frac,frac*194, min(1.,ps*1e-12*4*pi**2/(205e-15*915)))
    for f in [38,132,210,1000,3000]:
        a = 2*pi*f*1e6*tau
        r = 38/f
        upper = r**2+(1-r**2)*(1/(1+a*a) if a<=1 else .5/a)
        print('MHz, sharp relative bound, one line, maximal excess A',
              f,upper,(1+(r*a)**2)/(1+a*a),194*upper)
    print('At 55 T, predicted excess A at 90 T if shape fixed',
          [(A-11)*REAL/(1/960-1/1000) for A in (45,50,55,60)])


def low_predictions(t, u, mass):
    # Initial state at zero field. This describes just the extremal spectrum.
    b = .001 - mass*K(t).real
    print('Zero field speed: corner kHz, fully relaxed, fast',38000/t,1/(b+mass),1/b)
    for kHz in (10,30,50,100,300,1000,38000,50000,210000):
        z = b+mass*K(t*kHz/38000)
        print(kHz,1/z.real, 2*pi*kHz*1000*z.imag, 2*pi*z.imag/(kHz*1e-12))
    close(b+mass*K(t),complex(.001,mass*K(t).imag))
    close((b+mass*K(u)).real,1/915)


def support_check():
    # Verify the projection bound in Theorem 4.6 on a grid.
    cnt = 0
    for ell in (1.001, 50/38, 4, 25):
        for R in (3.,4.,100.,58161.72223):
            c,s = hyper(R)
            k = (R-1)/(R+1)
            for m in (0.,.01263,.5,10.):
                t = (m*(1+R)+hypot(m*(1+R),2*sqrt(R)))/2
                u = t/R
                y = (u*u-1)/(u*u+1)
                f = 2*u/(u*u+1)
                der = 2*t*t*(ell*ell-1)/((1+t*t)*(1+(ell*t)**2)*f*f)
                beta = (y/f-der*f)/(1+der*(y+k))
                def proj(v,w):
                    jump = K(w)-K(v)
                    return (jump.real+beta*jump.imag)*ell/K(ell*v).imag
                optimum = proj(t,u)
                check(optimum>0,'projection sign')
                for i in range(-48,49):
                    v = 2.**(i/2)
                    for j in range(-4,5):
                        check(proj(v, v*R**(j/4))<=optimum*(1+1e-10),'support grid')
                        cnt+=1
    print('Support comparisons passed',cnt)


def mixed(A50, d=REAL, j=194*SCALE, ell=50/38):
    m = j/d
    P = SCALE*A50
    def H(t):
        return (1+(ell*t)**2)/(1+t*t)
    def residual(t):
        return H(t)*(t-1/t-2*m)/(1+m*m)-d/P
    low, high = m+hypot(m,1),2*(m+hypot(m,1))
    while residual(high)<0:
        high*=2
    for _ in range(80):
        mid = (low+high)/2
        if residual(mid)<0:
            low=mid
        else:
            high=mid
    t = (low+high)/2
    u = (1+m*t)/(t-m)
    R = t/u
    mass = P*ell/K(ell*t).imag
    b = .001-mass*K(t).real
    check(R>=3 and b>=0, 'calibration hypotheses')
    close(mass*(K(u)-K(t)),d+1j*j)
    close(mass*K(ell*t).imag/ell,P)
    close(mass*K(t).imag,H(t)*P)
    print('A50, inferred A38, R, t, u, initial us, final ps',
          A50,H(t)*A50,R,t,u,t/(2*pi*38),u*1e6/(2*pi*38))
    if A50==11:
        low_predictions(t,u,mass)
        check(residual(806.70065)<0<residual(806.70070),'root bracket')
    return R


def calibrate():
    print('Original optimizer prediction at 50 MHz')
    _,t,u,mass = single(REAL,SCALE*11,SCALE*205)
    low_predictions(t,u,mass)
    print(11*(1+t*t)/(1+(50*t/38)**2))
    for A in [9.99,11,11.1,12.21]:
        ceiling = A*(50/38)**2
        p,q = ceiling*SCALE,(ceiling+194)*SCALE
        crude = factor(REAL,p,q)
        lower = minimum(REAL,p,q,100)/REAL
        print('A38 ceiling, elementary lower factor, lower G100/d',ceiling,crude,lower)
        check(mixed(A)>=crude, 'mixed threshold')
    print('Reduced increment and velocity scenario')
    mixed(12.21, .08/(1010*.92),174*SCALE)


def main():
    f = 38e6
    omega = 2 * pi * f
    x = 1 / 1000
    d = 1 / 915 - x
    p, q = (f * a * 1e-15 / (2 * pi) for a in (11, 205))
    print("Initial loss, final loss, slowness increase in s/m", p, q, d)
    print("Amplitude ratio at 5 mm", exp(-0.005 * omega * (q - p)))
    print("Phase delay increase in us", d * 0.005 * 1e6)
    print("Lower time scale from the total loss in ps", 1e12 * q * 915 / omega)
    r, t, u, mass = single(d, p, q)
    print("Least factor, initial time (us), final time (ps), mass (s/m)",
          r, t / omega * 1e6, u / omega * 1e12, mass)
    H = hyper(r)[0]
    lam = (H * q - p) / (H * p - q)
    close(sqrt(lam**2 + 2 * lam * cosh(log(r)) + 1) / sinh(log(r)),
          (lam * p + q) / d)
    print("Transition factor", q / p + sqrt((q / p)**2 - 1))
    print("R and unmatched strength / d")
    for R in (1, 10, 100, 1000, 10000, 100000):
        print(R, minimum(d, p, q, R) / d)
    for D in (0.085 / 1000, d / 2, d / 10):
        print("Alternative real shift and minimum factor", D, factor(D, p, q))
    z0, z1 = complex(x, p)**2, complex(x + d, q)**2
    print("Squared slowness factor", factor((z1 - z0).real, z0.imag, z1.imag))
    for speed, A in ((960, 55), (960, 60), (915, 205)):
        tau = (A - 11) * 1e-15 / (4 * pi**2 * (1 / speed - x))
        print("Speed, normalized loss in table units, mean time in ps, GHz, ratio bound",
              speed, A, tau * 1e12, 1 / (2 * pi * tau) / 1e9, (1 + (omega * tau)**2) / 2)
    print("Conditional full factor bound with 10 percent initial loss tolerance",
          (1 - (38 / 210)**2) * d**2 / (q * 0.1 * p))
    print("Alternative loss baseline factor", factor(d, q-p, 2*(q-p)))
    transport()
    sweep()
    magnetic()
    calibrate()
    support_check()
    relaxed_check()
    interval_check()
    stability_check()


if __name__ == "__main__":
    main()

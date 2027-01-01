"""Loss tests for monotone exchanges and all linear ramps, Section 12.

Run python3 -B ramps.py next to switching.py and the companion scripts.
Python 3.9+ standard library. The certificate uses rational arithmetic,
including the transition probability and character enclosures. There is
no discretization of the contact matrix or truncation of ramp durations.
"""
from fractions import Fraction as F
from collections import defaultdict

from oxygen import check
from switching import exponential, thermal, transition, pi_box, point


def triplet():
    """Bounds at mesh points plus interpolation and the adiabatic tail."""
    a = F('4.1')
    small, large = [], []
    for k in range(111):
        lam = F(k, 10)
        c1 = transition(1, lam, 320)[0]
        if k <= 30:
            c0 = transition(0, lam, 320)[0]
            small.append(a*c1.lo-c0.hi)
        if k >= 30:
            large.append(c1.lo)
    check(min(small) > F('.168') > (36+a*F('2.25'))/800, "short ramps")
    check(min(large) > F('.2474') > 1/a+F('2.25')/800, "intermediate ramps")
    # phi = arccos(2/3) < .85 (alternating cosine series).
    t = F('.85')
    check(1-t*t/2+t**4/24 < F(2, 3), "angle")
    check((2+t)**2*F(5, 16) < F('1.6')**2, "adiabatic constant")
    check((1-(F('1.6')/11)**2)/4 > 1/a, "tail")
    print("C0 <= 4.1 C1, all lambda. Mesh minima exceed .168 and .2474.")


def mul(*args):
    """Polynomial in X,Y represented by pairs of exponents."""
    result = {(0, 0): F(1)}
    for poly in args:
        out = defaultdict(F)
        for (i, j), a in result.items():
            for (k, l), b in poly.items():
                out[i+k, j+l] += a*b
        result = out
    return result


def linear(*terms):
    out = defaultdict(F)
    for scale, poly in terms:
        for ij, coefficient in poly.items():
            out[ij] += scale*coefficient
    return out


def characters(field):
    # At zero exchange, thermal weights are the spin characters themselves.
    w, _, _ = thermal(field, 0, 77)
    unit = 10**6
    row = tuple(F(int(p.lo*unit), unit) for p in w)
    check(w[0] == point(1), "singlet")
    check(all(r <= p.lo and p.hi < r+F(1, unit) for p, r in zip(w, row)),
          "character brackets")
    print("Field, character lower endpoints", field, *(float(t) for t in row))
    return row, (row[0], row[1]+F(1,unit), row[2]+F(1,unit))


def Z(r, chars):
    return 1+r*chars[1]+r**3*chars[2]


def cone(a, b, x_max, split, ratio, tail):
    """Certify p H_1 - n H_2 positive semidefinite by polynomial signs.

    x = x_max X/(1+X), y = split Y/(1+Y) or split+Y, X,Y >= 0.
    All entries below are homogenized to the same positive denominator.
    """
    dx = {(0, 0): 1, (1, 0): 1}
    dy = {(0, 0): 1} if tail else {(0, 0): 1, (0, 1): 1}
    ny = {(0, 0): split, (0, 1): 1} if tail else {(0, 1): split}
    x = mul({(1, 0): x_max}, dy)
    one = mul(dx, dy)
    y = mul(ny, dx)
    def q(row):
        return linear((1, x), (row[1], one), (row[2], y))
    q1, q2 = q(a[1]), q(b[0])           # large q1, small q2
    p, n = mul(q2, q2), mul(q1, q1)
    g = [linear((ratio*a[0][s], p), (-b[1][s], n)) for s in range(3)]
    # g0 and g1 are positive, so evaluating at vector (-3,1) gives
    # a strictly positive quadratic form even at x=0, independently of g2.
    for poly in g[:2]:
        check(min(poly.values()) >= 0 and poly[0,0] > 0, "positive direction")
    d = linear((1, mul(x, one, g[0], g[1])),
               (9, mul(x, y, g[0], g[2])),
               (4, mul(one, y, g[1], g[2])))
    check(min(d.values()) >= 0, "polynomial determinant")


def bounds():
    nodes = [F(n, 1000) for n in (280, 320, 350, 370, 380, 385, 390, 394)]
    check(nodes[0] < exponential(F(-98, 77)).lo and
          exponential(F('-71.8')/77).hi < nodes[-1], "exchange interval")
    a = characters(55)
    b80, b90 = characters(80), characters(90)
    for b, k, bound, cut in ((b80,'9','2.84','.12'), (b80,'4.1','2.52','.08'),
                             (b90,'4.1','3.88','.07')):
        # Increasing character ratios, so Z_2/Z_1 is increasing in w.
        lower = [s/r for s,r in zip(b[0], a[1])]
        upper = [s/r for s,r in zip(b[1], a[0])]
        check(1 < lower[1] and upper[1] < lower[2] and upper[2] < F(bound),
              "ordered characters, large frequency endpoint")
        for l, r in zip(nodes, nodes[1:]):
            ratio = F(bound)*(Z(r,a[0])/Z(r,b[1]))**2
            for tail in (False, True):
                cone(a, b, F(k)/l, F(cut), ratio, tail)
        field = 80 if b == b80 else 90
        print("L(%d)/L(55) <= %s when C0 <= %s C1" % (field,bound,k))


def example():
    c = [transition(s, F('7.8'), 420)[0] for s in range(3)]
    omega = F('.000076')*pi_box()
    def loss(b):
        w, z, _ = thermal(b,-40,77)
        h = [x*y for x,y in zip(c,w)]
        q = sum(h)
        t = 4*z.square()/q
        m = sum(x*(d-F('.12'))**2 for d,x in zip((0,1,3),h))/q
        return m*t/(1+(omega*t).square())
    ratio = loss(90)/loss(55)
    print("lambda 7.8 example, ratio",ratio.decimal(6))
    check(F('3.6026') < ratio.lo < ratio.hi < F('3.6027'), "example")
    print("The example compares line losses only.")


def verify_envelope():
    """Zero field certificate for a common matrix and for separate sectors."""
    one = {(0,0): F(1)}
    den = {(0,0): F(1), (0,1): F(1)}
    num = {(0,0): F('.28'), (0,1): F('.394')}
    const, t, u = mul(den,den,den), mul(den,den,num), mul(num,num,num)
    w=F('.393582')
    check(F('.28') < exponential(F(-98,77)).lo and
          exponential(F('-71.8')/77).hi < w < F('.394'), "exchange range")
    a = (1,3,5)
    z0 = linear((1,const),(3,t),(5,u))
    d0 = linear((3,t),(15,u))
    for B,K,split,M,A in [(90,9,'.1314','12.908','-.0592'), (90,'4.1','.09236','9.725','-.1179'),
                        (80,9,'.15085','8.023','-.0579'), (80,'4.1','.10535','6.380','-.1156')]:
        M, x, split = F(M), F(K)/w, F(split)
        lo,hi=characters(B)
        E=F('.42' if B == 90 else '.36')
        check(hi[2]/5 < ((1+E)/(1-E))**2,'log q derivative')
        z = linear((1,const),(hi[1],t),(hi[2],u))
        d = linear((lo[1],t),(3*lo[2],u))
        elastic = linear((1,mul(d,z0)),(-1,mul(d0,z)),(-E,mul(z0,z)))
        check(min(elastic.values())>0,'log Z derivative')
        r=M*(Z(w,a)/Z(w,hi))**2
        check(hi[2]/5 < M and hi[2]/5 < r*(lo[1]/3)**2,'infinity and x=0')
        check(F(50,38)**2*(hi[2]/5)*(Z(F('.28'),a)/Z(F('.28'),lo))**2 < M,
              'mixed frequency limit')
        double = (Z(w,hi)/Z(w,a))**2
        check(double < F('4.287' if B == 90 else '3.135'), 'double selection')
        sector = double*(hi[2]/5)*((x+3)/(x+lo[1]))**2
        if B == 80:
            check(sector < F('11.460' if K == 9 else '9.911'), 'sector loss bound')
            check(11*(sector-1) < F('128.24') < (F('423.5')-250)/F('1.246')-11,
                  '80 T exclusion')
        for D,Y in ((den,{(0,1):split}),(one,{(0,0):split,(0,1):1})):
            q0=linear((x+3,D),(5,Y))
            q=linear((x+lo[1],D),(lo[2],Y))
            g=[linear((r*a[s],mul(q,q)),(-hi[s],mul(q0,q0))) for s in range(3)]
            det=linear((x,mul(D,g[0],g[1])),(9*x,mul(Y,g[0],g[2])),(4,mul(Y,g[1],g[2])))
            check(all(min(p.values())>0 for p in (g[0],g[1],det)),'endpoint determinant')
        # Relaxed parameter test, lower bound at x=K/w, y=split, H=1.
        A = F(A)
        wl=F('.393581')
        check(wl<exponential(F('-71.8')/77).lo, 'lower exchange test')
        if B==80:
            lower_sector = (Z(wl,lo)/Z(wl,a))**2 * (lo[2]/5) * ((F(K)+3*wl)/(F(K)+hi[1]*wl))**2
            check(lower_sector > F('11.459' if K == 9 else '9.909'), 'separate sectors lower')
        check(F(50,38)**2*(hi[2]/5)*(Z(F('.28'),a)/Z(F('.28'),lo))**2 < F('3.264' if B==80 else '3.474'),'large spacing')
        check(double*(hi[2]/5)/(lo[1]/3)**2 < F('4.373' if B==80 else '6.221'), 'x=0')
        xu=F(K)/wl
        p=x*A**2+lo[1]*(A+1)**2+split*lo[2]*(A+3)**2
        p0=xu*A**2+3*(A+1)**2+5*split*(A+3)**2
        val=p/p0*(Z(wl,lo)/Z(wl,a)*(x+3+5*split)/(xu+hi[1]+hi[2]*split))**2
        check(val>M-F('.001'), 'lower test')
        print(B, 'K =',K, 'relaxed lower and upper',float(val),float(M),
              'separate sectors',float(sector))
    for maximum in ('12.908','9.725','4.287'):
        excess = 11*(F(maximum)-1)
        print('excess ceiling',float(excess),'missing fraction',float(1-excess/174),
              'reference needed',float(174/(F(maximum)-1)))


def constant_step(s, duration=F(187,4)):
    """u=11/25, nominal duration 187/4. Use the same scaled blocks as switching."""
    from math import factorial
    from switching import BLOCKS, dot, enclose
    block = BLOCKS[s]
    H = [[duration.numerator*(14*(block.old6[i] if i == j else 0)+11*b)
          for j,b in enumerate(row)] for i,row in enumerate(block.new6)]
    denom = duration.denominator*25*6
    v = [1]+[0]*(len(H)-1)
    re, im, fac = 0, 0, 1
    N = 600
    for k in range(N+1):
        m = k*denom if k else 1
        re, im, fac = re*m, im*m, fac*m
        value = dot(block.final6,v)
        re += (1,0,-1,0)[k%4]*value
        im += (0,-1,0,1)[k%4]*value
        v = [dot(row,v) for row in H]
    prob = F(re*re+im*im,(6*fac)**2)
    err = (4*duration)**(N+1) / factorial(N+1)
    check(err < F(1,10**40), "constant-step vector error")
    rad = err*(2+err)
    return enclose(prob-rad,prob+rad)


def duration_test():
    """Average probabilities, not amplitudes, for a uniform two percent spread."""
    from switching import enclose
    half = F(187,200)
    N = 64
    step = 2*half/N
    error = 8**4*step**4/180
    values = []
    for s in (0,1):
        a = sum((1 if i in (0,N) else 4 if i%2 else 2) *
                constant_step(s,F(187,4)-half+i*step) for i in range(N+1))/(3*N)
        values.append(enclose(a.lo-error,a.hi+error))
    r = values[0]/values[1]
    check(F('4.415') < r.lo < r.hi < F('4.417'), 'uniform pause duration')
    print('Uniform pause ratio:',float(r.lo),float(r.hi))


def pause():
    """The misleading large-field example; compute its zero-field cost."""
    c = [constant_step(s) for s in range(3)]
    omega = F('.000076')*pi_box()
    print('Pause', *(p.decimal(8) for p in c))
    for field in (0,55,80,90):
        w,z,_ = thermal(field,-40,77)
        h = [x*y for x,y in zip(c,w)]
        q = sum(h)
        t = 8*z.square()/q
        m = sum(x*(d-F('.07'))**2 for d,x in zip((0,1,3),h))/q
        loss = F('15.3')*m*(t/8)/(1+(omega*t).square())
        if field==0:
            L0 = loss
            ref = F('15.3')*m*(t/8)/(1+(omega*t*F(50,38)).square())
            check(ref.lo>11, 'too much reference loss')
            print("50 MHz reference cost",ref.decimal(6))
        print("B",field,"L",loss.decimal(6),"11+L", (11+loss).decimal(6),
              "rescaled loss",(11*loss/ref).decimal(5), "less", (11*L0/ref).decimal(5))


if __name__ == "__main__":
    triplet()
    bounds()
    example()
    verify_envelope()
    pause()
    duration_test()

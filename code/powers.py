"""Elasticity and integer powers, Sections 5 and 10. Run python3 -B powers.py.
Python 3.9+, standard library. The intervals are deterministic and the density
law is a scenario. Each time test permits an independent strength at each field.
Rational outward bounds including the partition sums from switching.py.
Only the displays of results use floating point.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt
from comparison import FACTOR, SWEEP, loss_bounds, obsrows
from switching import Box, thermal, point
from oxygen import check

B = [b for b, _, _ in SWEEP]
V, P = "velocity", "phase"


@lru_cache(None)
def E(b):
    r = 1-Q(".028")*Q(b, 90)**2
    scale = 10**25
    a = isqrt(int(scale**2/r**5))
    return Box(Q(a, scale)-1, Q(a+1, scale)-1)


def I(b, j):
    return thermal(0, j, 79)[1]/thermal(b, j, 79)[1]


def opt(b, k):
    u, v = obsrows[B.index(b)][k]
    return Q(553-2*v, 268)-Q(".10"), Q(553-2*u, 268)+Q(".10")


def root(b, target):
    a, d = Q(-49), Q("-35.9")
    for _ in range(39):
        m = (a+d)/2
        y = I(b, m)
        if y.hi < target:
            d = m
        else:
            check(y.lo > target, "root bisection")
            a = m
    check(I(b, d).hi < target < I(b, a).lo, "root bracket")
    return a, d


def optics():
    jl = root(55, opt(55, 1)[1])
    jr = root(80, opt(80, 0)[0])
    for b in B:
        for k in (0, 1):
            l, u = opt(b, k)
            if (b, k) != (55, 1):
                check(I(b, jl[0]).hi < u, "remaining upper optical bound")
            if (b, k) != (80, 0):
                check(I(b, jr[1]).lo > l, "remaining lower optical bound")
    print("Optical endpoint enclosures", *[(float(a),float(d)) for a,d in (jl,jr)])
    return jl, jr


def D(h, mode):
    return h/(1-h) if mode == V else h


@lru_cache(None)
def readings(mode, narrow=False):
    data = {}
    for b,h0,_ in SWEEP:
        h = Q(str(h0))
        l,u = loss_bounds(b)
        if b == 55 and not narrow:
            l,u = Q(45),Q(60)
        d,a = D(h-Q(".002"),mode),D(h+Q(".002"),mode)
        check(d > E(b).hi, "strictly positive residual")
        data[b] = (d,a,l-11,u-11)
    return data


def Z(b,j):
    return Box(thermal(b,j[0],77)[1].lo,thermal(b,j[1],77)[1].hi)


def power(x,n):
    return Box(x.lo**n,x.hi**n)


def bounds(mode,n,j,e,plateau=False,narrow=False):
    # Lower and upper bounds on x = 1/(4 pi^2 theta).
    lower,upper = {},{}
    for b,(d,a,l,u) in readings(mode,narrow).items():
        f = point(Q(".01")) if plateau else E(b)*e
        z = power(Z(b,j),n)
        lower[b] = (point(d)-f)*z/u
        upper[b] = (point(a)-f)*z/l
    return lower,upper


def feasible(mode,n,j,e,active=None):
    a,b = bounds(mode,n,j,e)
    for i in B:
        for k in B:
            if (i,k) != active:
                check(a[i].hi < b[k].lo,"all other inequalities strict")


def cross(mode,n,j,i,k,upper=False):
    d,_,_,u = readings(mode)[i]
    _,v,l,_ = readings(mode)[k]
    x = power(Z(i,j),n)/u
    y = power(Z(k,j),n)/l
    if upper:
        e = (y*v-x*d)/(y*E(k)-x*E(i))
    else:
        e = (x*d-y*v)/(x*E(i)-y*E(k))
    print(mode,n,"active pair",i,k,"threshold",e.decimal(8))
    return e


def classify(mode,jl,jr):
    # Z_i/Z_k increases with j for i>k. A violation at jl therefore
    # excludes every j for this pair; reverse the fields for jr.
    for e in (0,1):
        a,b = bounds(mode,1,jr,e)
        check(a[65].lo > b[85].hi,"exclude n=1")
    low = 5 if mode == V else 7
    for e in (0,1):
        a,b = bounds(mode,low,jl,e)
        check(a[85].lo > b[60].hi,"all high powers")
    if mode == V:
        for e in (0,1):
            feasible(mode,2,(-42,-42),e)
    else:
        e = cross(P,2,jr,55,90,True)
        feasible(P,2,jr,0)
        feasible(P,2,jr,e,(55,90))
    for n in range(3,low):
        k = 70 if mode == P and n == 3 else 60
        e = cross(mode,n,jl,85,k)
        check(0 < e.lo <= e.hi < 1,"entry in range")
        feasible(mode,n,jl,e,(85,k))
        if mode == P and n == 3:
            for j in (jl,(-42,-42)):
                feasible(mode,n,j,Q(".8"))
            feasible(mode,n,(-42,-42),1)
        else:
            feasible(mode,n,jl,1)


def witness(mode,n,j,t,e=1,plateau=False,narrow=False):
    t = Q(t)
    a,b = bounds(mode,n,(j,j),e,plateau,narrow)
    X = point(1)/(FACTOR*t)
    l,u = max(z.hi for z in a.values()),min(z.lo for z in b.values())
    check(l < X.lo <= X.hi < u,"spacing witness")
    print(mode,n,"j",j,"theta",float(t),"allowed",float(1/(FACTOR.hi*u)),
          float(1/(FACTOR.lo*l)),"plateau",plateau,"tight",narrow)


def shapes(mode):
    R = readings(mode)
    d,_,_,u = R[85]
    _,a,l,_ = R[60]
    ratio = (1+E(85))/(1+E(60))
    hi = max(a/(1+d-ratio.hi),(a-E(60).lo)/(d-E(85).hi))*u/l
    lo = Z(85,(-49,-49)).lo/Z(60,(-49,-49)).hi
    n = 5 if mode == V else 7
    check(hi < lo**n,"arbitrary slope, high powers")
    print(mode,"85/60 upper bound and partition lower bound",float(hi),float(lo**n))
    check(Q(85,65)**2 > R[85][1]/R[65][0],"shape for n=1")
    witness(mode,1,-42,"13.6" if mode == V else "14.7",plateau=True)


def values():
    for b,h,loss in SWEEP:
        h = Q(str(h))
        d = D(h,V)
        t = point(loss-11)/FACTOR
        print("B, E, fast %, corrected ps (velocity, phase)",b,E(b).decimal(9),
              (100*E(b)/d).decimal(6),(t/(point(d)-E(b))).decimal(6),
              (t/(point(h)-E(b))).decimal(6))


def caps(mode,jl,jr):
    for n in range(1,8):
        j = jr if n==1 else (-42,-42) if n==2 else jl
        a,b = bounds(mode,n,j,0)
        if n==2:
            feasible(mode,n,j,0)
            continue
        i = 65 if n==1 else 85 if n==3 else 90
        k = 85 if n==1 else 60 if n<7 else 55
        check(all(a[i].lo > a[h].hi for h in B if h!=i),"maximizer")
        check(all(b[k].hi < b[h].lo for h in B if h!=k),"minimizer")
        cap = point(1)-b[k]/a[i]
        print(mode,n,"minimum fraction",cap.decimal(6))


def central():
    """Global minimax at the central acoustic readings, using optical midpoints."""
    lo = root(55,Q(553-179-183,268)+Q(".10"))
    hi = root(80,Q(553-180-186,268)-Q(".10"))
    for b,row in zip(B,obsrows):
        for k,(u,v) in enumerate(row[:2]):
            m = Q(553-u-v,268)
            if (b,k)!=(55,1):
                check(I(b,lo[0]).hi<m+Q(".10"),"midpoint upper")
            if (b,k)!=(80,0):
                check(I(b,hi[1]).lo>m-Q(".10"),"midpoint lower")
    print("Blue midpoints",[(float(l),float(h)) for l,h in (lo,hi)])
    for mode,n,k,q,r,A,tie in ((V,3,65,70,90,Q("1.029463"),"-41.725669"),
                                (P,4,80,90,85,Q("1.038966"),"-42.371960")):
        t = {b:point(loss-11)/(point(D(Q(str(h)),mode))-E(b))
             for b,h,loss in SWEEP}

        def values(j,p):
            return {b:t[b]/power(Z(b,j),p) for b in B}

        # The ratio at higher field to lower field decreases with j.
        a,d = Q(tie)-Q(".0000005"),Q(tie)+Q(".0000005")
        check(lo[1]<a<d<hi[0],"interior crossover")
        left,right = values((a,a),n),values((d,d),n)
        check(left[q].lo>left[60].hi and right[q].hi<right[60].lo,"crossover")
        v = values((a,d),n)
        for b in B:
            if b!=k:
                check(v[k].hi<v[b].lo,"active minimum")
            if b not in (60,q):
                check(v[b].hi<v[60].lo,"active maximum")
        err = Q(".0000005")
        factor2 = v[60]/v[k]
        check((A-err)**2<factor2.lo<factor2.hi<(A+err)**2,"minimax factor")
        smaller = values(hi,n-1)
        larger = values(lo,n+1)
        f = smaller[90]/smaller[55]
        g = larger[60]/larger[r]
        check(f.lo>Q("1.447" if mode==V else "1.413") and
              g.lo>Q("1.358" if mode==V else "1.336"),"adjacent powers")
        check(f.lo>Q("1.15")**2 and g.lo>Q("1.15")**2,"all other integers")
        print(mode,"best power",n,"factor",float(A),"other squared lower bounds",
              float(f.lo),float(g.lo))


def main():
    values()
    central()
    jl,jr = optics()
    for mode in (V,P):
        classify(mode,jl,jr)
        shapes(mode)
        caps(mode,jl,jr)
    for n,t in enumerate(("12.3","3.6","1.05"),2):
        witness(V,n,-42,t)
    for n,t in enumerate(("4.9","1.4",".42"),3):
        witness(P,n,-42,t)
    witness(P,6,Q("-48.35"),".3467")
    witness(V,2,Q("-39.2"),"9.85",narrow=True)
    for mode,n in [(V,5),(P,6)]:
        a,b = bounds(mode,n,(-45,-45),1,narrow=True)
        check(a[85].lo>b[60].hi,"tight exclusion")
    check(I(55,-45).lo > Q(553-179-183,268)+Q(".10"),"midpoint cutoff")
    for m,j in ((V,Q("-39.2")),(V,-42),(P,-42)):
        for b,row in zip(B,obsrows):
            for u,v in row[:2]:
                val = I(b,j)
                mid = Q(553-u-v,268)
                check(max(mid-val.lo,val.hi-mid)<Q(".1"),"midpoint witness")
        if j==-42:
            for n,t in ([(3,"3.6"),(4,"1.05")] if m==V else [(3,"4.674"),(4,"1.4"),(5,".42")]):
                witness(m,n,j,t,narrow=True)
    print("All elastic power checks passed.")


if __name__ == "__main__":
    main()

"""Possible loss of the line at zero field, Section 10.
Run python3 -B baseline.py beside powers.py. Python 3.9+, standard library.
All decisions use rational enclosures. The scale is s = 4*pi^2*theta*Z0^n.
"""
from fractions import Fraction as Q
from functools import lru_cache

from powers import B, E, P, V, Z, optics, power, readings
from switching import Box, exponential, point, thermal
from oxygen import check


def ratio(b,j,n):
    return power(Z(b,j)/Z(0,j), n)


def endpoint(mode,n,j,r=None):
    """Extremal e for r=11, or minimum r if e=0 on the phase cube."""
    i,k = (55,90) if n==2 else (85,70)
    D = readings(mode)
    d,_,_,U = D[i]
    _,v,L,_ = D[k]
    z = {b:ratio(b,j,n) for b in B}
    if r is None:
        m = z[i]*d/(z[k]*v)
        r = (m*L-U)/(m*(z[k]-1)-(z[i]-1))
        e = point(0)
    else:
        f = (point(U)-(z[i]-1)*r)/z[i]
        g = (point(L)-(z[k]-1)*r)/z[k]
        if n==2:
            e = (f*v-g*d)/(f*E(k)-g*E(i))
        else:
            e = (g*d-f*v)/(g*E(i)-f*E(k))
    check(((z[i]-1)/(z[k]-1)).hi < U/L, "H increasing in r at optimum")
    if n==2:
        check(d*E(k).lo>v*E(i).hi, "delay ratio increasing")
    elif mode==V:
        check(d*E(k).hi<v*E(i).lo, "delay ratio decreasing")
    check(0 <= r.lo <= r.hi <= 11 and 0 <= e.lo <= e.hi <= 1, "range")
    s = (point(U)-(z[i]-1)*r)/(z[i]*(point(d)-e*E(i)))
    check((r/s).hi<Q('.027'),"line delay at zero")
    for b,(a,c,l,u) in D.items():
        low = s*z[b]*(point(a)-e*E(b))+(z[b]-1)*r
        high = s*z[b]*(point(c)-e*E(b))+(z[b]-1)*r
        if b!=i:
            check(low.hi<u, "upper constraint")
        if b!=k:
            check(high.lo>l, "lower constraint")
    print(mode, n, "e", e.decimal(8), "r", r.decimal(6),
          "normalized delay at zero", (r/s).decimal(6))
    return r


@lru_cache(None)
def terms(b,w):
    # J is the logarithmic derivative in w. It increases by the variance.
    _,p,q = thermal(b,0,77)[0]
    Zb = 1+p*w+q*w**3
    return Zb,(p*w+3*q*w**3)/Zb


def derivative(b,n,l,u):
    a,m = terms(b,l)
    c,p = terms(0,l)
    A,M = terms(b,u)
    C,P0 = terms(0,u)
    z = Box(power(a/c,n).lo,power(A/C,n).hi)
    g = Box((m-P0).lo,(M-p).hi)
    return z,g


def monotonicity(n,r):
    i,k = (55,90) if n==2 else (85,70)
    U,L = readings(P)[i][3],readings(P)[k][2]
    for m in range(280,394):
        l,u = Q(m,1000),Q(m+1,1000)
        x,f = derivative(i,n,l,u)
        y,g = derivative(k,n,l,u)
        left = f*(point(1)-r*y/(L+r))
        right = g*(point(1)-r*x/(U+r))
        check(left.lo>0 and right.lo>0, "positive derivative factors")
        if n==2:
            check(left.hi<right.lo, "square H increasing")
        else:
            check(right.hi<left.lo, "cube H decreasing")


def main():
    jl,jr = optics()
    check(exponential(Q(-98,77)).lo>Q('.28') and
          exponential(Q('-71.8')/77).hi<Q('.394'), "w limits")
    for i,k,n,j in ((65,85,1,jr),(85,60,4,jl)):
        r = (ratio(i,j,n)-1)/(ratio(k,j,n)-1)
        check(r.lo > Q(".4967" if n==1 else "3.8186"), "displayed N bound")
        check(r.lo > readings(P)[i][3]/readings(P)[k][2], "ratio exclusion")
        print("N",i,k,n,r.decimal(6))
    for mode,n,j,r in ((V,3,jl,point(11)),(P,2,jr,point(11)),(P,3,jl,None)):
        monotonicity(n,endpoint(mode,n,j,r))
    print("All zero field power checks passed.")


if __name__ == "__main__":
    main()

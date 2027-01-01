"""Section 8. Run python3 dynamics.py beside oxygen.py. Python 3.9+, stdlib.
Illustrative field and temperature sweeps, not experimental time measurements.
The rounded h,A pairs are from oxygen.SWEEP, with the same reference convention.
B in T, T and J/k_B in K, f in MHz, t in ps, z in s/m. A in 10^-15 s^2/m.
An optional --raster page.png runs the same pixel test as pairs.py at 45 T.
Numerical checks in this file are floating-point evaluations, not uncertainty bars.
"""
import cmath
import sys
from math import exp, log, pi, sinh
from oxygen import SWEEP, zeeman, check, close

W = 2*pi*38e-6                   # angular frequency in rad/ps
ZREF = .001+1j*38e-9*11/(2*pi)
B1, B2 = SWEEP[0][0], SWEEP[-1][0]


def coefficients(J=-15., T=77.):
    a = exp(2*J/T)
    return 1+3*a+5*a**3, 2*a+10*a**3, 4*a**3


def Z(B, J=-15., T=77.):
    y = zeeman(B,T)
    c0,c1,c2 = coefficients(J,T)
    return c0+y*(c1+c2*y)


def polar(B, J=-15., T=77.):
    x = 2*.671714*B/T
    a = exp(2*J/T)
    return ((a+a**3)*sinh(x)+2*a**3*sinh(2*x))/Z(B,J,T)


def independent_spin_sum(B,J=-15.,T=77.):
    """Enumerate all nine magnetic sublevels for an independent check."""
    x = 2*.671714*B/T
    w = [(m,exp(s*(s+1)*J/T+x*m)) for s in range(3) for m in range(-s,s+1)]
    z = sum(v for m,v in w)
    close(z,Z(B,J,T))
    close(sum(m*v for m,v in w)/(2*z),polar(B,J,T))


def density(B):
    return 1-.028*(B/90)**2


def infer(B,h,A,compliance=False):
    z = .001/(1-h)+1j*38e-9*A/(2*pi)
    dz = z*z/density(B)-ZREF**2 if compliance else z-ZREF
    t = dz.imag/(W*dz.real)
    mass = dz.real*(1+(W*t)**2)
    return t/Z(B), mass/polar(B)**2, t, mass


def predict(B,theta,L,compliance=False):
    t = theta*Z(B)
    dz = L*polar(B)**2/(1-1j*W*t)
    z = cmath.sqrt(density(B)*(ZREF**2+dz)) if compliance else ZREF+dz
    return 1-.001/z.real, 2*pi*z.imag/(38e-9), t


def bisect(func,low,high):
    check(func(low)<=0<=func(high),"root must be bracketed in increasing order")
    for _ in range(80):
        mid = (low+high)*.5
        if func(mid)>0:
            high = mid
        else:
            low = mid
    return (low+high)*.5


def peak(f,theta):
    def slope(B):
        x = 2*.671714*B/77
        y = zeeman(B)
        _,c,d = coefficients()
        zp = (c+2*d*y)*sinh(x)
        zpp = (c+2*d*y)*(1+y)+2*d*sinh(x)**2
        r = (2*pi*f*1e-6*theta*Z(B))**2
        return 2*Z(B)*zpp/zp**2-1-2*r/(1+r)
    b = bisect(lambda u:-slope(u),1e-5,500)
    def loss(u):
        t = theta*Z(u)
        return t*polar(u)**2/(1+(2*pi*f*1e-6*t)**2)
    check(loss(b)>max(loss(b-.05),loss(b+.05)),"maximum")
    check(2*pi*f*1e-6*theta*Z(b)>1,"peak condition")
    return b


def switching(t1,t2):
    p1,p2 = 1/Z(B1),1/Z(B2)
    ell = .55
    r = (W*ell)**2
    theta = ((p1+r)*t1-(1-p1)*ell)/(1+r)
    k,g = 1/theta,1/ell
    print("refresh model, ell, theta, formal dc inversion of ell",
          ell,theta,(t2*Z(B1)-t1*Z(B2))/(Z(B2)-Z(B1)))
    for p in (p1,p2):
        times = []
        for f in (38,132,3000,10000,500000):
            w = 2*pi*f*1.e-6
            s = -1j*w
            F = k*p*(s+g)/(s*s+(k+g)*s+k*g*p)
            # Direct solution of the two conditional first-moment equations.
            a,b,c,d = s+k+g*(1-p),-g*(1-p),-g*p,s+g*p
            uo,uc = k*d/(a*d-b*c),-k*c/(a*d-b*c)
            close(p*uo+(1-p)*uc,F)
            close(1/F,1+s/p*(theta+(1-p)/(s+g)))
            t = ((1+(w*ell)**2)*theta+(1-p)*ell)/(p+(w*ell)**2)
            close(t,F.imag/(w*F.real))
            times.append(t)
        if p==p1:
            close(times[0],t1)
        check(all(u>v for u,v in zip(times,times[1:])),"strict decrease")
        print("p, dc, t(38 MHz), t(3 GHz), high-frequency limit",
              p,(theta+ell)/p-ell,times[0],times[2],theta)


def ink_45(path):
    from PIL import Image
    from pairs import ordinate
    im = Image.open(path).convert("RGB")
    check(im.size==(1224,1584),"render arXiv:2109.05189 p.4 at 1224 x 1584")
    rows = []
    for row in range(130,416):
        for col in range(364,367):
            p = im.getpixel((col,row))
            if 20<ordinate(row)<60 and max(p)<143 and max(p)-min(p)<50:
                rows.append(row)
    if rows:
        print("45 T rows and ordinates",min(rows),max(rows),ordinate(max(rows)),ordinate(min(rows)))
    else:
        print("no qualifying pixels at 45 T in this rendering")


def three_spins():
    """Exact integer tests on the 27 spin-one product states.
    For spin one the product of two ladder elements divided by two is 1.
    The input singlet has squared norm three to avoid square roots.
    """
    from itertools import product
    labels = list(product((-1,0,1),repeat=3))

    def dot(i,j,state):
        out = dict.fromkeys(labels,0)
        for label,amp in state.items():
            out[label] += label[i]*label[j]*amp
            for sign in (-1,1):
                dest = list(label)
                dest[i] += sign
                dest[j] -= sign
                if tuple(dest) in out:
                    out[tuple(dest)] += amp
        return out

    vectors = []
    for m in (-1,0,1):
        singlet = {(1,-1,m):1,(0,0,m):-1,(-1,1,m):1}
        # Pair spin zero corresponds to S1.S2=-2 and spin one to -1.
        t = dot(0,1,singlet)
        check(all(t[x]==-2*singlet.get(x,0) for x in labels),"spin 0")
        a,b = dot(0,2,singlet),dot(1,2,singlet)
        check(all(a[x]==-b[x] for x in labels),"symmetric coupling")
        r = dot(0,1,a)
        check(all(r[x]==-a[x] for x in labels),"spin 1")
        vectors.append(a)
    for i,a in enumerate(vectors):
        for j,b in enumerate(vectors):
            check(sum(a[x]*b[x] for x in labels)==4*(i==j),"Gram matrix")
    print("Three spin matrices, exact triplet coefficient 4/3 for unit asymmetry.")


def chain():
    """Check time from the 0,1,2 master equation by independent elimination."""
    rows = []
    for obs in (SWEEP[0],SWEEP[-1]):
        B = obs[0]
        p = 1/Z(B)
        r = exp(-30/77)*(3+2*zeeman(B))*p
        q = 1-p-r
        A,D,C = 1/p,(1-p)**2/p,q*q/r
        rows.append((A,D,C))
        print("B, multiplet probabilities, time coefficients, conditional visit bound",
              B,p,r,q,(A,D,C),infer(*obs)[2]/D)
        for theta,u,v in ((1.2,.3,.8),(.2,2.,4.),(5.,1.,.01)):
            # Integrated response solves (L+kD) h = 1. Compute h by elimination.
            back1,back2 = p*u/r,r*v/q
            h1_minus_h0 = (1+v/back2)/back1
            h0 = theta*(1+u*h1_minus_h0)
            h1 = h0+h1_minus_h0
            h2 = h1+1/back2
            close(p*h0+r*h1+q*h2,theta*A+D/u+C/v)
    print("fixed-rate ratios",[b/a for a,b in zip(*rows)])


def main():
    three_spins()
    chain()
    theta,L,t1,m1 = infer(*SWEEP[0])
    _,_,t2,m2 = infer(*SWEEP[-1])
    y1,y2 = zeeman(B1),zeeman(B2)
    a0,a1,a2 = [theta*q for q in coefficients()]
    u,v,w = a0-1.5*a1+2.5*a2,a1/2-5*a2/4,a2/4
    close(u,theta)
    close(v**3,u*u*w)
    print("theta, Lambda",theta,L)
    print("polynomial",a0,a1,a2)
    print("chord and maximum deviation",a0-a2*y1*y2,a1+a2*(y1+y2),a2*(y2-y1)**2/4)
    print("B, p, m, inferred t, model t, model 100h, model A")
    errors = []
    for B,h,A in SWEEP:
        independent_spin_sum(B)
        t = infer(B,h,A)[2]
        hp,Ap,tp = predict(B,theta,L)
        th,lam,*_ = infer(B,hp,Ap)
        close(th,theta)
        close(lam,L)
        print("%2d %.7f %.7f %.6f %.6f %.6f %.6f"%(B,1/Z(B),polar(B),t,tp,100*hp,Ap))
        errors.append((abs(tp-t),100*abs(hp-h),abs(Ap-A)))
    print("max errors, ps, percentage points, units",list(map(max,zip(*errors[1:]))))
    rz = Z(B2)/Z(B1)
    j = lambda y:3+2*y
    H = lambda y:5+10*y+4*y*y
    print("time and mass ratios, inferred then predicted",t2/t1,rz,m2/m1,
          (polar(B2)/polar(B1))**2)
    print("max other fraction",(rz*t1/t2-1)/(j(y2)/j(y1)-1))
    print("Z ratios, AF and unrestricted",(j(y2)/j(y1))**2,H(y2)/H(y1))
    print("two-state AF bound relative to B=0",(j(y2)/3)**4)
    print("depletion with singlet time, unrestricted and AF",
          *[y2*(1+r*y2)/(y1*(1+r*y1)) for r in (.4,1/3)])
    for a,b in [(55,205),(60,185),(45,230)]:
        th,lam,t,_ = infer(B1,SWEEP[0][1],a)
        ratio = infer(B2,SWEEP[-1][1],b)[2]/t
        result = "outside range"
        if 1<ratio<H(y2)/H(y1):
            result = bisect(lambda J:Z(B2,J)/Z(B1,J)-ratio,-500,500)
        print("A1,A2, time ratio, inferred J/k_B, A2 predicted from A1",
              a,b,ratio,result,predict(B2,th,lam)[1])
    tc,lc,*_ = infer(*SWEEP[0],compliance=True)
    print("compliance",tc,lc,predict(B2,tc,lc,True))
    r45 = polar(90)**2*Z(90)/(polar(45)**2*Z(45))
    print("45 T model, ratio ceiling 90/45, min A45 for A90=185",predict(45,theta,L)[1],r45,11+174/r45)
    print("max A90 for A45=32",11+21*r45)
    print("bound on 138 T drop",100*(1-.001/(.001+L*polar(138)**2)))
    print("effective activation free energy in K",77*log(theta*77/47.99243))
    for T in (60,65,70,77,80,85,90):
        for B in (B1,B2):
            independent_spin_sum(B,T=T)
        print("T, time ratio",T,Z(B2,T=T)/Z(B1,T=T))
    switching(t1,t2)
    for f in (38,132,210,1000,3000,5000,10000):
        print("f MHz, peak T",f,peak(f,theta))


if __name__=="__main__":
    main()
    if len(sys.argv)==3 and sys.argv[1]=="--raster":
        ink_45(sys.argv[2])

"""Conditional singlet rates and four-molecule tests in Section 10.
Run python3 rearrange.py in this directory (Python 3.9+, standard library).
Optional: python3 rearrange.py --raster page8.jpg for additional optical rows
on the same image as optics.py. No graph images required for the calculations.
J denotes J/k_B in K, times in ps and A in units of 10^-15 s^2/m.
The integer-power exclusion and witness are checked with rational intervals.
Remaining tables use floating point. No distribution of measurement errors
is assumed. The illustrative rectangles are not joint confidence regions.
"""
import sys
from fractions import Fraction as Q
from math import exp, factorial, log, pi, sqrt
from functools import lru_cache
from itertools import product
from dynamics import infer, Z, W, polar, bisect, independent_spin_sum
from optics import SWEEP, E, B, O, T, data, error, ib, attenuation, INK
from oxygen import close, check

G = 1.343428
BLUE = {100: [(201,207),(215,219)], 110: [(206,217),(224,225)],
        120: [(220,231)], 130: [(225,237)], 140: [(240,244)]}
RED140 = [(254,258)]


def high_field(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    check(im.size == (1224,1584), "image dimensions")
    for b in BLUE:
        x = round(906 + 1.14*b)
        for blue in ([True, False] if b == 140 else [True]):
            def keep(c):
                r,g,k = c
                if blue:
                    return k-r >= 30 and g-r >= 14
                return r-g >= 35 and r-k >= 12
            groups = []
            for y in range(195,274):
                if any(keep(im.getpixel((xx,y))) for xx in range(x-1,x+2)):
                    if not groups or y-groups[-1][-1] > 3:
                        groups.append([])
                    groups[-1].append(y)
            print("extra rows, B, blue, found, stored",b,blue,
                  [(v[0],v[-1]) for v in groups], BLUE[b] if blue else RED140)


def intensity(b,j,t=79):
    return Z(0,j,t)/Z(b,j,t)


def spin():
    # Real unnormalized spin singlet. Basis indices -1,0,1.
    def s(i,j):
        return (int(i != 0)*2-1)*int(i == -j)
    states = list(product(range(-1,2),repeat=4))
    a = [s(i,j)*s(k,l) for i,j,k,l in states]
    f = [s(i,k)*s(j,l) for i,j,k,l in states]
    check(sum(v*v for v in a)==sum(v*v for v in f)==9,"norm")
    check(sum(v*w for v,w in zip(a,f))==3,"recoupling")
    # Contraction of the 12 projection with the final state.
    for k,l in product(range(-1,2),repeat=2):
        check(sum(s(i,j)*s(i,k)*s(j,l) for i,j in product(range(-1,2),repeat=2))
              == s(k,l),"singlet contraction")
    for b in (55,90):
        L = (2*G*b+8)/77
        d = (8/9)*(6/77)**2*(exp(L)-1-L)/L**2
        print("anisotropy, B and delta",b,d)
    for branch in range(2):
        R = O[90][branch]*T[90]/(O[55][branch]*T[55])
        print("ratio, rate ratio, barrier, moment in muB",R,1/R,77*log(R),
              2*77*log(R)/(G*35))
        for p0 in (1/9,.5):
            print("minimum return time",p0,p0*(O[90][branch]*T[90]-
                  O[55][branch]*T[55])/(1-p0*O[90][branch]))


def calibrated(n):
    j = bisect(lambda u: (Z(90,u)/Z(55,u))**n-T[90]/T[55],-200.,0.)
    return j,T[55]/Z(55,j)**n


def acoustic(t,mass):
    d = 1000*mass/(1+(W*t)**2)
    return 100*d/(1+d),11+4*pi*pi*t*d


def central():
    for n in (1,2,3,4):
        j,theta = calibrated(n)
        print("n,J,theta,I55,90,140",n,j,theta,[intensity(b,j) for b in (55,90,140)])
        for k in range(4):
            rows = [(b,l**(1/n),r**(1/n),o,y) for b,l,r,o,y in data(k)]
            print("branch, product ratio, delta, max optical residual",k,
                  T[90]/T[rows[0][0]]*(O[90][k]/O[rows[0][0]][k])**n,
                  error(rows)[0],max(abs(intensity(b,j)-O[b][k]) for b,*_ in rows))
    j,theta = calibrated(2)
    a = exp(2*j/77)
    print("trial times with and without initial selection",
          theta/9,theta*(1+3*a*a+5*a**6)/9)
    for b in B:
        independent_spin_sum(b,j)
        t = theta*Z(b,j)**2
        print("central, B, time, inferred, I, p, q",b,t,T[b],intensity(b,j),1/Z(b,j),1/(9*Z(b,j)))
    for b,intervals in BLUE.items():
        print("high field, B, predicted, read",b,intensity(b,j),
              [ib((u+v)/2) for u,v in intervals])
    print("red 140", ib(sum(RED140[0])/2))
    print("bulk check", [polar(120,j,u) for u in (55,57)])
    for c in (-15,-41,-48,-50):
        print("scale J, times using 0.55 ps and ratio",c,
              [4.95*Z(b,c)**2 for b in (55,90)],(Z(90,c)/Z(55,c))**2)
    for weighted in (False,True):
        L = infer(*SWEEP[0])[3]/polar(55,j)**2*Z(55,j)**int(weighted)
        for b in [45,90,138]:
            print("central strength",weighted,b,
                  acoustic(theta*Z(b,j)**2,L*polar(b,j)**2/Z(b,j)**int(weighted)))


@lru_cache(None)
def zbox(b,j,t):
    # Positive rational Taylor sums for a positive argument. Invert for x < 0.
    def e(x):
        if x < 0:
            l,r = e(-x)
            return 1/r,1/l
        check(x < 10,"series range")
        d = sum(x**i/factorial(i) for i in range(51))
        return d,d+x**51/factorial(51)/(1-x/52)
    v = [e((s*(s+1)*Q(j)+Q('1.343428')*b*m)/t)
         for s in range(3) for m in range(-s,s+1)]
    return tuple(sum(tail) for tail in zip(*v))


def test_power():
    # The lower and upper estimates from the optical pixels at 55 and 80 T.
    z = zbox(0,-49,79)[0]/zbox(55,-49,79)[1]
    y = zbox(0,'-35.9',79)[1]/zbox(80,'-35.9',79)[0]
    check(z>Q('.830')>(Q('276.5')-179)/134+Q('.1'),"J lower")
    check(y<Q('.575')<(Q('276.5')-186)/134-Q('.1'),"J upper")
    def time(row,h):
        return ((Q('423.5')-row)/Q('1.246')-11)*(1-h)/h
    low = time(214,Q('.081'))/time(321,Q('.050'))
    high = time(201,Q('.077'))/time(349,Q('.047'))
    one = zbox(85,'-35.9',77)[1]/zbox(65,'-35.9',77)[0]
    three = (zbox(85,-49,77)[0]/zbox(60,-49,77)[1])**3
    print("F55,F80,low,high,one,three",*[float(x) for x in (z,y,low,high,one,three)])
    check(one<Q('1.316')<Q('1.3167')<low,"one")
    check(three>Q('2.084')>Q('2.031')>high,"three or more")
    # A time-only witness even for optical midpoints, h unchanged.
    # Alternating arctangent series and Machin's identity bracket pi.
    def atan_box(m):
        v = sum(Q((-1)**i,(2*i+1)*m**(2*i+1)) for i in range(16))
        return v,v+Q(1,33*m**33)
    pi0,pi1 = Q('3.14159265358979'),Q('3.14159265358980')
    a0,a1 = atan_box(5)
    b0,b1 = atan_box(239)
    check(pi0 < 16*a0-4*b1 < 16*a1-4*b0 < pi1,"pi")
    for b,h,a in SWEEP:
        p = Q(str(h))
        l,r = zbox(b,-43,77)
        al = 11+4*pi0**2*Q('3.52')*l*l*p/(1-p)
        ar = 11+4*pi1**2*Q('3.52')*r*r*p/(1-p)
        lo,hi = ((Q(185),Q(230)) if b==90 else
                 tuple((Q('423.5')-v)/Q('1.246') for v in reversed(INK[b])))
        check(lo < al <= ar < hi, "time witness")
        il = zbox(0,-43,79)[0]/zbox(b,-43,79)[1]
        ir = zbox(0,-43,79)[1]/zbox(b,-43,79)[0]
        from optics import obsrows
        for u,v in obsrows[B.index(b)][:2]:
            c = Q(553-u-v,268)
            check(c-Q('.1') < il <= ir < c+Q('.1'),"optical witness")
        print("time witness",b,float(al),float(il))


def environment(b,t=77):
    return Z(b,-41,t)*Z(b,0,t)/Z(b,-28,t)


def joint():
    L = infer(*SWEEP[0])[3]*Z(55,-48)/polar(55,-48)**2
    print("amplitude constant",L)
    for model in ('square','environment'):
        print(model)
        dh,di,dp = [],[],[]
        for b,h,a in SWEEP+[(45,0,0),(138,0,0)]:
            if model == 'square':
                j = -48
                t = 4.59*Z(b,j)**2
                m = L*polar(b,j)**2/Z(b,j)
            else:
                j = -41
                t = 2.46*environment(b)
                m = .0002572*((polar(b,0)+polar(b,j))/2)**2
            i = intensity(b,j)
            H,A = acoustic(t,m)
            print(b,*['%.6f'%x for x in (t,i,H,A)])
            if b not in B:
                continue
            low,high = attenuation(b,a,'ink')
            check(low < A < high,"attenuation trace")
            dh.append(abs(H-100*h))
            for k in range(2):
                di.append(abs(i-O[b][k]))
                u,v = E[b][k]
                dp.append(max(0,u-i,i-v))
        print("max drops, optical midpoint, pixel residual",max(dh),max(di),max(dp))
        check(max(dh)<.2 and max(dp)<.1,"witness")
    for j in (3.42,-14.5,2.73,-14.1,0,-28):
        print("exchange and ratio",j,Z(90,j)/Z(55,j))
    print("conditional rate ratio",Z(90,0)/Z(55,0)*Z(55,-28)/Z(90,-28))
    for temp in (60,65,70,77,80,85,90):
        print("T, tau ratios and product ratios",temp,
              (Z(90,-48,temp)/Z(55,-48,temp))**2,environment(90,temp)/environment(55,temp),
              Z(90,-48,temp)/Z(55,-48,temp),Z(90,0,temp)/Z(55,0,temp)*Z(55,-28,temp)/Z(90,-28,temp))
    for b in (100,110,120,130,140):
        print("test field, predicted times",b,4.59*Z(b,-48)**2,2.46*environment(b))
    for b in (55,90):
        print("q(B) and P_s",b,1/(9*Z(b,-48)),1/Z(b,-48),
              Z(b,-28)/Z(b,0)/2.46)



def power_limits():
    # Optical half-spaces for a single equilibrium curve for the two blue traces.
    for edges in (True,False):
        rows = data(0,'endpoints',.002)
        obs = [(b,*E[b][k]) if edges else (b,O[b][k],O[b][k])
               for b in B for k in (0,1)]
        a = bisect(lambda j: min(y+.1-intensity(b,j) for b,x,y in obs),-100.,0.)
        c = bisect(lambda j: max(x-.1-intensity(b,j) for b,x,y in obs),-100.,0.)
        for j in (a,c):
            lower = max((log(l/R)/log(Z(b,j)/Z(d,j)),b,d)
                        for b,l,r,*_ in rows for d,L,R,*_ in rows if b>d)
            upper = min((log(r/L)/log(Z(b,j)/Z(d,j)),b,d)
                        for b,l,r,*_ in rows for d,L,R,*_ in rows if b>d)
            print("edges, j, power bounds and active fields",edges,j,lower,upper)
            check(lower[0]<2<upper[0],"overlap of exponent intervals")
    rows = data(0,'endpoints',.003)
    first = max(l/Z(b,-41) for b,l,r,*_ in rows)
    last = min(r/Z(b,-41) for b,l,r,*_ in rows)
    print("n=1, j=-41, dh=.003, theta bounds",first,last)
    check(first<11.24<last and all(abs(intensity(b,-41)-O[b][k])<.1
          for b in B for k in (0,1)), "wider witness")
    critical = (5-sqrt(55))/10
    def pulse(c):
        return (65-36*c-60*c*c+40*c**3)/81
    theta = calibrated(2)[1]
    close(pulse(1),1/9)
    print("pulse C, eta ranges",[(pulse(c),theta*pulse(c)) for c in (-1,critical)])
    print("sudden pulse with memory scale",W*W*T[55])


if __name__ == "__main__":
    spin()
    central()
    test_power()
    power_limits()
    joint()
    if len(sys.argv)==3 and sys.argv[1]=="--raster":
        high_field(sys.argv[2])


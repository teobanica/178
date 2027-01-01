"""Sections 6-7. Run python3 pairs.py with oxygen.py in the same folder (3.9+, stdlib).
Use python3 pairs.py --raster page.jpg for an optional Pillow cross-check of
the black ink in a 1224 x 1584 rendering of arXiv:2109.05189 p.4, Fig. 4.
Rendering, compression and overlap of colored curves affect the last pixels.
Input rectangles and error limits below are scenarios, not a probability law.
The rational threshold checks and polynomial proof are exact. Other printed
estimates use floating point. See the paper for the hypotheses of each test.
"""
from math import exp, cosh, sinh, pi, sqrt, tanh
from itertools import combinations
from fractions import Fraction as Q
import sys
from oxygen import SWEEP, zeeman, depleted, physical, check, close

B = [b for b, _, _ in SWEEP]
E = [a-11 for _, _, a in SWEEP]
Y = [zeeman(b) for b in B]
C = Y[-1]/Y[0]
# Rows in the 3 columns centered at 203 + 3.6 B (zero-based), envelope of ink.
INK = {10:(403,405),55:(355,366),60:(333,349),65:(321,332),70:(298,309),
       75:(271,282),80:(241,250),85:(201,214),90:(165,173)}


def ordinate(row):
    return (423.5-row)/1.246


def read_ink(path):
    from PIL import Image
    im = Image.open(path).convert('RGB')
    check(im.size == (1224,1584), 'expected 1224 x 1584 image')
    for b in INK:
        x = round(203+3.6*b)
        low,high = ((9,30) if b == 10 else (28,78) if b<=60 else
                    (52,160) if b<=75 else (115,230))
        rows = []
        for i in range(130,416):
            for j in range(x-1,x+2):
                p = im.getpixel((j,i))
                if low < ordinate(i) < high and max(p)<143 and max(p)-min(p)<50:
                    rows.append(i)
        print('B, computed rows, recorded rows',b,(min(rows),max(rows)) if rows else [],INK[b])
    blue = []
    for row in range(330,402):
        r,g,b = im.getpixel((401,row))
        if b>r+38 and g>r+14 and b>125:
            blue.append(row)
    print('132 MHz visible rows near 55 T',blue)
    print('Check cap rows near 141 and 191',
          [i for i in range(120,226)
           if sum(max(im.getpixel((j,i)))<115 for j in range(537,550))>=6])


def observations():
    for b,(i,j) in INK.items():
        print('graph envelope B, x, A', b,round(203+3.6*b),ordinate(j),ordinate(i))
    print('132 MHz visible ordinates',ordinate(360),ordinate(357))
    print('90 T bar caps',ordinate(191),ordinate(141))
    for b in (55,60,65,70):
        c = zeeman(90)/zeeman(b)
        print('B, ceiling, required A given A90=185',b,c,11+174/c)
    print('Three-field ceiling and lower ratio',
          (zeeman(90)-zeeman(10))/(zeeman(55)-zeeman(10)),175/50)
    for e1,e2 in [(44,194),(49,174)]:
        deficit = e2-C*e1
        print('excesses, deficit, share, multiplier, amplitude ratio',
              e1,e2,deficit,deficit/e2,e2/(C*e1),exp(-.00722*deficit))
        for c in [C,depleted(90,-30)/depleted(55,-30),depleted(90)/depleted(55)]:
            print('ceiling, missing fraction, required gain',c,1-c*e1/e2,e2/(c*e1))
    print('Common increment error to remove nominal endpoint contrast',(194-C*44)/(C-1))
    for a0 in (11,19.04):
        F1 = physical(55,.04,11)[2]
        w = ((a0+C*((49+a0)*F1-a0))/(.972*(174+a0)))**(1/3)
        print('a0 and break-even speed drop for corrected model',a0,1-w)
    s = 75*2/2.01
    print('common T and g stress ceiling',zeeman(90,s)/zeeman(55,s))
    print('also shifting fields independently by 1 T',zeeman(91,s)/zeeman(54,s))
    print('heating test derivatives, exponent bound',
          2*.671714*90/tanh(.671714*90/75),
          (90/55)**2*exp(180*2.03/75**2))


def minimax(M,weights=(1,)*8):
    z = Y if M is None else [depleted(b,-M) for b in B]
    check(all(E[i+1]*z[i]>E[i]*z[i+1] for i in range(7)), 'ordered input')
    err,i,j = max(((E[j]*z[i]-E[i]*z[j])/(weights[j]*z[i]+weights[i]*z[j]),i,j)
                  for i,j in combinations(range(8),2))
    k = (E[i]+err*weights[i])/z[i]
    residuals = [k*z[n]-E[n] for n in range(8)]
    close(max(abs(v)/w for v,w in zip(residuals,weights)),err)
    print('M, weighted error, contact fields, coefficient, residuals',
          M,err,B[i],B[j],k,[round(r,5) for r in residuals])
    return err


def root(fun,lo,hi):
    check(fun(lo)<0<fun(hi),'root not bracketed')
    for _ in range(65):
        mid = (lo+hi)/2
        if fun(mid)<0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def exchanges():
    for M in [0,15,30,45,60,90,120,150,None]:
        minimax(M)
    minimax(None,E)
    f = lambda M: depleted(90,-M)/depleted(65,-M)-2
    M = root(f,121.73079,121.73081)
    close(minimax(M),20.)
    for m in (30,60,100):
        r = f(m)+2
        c = zeeman(90)/zeeman(65)
        p = (2-r)/(c-r)
        print('M, cap, strong exchange share at 65 and 90 T',m,r,p,c*p/2)


def exact_limits():
    """Positive rational enclosures for nominal data taken as printed.
    exp via terms 0..50, geometric tail from term 51. Round endpoints
    outwards on a rational grid. No rounding guarantees are needed from libm.
    """
    def exponential(x):
        check(isinstance(x,Q) and 0<=x<=5, 'Taylor range')
        term = total = Q(1)
        for i in range(1,51):
            term *= x/i
            total += term
        top = total+term*x/51/(1-x/52)
        d = 10**25
        return Q(int(d*total),d),Q(int(d*top)+1,d)

    def zeeman_box(b):
        # y = (exp(x)-1)^2/(2 exp(x)), increasing in exp(x) for x>0.
        return tuple((v-1)**2/(2*v) for v in exponential(Q('1.343428')*b/77))

    y = [zeeman_box(b) for b in B]
    for i in range(7):
        check(E[i+1]*y[i][0] > E[i]*y[i+1][1],'strict ordering')
    cl,cu = y[-1][0]/y[0][1],y[-1][1]/y[0][0]
    check(Q('3.034983')<cl<cu<Q('3.034984'),'55 T cap')
    check(174-49*cu>Q('25.28') and 1-49*cu/174>Q('.1453'),'missing')
    check(174>Q('1.17')*49*cu,'gain')
    exact = []
    for i,j in combinations(range(8),2):
        # decreasing in c = y_j/y_i
        lo,hi = y[j][0]/y[i][1], y[j][1]/y[i][0]
        exact.append(((E[j]-hi*E[i])/(1+hi),(E[j]-lo*E[i])/(1+lo),i,j))
    active = max(exact)
    check(active[2:]==(2,7) and all(t==active or t[1]<active[0] for t in exact),
          '65 and 90 T unique active pair')
    check(Q('16.95043') < active[0] < active[1] < Q('16.95044'),'minimax error')

    def at(m):
        l,u = exponential(2*m/77)
        return Q(1)/u,Q(1)/l

    def shape_box(a,i):
        # numerator and denominator evaluated separately using positive terms
        def values(v,z):
            w = (2*v+10*v**3)*z+4*v**3*z*z
            return w,1+3*v+5*v**3+w
        low = values(a[0],y[i][0])
        high = values(a[1],y[i][1])
        return low[0]/high[1],high[0]/low[1]

    a,b = at(Q('121.73079')),at(Q('121.73081'))
    check(shape_box(a,7)[1] < 2*shape_box(a,2)[0] and
          shape_box(b,7)[0] > 2*shape_box(b,2)[1],'exchange root')
    whole = (b[0],a[1])
    ll,uu = shape_box(whole,2)
    for i in (0,1,3,4,5,6):
        l,u = shape_box(whole,i)
        check(E[i]-20 < 87*l/uu <= 87*u/ll < E[i]+20,'six interior residuals')
    cmax = y[7][1]/y[2][0]
    rmax = shape_box(at(Q(30)),7)[1]/shape_box(at(Q(30)),2)[0]
    pmin = (2-rmax)/(cmax-rmax)
    check(pmin>Q('.78') and 1-rmax*(1-pmin)/2>Q('.82'),'strong exchange shares')
    print('Exact rational checks passed for error thresholds, support and missing shares.')


def poly_certificate():
    # Recover coefficients in u,v by exact interpolation at integers.
    # A and D below are polynomials in a,t. A=denominator, D=numerator.
    # t>=1: t=1+u, remove factor t*a. 0<t<=1: t=1/(1+u).
    # In a use the split at a=1/4. Degree <=4 in u and <=9 in v.
    def value(u,v,large_t,large_a):
        t = 1+u if large_t else Q(1,1+u)
        a = Q(1,4)+v if large_a else Q(1,4*(1+v))
        j = 1+t
        h = 1+3*t+Q(9,5)*t*t
        A = (1+15*a*a+20*a**3)*(1+3*j*a+5*h*a**3)**2
        D = (j+15*h*a*a+20*j*h*a**3)*(1+3*a+5*a**3)**2
        g = (j*A-D)/(a*t) if large_t else (2*A-D)*(1+u)**4
        return g if large_a else g*(1+v)**9

    def coeffs(values):
        # Newton basis to ordinary powers. All arithmetic is rational.
        c = [Q(0)]*len(values)
        basis = [Q(1)]
        for k in range(len(values)):
            for l,p in enumerate(basis):
                c[l] += p*values[0]
            basis = [(a-k*b)/(k+1) for a,b in zip([Q(0)]+basis,basis+[Q(0)])]
            values = [b-a for a,b in zip(values,values[1:])]
        return c

    for lt in (True,False):
        for la in (True,False):
            grid = [[value(u,v,lt,la) for v in range(10)] for u in range(5)]
            powers = [coeffs(v) for v in zip(*[coeffs(r) for r in grid])]
            coeff = [v for line in powers for v in line]
            check(min(coeff)>=0 and coeff[0]>0,'polynomial certificate')
            for u,v in [(Q(1,7),Q(1,3)),(7,11)]:
                check(sum(b*u**i*v**j for j,row in enumerate(powers)
                          for i,b in enumerate(row))==value(u,v,lt,la),'interpolation')
            print('large t, large a, number positive, min positive, sum',
                  lt,la,sum(x>0 for x in coeff),min(x for x in coeff if x>0),sum(coeff))


def variances():
    poly_certificate()
    for temp,g in [(77,2),(75,2.01)]:
        x = g*.671714*90/temp
        j = (1+2*cosh(x))/3
        h = (1+2*cosh(x)+2*cosh(2*x))/5
        print('T,g,j,h',temp,g,j,h)
        for M in (0,15,30,60,120,300):
            a = exp(-2*M/temp)
            v = (j+15*h*a*a+20*j*h*a**3)/(1+15*a*a+20*a**3)
            v *= ((1+3*a+5*a**3)/(1+3*j*a+5*h*a**3))**2
            def var(p):
                m = (p[1]+3*p[2])/sum(p)
                return sum(w*(i-m)**2 for w,i in zip(p,[0,1,3]))/sum(p)
            close(v,var([1,3*j*a,5*h*a**3])/var([1,3*a,5*a**3]))
            check(v<=max(j,2),'exchange ratio')
            print('M and variance growth',M,v)
        for a0,e,r,w in [(11,194,.972,.915),(19.04,194,.972,.915),
                          (21.14,174,.972,.915),(21.14,174,.965,.91)]:
            H = r*w**3*(1+e/a0)
            for k in (h,max(2,j)):
                print('a0, increment, H, cap, shortfall, scale, bulk scale, amplitude',
                      a0,e,H,k,1-k/H,H/k,(1+(H-1)/.375)/k,sqrt(H/k))
    b = 2*.671714*90
    x = b/90
    print('minimum log Zeeman slope',b*(2*sinh(x)+4*sinh(2*x))/(1+2*cosh(x)+2*cosh(2*x)))


def moving_time(a55=55,a90=205):
    omega = 2*pi*38e6
    d1,d2 = 1/960-1/1000,1/915-1/1000
    t1,t2 = [(a-11)*1e-15/(4*pi**2*d) for a,d in [(a55,d1),(a90,d2)]]
    m1,m2 = d1*(1+(omega*t1)**2),d2*(1+(omega*t2)**2)
    M = root(lambda m: depleted(90,-m)/depleted(55,-m)-m2/m1,0.,150.)
    lam = m1/depleted(55,-M)
    slope = (t2-t1)/(Y[-1]-Y[0])
    intercept = t1-slope*Y[0]
    print('Endpoints, strength ratio, -J/kB, strength, time intercept and slope in ps',
          a55,a90,m2/m1,M,lam,1e12*intercept,1e12*slope)
    errors = []
    for b,h,a in SWEEP:
        tau = intercept+slope*zeeman(b)
        d = lam*depleted(b,-M)/(1+(omega*tau)**2)
        A = 11+4*pi**2*1e15*d*tau
        s = 100*d/(.001+d)
        print('B, speed drop %, A, time ps',b,s,A,tau*1e12)
        if b in (55,90):
            close(s,100*h)
            close(A,a55 if b==55 else a90)
        else:
            errors.append((abs(s-100*h),abs(A-a)))
    print('Largest interior deviations',*[max(x) for x in zip(*errors)])
    hmin = depleted(90,0)/depleted(55,0)
    print('Mean time ratio and AF limit',t2/t1,C/hmin)
    lmax = lambda y: (10*y+4*y*y)/(5+10*y+4*y*y)
    for lower in [hmin,lmax(Y[-1])/lmax(Y[0])]:
        k = C/lower
        ratio = t2/t1
        if ratio<k:
            upper = t1*t2*(k-1)/(k*t1-t2)
            lower_t = (k*t1-t2)/(k-1)
            width = ((sqrt(k*ratio)-1)/(sqrt(k)-sqrt(ratio)))**2
            print('K, min upper ps, max lower ps, width',k,upper*1e12,lower_t*1e12,width)
            for F in (132,210):
                Omega = 2*pi*F*1e6
                b = (omega/Omega)**2
                check(Omega*t2 < .5,'frequency range')
                print('F, two-field upper bound, moving line at 55 T',
                      F,b+(1-b)/(2*Omega*upper),(1+(omega*t1)**2)/(1+(Omega*t1)**2))


if __name__ == '__main__':
    if len(sys.argv)>1:
        check(len(sys.argv)==3 and sys.argv[1]=='--raster','use --raster page.jpg')
        read_ink(sys.argv[2])
    observations()
    exact_limits()
    exchanges()
    variances()
    moving_time()
    moving_time(60,185)

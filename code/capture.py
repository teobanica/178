"""Four-spin selection, Section 11. Run python3 -B capture.py in this directory.

Uses only the Python 3.9+ standard library. The recoupling table and full
81-component Taylor cross-check use integers or fractions. The additional
field comparisons and illustrative capture models use floating point.
See switching.py for certified error bounds on the finite-duration fit.
"""
from fractions import Fraction as F
from itertools import product
from math import cosh, exp, log

from dynamics import Z, polar
from optics import SWEEP, O, attenuation
from oxygen import check, close
from rearrange import acoustic, calibrated, G, intensity
from switching import transition

labels = range(3)
states = list(product(labels, repeat=4))


def proj6(s, i, j, k, l):
    """6 times a two-site projection in the Cartesian spin-one basis."""
    identity = int(i == k and j == l)
    swap = int(i == l and j == k)
    scalar = int(i == j and k == l)
    return (2*scalar, 3*(identity-swap), 3*(identity+swap)-2*scalar)[s]


def recouple(s, u, v):
    tr = sum(proj6(s,k,l,m,n)*proj6(u,j,m,i,k)*proj6(v,j,n,i,l)
             for i,j,k,l,m,n in product(labels,repeat=6))
    return F(tr, 3*(2*s+1)*6**3)


W = [[[recouple(s,u,v) for v in labels] for u in labels] for s in labels]


def contraction_checks():
    ref = [[20,0,0,60,0,100],[0,20,0,15,25,75],[0,0,20,15,45,35]]
    for s in labels:
        a = W[s]
        check(sum(map(sum,a))==1, "probability")
        check(all(a[i][j]==a[j][i] for i,j in product(labels,repeat=2)), "symmetry")
        vals = [180*a[i][j] for i,j in product(labels,repeat=2) if i<=j]
        check(vals == ref[s], "recoupling table")
        print("180 W",s,*vals)
    # From the diagonal pair sum -3 and probability 5/9 of 00.
    p = F(5,9)
    q = (3+2-6*p)/4
    check((p,q,1-p-q)==(F(5,9),F(5,12),F(1,36)), "square ground state")


# Independent calculation in the full Cartesian space. No coupled-spin
# basis, reduced evolution matrices or recoupling probabilities used.
def edge(i,j):
    """Rows for S_i dot S_j = swap - delta delta^t."""
    rows = []
    for x in states:
        y = list(x)
        y[i],y[j] = y[j],y[i]
        plus = states.index(tuple(y))
        minus = []
        if x[i] == x[j]:
            for a in labels:
                y[i] = y[j] = a
                minus.append(states.index(tuple(y)))
        rows.append((plus,minus))
    return rows


old = (edge(0,1),edge(2,3))
new = (edge(0,2),edge(1,3))


def act(edges,x):
    return [x[i]+x[j]-sum(x[k] for k in a)-sum(x[k] for k in b)
            for (i,a),(j,b) in zip(*edges)]


def full(s, degree=160):
    """Exact squared projection of the Taylor polynomial at lambda=4."""
    # A nonzero scalar, alternating tensor or symmetric traceless tensor
    # supplies a representative vector of spin s on sites 3 and 4.
    def tensor(k,l):
        a,b = int((k,l)==(0,1)),int((k,l)==(1,0))
        return [int(k==l),a-b,a+b][s]
    re = [int(i==j)*tensor(k,l) for i,j,k,l in states]
    n0 = sum(v*v for v in re)
    im = ore = oim = [0]*81
    sr,si,den = re,im,1
    def step(v,prev,n):
        return [4*(x+n*(y-z)) for x,y,z in
                zip(act(old,v),act(new,prev),act(old,prev))]
    for n in range(degree):
        # Taylor vectors multiplied by n! have Gaussian integer entries.
        nr = step(im,oim,n)
        ni = [-v for v in step(re,ore,n)]
        ore,oim,re,im = re,im,nr,ni
        den *= n+1
        sr = [(n+1)*a+b for a,b in zip(sr,re)]
        si = [(n+1)*a+b for a,b in zip(si,im)]
    def contracted(v,j,l):
        return sum(v[states.index((i,j,i,l))] for i in labels)
    norm = sum(contracted(v,j,l)**2 for v in (sr,si)
               for j,l in product(labels,repeat=2))
    ans = F(norm,3*n0*den**2)
    box,err = transition(s,F(4),degree)
    check(box.lo <= ans <= box.hi, "full 81-state vs reduced model")
    check(err < F(1,10**21), "reduced residual")
    print("full Taylor projection, s =",s, float(ans))


def split(duration, degree=480):
    """Start in the square ground state. Hold the new coupling at K=100 K,
    reduce the old one linearly to zero. Duration in ps as a decimal string.
    In scaled coordinates the initial vector (10,5,1) has norm sqrt(180).
    """
    from switching import norm_bound, enclose, HBAR
    lam = 100*F(duration)/HBAR
    p,h = lam.numerator,3*lam.denominator
    old3 = (-12,-6,6)
    initial3 = ((-12,-12,0),(-4,-9,-5),(0,-3,-3))  # 3(A+D)
    weights = (1,3,5)
    re,im = [10,5,1],[0,0,0]
    check([dot(row,re) for row in initial3]==[-18*x for x in re],"square eigenstate")
    check(sum(x*x*w for x,w in zip(re,weights))==180,"normalization")
    X,Y,den = re,im,1
    ore,oim = im,im
    def step(v,prev,n):
        return [p*(dot(row,v)-n*h*a*x) for row,a,x in zip(initial3,old3,prev)]
    for n in range(degree+1):
        nr = step(im,oim,n)
        ni = [-v for v in step(re,ore,n)]
        if n==degree:
            break
        ore,oim,re,im = re,im,nr,ni
        den *= (n+1)*h
        X = [(n+1)*h*a+b for a,b in zip(X,re)]
        Y = [(n+1)*h*a+b for a,b in zip(Y,im)]
    # Bound the residual even before dividing by the initial norm.
    def linear(v):
        return [a*b for a,b in zip(v,old3)]
    err = F(norm_bound(weights,nr,ni),(degree+1)*den*h)
    err += F(p*norm_bound(weights,linear(re),linear(im)),(degree+2)*den*h)
    check(err < F(1,10**21),"exit residual")
    prob = F(dot(weights,X)**2+dot(weights,Y)**2,9*180*den**2)
    rad = (2+err)*err
    print("square exit",duration,enclose(prob-rad,prob+rad).decimal(10))


def chars(b,t=77):
    x = G*b/t
    z = 1+2*cosh(x)
    return 1,z,z+2*cosh(2*x)


def weights(b,j,t=77):
    w = exp(2*j/t)
    return [a*y for a,y in zip((1,w,w**3),chars(b,t))]


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def sudden(f):
    return [sum(W[s][i][j]*f[i]*f[j] for i,j in product(labels,repeat=2))
            for s in labels]


def independent():
    mat = ((1,3,5),(2,3,-5),(2,-3,1))
    # Verify three quadratic identities using diagonal and mixed terms.
    for f in product((0,1),repeat=3):
        for row,d in zip(mat,(9,18,18)):
            check(d*dot(row,sudden(f))==dot(row,f)**2, "independent capture")
    check(sudden((F(9,14),F(9,14),0))==sudden((1,F(13,28),F(1,28))), "ordered")
    a,b = (0,F(3,5),0),(1,F(1,10),F(1,10))
    check(sudden(a)==sudden(b)==[F(12,100),F(3,100),F(3,100)], "two spin rules")
    for f,eta in [(a,.61128),(b,.61128),((1,exp(-100/77),exp(-300/77)),.828)]:
        print("acceptance",f,"eta",eta)
        c = sudden(f)
        for B,h,obs in SWEEP+[(45,0,0),(138,0,0)]:
            q = dot(c,weights(B,-41))
            t = eta*Z(B,-41)**2/q
            H,A = acoustic(t,.0002425*polar(B,-20)**2)
            I = intensity(B,-41)
            print(B,*(round(x,6) for x in (t,H,A,I,f[0]**2/(9*q))))
            if h:
                L,U = attenuation(B,obs,"ink")
                check(L<A<U and abs(H-100*h)<.177, "acoustics")
                check(max(abs(I-y) for y in O[B][:2])<.086,"optics")


def square(k):
    r = exp(-k/77)
    c = [(5+3*r**4+r**6)/9, (15*r+10*r**3+3*r**5+8*r**6)/36,
         (7*r**3+18*r**5+8*r**6+3*r**7)/36]
    for s in labels:
        d = sum(W[s][l][q]*r**(6+(s*(s+1)-l*(l+1)-q*(q+1))//2)
                for l,q in product(labels,repeat=2) if W[s][l][q])
        close(d,c[s])
    x,y = [dot(c,chars(b)) for b in (55,90)]
    print("thermal square K, singlet shares, product ratio",k,c[0]/x,c[0]/y,x/y)


def bounds():
    j = calibrated(2)[0]
    def col(b,u,v):
        return dot(weights(b,j),[W[s][u][v] for s in labels])
    rho,u,v = min((col(90,u,v)/col(55,u,v)-1,u,v)
                  for u,v in product(labels,repeat=2) if u+v)
    check((u,v)==(1,1),"minimizing column")
    print("rho and upper fraction at 5 percent",rho,(1/.95-1)/rho)
    for k in (82,-2*j,100,250,251):
        square(k)
    for n in (9,4.5):
        val = (n+weights(55,-49)[1])/(n+weights(90,-49)[1])
        print("uniform bound",n,val)
        check(val < (.9471 if n==9 else .9085),"triplet transmission")
    print("minimum exchange scale",77*log((.95*chars(90)[1]-chars(55)[1])/.10))


if __name__ == "__main__":
    contraction_checks()
    for s in labels:
        full(s)
    for tau in ("0",".08",".16",".25",".30",".40",".55","1"):
        split(tau)
    bounds()
    independent()


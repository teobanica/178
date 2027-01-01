"""Direct test of the optical product in Section 9.
Run python3 optics.py next to oxygen.py, pairs.py and dynamics.py, Python 3.9+.
Floating point graph examples; exact rational proofs of all mixture bounds.
Optional: python3 optics.py --raster page8.jpg (also needs Pillow).
Reference raster: 1224 x 1584 pixels, arXiv:2109.05189 p.8 Fig.9(d).
Re-rendering this two-column preprint may affect color or pixel thresholds.
No figures redistributed. Observations below are readings, not raw data.
"""
import sys
from math import log, pi, factorial, lcm
from fractions import Fraction as Q
from oxygen import check, close, SWEEP
from dynamics import infer, Z
from pairs import INK, ordinate

# (0-1) blue up/down, (0-0) magenta up/down. No assignment of magenta at 55 T.
NAMES = ['01 up','01 down','00 up','00 down']
obsrows=[[(165,170),(179,183)],
[(166,171),(180,185),(159,164),(186,193)],
[(169,173),(183,191),(165,167),(198,204)],
[(171,178),(189,196),(178,186),(203,208)],
[(177,181),(192,198),(183,186),(205,210)],
[(180,186),(196,204),(187,189),(208,213)],
[(185,193),(204,209),(193,200),(213,218)],
[(192,198),(207,214),(198,203),(219,225)]]
ib=lambda y:(276.5-y)/134
B=[row[0] for row in SWEEP]
O={b:[ib((u+v)/2) for u,v in row] for b,row in zip(B,obsrows)}
E={b:[(ib(v),ib(u)) for u,v in row] for b,row in zip(B,obsrows)}
T={b:infer(b,h,A)[2] for b,h,A in SWEEP}

def raster(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    check(im.size==(1224,1584),"render preprint p.8 at 1224 by 1584")
    def color(c):
        r,g,b = c
        if r-g>=35 and r-b>=12:
            return 'r'
        if b-r>=30 and g-r>=14:
            return 'b'
        return '.'
    for b,old in zip(B,obsrows):
        x = round(906+1.14*b)
        found = []
        for v in ('b' if b==55 else 'br'):
            rows = [y for y in range(158,235) if any(
                color(im.getpixel((xx,y)))==v for xx in range(x-1,x+2))]
            groups = []
            for y in rows:
                if not groups or y-groups[-1][-1]>3:
                    groups.append([])
                groups[-1].append(y)
            found += [(g[0],g[-1]) for g in groups]
        print("B, column, optical rows found, stored",b,x,found,old)
    bar = [y for y in range(230,268) if max(im.getpixel((1083,y)))<128]
    if bar:
        print("optical bar rows and half-length",min(bar),max(bar),(max(bar)-min(bar))/268)


def attenuation(b,A,scenario):
    if scenario=='nominal':
        return A,A
    if scenario=='bar':
        return (185,225) if b==90 else (A,A)
    if scenario not in ('ink','endpoints'):
        raise ValueError(scenario)
    if b==90:
        return 185,230
    if scenario=='endpoints' and b==55:
        return 45,60
    low,high=INK[b]
    return ordinate(high),ordinate(low)


def data(branch,scenario='nominal',dh=0.,correct=False,edges=False):
    """Intervals (field, t_low, t_high, I_low, I_high) for one branch."""
    out=[]
    for b,h,A in SWEEP:
        if branch>=len(O[b]):
            continue
        L,U=attenuation(b,A,scenario)
        t=lambda a,d:(a-11)*(1-d)/(4*pi**2*d)
        # One possible temperature transfer; nominal comparisons do not use it.
        c=Z(0)*Z(b,T=79)/(Z(b)*Z(0,T=79)) if correct else 1.
        lo,hi=E[b][branch] if edges else (O[b][branch],)*2
        out.append((b,c*t(L,h+dh),c*t(U,h-dh),lo,hi))
    return out


def error(rows,delta=.1):
    eps,b1,b2=max(((l*o-R*O2)/(l+R),b,a)
                  for b,l,r,o,h in rows for a,L,R,D,O2 in rows)
    low=max(l*(o-delta) for b,l,r,o,h in rows)
    high=min(r*(h+delta) for b,l,r,o,h in rows)
    return max(0,eps),(b1,b2),(low,high)


def readings():
    for b in B:
        print("B,t,optical midpoints,products",b,round(T[b],4),
              [round(x,5) for x in O[b]], [round(x*T[b],4) for x in O[b]])
    R=T[90]/T[55]
    print("R and required intensity ratio",R,1/R)
    for branch in range(4):
        rows=data(branch)
        b=rows[0][0]
        print(NAMES[branch],"start B, optical ratio, product ratio",
              b,O[90][branch]/O[b][branch],T[90]*O[90][branch]/(T[b]*O[b][branch]))
        print("60 to 90 T product ratio",T[90]*O[90][branch]/(T[60]*O[60][branch]))
        if branch<2:
            check(all(T[a]*O[a][branch]<T[b]*O[b][branch] for a,b in zip(B,B[1:])),
                  "unexpected decrease of nominal product")
            corr=data(branch,correct=True)
            print("adjusted product ratio",corr[-1][1]*corr[-1][3]/(corr[0][1]*corr[0][3]))
            for case in ('nominal','bar','endpoints'):
                est=data(branch,case)
                _,l,r,x,y=est[0]
                _,u,v,a,d=est[-1]
                print("55-90 only",case,error([est[0],est[-1]]),
                      "range at 0.1",u*(a-.1)/(r*(y+.1)),v*(d+.1)/(l*(x-.1)))
        for args in [('nominal',),('nominal',0,True),('nominal',0,False,True),
                     ('bar',),('ink',),('ink',.002),('endpoints',),('endpoints',.002)]:
            print("all fields",args,"delta, active pair, limits at .1",error(data(branch,*args)))
    print("corrected ratio factor",Z(90,T=79)*Z(55)/(Z(55,T=79)*Z(90)))
    for b in (55,90):
        print("model at 79 K, transfer factor",b,Z(0,T=79)/Z(b,T=79),
              Z(0)*Z(b,T=79)/(Z(b)*Z(0,T=79)))
    for lastV in [.076,.097,.106]:
        ratio=log(.194/lastV)/log(.194/.164)*.027/.076
        print("STC with trial amplitude, linear phase and literal speed",
              lastV,ratio,ratio*(1-.076)/(1-.027))


def witness(branch,J,theta,dh):
    print("Illustrative feasibility test",NAMES[branch],J,theta)
    for b,h,A in SWEEP:
        L,U=attenuation(b,A,'endpoints')
        c=4*pi**2*theta*Z(b,J)
        a=min(U,max(L,11+c*h/(1-h)))
        d=(a-11)/(a-11+c)
        area=Z(0,J,79)/Z(b,J,79)
        check(abs(d-h)<=dh+1.e-12 and abs(area-O[b][branch])<=.1,'outside test')
        close(theta*Z(b,J),infer(b,d,a)[2])
        print(b,"h, A, I, I minus center",d,a,area,area-O[b][branch])


def interior():
    # Pixel and velocity bounds for the interior test, exact rational inputs.
    def loss(y):
        return (Q("423.5")-y)/Q("1.246")-11
    R=loss(INK[85][1])/loss(INK[65][0])*Q(919*50,81*950)
    x=(Q("276.5")-obsrows[B.index(80)][0][1])/134-Q(".1")
    check(R>Q("1.3167") and x>Q(".575"),"interior comparison")
    check(Q(obsrows[2][3][0]-obsrows[2][2][1],134)>Q(".2"),"65 T gap")
    rows=data(0,"endpoints",.002)
    close(float(R),rows[6][1]/rows[2][2])
    close(float(x),E[80][0][0]-.1)
    print("min R 65 to 85",float(R),"I80 floor",float(x))


# Exact proof. All powers below are powers of u=exp(2(J/k_B)/(77*79)).
# In the lower polynomial, substitute lower y in products added, upper y
# in products subtracted. Every factor has positive coefficients in u.


def ybox(b,t):
    x=Q(1343428*b,1000000*t)
    y=sum(x**(2*i)/factorial(2*i) for i in range(1,13))
    u=y+x**26/factorial(26)/(1-x*x/(27*28))
    return y,u


def poly(b,t,h):
    y=ybox(b,t)[h]
    d=77*79//t
    return {0:Q(1),d:3+2*y,3*d:5+10*y+4*y*y}


def mul(a,b):
    v={}
    for i,x in a.items():
        for j,y in b.items():
            v[i+j]=v.get(i+j,0)+x*y
    return v


def product(lst):
    p={0:1}
    for x in lst:p=mul(x,p)
    return p


def certificate(x,r,c,raw,fields):
    B1,B2,H=fields
    vals={}
    for sig,inds in ((r,['m','a','z']),(c*x,['z','a','b']),(-1,['m','b','z']),(-c,['o','a','b'])):
        lookup={'m':(0,79 if raw else 77),'a':(B1,77),'b':(B2,77),'o':(0,79),'z':(H,79)}
        for i,q in product([poly(*lookup[tag],int(sig<0)) for tag in inds]).items():
            vals[i]=vals.get(i,0)+sig*q
    return vals

PARAMS=[
    ((55,90,90),'0.500','1.577','1',98750,98810),
    ((55,90,90),'0.493','1.591','1',98794,98850),
    ((55,90,90),'0.485','1.608','1',98845,98897),
    ((55,90,90),'0.390','1.837','1.055',99244,99278),
    ((55,90,90),'0.345','1.972','1.075',99450,99476),
    ((55,90,90),'0.343','1.9775','1.074',99464,99490),
    ((65,85,80),'0.590','1.300','.56',98750,98787),
    ((65,85,80),'0.575','1.316','.56',98808,98843)]


def transform(P,split):
    degree=705
    check(min(P)>=0 and max(P)<=degree,"degree")
    scale=1
    for v in P.values():
        scale=lcm(scale,v.denominator)
    weights={m:int(scale*q)*split**m*100000**(degree-m) for m,q in P.items()}
    for reverse in [False,True]:
        pol=[0]*(degree+1)
        for m,num in weights.items():
            n=degree-m if reverse else m
            term=num
            for j in range(n+1):
                pol[j]+=term
                term=term*(n-j)//(j+1)   # exact binomial recurrence
        check(min(pol)>0, "coefficient certificate failed")
        yield len(pol)


def proof():
    for fields,x,r,c,d,e in PARAMS:
        for raw,split in [(False,d),(True,e)]:
            P=certificate(Q(x),Q(r),Q(c),raw,fields)
            print("fields, floor, ceiling, raw, split, positive counts",
                  fields,x,r,raw,split,list(transform(P,split)))


if __name__=="__main__":
    readings()
    proof()
    interior()
    witness(1,-24.,5.9,0.)
    witness(0,-40.,10.90,.003)
    if len(sys.argv)==3 and sys.argv[1]=="--raster":
        raster(sys.argv[2])


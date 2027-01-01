"""Volume, compliance, and acoustic calibration in Sections 1 and 5.
Run python3 -B volume.py near powers.py with Python 3.9+ (standard library).
Floating-point examples using the rounded inputs in the article. Density
and magnetic derivatives at high field are assumptions, not measured data.
"""
from math import exp, log, pi, sqrt
from oxygen import factor, check, SCALE, REAL, SWEEP


def slope():
    for T,a,b,c,d in [(76,37.790,1019,38.276,1052),(78,37.498,1003,38.003,1037)]:
        print(T,"K log secant",log(d/b)/log(c/a))
    print("full density estimate, 90 T shift",
          factor(REAL-(.972**-2.5-1)/1000,11*SCALE,205*SCALE))


def susceptibility(B,j):
    gamma, T = 1.343428, 77
    weights = [(m,exp((s*(s+1)*j+gamma*B*m)/T)) for s in range(3)
               for m in range(-s,s+1)]
    def moment(k):
        return sum(m**k*w for m,w in weights)/sum(w for m,w in weights)
    return 8.31446*gamma**2/(2*.0319988*T)*(moment(2)-moment(1)**2)


def compliance():
    omega = 2*pi*38e6
    for b,h,loss in (SWEEP[0],SWEEP[-1]):
        r = 1-.028*(b/90)**2
        k = .056*b/(90**2*r)
        z = .001/(1-h)+1j*SCALE*loss
        z0 = .001+1j*SCALE*11
        x,y = (z*z-z0*z0).real,(z*z-z0*z0).imag
        f = (r**-5-1)*1e-6
        residual = x-f
        lower = residual+y*y/residual
        upper = residual+omega*1e-9*y
        print("B, 10^4 k, 10^9 X,Y,F, t (ps)",b,1e4*k,1e9*x,1e9*y,
              1e9*f,1e12*y/(omega*residual))
        print("susceptibility required: one line, cutoff",k*k/lower,k*k/upper)
        print("independent dimer values",[susceptibility(b,j) for j in (-15,-42,0)])
        if b==90:
            share = sqrt(2*upper)/k
            cap = (x+omega*1e-9*y-k*k/8)/x
            time = (k*k/8-residual)/(omega*y)*1e9
            print("slow share cap, fast cap, full fast share, time (ns)",
                  share,cap,f/x,time)
            check(share<.456 and cap<.740<f/x and time>15,"conditional bounds")


def reference():
    a = 17*1e15/(44.4e6)**2
    print("44.4 MHz, Galt, line normalized at 50 MHz",a,11*(50/44.4)**2)
    for loss in (11.6,11.6*(50/44.4)**2):
        print("relative allowance using 8.6",(loss-8.6)/(loss+8.6))
    print("widths at 3 GHz in Hz",27.5*1000/pi,11e-15*(3e9)**2*1000/pi)
    k = ((50/38)**2-1)/(1-(50/3000)**2)
    a = 11+1.1*k
    bound = (1-(38/3000)**2)*REAL**2/(SCALE**2*(a+194)*(a-9.9))
    print("38 MHz ceiling and required R",a,bound)
    check(a<11.805 and bound>600000,"frequency comparison")


if __name__ == "__main__":
    slope()
    compliance()
    reference()

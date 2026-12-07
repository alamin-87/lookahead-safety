# notebook cell 16
from scipy.optimize import brentq

def calibrate(H, r, k, T_ref, eta_ref=0.5):
    """p_adv such that the base policy's violation probability hits eta_ref."""
    def f(p):
        P,U,pi = E.build_chain(H, r, p_adv=p)
        mu=np.zeros(H+1); mu[0]=1.0
        return E.violation_prob(P,U,pi,H+1,2,T_ref,k,1.0,mu) - eta_ref
    lo, hi = 1e-4, 0.999
    if f(lo) > 0 or f(hi) < 0:
        return None
    return brentq(f, lo, hi, xtol=1e-6)

H, k, T_ref = 12, 2, 120
print(f"calibrating at T_ref={T_ref}, eta_ref=0.5   (Thm 3 needs T >= {4*(H-k)/0.5:.0f})\n")
print(f"{'r':>6}{'p_adv*':>10}" + "".join(f"{f'eta0 T={T}':>12}" for T in [80,120,200,320]))
cal={}
for r in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]:
    p = calibrate(H, r, k, T_ref)
    if p is None:
        print(f"{r:>6}{'--':>10}   uncalibratable"); continue
    cal[r]=p
    P,U,pi = E.build_chain(H, r, p_adv=p); mu=np.zeros(H+1); mu[0]=1.0
    row=[E.violation_prob(P,U,pi,H+1,2,T,k,1.0,mu) for T in [80,120,200,320]]
    print(f"{r:>6}{p:>10.4f}" + "".join(f"{v:>12.4f}" for v in row))
print("\ncal =", {k2: round(v,5) for k2,v in cal.items()})

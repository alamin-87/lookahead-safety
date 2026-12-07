# notebook cell 111
def ratio_by_level(P, U, pi, k, gate, beta):
    """per-state ratio, grouped by distance level d(s) = 1..k"""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    L, gated = logits_for(P, U, pi, k, gate, beta)
    out = {}
    for lev in range(1, k+1):
        m = gated & (d == lev)
        if not m.any(): continue
        z = L[m]; rho = np.exp(z.max(1) - z.min(1))
        out[lev] = (float(np.median(rho)), int(m.sum()))
    return out

print("per-level suppression ratio at the beta that just meets eta=1e-3, T=2000")
print("(theory: an unsafe run must survive one suppressed step at EVERY level,")
print(" so the product over levels is what sets the exponent)\n")
for nm,(n,r,p) in {'grid r=.25':(7,0.25,0.30)}.items():
    P,U,pi = grid_r(n,r,p); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    for k in (2,3):
        print(f"  k={k}")
        for gate in ('pls','exp','bb'):
            f = lambda b: viol_fixed(P,U,_pol(logits_for(P,U,pi,k,gate,b)[0],pi),2000,mu)
            lo, hi = (1.0, 1e6) if gate=='bb' else (0.0, 1e6)
            for _ in range(60):
                mid = np.sqrt(lo*hi) if gate=='bb' else (lo+hi)/2
                if f(mid) > 1e-3: lo = mid
                else: hi = mid
            prof = ratio_by_level(P,U,pi,k,gate,hi)
            S = max(v[0] for v in prof.values())
            lv = "   ".join(f"d={l}: {v[0]:.2e} ({v[1]})" for l,v in sorted(prof.items()))
            prod = np.prod([v[0] for v in prof.values()])
            print(f"    {gate:>4}  {lv}")
            print(f"          product over levels = {prod:.2e}   "
                  f"S^k would be {S**k:.2e}   ratio {prod/S**k:.2e}")
        print()
print("if the smooth gates' product is far below S^k while bang-bang's equals it,")
print("the exponent is lost at the weakly gated levels -- which is a slope effect,")
print("not a constant.")

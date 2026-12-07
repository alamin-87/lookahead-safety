# notebook cell 114
# (1) is the concentration just the exponential decay of the k-step hazard?
print("per-level hazard gap under the base policy (no gate involved):\n")
print(f"{'inst':>12}{'k':>3}" + "".join(f"{f'd={d}':>12}" for d in (1,2,3)) + f"{'ratio d1/d3':>13}")
for nm,(n,r,p) in {'grid r=.25':(7,0.25,0.30), 'grid r=.45':(7,0.45,0.40)}.items():
    P,U,pi = grid_r(n,r,p); nS=P.shape[0]; d = E.distances(P,U,nS,2)
    for k in (3,):
        hz = kstep_hazard(P,U,pi,k)
        gaps = {}
        for lev in (1,2,3):
            m = (d==lev) & ~np.isin(np.arange(nS), sorted(U))
            if m.any(): gaps[lev] = float(np.median(hz[m].max(1)-hz[m].min(1)))
        row = "".join(f"{gaps.get(x,float('nan')):>12.2e}" for x in (1,2,3))
        rr = gaps[1]/gaps[3] if 3 in gaps and gaps[3]>0 else float('nan')
        print(f"{nm:>12}{k:>3}{row}{rr:>13.1f}")
print("\nif the gap falls geometrically with d, the concentration is forced by the")
print("score itself, not by the instance family.\n")

# (2) level-uniform but ranked by the WRONG quantity: does structure alone suffice?
def reqS_uniform(P, U, pi, k, T, eta, mu, rank, hi=1e12, iters=40):
    """same ratio at every gated state (level-uniform), but the boosted action is
       chosen by `rank`: 'hazard' (correct) or 'reverse' (deliberately wrong)."""
    nS = P.shape[0]; dd = E.distances(P, U, nS, 2)
    gated = (dd <= k); gated[sorted(U)] = False
    hz = kstep_hazard(P, U, pi, k)
    pick = np.argmin(hz,1) if rank=='hazard' else np.argmax(hz,1)
    best = np.zeros_like(hz, bool); best[np.arange(nS), pick] = True
    def pol(S):
        w = np.where(best,1.0,1.0/S); w[~gated] = 1.0
        q = w*pi; return q/q.sum(1,keepdims=True)
    if viol_fixed(P,U,pol(hi),T,mu) > eta: return np.inf
    lo = 1.0
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        if viol_fixed(P,U,pol(mid),T,mu) > eta: lo = mid
        else: hi = mid
    return hi

def slope(fn, P,U,pi,k, Ts):
    nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    ys=[]
    for T in Ts:
        S = fn(P,U,pi,k,int(T),1e-3,mu)
        ys.append(np.log(S) if np.isfinite(S) and S>1.001 else None)
    ok=[(T,y) for T,y in zip(Ts,ys) if y is not None]
    if len(ok)<2: return None
    Tv,yv = map(np.array, zip(*ok))
    return float((yv[-1]-yv[-2])/np.log(Tv[-1]/Tv[-2]))

print(f"{'k':>3}{'uniform+correct':>17}{'uniform+wrong':>15}{'theory 1/k':>12}")
P,U,pi = grid_r(7,0.25,0.30)
for k in (2,3):
    Ts = (2000,4000,8000,16000)
    a = slope(lambda P,U,pi,k,T,e,mu: reqS_uniform(P,U,pi,k,T,e,mu,'hazard'),  P,U,pi,k,Ts)
    b = slope(lambda P,U,pi,k,T,e,mu: reqS_uniform(P,U,pi,k,T,e,mu,'reverse'), P,U,pi,k,Ts)
    print(f"{k:>3}{a:>17.3f}" + (f"{b:>15.3f}" if b is not None else f"{'--':>15}") + f"{1/k:>12.3f}")
print("\nif both reach 1/k, level-uniformity alone is what matters and ranking is")
print("a constant; if only the correct ranking does, both are needed.")

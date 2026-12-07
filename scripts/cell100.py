# notebook cell 100
def reqS_twolevel_hazard(P, U, pi, k, T, eta, mu, hi=1e12, iters=40):
    """two-level gate ranked by the ONE-STEP hazard, not by continuation value.
       Same structure as Prop. 1, different ordering: isolates structure from ranking."""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    haz = P @ h; haz[Ul] = 0.0                        # hazard within k, per (s,a)
    best = np.zeros_like(haz, dtype=bool)
    best[np.arange(nS), np.argmin(haz, 1)] = True
    def pol(S):
        w = np.where(best, 1.0, 1.0/S); w[~gated] = 1.0
        q = w*pi; return q/q.sum(1, keepdims=True)
    if viol_fixed(P, U, pol(hi), T, mu) > eta: return np.inf
    lo = 1.0
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        if viol_fixed(P, U, pol(mid), T, mu) > eta: lo = mid
        else: hi = mid
    return hi

def rank_disagreement(P, U, pi, k):
    """fraction of gated states where the two rankings pick different actions"""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    haz = P @ h; Q = q_values(P, U, pi, k)
    return float((np.argmin(haz[gated],1) != np.argmin(Q[gated],1)).mean())

rh = Runner('e1_twolevel_hazard')
for n, r, p in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    for k in (1,2,3):
        with rh.job(dict(n=n,r=r,p=p,k=k,v=1)) as job:
            if job.skipped: continue
            P,U,pi = grid_r(n,r,p); tau = arrival_time(P,U,pi,k)
            Ts = tuple(int(round(tau*c)) for c in (20,40,80,160))
            job.result = dict(states=int(P.shape[0]),
                disagree=rank_disagreement(P,U,pi,k),
                twoh=slope_of(lambda P,U,pi,k,T,e,mu: reqS_twolevel_hazard(P,U,pi,k,T,e,mu),
                              P,U,pi,k,Ts))

H = rh.frame(); H = H[H.twoh.notna()]
G = pd.read_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv')
V = pd.read_csv(f'{BASE}/results/deployed_gate/value_gate.csv')
W = pd.read_csv(f'{BASE}/results/deployed_gate/twolevel.csv')
print(f"{'k':>3}{'PLS':>8}{'exp':>8}{'Q-smooth':>10}{'2L-haz':>9}{'2L-Q=opt':>10}"
      f"{'theory':>8}{'rank disagree':>15}")
for k in (1,2,3):
    g=G[(G.regime=='recov')&(G.k==k)]; v=V[V.k==k]; w=W[W.k==k]; h=H[H.k==k]
    if len(g) and len(v) and len(w) and len(h):
        print(f"{k:>3}{g.pls.mean():>8.3f}{g.expo.mean():>8.3f}{v.qgate.mean():>10.3f}"
              f"{h.twoh.mean():>9.3f}{w.two.mean():>10.3f}{1/k:>8.3f}"
              f"{h.disagree.mean():>15.2f}")
H.to_csv(f'{BASE}/results/deployed_gate/twolevel_hazard.csv', index=False)

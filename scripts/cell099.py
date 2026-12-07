# notebook cell 99
def reqS_twolevel(P, U, pi, k, T, eta, mu, hi=1e12, iters=40):
    """two-level gate: 1 on the safest action per gated state, 1/S on the rest.
       Threshold fixed by rank, NOT optimised — the shape of Prop. 1 without
       its optimisation."""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    Q = q_values(P, U, pi, k)
    best = np.zeros_like(Q, dtype=bool)
    best[np.arange(nS), np.argmin(Q, 1)] = True        # boost the safest only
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

rt = Runner('e1_twolevel')
for n, r, p in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    for k in (1,2,3):
        with rt.job(dict(n=n,r=r,p=p,k=k,v=1)) as job:
            if job.skipped: continue
            P,U,pi = grid_r(n,r,p); tau = arrival_time(P,U,pi,k)
            Ts = tuple(int(round(tau*c)) for c in (20,40,80,160))
            job.result = dict(states=int(P.shape[0]),
                two=slope_of(lambda P,U,pi,k,T,e,mu: reqS_twolevel(P,U,pi,k,T,e,mu),P,U,pi,k,Ts))

W = rt.frame(); W = W[W.two.notna()]
G = pd.read_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv')
V = pd.read_csv(f'{BASE}/results/deployed_gate/value_gate.csv')
print(f"{'k':>3}{'PLS':>8}{'exp':>8}{'Q-smooth':>10}{'two-level':>11}{'optimal':>9}{'theory':>8}")
for k in (1,2,3):
    g = G[(G.regime=='recov')&(G.k==k)]; v = V[V.k==k]; w = W[W.k==k]
    if len(g) and len(v) and len(w):
        print(f"{k:>3}{g.pls.mean():>8.3f}{g.expo.mean():>8.3f}{v.qgate.mean():>10.3f}"
              f"{w.two.mean():>11.3f}{v.opt.mean():>9.3f}{1/k:>8.3f}")
W.to_csv(f'{BASE}/results/deployed_gate/twolevel.csv', index=False)

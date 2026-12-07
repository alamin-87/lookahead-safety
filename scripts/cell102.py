# notebook cell 102
# the k-step-measurable optimum: the fair comparator for §6.4
def kstep_hazard(P, U, pi, k):
    """h_k(s,a) = P(reach U within k steps | take a, then follow pi).
       A function of the k-step future of s only — exactly Definition 1(ii)."""
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    hz = P @ h; hz[Ul] = 0.0
    return np.clip(hz, 0.0, 1.0)

def reqS_kstep_opt(P, U, pi, k, T, eta, mu, hi=1e12, iters=40):
    """bang-bang gate ranked by the k-step hazard: the best mechanism that
       obeys Definition 1(ii). Contrast with req_S2, whose gate uses Q and so
       sees the whole horizon."""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    hz = kstep_hazard(P, U, pi, k)
    best = np.zeros_like(hz, dtype=bool)
    best[np.arange(nS), np.argmin(hz, 1)] = True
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

def ascent_b(P, U, pi, k, S=50.0):
    """the b of Theorem 3: least ascent probability at a gated state under the
       bang-bang mechanism (measured, not assumed)"""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    hz = kstep_hazard(P, U, pi, k)
    best = np.zeros_like(hz, dtype=bool); best[np.arange(nS), np.argmin(hz,1)] = True
    w = np.where(best, 1.0, 1.0/S); w[~gated] = 1.0
    pol = (w*pi); pol /= pol.sum(1, keepdims=True)
    vals = []
    for s in range(nS):
        if not gated[s]: continue
        vals.append(sum(pol[s,a]*P[s,a,t] for a in range(2)
                        for t in range(nS) if d[t] > d[s]))
    return float(min(vals)) if vals else float('nan')

rk = Runner('e1_kstep_opt')
for n, r, p in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    for k in (1,2,3):
        with rk.job(dict(n=n,r=r,p=p,k=k,v=1)) as job:
            if job.skipped: continue
            P,U,pi = grid_r(n,r,p); tau = arrival_time(P,U,pi,k)
            Ts = tuple(int(round(tau*c)) for c in (20,40,80,160))
            job.result = dict(states=int(P.shape[0]), b=ascent_b(P,U,pi,k),
                kopt=slope_of(lambda P,U,pi,k,T,e,mu: reqS_kstep_opt(P,U,pi,k,T,e,mu),
                              P,U,pi,k,Ts))

K = rk.frame(); K = K[K.kopt.notna()]
G = pd.read_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv')
V = pd.read_csv(f'{BASE}/results/deployed_gate/value_gate.csv')
print(f"{'k':>3}{'PLS':>8}{'exp':>8}{'Q-smooth':>10}{'k-step opt':>12}"
      f"{'full-Q opt':>12}{'theory':>8}{'min b':>8}")
for k in (1,2,3):
    g=G[(G.regime=='recov')&(G.k==k)]; v=V[V.k==k]; kk=K[K.k==k]
    if len(g) and len(v) and len(kk):
        print(f"{k:>3}{g.pls.mean():>8.3f}{g.expo.mean():>8.3f}{v.qgate.mean():>10.3f}"
              f"{kk.kopt.mean():>12.3f}{v.opt.mean():>12.3f}{1/k:>8.3f}{kk.b.min():>8.3f}")
K.to_csv(f'{BASE}/results/deployed_gate/kstep_opt.csv', index=False)

# notebook cell 94
# three gates, one measurement: does the theoretically optimal gate shape recover the 1/k rate that PLS's gate leaves on the table?
def exp_gate(P, U, pi, k):
    """G = exp(-lambda * hazard), the extremal shape of Theorem 5.
       Phi = P(safe within k), so log G is linear in the safety score."""
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    haz = P @ h                                  # hazard within k, per (s,a)
    haz[Ul] = 0.0
    return np.clip(haz, 0.0, 1.0)                # returns hazard; gate = exp(-beta*haz)

def gate_pol_exp(P, U, pi, haz, beta):
    w = np.exp(-beta*haz)*pi
    return w/w.sum(1, keepdims=True)

def strictness_exp(haz, beta, gated):
    h = haz[gated]
    return float(np.exp(beta*(h.max(1)-h.min(1))).max())

def reqS_exp(P, U, pi, k, T, eta, mu, bmax=4000.0, iters=45):
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    haz = exp_gate(P, U, pi, k)
    if viol_fixed(P, U, gate_pol_exp(P,U,pi,haz,bmax), T, mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P, U, gate_pol_exp(P,U,pi,haz,mid), T, mu) > eta: lo = mid
        else: hi = mid
    return strictness_exp(haz, hi, gated)

def slope_of(fn, P, U, pi, k, Ts):
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    ys = []
    for T in Ts:
        S = fn(P, U, pi, k, int(T), 1e-3, mu)
        ys.append(np.log(S) if np.isfinite(S) and S > 1.001 else None)
    ok = [(T,y) for T,y in zip(Ts,ys) if y is not None]
    if len(ok) < 2: return None
    Tv, yv = map(np.array, zip(*ok))
    return float((yv[-1]-yv[-2])/np.log(Tv[-1]/Tv[-2]))

cells = [('irrev', 7, 0.0, 0.18), ('irrev', 9, 0.0, 0.18),
         ('recov', 7, 0.25, 0.30), ('recov', 9, 0.25, 0.30),
         ('recov', 7, 0.45, 0.40), ('recov', 9, 0.45, 0.40)]
rows = []
rge = Runner('e1_gate_shapes')
for reg, n, r, p in cells:
    for k in (1, 2, 3):
        cfg = dict(n=n, r=r, p=p, k=k, v=1)
        with rge.job(cfg) as job:
            if job.skipped: continue
            P, U, pi = grid_r(n, r, p); nS = P.shape[0]
            tau = arrival_time(P, U, pi, k)
            Ts = tuple(int(round(tau*c)) for c in (20, 40, 80, 160))
            job.result = dict(
                regime=reg, states=nS, tau=tau,
                pls = slope_of(lambda P,U,pi,k,T,e,mu: reqS_gate(P,U,pi,k,T,e,mu), P,U,pi,k,Ts),
                expo= slope_of(lambda P,U,pi,k,T,e,mu: reqS_exp (P,U,pi,k,T,e,mu), P,U,pi,k,Ts),
                opt = slope_of(lambda P,U,pi,k,T,e,mu: req_S2(P,U,pi,T,k,e,mu),    P,U,pi,k,Ts))

G = rge.frame(); G = G[G.opt.notna()].copy()
G['theory'] = np.where(G.regime == 'irrev', 1.0, 1.0/G.k)
print(f"{'regime':>7}{'states':>7}{'k':>3}{'PLS gate':>10}{'exp gate':>10}"
      f"{'optimal':>9}{'theory':>8}")
for _, x in G.sort_values(['regime','states','k']).iterrows():
    print(f"{x.regime:>7}{x.states:>7.0f}{x.k:>3.0f}{x.pls:>10.3f}"
          f"{x.expo:>10.3f}{x.opt:>9.3f}{x.theory:>8.3f}")

print(f"\n{'regime':>7}{'k':>3}{'PLS':>8}{'exp':>8}{'opt':>8}{'theory':>8}")
for reg in ('irrev','recov'):
    for k in (1,2,3):
        s = G[(G.regime==reg)&(G.k==k)]
        if len(s): print(f"{reg:>7}{k:>3}{s.pls.mean():>8.3f}{s.expo.mean():>8.3f}"
                         f"{s.opt.mean():>8.3f}{s.theory.iloc[0]:>8.3f}")
G.to_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv', index=False)

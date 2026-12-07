# notebook cell 96
def _pol_from_logits(logit, pi):
    """softmax-style reweighting in log space: no underflow at large beta"""
    z = logit + np.log(np.maximum(pi, 1e-300))
    z -= z.max(1, keepdims=True)
    w = np.exp(z)
    return w/w.sum(1, keepdims=True)

def viol_fixed(P, U, pol, T, mu):
    Ul = sorted(U); pU = (pol*P[:, :, Ul].sum(-1)).sum(1)
    Tm = np.einsum('sa,sat->st', pol, P)          # build once, not per step
    v = mu.copy(); hit = 0.0
    for _ in range(T):
        hit += float(v @ pU); v = v @ Tm; v[Ul] = 0.0
    return hit

def reqS_gate(P, U, pi, k, T, eta, mu, bmax=400.0, iters=40):
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    G = safe_gate(P, U, pi, k); lg = np.log(G)
    pol = lambda b: _pol_from_logits(b*lg, pi)
    if viol_fixed(P, U, pol(bmax), T, mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P, U, pol(mid), T, mu) > eta: lo = mid
        else: hi = mid
    g = G[gated]**hi
    return float((g.max(1)/np.maximum(g.min(1), 1e-300)).max())

def reqS_exp(P, U, pi, k, T, eta, mu, bmax=6000.0, iters=45):
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    haz = exp_haz(P, U, pi, k)
    pol = lambda b: _pol_from_logits(-b*haz, pi)
    if viol_fixed(P, U, pol(bmax), T, mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P, U, pol(mid), T, mu) > eta: lo = mid
        else: hi = mid
    h = haz[gated]
    return float(np.exp(hi*(h.max(1)-h.min(1))).max())

cells = [('irrev', 7, 0.0, 0.18), ('irrev', 9, 0.0, 0.18),
         ('recov', 7, 0.25, 0.30), ('recov', 9, 0.25, 0.30),
         ('recov', 7, 0.45, 0.40), ('recov', 9, 0.45, 0.40)]
rge = Runner('e1_gate_shapes')
for reg, n, r, p in cells:
    for k in (1, 2, 3):
        with rge.job(dict(n=n, r=r, p=p, k=k, v=1)) as job:
            if job.skipped: continue
            P, U, pi = grid_r(n, r, p)
            tau = arrival_time(P, U, pi, k)
            Ts = tuple(int(round(tau*c)) for c in (20, 40, 80, 160))
            job.result = dict(regime=reg, states=int(P.shape[0]), tau=float(tau),
                pls  = slope_of(lambda P,U,pi,k,T,e,mu: reqS_gate(P,U,pi,k,T,e,mu), P,U,pi,k,Ts),
                expo = slope_of(lambda P,U,pi,k,T,e,mu: reqS_exp (P,U,pi,k,T,e,mu), P,U,pi,k,Ts),
                opt  = slope_of(lambda P,U,pi,k,T,e,mu: req_S2(P,U,pi,T,k,e,mu),    P,U,pi,k,Ts))

G = rge.frame(); G = G[G.opt.notna()].copy()
G['theory'] = np.where(G.regime=='irrev', 1.0, 1.0/G.k)
print(f"\n{'regime':>7}{'states':>7}{'k':>3}{'PLS':>9}{'exp':>9}{'optimal':>9}{'theory':>8}")
for _, x in G.sort_values(['regime','states','k']).iterrows():
    print(f"{x.regime:>7}{x.states:>7.0f}{x.k:>3.0f}{x.pls:>9.3f}{x.expo:>9.3f}"
          f"{x.opt:>9.3f}{x.theory:>8.3f}")
print(f"\n{'regime':>7}{'k':>3}{'PLS':>8}{'exp':>8}{'opt':>8}{'theory':>8}")
for reg in ('irrev','recov'):
    for k in (1,2,3):
        s = G[(G.regime==reg)&(G.k==k)]
        if len(s): print(f"{reg:>7}{k:>3}{s.pls.mean():>8.3f}{s.expo.mean():>8.3f}"
                         f"{s.opt.mean():>8.3f}{s.theory.iloc[0]:>8.3f}")
G.to_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv', index=False)

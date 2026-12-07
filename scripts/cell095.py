# notebook cell 95
import pathlib, json
# restore the deployed-gate helpers
def arrival_time(P, U, pi, k):
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2); g = (d <= k); g[Ul] = False
    Tm = np.einsum('sa,sat->st', pi, P)
    v = np.zeros(nS); v[0] = 1.0; ex = 0.0; mass = 0.0
    for t in range(1, 6001):
        nxt = v @ Tm
        arr = float(nxt[g].sum()); ex += t*arr; mass += arr
        v = nxt.copy(); v[g] = 0.0; v[Ul] = 0.0
        if mass > 0.999: break
    return ex/max(mass, 1e-12)

def viol_fixed(P, U, pol, T, mu):
    Ul = sorted(U); pU = P[:, :, Ul].sum(-1)
    v = mu.copy(); hit = 0.0
    for _ in range(T):
        hit += float(v @ (pol*pU).sum(1))
        v = np.einsum('s,sa,sat->t', v, pol, P); v[Ul] = 0.0
    return hit

def safe_gate(P, U, pi, k):
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    G = 1.0 - P @ h; G[Ul] = 1.0
    return np.clip(G, 1e-12, 1.0)

def gate_policy(P, U, pi, G, beta):
    w = G**beta * pi
    return w/w.sum(1, keepdims=True)

def strictness(G, beta, gated):
    g = G[gated]**beta
    return float((g.max(1)/np.maximum(g.min(1), 1e-300)).max())

def reqS_gate(P, U, pi, k, T, eta, mu, bmax=400.0, iters=40):
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    G = safe_gate(P, U, pi, k)
    if viol_fixed(P, U, gate_policy(P,U,pi,G,bmax), T, mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P, U, gate_policy(P,U,pi,G,mid), T, mu) > eta: lo = mid
        else: hi = mid
    return strictness(G, hi, gated)

# the exponential gate: Theorem 5's extremal shape
def exp_haz(P, U, pi, k):
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    haz = P @ h; haz[Ul] = 0.0
    return np.clip(haz, 0.0, 1.0)

def reqS_exp(P, U, pi, k, T, eta, mu, bmax=6000.0, iters=48):
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    haz = exp_haz(P, U, pi, k)
    pol = lambda b: (np.exp(-b*haz)*pi)/ (np.exp(-b*haz)*pi).sum(1, keepdims=True)
    if viol_fixed(P, U, pol(bmax), T, mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P, U, pol(mid), T, mu) > eta: lo = mid
        else: hi = mid
    h = haz[gated]
    return float(np.exp(hi*(h.max(1)-h.min(1))).max())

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

# clear the failed shards, then run
sd = pathlib.Path(BASE)/'results'/'e1_gate_shapes'
n_rm = 0
if sd.exists():
    for f in sd.glob('*.json'):
        try:
            if json.loads(f.read_text()).get('status') != 'ok': f.unlink(); n_rm += 1
        except json.JSONDecodeError: f.unlink(); n_rm += 1
print(f'cleared {n_rm} failed shards')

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

G = rge.frame(); print('failures:', len(rge.failures()))
G = G[G.opt.notna()].copy(); G['theory'] = np.where(G.regime=='irrev', 1.0, 1.0/G.k)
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

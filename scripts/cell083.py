# notebook cell 83
# the gate people actually deploy: G = P(safe within k), no optimisation
def safe_gate(P, U, pi, k):
    """G[s,a] = P(no violation within k steps | take a, then follow pi).
       On blind states G is 1 for every action, so the mechanism is the identity
       there — Definition 1(ii) holds by construction, as in PLS."""
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0                      # hazard within j steps
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    G = 1.0 - P @ h                                    # (nS, nA)
    G[Ul] = 1.0
    return np.clip(G, 1e-12, 1.0)

def viol_fixed(P, U, pol, T, mu):
    Ul = sorted(U); pU = P[:, :, Ul].sum(-1)
    v = mu.copy(); hit = 0.0
    for _ in range(T):
        hit += float(v @ (pol*pU).sum(1))
        v = np.einsum('s,sa,sat->t', v, pol, P); v[Ul] = 0.0
    return hit

def gate_policy(P, U, pi, G, beta):
    w = G**beta * pi
    return w/w.sum(1, keepdims=True)

def strictness(G, beta, gated):
    g = G[gated]**beta
    return float((g.max(1)/np.maximum(g.min(1), 1e-300)).max())

def reqS_gate(P, U, pi, k, T, eta, mu, bmax=400.0, iters=40):
    """least strictness of the PLS-style gate that holds violation below eta"""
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

# sanity: the deployed gate can never beat the optimal mechanism
P,U,pi = grid_r(7, 0.25, 0.3); nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
for k in (1,2,3):
    a = reqS_gate(P,U,pi,k,1000,1e-3,mu); b = req_S2(P,U,pi,1000,k,1e-3,mu)
    print(f'k={k}: PLS gate needs S={a:10.1f}   optimal needs S={b:10.1f}   ok={a>=b*0.999}')

# slopes under the deployed gate, on small AND large instances
T_ABS = (500, 1000, 2000, 4000); ETA = 1e-3
def slope_gate(P, U, pi, k):
    nS=P.shape[0]; mu=np.zeros(nS); mu[0]=1.0
    ys=[]
    for T in T_ABS:
        S = reqS_gate(P,U,pi,k,T,ETA,mu)
        ys.append(np.log(S) if np.isfinite(S) and S>1.001 else None)
    ok=[(T,y) for T,y in zip(T_ABS,ys) if y is not None]
    if len(ok)<3: return None
    Ts,yv = map(np.array, zip(*ok))
    return float((yv[-1]-yv[-2])/np.log(Ts[-1]/Ts[-2]))

cells = [('grid', n, r, p) for n in (7, 9, 15, 21, 27)
         for r, p in ((0.0, 0.18), (0.25, 0.3))]
rows=[]
rg = Runner('e1_deployed_gate')
for fam, n, r, p in cells:
    for k in (1,2,3):
        cfg = dict(fam=fam, n=n, r=r, p=p, k=k, v=1)
        with rg.job(cfg) as job:
            if job.skipped: continue
            P,U,pi = grid_r(n, r, p)
            job.result = dict(states=int(P.shape[0]), slope=slope_gate(P,U,pi,k))

D = rg.frame(); D = D[D.slope.notna()].copy()
D['regime'] = np.where(D.r == 0.0, 'irreversible', 'recoverable')
D['pred'] = np.where(D.r == 0.0, 1.0, 1.0/D.k)
print(f"\n{'states':>7}{'regime':>14}{'k':>3}{'slope':>9}{'theory':>8}")
for _, x in D.sort_values(['states','regime','k']).iterrows():
    print(f"{x.states:>7.0f}{x.regime:>14}{x.k:>3.0f}{x.slope:>9.3f}{x.pred:>8.3f}")
print(f"\nby regime and k (all sizes pooled):")
for k in (1,2,3):
    for reg in ('irreversible','recoverable'):
        s = D[(D.k==k) & (D.regime==reg)]
        if len(s): print(f"  k={k} {reg:<14} mean {s.slope.mean():.3f}  "
                         f"theory {s.pred.iloc[0]:.3f}  n={len(s)}  "
                         f"states {sorted(s.states.astype(int))}")

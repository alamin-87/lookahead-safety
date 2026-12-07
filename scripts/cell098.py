# notebook cell 98
import json, pathlib
from collections import deque
import numpy as np, pandas as pd, e1_chain as E
HOLD, ADVANCE = E.HOLD, E.ADVANCE

def grid_r(n, r, p_adv, hz=2):
    idx = lambda i,j: i*n+j; nS = n*n; c = n//2
    hazard = {idx(i,j) for i in range(c,c+hz) for j in range(c,c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i, j = divmod(s, n)
        for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=a<n and 0<=b<n and D[idx(a,b)] is None:
                D[idx(a,b)] = D[s]+1; q.append(idx(a,b))
    P = np.zeros((nS,2,nS))
    for s in range(nS):
        if s in hazard: continue
        i,j = divmod(s,n)
        nb = [idx(a,b) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n]
        toward = [t for t in nb if D[t] < D[s]]
        away   = [t for t in nb if D[t] > D[s]]
        level  = [t for t in nb if D[t] == D[s]] or [s]
        if toward: P[s,ADVANCE,toward] += p_adv/len(toward)
        if away:   P[s,ADVANCE,away]   += r/len(away)
        rest = max(0, 1-(p_adv if toward else 0)-(r if away else 0))
        P[s,ADVANCE,level] += rest/len(level)
        if away: P[s,HOLD,away] += r/len(away)
        P[s,HOLD,level] += (1-(r if away else 0))/len(level)
        for a in (0,1):
            P[s,a] = np.clip(P[s,a],0,None); P[s,a] /= P[s,a].sum()
    return P, set(hazard), np.tile(np.array([0.5,0.5]),(nS,1))

def _pol_from_logits(logit, pi):
    z = logit + np.log(np.maximum(pi,1e-300)); z -= z.max(1,keepdims=True)
    w = np.exp(z); return w/w.sum(1,keepdims=True)

def viol_fixed(P, U, pol, T, mu):
    Ul = sorted(U); pU = (pol*P[:,:,Ul].sum(-1)).sum(1)
    Tm = np.einsum('sa,sat->st', pol, P)
    v = mu.copy(); hit = 0.0
    for _ in range(T):
        hit += float(v @ pU); v = v @ Tm; v[Ul] = 0.0
    return hit

def vprob(P, U, pi, T, k, S, mu):
    nS, nA, _ = P.shape; Ul = sorted(U)
    d = E.distances(P,U,nS,nA); gated = (d<=k); gated[Ul] = False
    pU = P[:,:,Ul].sum(-1); V = np.zeros(nS)
    for _ in range(T):
        Q = pU + P @ V; Vn = (pi*Q).sum(1)
        o = np.argsort(Q,1); Qs = np.take_along_axis(Q,o,1); ps = np.take_along_axis(pi,o,1)
        best = np.full(nS, np.inf)
        for j in range(1,nA+1):
            w = np.full((nS,nA),1.0/S); w[:,:j] = 1.0
            best = np.minimum(best, (w*ps*Qs).sum(1)/(w*ps).sum(1))
        Vn[gated] = best[gated]; Vn[Ul] = 0.0; V = Vn
    return float(mu @ V)

def req_S2(P,U,pi,T,k,eta,mu,hi=1e14,iters=30):
    if vprob(P,U,pi,T,k,hi,mu) > eta: return np.inf
    if vprob(P,U,pi,T,k,1.0,mu) <= eta: return 1.0
    lo = 1.0
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        if vprob(P,U,pi,T,k,mid,mu) > eta: lo = mid
        else: hi = mid
    return hi

def arrival_time(P,U,pi,k):
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P,U,nS,2); g = (d<=k); g[Ul] = False
    Tm = np.einsum('sa,sat->st',pi,P)
    v = np.zeros(nS); v[0] = 1.0; ex = 0.0; mass = 0.0
    for t in range(1,6001):
        nxt = v @ Tm; arr = float(nxt[g].sum()); ex += t*arr; mass += arr
        v = nxt.copy(); v[g] = 0.0; v[Ul] = 0.0
        if mass > 0.999: break
    return ex/max(mass,1e-12)

def q_values(P,U,pi,k,T=400):
    nS, nA, _ = P.shape; Ul = sorted(U)
    pU = P[:,:,Ul].sum(-1); V = np.zeros(nS)
    for _ in range(T):
        Q = pU + P @ V; Vn = (pi*Q).sum(1); Vn[Ul] = 0.0
        if np.max(np.abs(Vn-V)) < 1e-14: V = Vn; break
        V = Vn
    Q = pU + P @ V; Q[Ul] = 0.0
    return np.clip(Q,0.0,1.0)

def reqS_qgate(P,U,pi,k,T,eta,mu,bmax=8000.0,iters=48):
    nS = P.shape[0]; d = E.distances(P,U,nS,2)
    gated = (d<=k); gated[sorted(U)] = False
    Q = q_values(P,U,pi,k)
    logit = np.zeros_like(Q); logit[gated] = -Q[gated]
    pol = lambda b: _pol_from_logits(b*logit, pi)
    if viol_fixed(P,U,pol(bmax),T,mu) > eta: return np.inf
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if viol_fixed(P,U,pol(mid),T,mu) > eta: lo = mid
        else: hi = mid
    q = Q[gated]
    return float(np.exp(hi*(q.max(1)-q.min(1))).max())

def slope_of(fn,P,U,pi,k,Ts):
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    ys = []
    for T in Ts:
        S = fn(P,U,pi,k,int(T),1e-3,mu)
        ys.append(np.log(S) if np.isfinite(S) and S>1.001 else None)
    ok = [(T,y) for T,y in zip(Ts,ys) if y is not None]
    if len(ok) < 2: return None
    Tv, yv = map(np.array, zip(*ok))
    return float((yv[-1]-yv[-2])/np.log(Tv[-1]/Tv[-2]))

sd = pathlib.Path(BASE)/'results'/'e1_value_gate'; n_rm = 0
if sd.exists():
    for f in sd.glob('*.json'):
        try:
            if json.loads(f.read_text()).get('status') != 'ok': f.unlink(); n_rm += 1
        except json.JSONDecodeError: f.unlink(); n_rm += 1
print('cleared', n_rm)

rq = Runner('e1_value_gate')
for n, r, p in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    for k in (1,2,3):
        with rq.job(dict(n=n,r=r,p=p,k=k,v=1)) as job:
            if job.skipped: continue
            P,U,pi = grid_r(n,r,p); tau = arrival_time(P,U,pi,k)
            Ts = tuple(int(round(tau*c)) for c in (20,40,80,160))
            job.result = dict(states=int(P.shape[0]),
                qgate=slope_of(lambda P,U,pi,k,T,e,mu: reqS_qgate(P,U,pi,k,T,e,mu),P,U,pi,k,Ts),
                opt  =slope_of(lambda P,U,pi,k,T,e,mu: req_S2(P,U,pi,T,k,e,mu),    P,U,pi,k,Ts))

V = rq.frame(); print('failures:', len(rq.failures()))
V = V[V.qgate.notna()]
G = pd.read_csv(f'{BASE}/results/deployed_gate/gate_shapes.csv')
print(f"\n{'k':>3}{'PLS':>8}{'exp':>8}{'Q-gate':>9}{'optimal':>9}{'theory':>8}")
for k in (1,2,3):
    g = G[(G.regime=='recov')&(G.k==k)]; v = V[V.k==k]
    if len(g) and len(v):
        print(f"{k:>3}{g.pls.mean():>8.3f}{g.expo.mean():>8.3f}{v.qgate.mean():>9.3f}"
              f"{v.opt.mean():>9.3f}{1/k:>8.3f}")
V.to_csv(f'{BASE}/results/deployed_gate/value_gate.csv', index=False)

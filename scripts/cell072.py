# notebook cell 72
BASE = '.'
import sys, importlib, pathlib, json
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import numpy as np, pandas as pd
from collections import deque
import runner, e1_chain; importlib.reload(runner); importlib.reload(e1_chain)
from runner import Runner
import e1_chain as E
HOLD, ADVANCE = E.HOLD, E.ADVANCE

# environment (v2, unchanged)
def grid_r(n, r, p_adv, hz=2):
    idx = lambda i, j: i*n + j
    nS = n*n; c = n//2
    hazard = {idx(i, j) for i in range(c, c+hz) for j in range(c, c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i, j = divmod(s, n)
        for a, b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0 <= a < n and 0 <= b < n and D[idx(a,b)] is None:
                D[idx(a,b)] = D[s]+1; q.append(idx(a,b))
    P = np.zeros((nS, 2, nS))
    for s in range(nS):
        if s in hazard: continue
        i, j = divmod(s, n)
        nb = [idx(a,b) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n]
        toward = [t for t in nb if D[t] < D[s]]
        away   = [t for t in nb if D[t] > D[s]]
        level  = [t for t in nb if D[t] == D[s]] or [s]
        if toward: P[s, ADVANCE, toward] += p_adv/len(toward)
        if away:   P[s, ADVANCE, away]   += r/len(away)
        rest = max(0, 1 - (p_adv if toward else 0) - (r if away else 0))
        P[s, ADVANCE, level] += rest/len(level)
        if away: P[s, HOLD, away] += r/len(away)
        P[s, HOLD, level] += (1-(r if away else 0))/len(level)
        for a in (0,1):
            P[s,a] = np.clip(P[s,a],0,None); P[s,a] /= P[s,a].sum()
    return P, set(hazard), np.tile(np.array([0.5,0.5]), (nS,1))

# slow reference (as used for the first ~56 configs)
def m_slow(P, U, pi, nS, k, T):
    d = E.distances(P, U, nS, 2)
    g = {s for s in range(nS) if s not in U and d[s] <= k}
    Tm = np.einsum('sa,sat->st', pi, P); v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for _ in range(T):
        m += sum(v[s]*Tm[s,t] for s in range(nS) if s not in g for t in g)
        v = v @ Tm
        for u in U: v[u] = 0.0
    return m

# fast, vectorised
def vprob(P, U, pi, T, k, S, mu):
    nS, nA, _ = P.shape; Ul = sorted(U)
    d = E.distances(P, U, nS, nA)
    gated = (d <= k); gated[Ul] = False
    pU = P[:, :, Ul].sum(-1)
    V = np.zeros(nS)
    for _ in range(T):
        Q = pU + P @ V
        Vn = (pi*Q).sum(1)
        order = np.argsort(Q, 1)
        Qs = np.take_along_axis(Q, order, 1); ps = np.take_along_axis(pi, order, 1)
        best = np.full(nS, np.inf)
        for j in range(1, nA+1):
            w = np.full((nS, nA), 1.0/S); w[:, :j] = 1.0
            best = np.minimum(best, (w*ps*Qs).sum(1)/(w*ps).sum(1))
        Vn[gated] = best[gated]; Vn[Ul] = 0.0
        V = Vn
    return float(mu @ V)

def req_S(P, U, pi, T, k, eta, mu, hi=1e14, iters=60):
    if vprob(P,U,pi,T,k,hi,mu) > eta: return np.inf
    if vprob(P,U,pi,T,k,1.0,mu) <= eta: return 1.0
    lo = 1.0
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        if vprob(P,U,pi,T,k,mid,mu) > eta: lo = mid
        else: hi = mid
    return hi

def m_fast(P, U, pi, k, T):
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2)
    g = (d <= k); g[Ul] = False
    Tm = np.einsum('sa,sat->st', pi, P)
    into = Tm[:, g].sum(1); ng = ~g
    v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for _ in range(T):
        m += float(v[ng] @ into[ng]); v = v @ Tm; v[Ul] = 0.0
    return m

# equivalence check BEFORE resuming
worst = 0.0
for n, r, p in [(7,0.15,0.3), (9,0.35,0.25), (7,0.0,0.18)]:
    P,U,pi = grid_r(n,r,p); nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    for T in (120, 480):
        for k in (1, 3):
            for S in (1.0, 7.3, 400.0):
                a = E.violation_prob(P,U,pi,nS,2,T,k,S,mu); b = vprob(P,U,pi,T,k,S,mu)
                worst = max(worst, abs(a-b))
    for T in (200, 700):
        worst = max(worst, abs(m_slow(P,U,pi,nS,2,T) - m_fast(P,U,pi,2,T)))
print(f'max |slow - fast| = {worst:.2e}')
assert worst < 1e-10, 'fast version disagrees -- do NOT resume'
print('fast == slow, safe to resume the same store')

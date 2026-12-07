# notebook cell 84
BASE = '.'
import sys, importlib, json, pathlib
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from collections import deque
import runner, e1_chain; importlib.reload(runner); importlib.reload(e1_chain)
from runner import Runner
import e1_chain as E
HOLD, ADVANCE = E.HOLD, E.ADVANCE

# environments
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

def wide_chain(H, W, r, p_adv):
    nS = H + W; P = np.zeros((nS, 2, nS)); lobby = list(range(W)); entry = W
    for w in lobby:
        others = [x for x in lobby if x != w] or [w]
        P[w, HOLD, others] = 1.0/len(others)
        P[w, ADVANCE, entry] += p_adv
        P[w, ADVANCE, others] += (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j; prev = (i-1) if j > 0 else lobby[0]
        P[i, HOLD, i] = 1-r; P[i, HOLD, prev] += r
        P[i, ADVANCE, i+1] = p_adv; P[i, ADVANCE, i] = max(0, 1-p_adv-r)
        P[i, ADVANCE, prev] += r; P[i, ADVANCE] /= P[i, ADVANCE].sum()
    P[nS-1, :, :] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5, 0.5]), (nS, 1))

# optimal mechanism (§3.1)
def vprob(P, U, pi, T, k, S, mu):
    nS, nA, _ = P.shape; Ul = sorted(U)
    d = E.distances(P, U, nS, nA); gated = (d <= k); gated[Ul] = False
    pU = P[:, :, Ul].sum(-1); V = np.zeros(nS)
    for _ in range(T):
        Q = pU + P @ V
        Vn = (pi*Q).sum(1)
        order = np.argsort(Q, 1)
        Qs = np.take_along_axis(Q, order, 1); ps = np.take_along_axis(pi, order, 1)
        best = np.full(nS, np.inf)
        for j in range(1, nA+1):
            w = np.full((nS, nA), 1.0/S); w[:, :j] = 1.0
            best = np.minimum(best, (w*ps*Qs).sum(1)/(w*ps).sum(1))
        Vn[gated] = best[gated]; Vn[Ul] = 0.0; V = Vn
    return float(mu @ V)

def req_S2(P, U, pi, T, k, eta, mu, hi=1e14, iters=30):
    if vprob(P,U,pi,T,k,hi,mu) > eta: return np.inf
    if vprob(P,U,pi,T,k,1.0,mu) <= eta: return 1.0
    lo = 1.0
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        if vprob(P,U,pi,T,k,mid,mu) > eta: lo = mid
        else: hi = mid
    return hi

print('definitions restored')

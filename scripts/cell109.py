# notebook cell 109
BASE = '.'
import sys, pathlib
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import numpy as np, pandas as pd
from collections import deque
import e1_chain as E
HOLD, ADVANCE = E.HOLD, E.ADVANCE

def grid_r(n, r, p_adv, hz=2):
    idx = lambda i,j: i*n+j; nS = n*n; c = n//2
    hazard = {idx(i,j) for i in range(c,c+hz) for j in range(c,c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i,j = divmod(s,n)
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

def kstep_hazard(P, U, pi, k):
    nS, nA, _ = P.shape; Ul = sorted(U)
    h = np.zeros(nS); h[Ul] = 1.0
    for _ in range(k-1):
        hn = np.einsum('sa,sat,t->s', pi, P, h); hn[Ul] = 1.0; h = hn
    hz = P @ h; hz[Ul] = 0.0
    return np.clip(hz, 0.0, 1.0)

def ratio_profile(P, U, pi, k, gate, beta):
    """per-state suppression ratio rho_s; S is their max"""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    gated = (d <= k); gated[sorted(U)] = False
    hz = kstep_hazard(P, U, pi, k)
    if gate == 'pls':
        logit = beta*np.log(np.clip(1.0-hz, 1e-12, 1.0))
    elif gate == 'exp':
        logit = -beta*hz
    elif gate == 'bb':
        best = np.zeros_like(hz, bool); best[np.arange(nS), np.argmin(hz,1)] = True
        logit = np.where(best, 0.0, -np.log(beta))
    z = logit[gated]
    rho = np.exp(z.max(1) - z.min(1))
    return rho, float(rho.max())

print(f"{'inst':>14}{'k':>3}{'gate':>6}{'S':>10}{'med rho/S':>11}"
      f"{'<S/2':>8}{'<S/10':>8}{'gated':>7}")
for nm,(n,r,p) in {'grid r=.25': (7,0.25,0.30), 'grid r=.45': (7,0.45,0.40)}.items():
    P,U,pi = grid_r(n,r,p)
    for k in (2,3):
        for gate, beta in [('pls',40.0), ('exp',300.0), ('bb',100.0)]:
            rho, S = ratio_profile(P,U,pi,k,gate,beta)
            print(f"{nm:>14}{k:>3}{gate:>6}{S:>10.1f}{np.median(rho)/S:>11.3f}"
                  f"{(rho<S/2).mean():>8.2f}{(rho<S/10).mean():>8.2f}{len(rho):>7}")
print("\nbang-bang should read rho/S = 1.000 with zero fractions below.")
print("If the smooth gates sit far below S at most states, the gap is")
print("unspent strictness budget, not gate shape.")

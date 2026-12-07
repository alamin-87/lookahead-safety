# notebook cell 103
BASE = '.'
import sys, json, pathlib
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import numpy as np, pandas as pd
from collections import deque
from runner import Runner
import e1_chain as E

def grid3_r(n, r, p_adv, hz=2, p_jump=None):
    """n x n grid, interior hazard, THREE actions: hold / advance / leap."""
    idx = lambda i,j: i*n+j; nS = n*n; c = n//2
    if p_jump is None: p_jump = min(1.0, p_adv*1.6)
    hazard = {idx(i,j) for i in range(c,c+hz) for j in range(c,c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i,j = divmod(s,n)
        for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=a<n and 0<=b<n and D[idx(a,b)] is None:
                D[idx(a,b)] = D[s]+1; q.append(idx(a,b))
    P = np.zeros((nS,3,nS))
    for s in range(nS):
        if s in hazard: continue
        i,j = divmod(s,n)
        nb = [idx(a,b) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n]
        toward = [t for t in nb if D[t] < D[s]]
        away   = [t for t in nb if D[t] > D[s]]
        level  = [t for t in nb if D[t] == D[s]] or [s]
        deeper = []
        for t in toward:
            ti,tj = divmod(t,n)
            for a,b in ((ti-1,tj),(ti+1,tj),(ti,tj-1),(ti,tj+1)):
                if 0<=a<n and 0<=b<n and D[idx(a,b)] < D[t]: deeper.append(idx(a,b))
        deeper = list(set(deeper)) or toward
        if away: P[s,0,away] += r/len(away)
        P[s,0,level] += (1-(r if away else 0))/len(level)
        for act, (tg, pr) in ((1,(toward,p_adv)), (2,(deeper,p_jump))):
            if tg: P[s,act,tg] += pr/len(tg)
            if away: P[s,act,away] += r/len(away)
            rest = max(0, 1-(pr if tg else 0)-(r if away else 0))
            P[s,act,level] += rest/len(level)
        for act in (0,1,2):
            P[s,act] = np.clip(P[s,act],0,None); P[s,act] /= P[s,act].sum()
    return P, set(hazard), np.tile(np.array([1/3,1/3,1/3]),(nS,1))

# does |A|=3 actually create a choice?
for n, r, p in [(7,0.25,0.30), (7,0.45,0.40), (9,0.25,0.30)]:
    P,U,pi = grid3_r(n,r,p); nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P,U,nS,3)
    print(f"\nn={n} r={r} p={p}   states={nS}  actions={P.shape[1]}  "
          f"d(start)={d[0]}  blind@k=2: {int((d>2).sum())}")
    pU = P[:,:,Ul].sum(-1); V = np.zeros(nS)
    for _ in range(500):
        Vn = (pi*(pU + P @ V)).sum(1); Vn[Ul] = 0.0
        if np.max(np.abs(Vn-V)) < 1e-14: V = Vn; break
        V = Vn
    Q = pU + P @ V
    for k in (2,3):
        gated = (d<=k); gated[Ul] = False
        for S in (20.0, 200.0):
            o = np.argsort(Q,1); Qs = np.take_along_axis(Q,o,1); ps = np.take_along_axis(pi,o,1)
            best = np.full(nS,np.inf); bj = np.ones(nS,int)
            for j in (1,2,3):
                w = np.full((nS,3),1.0/S); w[:,:j] = 1.0
                val = (w*ps*Qs).sum(1)/(w*ps).sum(1)
                bj = np.where(val<best, j, bj); best = np.minimum(best,val)
            cnt = np.bincount(bj[gated], minlength=4)[1:]
            print(f"   k={k} S={S:>6.0f}:  j=1:{cnt[0]:>4}  j=2:{cnt[1]:>4}  j=3:{cnt[2]:>4}")
print("\nj=2 must win somewhere, or |A|=3 changes nothing and the test is void.")

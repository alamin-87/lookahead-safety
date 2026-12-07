# notebook cell 129
import sys, os, glob, importlib
from collections import deque
import numpy as np

cand = (glob.glob('code*/section6_4_grid_gate.py')
        + glob.glob('code/section6_4_grid_gate.py'))
assert cand, 'section6_4_grid_gate.py not found'
sys.path.insert(0, os.path.dirname(cand[0]))
import section6_4_grid_gate as G
importlib.reload(G)
print('using', cand[0], '\n')

HOLD, ADVANCE = 0, 1

def grid_r(n, r, p_adv, hz=2):
    idx = lambda i, j: i*n+j; nS = n*n; c = n//2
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

# 3. measurement
G.run(grid_r,
      configs=[dict(n=7, r=0.25, p=0.30), dict(n=7, r=0.45, p=0.40),
               dict(n=9, r=0.25, p=0.30), dict(n=9, r=0.45, p=0.40)],
      depths=[2, 3], horizons=[1000, 2000])

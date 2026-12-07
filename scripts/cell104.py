# notebook cell 104
import numpy as np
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

def margin_and_L(P, U, pi, k, S):
    """gamma: worst-case top-two gap in the shielded distribution at gated states.
       L: Theorem 5's bound on |d/dPhi log G| for a gate of strictness S."""
    nS, nA, _ = P.shape
    d = E.distances(P, U, nS, nA)
    gated = (d <= k); gated[sorted(U)] = False
    hz = kstep_hazard(P, U, pi, k)
    best = np.zeros_like(hz, dtype=bool); best[np.arange(nS), np.argmin(hz,1)] = True
    w = np.where(best, 1.0, 1.0/S); w[~gated] = 1.0
    pol = (w*pi); pol /= pol.sum(1, keepdims=True)
    g = np.sort(pol[gated], axis=1)
    gamma = float((g[:,-1] - g[:,-2]).min())
    dPhi = float((hz[gated].max(1) - hz[gated].min(1)).max())
    L = np.log(S)/max(dPhi, 1e-12)
    return gamma, L, gamma/(2*L)

print(f"{'k':>3}{'S':>9}{'gamma':>9}{'L':>10}{'r':>11}{'r*lnS':>10}")
P,U,pi = grid_r(7, 0.25, 0.30)
for k in (2,3):
    for S in (5.0, 20.0, 100.0, 1000.0, 1e4):
        gam, L, r = margin_and_L(P,U,pi,k,S)
        print(f"{k:>3}{S:>9.0f}{gam:>9.4f}{L:>10.3f}{r:>11.3e}{r*np.log(S):>10.4f}")
    print()
print("Theorem 5 treats gamma as fixed, so r ~ 1/ln S and the last column")
print("should be constant. If gamma grows with S, the chain is weaker than stated.")

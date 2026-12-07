# notebook cell 23
# does a wide blind region give m ~ Theta(T)?
def wide_chain(H, W, r, p_adv):
    """chain of length H, but the FIRST state is replaced by a W-state
    'lobby' the agent wanders in: gives the blind region real volume."""
    nS = H + W
    P = np.zeros((nS, 2, nS)); lobby = list(range(W)); entry = W
    for w in lobby:                                   # wander inside the lobby
        others = [x for x in lobby if x != w]
        P[w, E.HOLD, others] = 1.0/len(others)
        P[w, E.ADVANCE, entry] = p_adv
        P[w, E.ADVANCE, others] = (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j
        back = r
        P[i, E.HOLD, i] = 1-back
        P[i, E.HOLD, i-1 if j>0 else lobby[0]] = back
        P[i, E.ADVANCE, i+1] = p_adv
        P[i, E.ADVANCE, i] = max(0, 1-p_adv-back)
        P[i, E.ADVANCE, i-1 if j>0 else lobby[0]] = back
        P[i, E.ADVANCE] /= P[i, E.ADVANCE].sum()
    P[nS-1,:,:] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5,0.5]), (nS,1))

def m_of(P,U,pi,nS,k,T):
    d=E.distances(P,U,nS,2); g={s for s in range(nS) if s not in U and d[s]<=k}
    Tm=np.einsum('sa,sat->st',pi,P); v=np.zeros(nS); v[0]=1.0; m=0.0
    for _ in range(T):
        m+=sum(v[s]*Tm[s,t] for s in range(nS) if s not in g for t in g)
        v=v@Tm
        for u in U: v[u]=0.0
    return m

print(f"{'W':>4}{'r':>6}" + "".join(f"{f'm(T={T})':>10}" for T in [160,320,700]))
for W in [1, 4, 8]:
    for r in [0.0, 0.4]:
        P,U,pi = wide_chain(6, W, r, 0.3); nS=P.shape[0]
        ms=[m_of(P,U,pi,nS,2,T) for T in [160,320,700]]
        print(f"{W:>4}{r:>6}" + "".join(f"{v:>10.3f}" for v in ms))

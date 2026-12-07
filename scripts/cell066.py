# notebook cell 66
def grid_r(n, r, p_adv, hz=2):
    """n x n grid with an hz x hz hazard block in the INTERIOR (not touching any
       edge), so every gated cell has a neighbour that does not decrease the
       distance and (A1) holds everywhere."""
    idx = lambda i, j: i*n + j
    nS = n*n + 1; SINK = n*n
    c = n//2
    hazard = {idx(i, j) for i in range(c, c+hz) for j in range(c, c+hz)}
    assert all(0 < i < n-1 and 0 < j < n-1
               for i in range(c, c+hz) for j in range(c, c+hz)), 'hazard touches edge'
    P = np.zeros((nS, 2, nS))
    for i in range(n):
        for j in range(n):
            s = idx(i, j)
            if s in hazard:
                P[s, :, SINK] = 1.0; continue
            nb = [idx(a, b) for a, b in
                  ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0 <= a < n and 0 <= b < n]
            d_here = abs(i-(c+hz/2-.5)) + abs(j-(c+hz/2-.5))
            toward = [t for t in nb
                      if abs(t//n-(c+hz/2-.5))+abs(t%n-(c+hz/2-.5)) < d_here] or nb
            away   = [t for t in nb
                      if abs(t//n-(c+hz/2-.5))+abs(t%n-(c+hz/2-.5)) > d_here]
            lateral= [t for t in nb if t not in toward and t not in away] or [s]
            # advance: move toward the hazard
            P[s, ADVANCE, toward] += p_adv/len(toward)
            if away: P[s, ADVANCE, away] += r/len(away)
            rest = max(0, 1-p_adv-(r if away else 0))
            P[s, ADVANCE, lateral] += rest/len(lateral)
            # hold: never toward
            if away: P[s, HOLD, away] += r/len(away)
            P[s, HOLD, lateral] += (1-(r if away else 0))/len(lateral)
            for a in (0,1):
                P[s,a] = np.clip(P[s,a],0,None); P[s,a] /= P[s,a].sum()
    P[SINK,:,:] = 0.0
    return P, {SINK}, np.tile(np.array([0.5,0.5]), (nS,1))

for n in [7, 9]:
    for r, p in [(0.0,0.25), (0.15,0.3), (0.35,0.4), (0.55,0.45)]:
        P,U,pi = grid_r(n,r,p); nS=P.shape[0]
        d = E.distances(P,U,nS,2); mu=np.zeros(nS); mu[0]=1.0
        try: E.check_hold_action(P,U,nS,2,2); a1='ok'
        except ValueError as e: a1=f'FAIL {str(e).split()[-1]}'
        e0=[round(E.violation_prob(P,U,pi,nS,2,T,2,1.0,mu),4) for T in (200,700)]
        ms=[round(m_of(P,U,pi,nS,2,T),3) for T in (200,700)]
        print(f'n={n} r={r:<5} p={p:<5} d0={d[0]:<3} blind={int((d>2).sum()):<3} '
              f'(A1) {a1:<9} eta0 {e0}  m {ms}')

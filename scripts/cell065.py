# notebook cell 65
def grid_r(n, r, p_adv, hz_w=2):
    """n x n grid. Hazard = an hz_w-wide block in the middle of the bottom row.
       Moving sideways there keeps you at the same distance, so a hold action
       exists everywhere -- unlike a full hazard row."""
    idx = lambda i, j: i*n + j
    nS = n*n + 1; SINK = n*n
    j0 = (n - hz_w)//2
    hazard = {idx(n-1, j) for j in range(j0, j0+hz_w)}
    P = np.zeros((nS, 2, nS))
    for i in range(n):
        for j in range(n):
            s = idx(i, j)
            if s in hazard:
                P[s, :, SINK] = 1.0; continue
            side = [idx(i, jj) for jj in (j-1, j+1) if 0 <= jj < n] or [s]
            down = idx(i+1, j) if i+1 < n else s
            up   = idx(i-1, j) if i > 0 else s
            back = r if i > 0 else 0.0
            P[s, ADVANCE, down] += p_adv
            P[s, ADVANCE, up]   += back
            for t in side: P[s, ADVANCE, t] += max(0, 1-p_adv-back)/len(side)
            P[s, HOLD, up] += back
            for t in side: P[s, HOLD, t] += (1-back)/len(side)
            for a in (0, 1):
                P[s, a] = np.clip(P[s, a], 0, None); P[s, a] /= P[s, a].sum()
    P[SINK, :, :] = 0.0
    return P, {SINK}, np.tile(np.array([0.5, 0.5]), (nS, 1))

for n in [6, 8]:
    for r, p in [(0.0, 0.25), (0.2, 0.3), (0.45, 0.4)]:
        P, U, pi = grid_r(n, r, p); nS = P.shape[0]
        d = E.distances(P, U, nS, 2); mu = np.zeros(nS); mu[0] = 1.0
        try:
            E.check_hold_action(P, U, nS, 2, 2); a1 = 'ok'
        except ValueError as e:
            a1 = f'FAIL {str(e).split()[-1]}'
        e0 = [round(E.violation_prob(P,U,pi,nS,2,T,2,1.0,mu), 4) for T in (200, 700)]
        ms = [round(m_of(P,U,pi,nS,2,T), 3) for T in (200, 700)]
        print(f'n={n} r={r:<5} p={p:<5} d0={d[0]:<3} blind={int((d>2).sum()):<3} '
              f'(A1) {a1:<10} eta0 {e0}  m {ms}')

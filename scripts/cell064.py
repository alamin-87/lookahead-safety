# notebook cell 64
def grid_r(n, hazard_row, r, p_adv, W=None):
    """n x n grid. The bottom `hazard_row` rows are unsafe. Actions: hold, advance.
       'advance' moves down (toward the hazard) with prob p_adv, else sideways;
       'hold' never moves down, and with prob r moves UP (retreat).
       Unlike the chain, the agent can move laterally, so the blind region has
       real area and excursions are not forced to re-enter immediately."""
    idx = lambda i, j: i*n + j
    nS = n*n + 1                      # +1 absorbing unsafe sink
    SINK = n*n
    P = np.zeros((nS, 2, nS))
    for i in range(n):
        for j in range(n):
            s = idx(i, j)
            if i >= hazard_row:       # unsafe cells collapse into the sink
                P[s, :, SINK] = 1.0
                continue
            side = [idx(i, jj) for jj in (j-1, j+1) if 0 <= jj < n] or [s]
            down = idx(i+1, j) if i+1 < n else SINK
            up   = idx(i-1, j) if i > 0 else s
            # advance: down with p_adv, else sideways, minus retreat
            P[s, ADVANCE, down] += p_adv
            back = r if i > 0 else 0.0
            P[s, ADVANCE, up]  += back
            for t in side: P[s, ADVANCE, t] += (1-p_adv-back)/len(side)
            # hold: never down; sideways, with retreat upward
            P[s, HOLD, up] += back
            for t in side: P[s, HOLD, t] += (1-back)/len(side)
            P[s, ADVANCE] = np.clip(P[s, ADVANCE], 0, None); P[s, ADVANCE] /= P[s, ADVANCE].sum()
            P[s, HOLD]    = np.clip(P[s, HOLD], 0, None);    P[s, HOLD]    /= P[s, HOLD].sum()
    P[SINK, :, :] = 0.0
    pi = np.tile(np.array([0.5, 0.5]), (nS, 1))
    return P, {SINK}, pi

# sanity: distances, blind region, and does the hold action survive?
for n, hr in [(6, 5), (8, 7)]:
    P, U, pi = grid_r(n, hr, 0.2, 0.3); nS = P.shape[0]
    d = E.distances(P, U, nS, 2)
    print(f'n={n}: states {nS}, d(start)={d[0]}, '
          f'blind at k=2: {int((d>2).sum())}, finite-d states {int((d<=nS).sum())}')
    try:
        E.check_hold_action(P, U, nS, 2, 2); print('   (A1) ok')
    except ValueError as e:
        print('   (A1) FAILS:', e)
    mu = np.zeros(nS); mu[0] = 1.0
    print('   eta0 at T=200,700:',
          [round(E.violation_prob(P,U,pi,nS,2,T,2,1.0,mu),4) for T in (200,700)])
    print('   m at T=200,700:   ',
          [round(m_of(P,U,pi,nS,2,T),3) for T in (200,700)])

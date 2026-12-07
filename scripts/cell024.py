# notebook cell 24
def wide_chain(H, W, r, p_adv):
    """chain of length H, preceded by a W-state 'lobby' the agent wanders in,
    so the blind region has volume and m can grow with T."""
    nS = H + W
    P = np.zeros((nS, 2, nS)); lobby = list(range(W)); entry = W
    for w in lobby:
        others = [x for x in lobby if x != w] or [w]      # W=1 -> self-loop
        P[w, E.HOLD, others] = 1.0/len(others)
        P[w, E.ADVANCE, entry] += p_adv
        P[w, E.ADVANCE, others] += (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j
        prev = (i-1) if j > 0 else lobby[0]
        P[i, E.HOLD, i] = 1-r
        P[i, E.HOLD, prev] += r
        P[i, E.ADVANCE, i+1] = p_adv
        P[i, E.ADVANCE, i] = max(0, 1-p_adv-r)
        P[i, E.ADVANCE, prev] += r
        P[i, E.ADVANCE] /= P[i, E.ADVANCE].sum()
    P[nS-1,:,:] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5,0.5]), (nS,1))

print(f"{'W':>4}{'r':>6}" + "".join(f"{f'm(T={T})':>10}" for T in [160,320,700])
      + f"{'alpha':>9}")
for W in [1, 4, 8, 16]:
    for r in [0.0, 0.4]:
        P,U,pi = wide_chain(6, W, r, 0.3); nS=P.shape[0]
        Ts=[160,320,700]; ms=[m_of(P,U,pi,nS,2,T) for T in Ts]
        a=np.polyfit(np.log(Ts), np.log(np.maximum(ms,1e-9)), 1)[0]
        print(f"{W:>4}{r:>6}" + "".join(f"{v:>10.3f}" for v in ms) + f"{a:>9.3f}")

# notebook cell 88
# upper bound for recoverable hazards, via gambler's ruin
def mech_policy(P, U, pi, k, S, T=1):
    """bang-bang mechanism of Prop. 1 at the stationary (large-T) limit"""
    nS, nA, _ = P.shape; Ul = sorted(U)
    d = E.distances(P, U, nS, nA); gated = (d <= k); gated[Ul] = False
    pU = P[:, :, Ul].sum(-1); V = np.zeros(nS)
    for _ in range(400):                      # value iteration to a fixed point
        Q = pU + P @ V
        order = np.argsort(Q, 1)
        Qs = np.take_along_axis(Q, order, 1); ps = np.take_along_axis(pi, order, 1)
        best = np.full(nS, np.inf); bj = np.ones(nS, int)
        for j in range(1, nA+1):
            w = np.full((nS, nA), 1.0/S); w[:, :j] = 1.0
            val = (w*ps*Qs).sum(1)/(w*ps).sum(1)
            bj = np.where(val < best, j, bj); best = np.minimum(best, val)
        Vn = (pi*Q).sum(1); Vn[gated] = best[gated]; Vn[Ul] = 0.0
        if np.max(np.abs(Vn-V)) < 1e-14: V = Vn; break
        V = Vn
    ws = np.where(np.arange(nA)[None,:] < bj[:,None], 1.0, 1.0/S)
    w = np.empty_like(ws); np.put_along_axis(w, order, ws, 1)
    q = w*pi; q /= q.sum(1, keepdims=True); q[~gated] = pi[~gated]
    return q, gated, d

def sigma_exact(P, U, pol, k):
    """sigma(s) = P[hit U before returning to the blind region]"""
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2); gated = [s for s in range(nS) if s not in U and d[s] <= k]
    idx = {s:i for i,s in enumerate(gated)}
    A = np.eye(len(gated)); b = np.zeros(len(gated))
    for s in gated:
        i = idx[s]
        for a in range(2):
            wgt = pol[s,a]
            for u in Ul: b[i] += wgt*P[s,a,u]
            for t in gated: A[i, idx[t]] -= wgt*P[s,a,t]
    return dict(zip(gated, np.linalg.solve(A, b)))

def ruin_kappa(P, U, pi, k, S):
    """kappa in sigma <= (kappa/S)^k/(1-kappa/S): descent/ascent drift ratio"""
    pol, gated, d = mech_policy(P, U, pi, k, S)
    nS = P.shape[0]; a_max, b_min = 0.0, 1.0
    for s in range(nS):
        if not gated[s]: continue
        dn = sum(pol[s,a]*P[s,a,t] for a in range(2) for t in range(nS) if d[t] < d[s])
        up = sum(pol[s,a]*P[s,a,t] for a in range(2) for t in range(nS) if d[t] > d[s])
        a_max = max(a_max, dn); b_min = min(b_min, up)
    return a_max, b_min, (a_max/b_min if b_min > 0 else np.inf)

print(f"{'instance':>18}{'k':>3}{'S':>8}{'sigma exact':>13}{'ruin bound':>12}{'ok':>5}")
for name,(P,U,pi) in {'chain r=.30 p=.28': wide_chain(6,4,0.30,0.28),
                      'chain r=.60 p=.40': wide_chain(6,4,0.60,0.40),
                      'grid  r=.25 p=.30': grid_r(7,0.25,0.30),
                      'grid  r=.45 p=.40': grid_r(7,0.45,0.40)}.items():
    for k in (2,3):
        for S in (20.0, 200.0):
            pol,gated,d = mech_policy(P,U,pi,k,S)
            sig = max(sigma_exact(P,U,pol,k).values())
            a,b,rho = ruin_kappa(P,U,pi,k,S)
            bd = rho**k/(1-rho) if rho < 1 else np.inf
            print(f"{name:>18}{k:>3}{S:>8.0f}{sig:>13.3e}{bd:>12.3e}"
                  f"{str(sig <= bd*1.0001):>5}")

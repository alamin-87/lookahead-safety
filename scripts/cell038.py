# notebook cell 38
def gated_sets(P, U, nS, nA, k):
    d = E.distances(P, U, nS, nA)
    gated = [s for s in range(nS) if s not in U and d[s] <= k]
    blind = [s for s in range(nS) if d[s] > k]
    return gated, blind, d

def optimal_policy(P, U, pi, nS, nA, H_steps, k, S):
    d = E.distances(P, U, nS, nA); blind = d > k
    V = np.zeros(nS); pol = np.zeros((H_steps, nS, nA))
    for t in range(H_steps-1, -1, -1):
        Q = np.array([[sum(P[s,a,u] for u in U) + P[s,a] @ V for a in range(nA)]
                      for s in range(nS)])
        Vn = np.zeros(nS)
        for s in range(nS):
            if s in U: pol[t,s] = pi[s]; continue
            if blind[s]:
                pol[t,s] = pi[s]; Vn[s] = pi[s] @ Q[s]
            else:
                o = np.argsort(Q[s]); best, bw = np.inf, None
                for j in range(1, nA+1):
                    w = np.full(nA, 1.0/S); w[o[:j]] = 1.0
                    val = (w*pi[s]*Q[s]).sum() / (w*pi[s]).sum()
                    if val < best: best, bw = val, w
                q = bw*pi[s]; pol[t,s] = q/q.sum(); Vn[s] = best
        V = Vn
    return pol

def absorption_sigma(P, U, pol_s, nS, nA, gated):
    """sigma(s) = P[hit U before returning to the blind region | s]"""
    idx = {s:i for i,s in enumerate(gated)}; n = len(gated)
    A = np.eye(n); b = np.zeros(n)
    for s in gated:
        i = idx[s]
        for a in range(nA):
            w = pol_s[s,a]
            for u in U: b[i] += w*P[s,a,u]
            for t in gated: A[i, idx[t]] -= w*P[s,a,t]
    return dict(zip(gated, np.linalg.solve(A, b)))

lg = lambda v: np.log(max(1-v, 1e-15))

print(f"{'r':>6}{'p':>6}" + "".join(f"{f'T={T}':>11}" for T in [200,320,480,700]))
for _, x in Q.head(6).iterrows():
    P,U,pi = wide_chain(int(x.H), 4, x.r, x.p); nS = P.shape[0]
    gated, blind, _ = gated_sets(P, U, nS, 2, 2)
    s0 = absorption_sigma(P, U, pi, nS, 2, gated)          # base: stationary
    vals = []
    for T in [200, 320, 480, 700]:
        pol = optimal_policy(P, U, pi, nS, 2, T, 2, 50.0)
        sk = absorption_sigma(P, U, pol[0], nS, 2, gated)
        vals.append(lg(min(sk.values())) / lg(max(s0.values())))
    print(f"{x.r:>6.2f}{x.p:>6.2f}" + "".join(f"{v:>11.5f}" for v in vals))
print("\nflat rows => the log-terms carry no T, so the exponent is exactly a_k - a_0")

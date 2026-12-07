# notebook cell 89
def entry_states(P, U, k):
    """states at distance exactly k that are entered from the blind region"""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    es = set()
    for s in range(nS):
        if d[s] <= k: continue                      # must start blind
        for a in range(2):
            for t in np.nonzero(P[s, a])[0]:
                if d[t] <= k and t not in U: es.add(int(t))
    return sorted(es), d

print(f"{'instance':>18}{'k':>3}{'S':>7}{'entry d':>9}{'sig entry':>12}"
      f"{'sig max':>11}{'ruin bd':>11}{'ok':>5}")
for name,(P,U,pi) in {'chain r=.30 p=.28': wide_chain(6,4,0.30,0.28),
                      'chain r=.60 p=.40': wide_chain(6,4,0.60,0.40),
                      'grid  r=.25 p=.30': grid_r(7,0.25,0.30),
                      'grid  r=.45 p=.40': grid_r(7,0.45,0.40)}.items():
    for k in (2,3):
        for S in (20.0, 200.0):
            pol,gated,d = mech_policy(P,U,pi,k,S)
            sig = sigma_exact(P,U,pol,k)
            es,_ = entry_states(P,U,k)
            se = max(sig[s] for s in es) if es else float('nan')
            a,b,rho = ruin_kappa(P,U,pi,k,S)
            bd = rho**k/(1-rho) if rho < 1 else np.inf
            print(f"{name:>18}{k:>3}{S:>7.0f}{str(sorted({int(d[s]) for s in es})):>9}"
                  f"{se:>12.3e}{max(sig.values()):>11.3e}{bd:>11.3e}"
                  f"{str(se <= bd*1.0001):>5}")

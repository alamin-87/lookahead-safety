# notebook cell 90
def m_count(P, U, pi, k, T):
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2); g = (d <= k); g[Ul] = False
    Tm = np.einsum('sa,sat->st', pi, P); into = Tm[:, g].sum(1); ng = ~g
    v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for _ in range(T):
        m += float(v[ng] @ into[ng]); v = v @ Tm; v[Ul] = 0.0
    return m

def qhat(P, U, pi, k):
    """min over gated states of the base descent mass (Theorem 1's q-hat)"""
    nS = P.shape[0]; d = E.distances(P, U, nS, 2)
    vals = [sum(pi[s,a]*P[s,a,t] for a in range(2) for t in range(nS) if d[t] < d[s])
            for s in range(nS) if s not in U and d[s] <= k]
    return min(vals)

print(f"{'instance':>18}{'k':>3}{'T':>6}{'eta':>7}{'lower':>8}{'lnS':>8}"
      f"{'upper':>8}{'width':>8}{'in?':>5}")
rows = []
for name,(P,U,pi) in {'chain r=.30 p=.28': wide_chain(6,4,0.30,0.28),
                      'chain r=.60 p=.40': wide_chain(6,4,0.60,0.40),
                      'grid  r=.25 p=.30': grid_r(7,0.25,0.30),
                      'grid  r=.45 p=.40': grid_r(7,0.45,0.40)}.items():
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    for k in (2,3):
        qh = qhat(P, U, pi, k)
        for T in (1000, 2000, 4000):
            m = m_count(P, U, pi, k, T)
            for eta in (1e-3, 1e-5):
                S = req_S2(P, U, pi, T, k, eta, mu)
                if not np.isfinite(S): continue
                lo = np.log(m/(2*eta))/k + np.log(qh)              # Theorem 1
                _,_,rho = ruin_kappa(P, U, pi, k, S)               # at the solution
                kap = rho*S
                hi = np.log(m/eta)/k + np.log(kap) - np.log(1-rho)/k   # ruin bound
                a = np.log(S)
                rows.append(dict(inst=name,k=k,T=T,eta=eta,lo=lo,act=a,hi=hi,
                                 width=hi-lo, ok=bool(lo-1e-9 <= a <= hi+1e-9)))
                print(f"{name:>18}{k:>3}{T:>6}{eta:>7.0e}{lo:>8.3f}{a:>8.3f}"
                      f"{hi:>8.3f}{hi-lo:>8.3f}{str(rows[-1]['ok']):>5}")
R = pd.DataFrame(rows)
print(f"\ninside the bracket: {int(R.ok.sum())}/{len(R)}")
print("\nwidth, per instance and k  (theory: free of T and eta)")
for (i,k), g in R.groupby(['inst','k']):
    print(f"  {i:>18} k={k}:  {g.width.min():.3f}–{g.width.max():.3f}"
          f"   spread {g.width.max()-g.width.min():.4f}")
R.to_csv(f'{BASE}/results/dichotomy/recoverable_bracket.csv', index=False)

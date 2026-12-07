# notebook cell 91
def m_under(P, U, pol, k, T):
    """expected entries into the gated region under a stationary policy pol"""
    nS = P.shape[0]; Ul = sorted(U)
    d = E.distances(P, U, nS, 2); g = (d <= k); g[Ul] = False
    Tm = np.einsum('sa,sat->st', pol, P); into = Tm[:, g].sum(1); ng = ~g
    v = np.zeros(nS); v[0] = 1.0; m = 0.0
    for _ in range(T):
        m += float(v[ng] @ into[ng]); v = v @ Tm; v[Ul] = 0.0
    return m

print(f"{'instance':>18}{'k':>3}{'T':>6}{'eta':>7}{'m0':>8}{'mk':>8}"
      f"{'lower':>8}{'lnS':>8}{'upper':>8}{'width':>7}{'in?':>5}")
rows = []
for name,(P,U,pi) in {'chain r=.30 p=.28': wide_chain(6,4,0.30,0.28),
                      'chain r=.60 p=.40': wide_chain(6,4,0.60,0.40),
                      'grid  r=.25 p=.30': grid_r(7,0.25,0.30),
                      'grid  r=.45 p=.40': grid_r(7,0.45,0.40)}.items():
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    for k in (2,3):
        qh = qhat(P, U, pi, k)
        for T in (1000, 2000, 4000):
            m0 = m_count(P, U, pi, k, T)
            for eta in (1e-3, 1e-5):
                S = req_S2(P, U, pi, T, k, eta, mu)
                if not np.isfinite(S): continue
                pol,_,_ = mech_policy(P, U, pi, k, S)
                mk = m_under(P, U, pol, k, T)
                _,_,rho = ruin_kappa(P, U, pi, k, S); kap = rho*S
                lo = np.log(m0/(2*eta))/k + np.log(qh)
                hi = np.log(mk/eta)/k + np.log(kap) - np.log(1-rho)/k
                a = np.log(S)
                ok = bool(lo-1e-9 <= a <= hi+1e-9)
                rows.append(dict(inst=name,k=k,T=T,eta=eta,m0=m0,mk=mk,
                                 lo=lo,act=a,hi=hi,width=hi-lo,ok=ok))
                print(f"{name:>18}{k:>3}{T:>6}{eta:>7.0e}{m0:>8.1f}{mk:>8.1f}"
                      f"{lo:>8.3f}{a:>8.3f}{hi:>8.3f}{hi-lo:>7.3f}{str(ok):>5}")
R = pd.DataFrame(rows)
print(f"\ninside the bracket: {int(R.ok.sum())}/{len(R)}")
print(f"mk/m0 ratio: {(R.mk/R.m0).min():.1f}–{(R.mk/R.m0).max():.1f}")
print("\nwidth per instance and k (theory: free of T and eta)")
for (i,k), g in R.groupby(['inst','k']):
    print(f"  {i:>18} k={k}:  {g.width.min():.3f}–{g.width.max():.3f}"
          f"   spread {g.width.max()-g.width.min():.4f}")
R.to_csv(f'{BASE}/results/dichotomy/recoverable_bracket.csv', index=False)

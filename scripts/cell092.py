# notebook cell 92
rows = []
for name,(P,U,pi) in {'chain r=.30 p=.28': wide_chain(6,4,0.30,0.28),
                      'chain r=.60 p=.40': wide_chain(6,4,0.60,0.40),
                      'grid  r=.25 p=.30': grid_r(7,0.25,0.30),
                      'grid  r=.45 p=.40': grid_r(7,0.45,0.40)}.items():
    nS = P.shape[0]; mu = np.zeros(nS); mu[0] = 1.0
    for k in (2,3):
        qh = qhat(P, U, pi, k)
        for T in (1000, 2000, 4000):
            for eta in (1e-3, 1e-5):
                S = req_S2(P, U, pi, T, k, eta, mu)
                if not np.isfinite(S): continue
                pol,_,_ = mech_policy(P, U, pi, k, S)
                mk = m_under(P, U, pol, k, T)          # one m, the mechanism's own
                _,_,rho = ruin_kappa(P, U, pi, k, S); kap = rho*S
                lo = np.log(mk/(2*eta))/k + np.log(qh)
                hi = np.log(mk/eta)/k + np.log(kap) - np.log(1-rho)/k
                a  = np.log(S)
                rows.append(dict(inst=name,k=k,T=T,eta=eta,lo=lo,act=a,hi=hi,
                                 width=hi-lo, ok=bool(lo-1e-9 <= a <= hi+1e-9),
                                 kappa=kap, qhat=qh))
R = pd.DataFrame(rows)
print(f"inside the bracket: {int(R.ok.sum())}/{len(R)}\n")
print("width with a single m (theory: ln(2)/k + ln(kappa/qhat) - ln(1-rho)/k,")
print("                       free of T and eta)")
for (i,k), g in R.groupby(['inst','k']):
    pred = np.log(2)/k + np.log(g.kappa.mean()/g.qhat.iloc[0])
    print(f"  {i:>18} k={k}:  {g.width.min():.3f}–{g.width.max():.3f}"
          f"   spread {g.width.max()-g.width.min():.4f}   predicted {pred:.3f}")
print(f"\nslack, measured to upper bound: {(R.hi-R.act).min():.4f}–{(R.hi-R.act).max():.4f}")
R.to_csv(f'{BASE}/results/dichotomy/recoverable_bracket.csv', index=False)

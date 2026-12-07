# notebook cell 7
for r in sorted(df.r.unique()):
    d = df[(df.r == r) & df.lnS.notna()]
    X = np.column_stack([np.log(d['T']/d['k']),
                         np.log(d['T'])/d['k'],
                         np.log(1/d['eta'])/d['k'],
                         np.ones(len(d))])
    coef, *_ = np.linalg.lstsq(X, d['lnS'].values, rcond=None)
    pred = X @ coef
    r2 = 1 - ((d['lnS']-pred)**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()
    print(f"r={r}:  ln(T/k) {coef[0]:+.3f}   (lnT)/k {coef[1]:+.3f}"
          f"   ln(1/eta)/k {coef[2]:+.3f}   const {coef[3]:+.3f}   R2 {r2:.4f}")

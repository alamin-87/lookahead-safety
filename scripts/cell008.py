# notebook cell 8
def fit(d, horizon_term):
    X = np.column_stack([horizon_term, np.log(1/d['eta'])/d['k'], np.ones(len(d))])
    coef, *_ = np.linalg.lstsq(X, d['lnS'].values, rcond=None)
    resid = d['lnS'].values - X @ coef
    r2 = 1 - (resid**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()
    return coef, r2, np.abs(resid).max()

print(f"{'r':>5}  {'model':<12}{'horiz coef':>12}{'R2':>9}{'max|resid|':>12}")
for r in sorted(df.r.unique()):
    d = df[(df.r == r) & df.lnS.notna()]
    for name, term in [('irreversible', np.log(d['T']/d['k'])),
                       ('recoverable ', np.log(d['T'])/d['k'])]:
        coef, r2, mx = fit(d, term)
        print(f"{r:>5}  {name:<12}{coef[0]:>12.3f}{r2:>9.4f}{mx:>12.3f}")
    print()

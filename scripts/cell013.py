# notebook cell 13
rows = []
for r in [0.0, 0.05, 0.15, 0.3, 0.5, 0.8]:
    for k in [1, 2, 3]:
        for T in [20, 30, 45, 60, 80]:
            o = measure_rel(12, r, k=k, T=T)
            if o['lnS'] is not None and 1e-4 < o['eta0'] < 0.99:
                rows.append(dict(r=r, k=k, T=T, eta0=o['eta0'], lnS=o['lnS']))
import pandas as pd
D = pd.DataFrame(rows); print(len(D), 'usable points')

print(f"\n{'r':>5}  {'model':<13}{'coef':>9}{'R2':>9}{'max|res|':>10}{'n':>4}")
for r in sorted(D.r.unique()):
    d = D[D.r == r]
    if len(d) < 5: continue
    for name, term in [('irreversible', np.log(d['T']/d['k'])),
                       ('recoverable ', np.log(d['T'])/d['k'])]:
        X = np.column_stack([term, np.ones(len(d))])
        c, *_ = np.linalg.lstsq(X, d['lnS'].values, rcond=None)
        res = d['lnS'].values - X @ c
        r2 = 1 - (res**2).sum()/((d['lnS']-d['lnS'].mean())**2).sum()
        print(f"{r:>5}  {name:<13}{c[0]:>9.3f}{r2:>9.4f}{np.abs(res).max():>10.3f}{len(d):>4}")
    print()

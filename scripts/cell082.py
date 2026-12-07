# notebook cell 82
import json, pathlib, numpy as np, pandas as pd, matplotlib.pyplot as plt
OUT = pathlib.Path(BASE)/'results'/'dichotomy'; OUT.mkdir(parents=True, exist_ok=True)
FIG = pathlib.Path(BASE)/'figures'; FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
def boot(x, n=4000):
    x = np.asarray(x); b = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

A = ra.frame(); A = A[A.usable == True].copy()
A['irrev'] = A.r == 0.0
A['regime'] = np.where(A.irrev, 'irreversible', 'recoverable')
A['pred'] = np.where(A.irrev, 1.0, 1.0/A.k)
A['lnS_json'] = A.lnS.apply(json.dumps)
A.drop(columns=['lnS']).to_csv(OUT/'cells.csv', index=False)

rows = []
for k in (1, 2, 3):
    for reg in ('irreversible', 'recoverable'):
        for fam in ('chain', 'grid', 'both'):
            s = A[(A.k == k) & (A.regime == reg) & ((A.fam == fam) if fam != 'both' else True)]
            if len(s) < 2: continue
            m, lo, hi = boot(s.slope_last); e, elo, ehi = boot(s.eta_coef.dropna())
            rows.append(dict(k=k, regime=reg, family=fam, n=len(s),
                             slope=m, slope_lo=lo, slope_hi=hi,
                             pred=1.0 if reg == 'irreversible' else 1/k,
                             eta_coef=e, eta_lo=elo, eta_hi=ehi, eta_pred=1/k))
T = pd.DataFrame(rows); T.to_csv(OUT/'table.csv', index=False)

rec = A[~A.irrev]; irr = A[A.irrev]
head = dict(
    design='absolute eta=1e-3; T in (500,1000,2000,4000); slope over the last doubling; '
           'irreversible = no path back (r=0); CIs = bootstrap over cells',
    n_irreversible_cells=int(len(irr)//3), n_recoverable_cells=int(len(rec)//3),
    irreversible_slope=boot(irr.slope_last),                 # predicted 1
    recoverable_k_times_slope=boot(rec.slope_last*rec.k),    # predicted 1
    eta_coef_times_k=boot(A.eta_coef.dropna()*A.k[A.eta_coef.notna()]),  # predicted 1
    ratio_irrev_over_recov_at_k={int(k): float(irr[irr.k==k].slope_last.mean()
                                              / rec[rec.k==k].slope_last.mean()) for k in (1,2,3)})
(OUT/'summary.json').write_text(json.dumps(head, indent=1))

# figure
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
ks = np.array([1, 2, 3]); kk = np.linspace(0.8, 3.2, 50)
style = {('irreversible','chain'):('s','#d62728',-.09), ('irreversible','grid'):('D','#ff7f0e',-.03),
         ('recoverable','chain'):('o','#1f77b4', .03), ('recoverable','grid'):('^','#17becf', .09)}
a = ax[0]
a.plot(kk, np.ones_like(kk), 'k--', lw=1.2, label='Thm 3: slope 1')
a.plot(kk, 1/kk, 'k:', lw=1.4, label='Thm 1: slope $1/k$')
for (reg, fam), (mk, c, dx) in style.items():
    t = T[(T.regime == reg) & (T.family == fam)].sort_values('k')
    a.errorbar(t.k+dx, t.slope, yerr=[t.slope-t.slope_lo, t.slope_hi-t.slope],
               fmt=mk, c=c, ms=6, capsize=3, label=f'{reg[:5]}., {fam}')
a.set_xticks(ks); a.set_xlabel('lookahead depth $k$')
a.set_ylabel(r'd ln $S$ / d ln $T$'); a.set_title('(a) how the horizon enters', fontsize=10)
a.legend(fontsize=7, loc='upper right')

a = ax[1]
a.plot(kk, 1/kk, 'k:', lw=1.4, label='theory $1/k$')
for reg, mk, c in (('irreversible','s','#d62728'), ('recoverable','o','#1f77b4')):
    t = T[(T.regime == reg) & (T.family == 'both')].sort_values('k')
    dx = -.05 if reg == 'irreversible' else .05
    a.errorbar(t.k+dx, t.eta_coef, yerr=[t.eta_coef-t.eta_lo, t.eta_hi-t.eta_coef],
               fmt=mk, c=c, ms=6, capsize=3, label=reg)
a.set_xticks(ks); a.set_xlabel('lookahead depth $k$')
a.set_ylabel(r'd ln $S$ / d ln$(1/\eta)$'); a.set_title(r'(b) how $\eta$ enters', fontsize=10)
a.legend(fontsize=8)

a = ax[2]
Tv = np.array([500, 1000, 2000, 4000])
for reg, c in (('irreversible', '#d62728'), ('recoverable', '#1f77b4')):
    s = A[(A.k == 3) & (A.regime == reg) & (A.fam == 'chain')]
    for i, (_, row) in enumerate(s.head(6).iterrows()):
        y = np.array([v if v is not None else np.nan for v in row.lnS])
        a.plot(np.log(Tv), y - np.nanmin(y), '-', c=c, alpha=.55, lw=1.1,
               label=reg if i == 0 else None)
x = np.log(Tv); a.plot(x, (x-x[0])*1.0, 'k--', lw=1.1, label='slope 1')
a.plot(x, (x-x[0])/3, 'k:', lw=1.3, label='slope 1/3')
a.set_xlabel(r'ln $T$'); a.set_ylabel(r'ln $S$ (shifted)')
a.set_title('(c) raw curves, $k=3$, chain', fontsize=10); a.legend(fontsize=7.5)

fig.tight_layout()
for d in (OUT, FIG):
    fig.savefig(d/'f_dichotomy.pdf', bbox_inches='tight')
    fig.savefig(d/'f_dichotomy.png', dpi=200, bbox_inches='tight')
plt.show()

print(T[T.family == 'both'][['k','regime','n','slope','slope_lo','slope_hi','pred',
                             'eta_coef','eta_pred']].to_string(index=False,
                             float_format=lambda v: f'{v:.3f}'))
print('\n', json.dumps(head, indent=1))

# notebook cell 159
# f_dichotomy.pdf, this time against the columns the file has
import glob, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path('.')
OUT  = ROOT/'paper_figures'; OUT.mkdir(parents=True, exist_ok=True)
RES  = ROOT/'results'
INK  = '#1a1a1a'

# inventory, for panel (c)
print('='*74); print('every CSV under results/'); print('='*74)
for p in sorted(glob.glob(str(RES/'**'/'*.csv'), recursive=True)):
    try:
        d = pd.read_csv(p)
    except Exception as e:
        print(f'{p.replace(str(ROOT)+"/","")}  <unreadable: {e}>'); continue
    rel = p.replace(str(ROOT)+'/', '')
    print(f'{rel}\n    {len(d)} rows  cols {list(d.columns)}')
print()

tab = pd.read_csv(RES/'dichotomy'/'table.csv')
print('regimes', sorted(tab.regime.unique()), ' families', sorted(tab.family.unique()))
ks = np.array(sorted(tab.k.unique()), dtype=float)

# a raw per-run table for panel (c): recoverable_bracket.csv carries the measured ln S itself in `act`, with T, k, eta and inst alongside.
BR = RES/'dichotomy'/'recoverable_bracket.csv'
br = pd.read_csv(BR) if BR.exists() else None
if br is not None:
    print(f'\nrecoverable_bracket.csv: {len(br)} rows, '
          f'k {sorted(br.k.unique())}, T {sorted(br["T"].unique())}')

SER = [('irreversible', dict(marker='o', ls='-',  mfc=INK,     mec=INK, color=INK)),
       ('recoverable',  dict(marker='s', ls='--', mfc='white', mec=INK, color=INK))]

npan = 3 if br is not None else 2
fig, ax = plt.subplots(1, npan, figsize=(3.7*npan, 3.1), constrained_layout=True)

# (a) slope against k
a = ax[0]
for reg, st in SER:
    s = tab[tab.regime == reg].sort_values('k')
    a.errorbar(s.k, s.slope, yerr=[s.slope-s.slope_lo, s.slope_hi-s.slope],
               capsize=3, lw=1.2, ms=5.5,
               label=f'{reg} ($n={int(s.n.iloc[0])}$)', **st)
a.plot(ks, np.ones_like(ks), color='0.5', lw=1.0, ls=(0,(6,3)), zorder=0)
a.plot(ks, 1/ks,             color='0.5', lw=1.0, ls=(0,(1,2)), zorder=0)
a.annotate('$1$',   (ks[-1], 1.0),      fontsize=8.5, color='0.35', va='bottom', ha='right')
a.annotate('$1/k$', (ks[-1], 1/ks[-1]), fontsize=8.5, color='0.35', va='bottom', ha='right')
a.set_ylim(0, 1.25); a.set_xticks(ks.astype(int))
a.set_xlabel('lookahead depth $k$'); a.set_ylabel('slope of $\\ln S$ in $\\ln T$')
a.set_title('(a) horizon slope: the dichotomy', fontsize=9.5)
a.legend(fontsize=8, frameon=False, loc='lower left')

# (b) eta coefficient vs k
a = ax[1]
for reg, st in SER:
    s = tab[tab.regime == reg].sort_values('k')
    a.errorbar(s.k, s.eta_coef, yerr=[s.eta_coef-s.eta_lo, s.eta_hi-s.eta_coef],
               capsize=3, lw=1.2, ms=5.5, **st)
a.plot(ks, 1/ks, color='0.5', lw=1.0, ls=(0,(1,2)), zorder=0)
a.annotate('$1/k$', (ks[-1], 1/ks[-1]), fontsize=8.5, color='0.35', va='bottom', ha='right')
a.set_ylim(0, 1.15); a.set_xticks(ks.astype(int))
a.set_xlabel('lookahead depth $k$'); a.set_ylabel('coefficient of $\\ln(1/\\eta)$')
a.set_title('(b) $\\eta$ coefficient: $1/k$ in both', fontsize=9.5)

# (c) measured ln S against T, by depth
if br is not None:
    a   = ax[2]
    MK  = {1: 'o', 2: 's', 3: '^', 4: 'D'}
    for j, kk in enumerate(sorted(br.k.unique())):
        g = br[br.k == kk].groupby('T').act.mean().sort_index()
        a.plot(g.index, g.values, lw=1.2, ms=5.5, color=INK,
               marker=MK.get(int(kk), 'o'),
               mfc=('white' if j % 2 else INK), mec=INK,
               ls=['-', '--', ':', (0,(3,1,1,1))][j % 4], label=f'$k={int(kk)}$')
    a.set_xscale('log'); a.set_xlabel('horizon $T$ (log scale)')
    a.set_ylabel('measured $\\ln S$')
    a.set_title('(c) recoverable: $\\ln S$ flattens with $k$', fontsize=9.5)
    a.legend(fontsize=8, frameon=False)

for a in ax: a.grid(alpha=.25, lw=.5); a.set_axisbelow(True)
fig.savefig(OUT/'f_dichotomy.pdf', bbox_inches='tight')
print(f'\nwrote {OUT/"f_dichotomy.pdf"}  ({npan} panels, data series present)')
for reg, _ in SER:
    s = tab[tab.regime == reg].sort_values('k')
    print(f'  {reg:12s} slope ' + ' '.join(f'k{int(r.k)}={r.slope:.3f}' for r in s.itertuples()))

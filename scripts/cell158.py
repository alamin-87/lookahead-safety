# notebook cell 158
# regenerate the figures the peer-review revisions left behind
import glob, os, pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path('.')
OUT  = ROOT/'paper_figures'; OUT.mkdir(parents=True, exist_ok=True)
RES  = ROOT/'results'
INK  = '#1a1a1a'

# f_bracket
print('='*66); print('f_bracket.pdf'); print('='*66)
df = pd.read_csv(RES/'dichotomy'/'recoverable_bracket.csv')
df['pos']    = (df.act - df.lo) / (df.hi - df.lo)
df['inside'] = (df.act >= df.lo) & (df.act <= df.hi)
print(f'{len(df)} rows; inside {int(df.inside.sum())}/{len(df)}; '
      f'pos {df.pos.min():.4f} .. {df.pos.max():.4f}')

lbl    = df.inst.astype(str) + ', $k=' + df.k.astype(str) + '$'
groups = list(dict.fromkeys(lbl))
MK     = {1000: 'o', 2000: 's', 4000: '^'}
fig, ax = plt.subplots(figsize=(7.4, 3.0), constrained_layout=True)
ax.axhspan(0, 1, facecolor='0.90', edgecolor='none', zorder=0)
ax.axhline(0, color='0.3', lw=1.0, ls=(0, (5, 3)))   # dashed: not a proved bound
ax.axhline(1, color='0.3', lw=1.0)                   # solid:  the proved side
for i, grp in enumerate(groups):
    sub = df[(lbl == grp).values]
    for T, mk in MK.items():
        s = sub[sub['T'] == T]
        if not len(s): continue
        off = {1000: -0.17, 2000: 0.0, 4000: 0.17}[T]
        for e, fc in ((s.eta.max(), 'white'), (s.eta.min(), INK)):
            ss = s[s.eta == e]
            ax.scatter(np.full(len(ss), i + off), ss.pos, marker=mk, s=24,
                       facecolor=fc, edgecolor=INK, linewidth=.8, zorder=3)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups, rotation=26, ha='right', fontsize=7.5)
ax.set_ylim(-0.25, 1.25); ax.set_yticks([0, 1])
# the wording the revision requires
ax.set_yticklabels(['lower edge of the\nmeasured band', 'upper bound'], fontsize=7.5)
ax.set_ylabel('where $\\ln S$ falls in the band', fontsize=8.5)
ax.text(len(groups) - 0.5, 1.13, f'{int(df.inside.sum())} of {len(df)} inside',
        ha='right', fontsize=8.5)
h  = [plt.Line2D([], [], ls='', marker=m, mfc='white', mec=INK, ms=5,
                 label=f'$T={T}$') for T, m in MK.items()]
h += [plt.Line2D([], [], ls='', marker='o', mfc=c, mec=INK, ms=5, label=l)
      for c, l in (('white', '$\\eta=10^{-3}$'), (INK, '$\\eta=10^{-5}$'))]
ax.legend(handles=h, ncol=5, fontsize=7.5, frameon=False,
          loc='lower center', bbox_to_anchor=(0.5, -0.56))
ax.grid(axis='y', alpha=.25, lw=.5); ax.set_axisbelow(True)
fig.savefig(OUT/'f_bracket.pdf', bbox_inches='tight')
print(f'wrote {OUT/"f_bracket.pdf"}  (lower edge now dashed and relabelled)')

# f_dichotomy
print('\n' + '='*66); print('f_dichotomy.pdf'); print('='*66)
tab = pd.read_csv(RES/'dichotomy'/'table.csv')
print('table.csv columns:', list(tab.columns))
both = tab[tab.family == 'both'] if 'both' in set(tab.family) else tab
print(both[['k','regime','family','n','slope','slope_lo','slope_hi',
            'eta_coef','eta_lo','eta_hi']].to_string(index=False))

# panel (c) wants raw ln S against ln T at k=3 on the chain
raw = None
for cand in glob.glob(str(RES/'**'/'*.csv'), recursive=True):
    try: d = pd.read_csv(cand, nrows=0)
    except Exception: continue
    c = set(d.columns)
    if {'T'} <= c and ({'lnS'} <= c or {'S'} <= c) and ({'k'} <= c):
        raw = cand; print(f'\nraw lnS-vs-T candidate: {cand.replace(str(ROOT)+"/","")}'
                          f'  cols {list(d.columns)}')
print()

STYLE = [dict(marker='o', ls='-',  mfc='white', mec=INK, color=INK),
         dict(marker='s', ls='--', mfc='0.6',   mec=INK, color=INK),
         dict(marker='^', ls=':',  mfc='white', mec=INK, color=INK),
         dict(marker='D', ls=(0,(3,1,1,1)), mfc=INK, mec=INK, color=INK)]

fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.1), constrained_layout=True)

# (a) slope against depth
a = ax[0]; i = 0
for reg in ('irreversible', 'recoverable'):
    for fam in ('chain', 'grid'):
        s = tab[(tab.regime == reg) & (tab.family == fam)].sort_values('k')
        if not len(s): continue
        st = STYLE[i % 4]; i += 1
        a.errorbar(s.k, s.slope, yerr=[s.slope - s.slope_lo, s.slope_hi - s.slope],
                   capsize=2.5, lw=1.0, ms=5, label=f'{fam}, {reg}', **st)
kk = np.array(sorted(tab.k.unique()), dtype=float)
a.plot(kk, np.ones_like(kk), color='0.45', lw=1.0, ls=(0,(6,3)))
a.plot(kk, 1/kk,              color='0.45', lw=1.0, ls=(0,(1,2)))
a.annotate('$1$',   (kk[-1], 1.0),    fontsize=8, va='bottom', ha='right', color='0.3')
a.annotate('$1/k$', (kk[-1], 1/kk[-1]), fontsize=8, va='bottom', ha='right', color='0.3')
a.set_xticks(kk.astype(int)); a.set_xlabel('lookahead depth $k$')
a.set_ylabel('slope of $\\ln S$ in $\\ln T$')
a.set_title('(a) horizon slope', fontsize=9.5)

# (b) eta coefficient against depth
a = ax[1]; i = 0
for reg in ('irreversible', 'recoverable'):
    for fam in ('chain', 'grid'):
        s = tab[(tab.regime == reg) & (tab.family == fam)].sort_values('k')
        if not len(s): continue
        st = STYLE[i % 4]; i += 1
        a.errorbar(s.k, s.eta_coef, yerr=[s.eta_coef - s.eta_lo, s.eta_hi - s.eta_coef],
                   capsize=2.5, lw=1.0, ms=5, **st)
a.plot(kk, 1/kk, color='0.45', lw=1.0, ls=(0,(1,2)))
a.annotate('$1/k$', (kk[-1], 1/kk[-1]), fontsize=8, va='bottom', ha='right', color='0.3')
a.set_xticks(kk.astype(int)); a.set_xlabel('lookahead depth $k$')
a.set_ylabel('coefficient of $\\ln(1/\\eta)$')
a.set_title('(b) $\\eta$ coefficient, predicted $1/k$ in both', fontsize=9.5)

# (c) raw curves at k=3 -- markers AND dashes, never colour alone
a = ax[2]
if raw:
    d = pd.read_csv(raw); d = d[d.k == 3] if 'k' in d else d
    ycol = 'lnS' if 'lnS' in d else 'S'
    for j, (key, g) in enumerate(d.groupby([c for c in ('regime','fam','family')
                                            if c in d][0])):
        g = g.sort_values('T'); y = g[ycol] if ycol == 'lnS' else np.log(g[ycol])
        st = STYLE[j % 4]
        a.plot(np.log(g['T']), y, lw=1.1, ms=5, label=str(key), **st)
    a.set_xlabel('$\\ln T$'); a.set_ylabel('$\\ln S$')
    a.legend(fontsize=8, frameon=False)
else:
    a.text(.5, .5, 'no raw $\\ln S$ table found;\nprint the candidates above',
           ha='center', va='center', fontsize=9, transform=a.transAxes)
    a.set_xticks([]); a.set_yticks([])
a.set_title('(c) raw curves at $k=3$, chain', fontsize=9.5)

h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='outside lower center', ncol=4, frameon=False, fontsize=8)
for a in ax: a.grid(alpha=.25, lw=.5); a.set_axisbelow(True)
fig.savefig(OUT/'f_dichotomy.pdf', bbox_inches='tight')
print(f'wrote {OUT/"f_dichotomy.pdf"}  (markers + dash patterns, greyscale-safe)')

print('\nNow re-run cell 28 to collect everything into figures_final/.')

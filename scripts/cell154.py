# notebook cell 154
# Figure 6 (Section 6.5) from results/dichotomy/recoverable_bracket.csv
import numpy as np, pandas as pd, pathlib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path('.')
OUT  = ROOT/'paper_figures'; OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT/'results'/'dichotomy'/'recoverable_bracket.csv')
print(f'{len(df)} rows'); print(df.to_string())

df['pos']    = (df.act - df.lo) / (df.hi - df.lo)
df['inside'] = (df.act >= df.lo) & (df.act <= df.hi)
print(f"\ninside {int(df.inside.sum())}/{len(df)}   "
      f"pos min {df.pos.min():.4f}  max {df.pos.max():.4f}")
print(f"margin to nearer edge: min {min((df.act-df.lo).min(), (df.hi-df.act).min()):.4f}")
print(f"width: min {df.width.min():.4f}  max {df.width.max():.4f}")
if 'ok' in df: print(f"stored ok flag: {df.ok.sum()}/{len(df)} true")
print('\nper instance and depth:')
print(df.groupby(['inst','k']).agg(n=('pos','size'), pos_min=('pos','min'),
      pos_max=('pos','max'), width_min=('width','min'),
      width_max=('width','max')).round(4).to_string())

lbl = df.inst.astype(str) + ', $k=' + df.k.astype(str) + '$'
groups = list(dict.fromkeys(lbl))
fig, ax = plt.subplots(figsize=(7.4, 3.0), constrained_layout=True)
ax.axhspan(0, 1, facecolor='0.90', edgecolor='none', zorder=0)
ax.axhline(0, color='0.3', lw=1.0); ax.axhline(1, color='0.3', lw=1.0)
MK = {1000:'o', 2000:'s', 4000:'^'}
for i, grp in enumerate(groups):
    sub = df[(lbl == grp).values]
    for T, mk in MK.items():
        s = sub[sub['T'] == T]
        if not len(s): continue
        off = {1000:-0.17, 2000:0.0, 4000:0.17}[T]
        for e, fc in ((s.eta.max(), 'white'), (s.eta.min(), '#1a1a1a')):
            ss = s[s.eta == e]
            ax.scatter(np.full(len(ss), i+off), ss.pos, marker=mk, s=24,
                       facecolor=fc, edgecolor='#1a1a1a', linewidth=.8, zorder=3)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups, rotation=26, ha='right', fontsize=7.5)
ax.set_ylim(-0.25, 1.25); ax.set_yticks([0, 1])
ax.set_yticklabels(['lower bound', 'upper bound'], fontsize=8)
ax.set_ylabel('where $\\ln S$ falls in the bracket', fontsize=8.5)
ax.text(len(groups)-0.5, 1.13, f'{int(df.inside.sum())} of {len(df)} inside',
        ha='right', fontsize=8.5)
h = [plt.Line2D([],[], ls='', marker=m, mfc='white', mec='#1a1a1a', ms=5,
                label=f'$T={T}$') for T, m in MK.items()]
h += [plt.Line2D([],[], ls='', marker='o', mfc=c, mec='#1a1a1a', ms=5, label=l)
      for c, l in (('white', '$\\eta=10^{-3}$'), ('#1a1a1a', '$\\eta=10^{-5}$'))]
ax.legend(handles=h, ncol=5, fontsize=7.5, frameon=False,
          loc='lower center', bbox_to_anchor=(0.5, -0.56))
ax.grid(axis='y', alpha=.25, lw=.5); ax.set_axisbelow(True)
fig.savefig(OUT/'f_bracket.pdf', bbox_inches='tight')
print(f'\nwrote {OUT/"f_bracket.pdf"}')

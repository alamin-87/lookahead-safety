# notebook cell 165
# write the corrected bracket file and rebuild f_bracket from it
import pathlib, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path('.')
OUT  = ROOT/'paper_figures'; OUT.mkdir(parents=True, exist_ok=True)
RES  = ROOT/'results'/'dichotomy'
INK  = '#1a1a1a'

PAPER = {('chain',0.30,2):(2.584,2.590), ('chain',0.30,3):(2.329,2.355),
         ('chain',0.60,2):(1.883,1.897), ('chain',0.60,3):(1.616,1.660),
         ('grid', 0.25,2):(2.771,2.773), ('grid', 0.25,3):(2.525,2.539),
         ('grid', 0.45,2):(2.180,2.185), ('grid', 0.45,3):(1.928,1.950)}
def key(inst):
    s=str(inst); f='chain' if 'chain' in s else 'grid'
    return f, float([t for t in s.replace('=',' ').split() if t.startswith('.')][0])

df = pd.read_csv(RES/'recoverable_bracket.csv')
df['rho']       = df.kappa/np.exp(df.act)
df['lo_stored'] = df.lo
df['width_stored'] = df.width
df['width']     = np.log(4)/df.k + np.log(df.kappa/df.qhat) - np.log(1-df.rho)/df.k
df['lo']        = df.hi - df.width
df['ok']        = (df.act >= df.lo) & (df.act <= df.hi)
df['gapln']     = df.hi - df.act
df['share']     = df.gapln/df.width

dst = RES/'recoverable_bracket_published.csv'
df.to_csv(dst, index=False)
print(f'wrote {dst.relative_to(ROOT)}  ({len(df)} rows)')
print(f"lower edge moved down by ln2/k: "
      f"{(df.lo_stored-df.lo).min():.5f} .. {(df.lo_stored-df.lo).max():.5f}")

print('\n' + '='*72); print('checks'); print('='*72)
print(f"inside the bracket: {int(df.ok.sum())}/{len(df)}")
bad = 0
for (inst,k),g in df.groupby(['inst','k']):
    f,r = key(inst); plo,phi = PAPER[(f,r,int(k))]
    hit = abs(g.width.min()-plo) < 6e-3 and abs(g.width.max()-phi) < 6e-3
    bad += (not hit)
    print(f"  {inst} k={k}: {g.width.min():.4f}-{g.width.max():.4f}  "
          f"paper {plo:.3f}-{phi:.3f}  {'ok' if hit else 'MISMATCH'}")
print(f"\nwidth table reproduced: {'PASS' if bad==0 else f'FAIL on {bad} rows'}")

print('\nthe three numbers Section 6.5 now quotes:')
print(f"  gap below the upper bound, in ln S:  "
      f"{df.gapln.min():.5f} .. {df.gapln.max():.5f}   -> caption says 0.031")
print(f"  gap as a share of the band width:    "
      f"{df.share.min():.5f} .. {df.share.max():.5f}   -> body says top 1.9 per cent")
big = df[df['T']==df['T'].max()]
print(f"  rho at the largest horizon:          "
      f"{big.rho.min():.5f} .. {big.rho.max():.5f}   -> text says 0.0004 to 0.026")

# figure
lbl    = df.inst.astype(str) + ', $k=' + df.k.astype(str) + '$'
groups = list(dict.fromkeys(lbl))
MK     = {1000:'o', 2000:'s', 4000:'^'}
fig, ax = plt.subplots(figsize=(7.4, 3.2), constrained_layout=True)
for i, grp in enumerate(groups):
    sub = df[(lbl == grp).values]
    for T, mk in MK.items():
        s = sub[sub['T'] == T]
        if not len(s): continue
        off = {1000:-0.17, 2000:0.0, 4000:0.17}[T]
        for e, fc in ((s.eta.max(), 'white'), (s.eta.min(), INK)):
            ss = s[s.eta == e]
            ax.scatter(np.full(len(ss), i+off), ss.gapln, marker=mk, s=26,
                       facecolor=fc, edgecolor=INK, linewidth=.8, zorder=3)
ax.set_yscale('log')
ax.set_ylim(df.gapln.min()/2.5, df.gapln.max()*2.5)
ax.set_xlim(-0.6, len(groups)-0.4)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups, rotation=26, ha='right', fontsize=7.5)
ax.set_ylabel('$\\ln S$ below the upper bound', fontsize=8.5)
h  = [plt.Line2D([],[],ls='',marker=m,mfc='white',mec=INK,ms=5,label=f'$T={T}$')
      for T, m in MK.items()]
h += [plt.Line2D([],[],ls='',marker='o',mfc=c,mec=INK,ms=5,label=l)
      for c, l in (('white','$\\eta=10^{-3}$'), (INK,'$\\eta=10^{-5}$'))]
ax.legend(handles=h, ncol=5, fontsize=7.5, frameon=False,
          loc='lower center', bbox_to_anchor=(0.5,-0.60))
ax.grid(axis='y', which='both', alpha=.25, lw=.5); ax.set_axisbelow(True)
fig.savefig(OUT/'f_bracket.pdf', bbox_inches='tight')
print(f'\nwrote {OUT/"f_bracket.pdf"} from the corrected file')
print('Now re-run cell 28.')

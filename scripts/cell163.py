# notebook cell 163
# which band is right, and f_bracket in ln units
import glob, json, pathlib, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path('.')
OUT  = ROOT/'paper_figures'; OUT.mkdir(parents=True, exist_ok=True)
RES  = ROOT/'results'
INK  = '#1a1a1a'
NEEDLE = 'recoverable_bracket'

# 1. find the code that wrote it
print('='*78); print('1. the code behind recoverable_bracket.csv'); print('='*78)
hits = 0
try:
    hist = get_ipython().user_ns.get('In', [])
    for i, src in enumerate(hist):
        if NEEDLE in src:
            hits += 1
            print(f'\n----- session cell In[{i}] -----\n{src}')
except Exception as e:
    print('no cell history available:', e)

if not hits:
    print('not in this session\'s history; searching notebooks on the drive')
    for p in glob.glob('./**/*.ipynb', recursive=True):
        try: nb = json.load(open(p))
        except Exception: continue
        for j, c in enumerate(nb.get('cells', [])):
            src = ''.join(c.get('source', []))
            if NEEDLE in src:
                hits += 1
                print(f'\n----- {p} cell {j} -----\n{src}')
if not hits:
    print('\nNOT FOUND. Then the only lead left is the lo/hi columns themselves,')
    print('printed below; the cell that builds them has to be found by hand.')

# 2. what the stored columns actually are
print('\n' + '='*78); print('2. the stored lo, act, hi'); print('='*78)
df = pd.read_csv(RES/'dichotomy'/'recoverable_bracket.csv')
df['w']     = df.hi - df.lo
df['S']     = np.exp(df.act)
df['rho']   = df.kappa / df.S
df['gapln'] = df.hi - df.act
df['ln2_k'] = np.log(2)/df.k
# the two ends the text describes, each on its own
df['hi_formula'] = np.log(4)/df.k + np.log(df.kappa/df.qhat) - np.log(1-df.rho)/df.k
print(df[['inst','k','T','eta','lo','act','hi','width','w','ok',
          'kappa','qhat','rho','gapln']].to_string(index=False,
          float_format=lambda v: f'{v:.5f}'))
print(f"\n'ok' column: {df.ok.sum()}/{len(df)} true; "
      f"lo<=act<=hi holds on {int(((df.act>=df.lo)&(df.act<=df.hi)).sum())}/{len(df)}")
print(f"width column equals hi-lo: {bool(np.allclose(df.width, df.w))}")
print('\nif the band should be wider by ln2/k, the lower edge moves to lo - ln2/k;')
print('the upper bound and so the gap in ln S are unchanged either way:')
print(f"  gap below hi, in ln S: {df.gapln.min():.5f} .. {df.gapln.max():.5f}")
print(f"  as a fraction of the stored width:  "
      f"{(df.gapln/df.w).min():.5f} .. {(df.gapln/df.w).max():.5f}")
print(f"  as a fraction of width + ln2/k:     "
      f"{(df.gapln/(df.w+df.ln2_k)).min():.5f} .. {(df.gapln/(df.w+df.ln2_k)).max():.5f}")

# 3. f_bracket, y axis in ln S
print('\n' + '='*78); print('3. f_bracket.pdf in ln S'); print('='*78)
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
print(f'wrote {OUT/"f_bracket.pdf"}  (y axis in ln S, no band-width units)')

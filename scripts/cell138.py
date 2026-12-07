# notebook cell 138
# (a) fix panel (c) of Figure 2; (b) show how the stored sweep defines its gates
import sys, json, inspect, importlib, pathlib
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt

ROOT = pathlib.Path('.')
RES, FIG = ROOT/'results', ROOT/'figures'
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()

print('=' * 74)
print('(a)  what lnS_json actually holds')
print('=' * 74)
cells = pd.read_csv(RES/'dichotomy'/'cells.csv')
raw = cells.lnS_json.iloc[0]
val = json.loads(raw)
print(f'  type {type(val).__name__}, length {len(val)}')
print(f'  first element: {val[0] if isinstance(val, list) else list(val.items())[0]}')
print(f'  raw[:160]: {raw[:160]}')
print('\n  the four sweep horizons are 500, 1000, 2000, 4000, so a list of four')
print('  numbers is ln S at each of those, in order.')

print('\n' + '=' * 74)
print('(b)  the gate definitions in section6_4_gate_sweep.py')
print('=' * 74)
try:
    import section6_4_gate_sweep as GS
    src = inspect.getsource(GS)
    print(f'  module at {GS.__file__}   ({len(src.splitlines())} lines)')
    print('\n  top-level functions:')
    for nm, ob in sorted(vars(GS).items()):
        if inspect.isfunction(ob):
            try: sig = str(inspect.signature(ob))
            except Exception: sig = '(?)'
            doc = (ob.__doc__ or '').strip().splitlines()
            print(f'    {nm}{sig}')
            if doc: print(f'        {doc[0][:84]}')
    print('\n  --- every line mentioning a gate shape ---')
    for i, ln in enumerate(src.splitlines(), 1):
        low = ln.lower()
        if any(w in low for w in ('pls', 'expo', 'safe', 'gate', 'beta', 'sigma',
                                  'level', 'ratio', 'budget')):
            print(f'    {i:4d}  {ln.rstrip()[:104]}')
except Exception as e:
    print(f'  could not import: {type(e).__name__}: {e}')
    f = next(iter(sorted(ROOT.rglob('section6_4_gate_sweep.py'))), None)
    if f:
        print(f'\n  printing {f} instead:\n')
        print(f.read_text()[:7000])

print('\n' + '=' * 74)
print('(c)  rebuilding Figure 2 with panel (c) fixed')
print('=' * 74)
mpl.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.7,
                     'figure.dpi':140,'savefig.bbox':'tight','pdf.fonttype':42,
                     'axes.grid':True,'grid.alpha':0.25,'grid.linewidth':0.5})
INK='#1a1a1a'
STYLE=[dict(marker='o',ls='-',mfc='white',color=INK),
       dict(marker='s',ls='--',mfc=INK,color=INK),
       dict(marker='^',ls=':',mfc='white',color='#555555'),
       dict(marker='D',ls='-.',mfc='#555555',color='#555555')]
TS = [500, 1000, 2000, 4000]
tab = pd.read_csv(RES/'dichotomy'/'table.csv')
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
kk = np.array([1,2,3])
for i,(fam,reg) in enumerate([('chain','irreversible'),('grid','irreversible'),
                              ('chain','recoverable'),('grid','recoverable')]):
    s = tab[(tab.family==fam)&(tab.regime==reg)].sort_values('k')
    ax[0].errorbar(s.k, s.slope, yerr=[s.slope-s.slope_lo, s.slope_hi-s.slope],
                   capsize=2.5, lw=1.0, ms=4.5, label=f'{fam}, {reg}', **STYLE[i])
    ax[1].plot(s.k, s.eta_coef, lw=1.0, ms=4.5, **STYLE[i])
for a, lab in ((ax[0],'predicted 1'), (ax[1], None)):
    a.plot(kk, 1/kk, color=INK, lw=0.8, alpha=.45)
ax[0].plot(kk, np.ones(3), color=INK, lw=0.8, alpha=.45)
ax[0].annotate('predicted 1',(3,1),xytext=(3.06,1),fontsize=7.5,va='center')
ax[0].annotate('predicted $1/k$',(3,1/3),xytext=(3.06,1/3),fontsize=7.5,va='center')
ax[1].annotate('predicted $1/k$',(3,1/3),xytext=(3.06,1/3),fontsize=7.5,va='center')
ax[0].set(xlabel='lookahead depth $k$', ylabel=r'slope of $\ln S$ in $\ln T$',
          xticks=[1,2,3], xlim=(0.8,3.9), title='(a) horizon slope')
ax[0].legend(fontsize=6.8, frameon=False, loc='center left')
ax[1].set(xlabel='lookahead depth $k$', ylabel=r'coefficient of $\ln(1/\eta)$',
          xticks=[1,2,3], xlim=(0.8,3.9), title=r'(b) $\eta$ coefficient')

ch = cells[(cells.fam.astype(str).str.contains('chain')) & (cells.k==3)]
drawn = 0
for j,(reg,st) in enumerate([('irreversible',STYLE[0]),('recoverable',STYLE[1])]):
    sub = ch[ch.regime==reg]
    if sub.empty: continue
    row = sub.iloc[len(sub)//2]
    v = json.loads(row.lnS_json)
    y = list(v.values()) if isinstance(v, dict) else list(v)
    x = TS[:len(y)]
    ax[2].plot(np.log(x), y, lw=1.1, ms=4.5, label=reg, **st); drawn += 1
if drawn: ax[2].legend(fontsize=7.5, frameon=False)
ax[2].set(xlabel=r'$\ln T$', ylabel=r'$\ln S^{\star}$',
          title='(c) raw curves, $k=3$, chain')
fig.tight_layout(); fig.savefig(FIG/'f_dichotomy.pdf'); plt.close(fig)
print(f'  panel (c) drew {drawn} series; saved {FIG/"f_dichotomy.pdf"}')

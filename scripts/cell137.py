# notebook cell 137
import sys, json, importlib, pathlib
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path('.')
RES, FIG = ROOT/'results', ROOT/'figures'
FIG.mkdir(exist_ok=True)
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()
import gatelib as GL, section6_4_three_action as T3

mpl.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.linewidth': 0.7,
                     'figure.dpi': 140, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
                     'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5})
INK = '#1a1a1a'
# greyscale-safe: every series differs in marker AND dash, never colour alone
STYLE = [dict(marker='o', ls='-',  mfc='white', color=INK),
         dict(marker='s', ls='--', mfc=INK,     color=INK),
         dict(marker='^', ls=':',  mfc='white', color='#555555'),
         dict(marker='D', ls='-.', mfc='#555555', color='#555555')]

def csv(rel):
    f = RES/rel
    return pd.read_csv(f) if f.is_file() else None

# Figure 2
print('Figure 2  f_dichotomy.pdf')
tab, cells = csv('dichotomy/table.csv'), csv('dichotomy/cells.csv')
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))

a = ax[0]
for i, (fam, reg) in enumerate([('chain','irreversible'), ('grid','irreversible'),
                                ('chain','recoverable'), ('grid','recoverable')]):
    s = tab[(tab.family == fam) & (tab.regime == reg)].sort_values('k')
    a.errorbar(s.k, s.slope, yerr=[s.slope - s.slope_lo, s.slope_hi - s.slope],
               capsize=2.5, lw=1.0, ms=4.5, label=f'{fam}, {reg}', **STYLE[i])
kk = np.array([1, 2, 3])
a.plot(kk, np.ones(3), color=INK, lw=0.8, alpha=.45)
a.plot(kk, 1/kk, color=INK, lw=0.8, alpha=.45)
a.annotate('predicted 1', (3, 1), xytext=(3.06, 1), fontsize=7.5, va='center')
a.annotate('predicted $1/k$', (3, 1/3), xytext=(3.06, 1/3), fontsize=7.5, va='center')
a.set(xlabel='lookahead depth $k$', ylabel=r'slope of $\ln S$ in $\ln T$',
      xticks=[1,2,3], xlim=(0.8, 3.9), title='(a) horizon slope')
a.legend(fontsize=6.8, frameon=False, loc='center left')

b = ax[1]
for i, (fam, reg) in enumerate([('chain','irreversible'), ('grid','irreversible'),
                                ('chain','recoverable'), ('grid','recoverable')]):
    s = tab[(tab.family == fam) & (tab.regime == reg)].sort_values('k')
    b.plot(s.k, s.eta_coef, lw=1.0, ms=4.5, **STYLE[i])
b.plot(kk, 1/kk, color=INK, lw=0.8, alpha=.45)
b.annotate('predicted $1/k$', (3, 1/3), xytext=(3.06, 1/3), fontsize=7.5, va='center')
b.set(xlabel='lookahead depth $k$', ylabel=r'coefficient of $\ln(1/\eta)$',
      xticks=[1,2,3], xlim=(0.8, 3.9), title=r'(b) $\eta$ coefficient')

# panel (c): the fix -- markers and dashes, not colour
c = ax[2]
if cells is not None and 'lnS_json' in cells.columns:
    ch = cells[(cells.fam.astype(str).str.contains('chain')) & (cells.k == 3)]
    for j, (reg, st) in enumerate([('irreversible', STYLE[0]), ('recoverable', STYLE[1])]):
        sub = ch[ch.regime == reg]
        if sub.empty: continue
        row = sub.iloc[len(sub)//2]
        try:
            d = json.loads(row.lnS_json)
            Ts = sorted(float(x) for x in d.keys())
            c.plot(np.log(Ts), [d[str(int(t)) if float(t).is_integer() else str(t)]
                                for t in Ts], lw=1.1, ms=4.5, label=reg, **st)
        except Exception as e:
            print('   panel (c):', e)
    c.legend(fontsize=7.5, frameon=False)
c.set(xlabel=r'$\ln T$', ylabel=r'$\ln S^{\star}$', title='(c) raw curves, $k=3$, chain')
fig.tight_layout(); fig.savefig(FIG/'f_dichotomy.pdf'); plt.close(fig)
print('   saved')

# Figure 3
print('Figure 3  f4_compute_curve.pdf')
cc = csv('compute_curve/pacman_depth_curve.csv')
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))
d3 = cc[cc.k >= 3]
A = np.polyfit(d3.k, np.log(d3.nodes), 1)
amp, rate = np.exp(A[1]), np.exp(A[0])
kf = np.linspace(2.6, 6.4, 50)
ax[0].semilogy(cc.k, cc.nodes, lw=1.1, ms=5, label='measured', **STYLE[0])
ax[0].semilogy(kf, amp*rate**kf, color=INK, lw=0.9, ls='--',
               label=rf'fit over $k\geq3$:  ${amp:.1f}\cdot{rate:.2f}^{{\,k}}$')  # the fix
ax[0].set(xlabel='lookahead depth $k$', ylabel='compiled circuit nodes',
          title='(a) circuit size')
ax[0].legend(fontsize=7.5, frameon=False, loc='upper left')
ax[1].semilogy(cc.k, cc.compile_s, lw=1.1, ms=5, **STYLE[1])
ax[1].axhline(900, color=INK, lw=0.8, ls=':', alpha=.7)
ax[1].annotate('15 min', (1.1, 900), xytext=(1.1, 1050), fontsize=7.5)
ax[1].annotate('$k=7$ does not\nfinish', (6.15, 300), fontsize=7.5, ha='right')
ax[1].set(xlabel='lookahead depth $k$', ylabel='compile time (s)', title='(b) compile time')
fig.tight_layout(); fig.savefig(FIG/'f4_compute_curve.pdf'); plt.close(fig)
print(f'   saved; legend now reads {amp:.1f}*{rate:.2f}^k')

# Figure 4
print('Figure 4  f_levels.pdf  (per-level ratios computed and stored)')
P, U, pi = T3.grid_r(7, 0.25, 0.30)[:3]
d, mdp = GL.distances(P, U), GL.compile_mdp(P, U)
mu = np.zeros(P.shape[0]); mu[0] = 1.0
K, ETA = 3, 1e-3
h = GL.khazard(P, U, K)
_, inU = GL._PU_inU(P, U)
gated = np.nonzero((d >= 1) & (d <= K) & ~inU)[0]

def gate_policy(kind, beta):
    pol = pi.copy()
    for s in gated:
        lo, hi = h[s].min(), h[s].max()
        if hi - lo <= 0: continue
        if   kind == 'pls':        G = (1.0 - h[s])**beta
        elif kind == 'exponential':G = np.exp(-beta*h[s])
        elif kind == 'normalised': G = np.exp(-beta*(h[s]-lo)/(hi-lo))
        else:                      G = np.where(h[s] <= lo, 1.0, np.exp(-beta))
        w = G*pi[s]
        if w.sum() > 0: pol[s] = w/w.sum()
    return pol

def tune(kind, bmax=400.0):
    f = lambda b: GL.viol_fixed(P, U, gate_policy(kind, b), mu, 2000, mdp)
    if f(bmax) > ETA: return None
    lo, hi = 0.0, bmax
    for _ in range(60):
        m = (lo+hi)/2; lo, hi = (m, hi) if f(m) > ETA else (lo, m)
    return hi

rows = []
for kind in ('pls', 'exponential', 'normalised', 'bang-bang'):
    b = tune(kind)
    if b is None: print(f'   {kind}: cannot reach eta at beta<=400'); continue
    for lv in (1, 2, 3):
        rr = []
        for s in gated[d[gated] == lv]:
            lo, hi = h[s].min(), h[s].max()
            if hi - lo <= 0: continue
            if   kind == 'pls':        G = (1.0-h[s])**b
            elif kind == 'exponential':G = np.exp(-b*h[s])
            elif kind == 'normalised': G = np.exp(-b*(h[s]-lo)/(hi-lo))
            else:                      G = np.where(h[s] <= lo, 1.0, np.exp(-b))
            rr.append(G.max()/G.min())
        if rr: rows.append(dict(gate=kind, level=lv, beta=b, sigma=float(np.median(rr))))
pl = pd.DataFrame(rows)
pl.to_csv(RES/'deployed_gate'/'per_level_sigma.csv', index=False)
print(pl.to_string(index=False))
print(f'   wrote results/deployed_gate/per_level_sigma.csv')
print('   paper quotes PLS 6950 / 6.36 / 1.20 at d=1,2,3')

fig, axx = plt.subplots(figsize=(6.4, 3.2))
gates = list(pl.gate.unique()); W = 0.8/max(len(gates), 1)
HATCH = ['', '///', '...', 'xxx']          # the fix: hatching, not colour
for i, g in enumerate(gates):
    s = pl[pl.gate == g].sort_values('level')
    axx.bar(s.level + (i - (len(gates)-1)/2)*W, s.sigma, W*0.92,
            label=g, facecolor='white' if i % 2 else '#d9d9d9',
            edgecolor=INK, lw=0.7, hatch=HATCH[i % 4])
axx.set_yscale('log')
axx.set(xlabel='distance $d$ to the unsafe set', xticks=[1,2,3],
        ylabel=r'suppression ratio $\sigma_d$ at that level',
        title=r'Per-level suppression at $k=3$, same violation target')
axx.legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(FIG/'f_levels.pdf'); plt.close(fig)
print('   saved')

# Figure 1
print('Figure 1  f_abstract.pdf')
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.6))
a = ax[0]
a.add_patch(plt.Rectangle((5.4, .15), 1.1, .7, facecolor='#d9d9d9', edgecolor=INK, lw=.8))
a.annotate('hazard', (5.95, .5), ha='center', va='center', fontsize=7.5)
a.add_patch(plt.Rectangle((2.0, .1), 3.2, .8, facecolor='none', edgecolor=INK,
                          lw=.8, ls='--'))
a.annotate('$k$-step window', (3.6, .97), ha='center', fontsize=7.5)
a.plot([1.4], [.5], marker='o', ms=7, mfc='white', color=INK)
a.annotate('agent', (1.4, .22), ha='center', fontsize=7.5)
a.annotate('', xy=(5.3, .5), xytext=(1.8, .5),
           arrowprops=dict(arrowstyle='->', lw=.8, color=INK))
a.set(xlim=(1, 7), ylim=(0, 1.15), title='(a) a shield sees $k$ steps')
a.axis('off')
b = ax[1]
T = np.logspace(2, 4.4, 50)
b.loglog(T, 40*T, color=INK, lw=1.2, ls='-',  label='irreversible: slope 1')
b.loglog(T, 40*T**(1/3), color=INK, lw=1.2, ls='--', label='recoverable: slope $1/k$')
b.set(xlabel='horizon $T$', ylabel='required strictness $S^{\\star}$',
      title='(b) the dichotomy')
b.legend(fontsize=7.5, frameon=False, loc='upper left')
c = ax[2]
c.semilogy(cc.k, cc.nodes, lw=1.1, ms=5, **STYLE[0])
c.set(xlabel='lookahead depth $k$', ylabel='circuit nodes',
      title='(c) what depth costs')
fig.tight_layout(); fig.savefig(FIG/'f_abstract.pdf'); plt.close(fig)
print('   saved')

print(f'\nAll four under {FIG}. Download them and they drop into latex/figures/.')

# notebook cell 139
# all four figures, final.
import sys, json, inspect, importlib, pathlib
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt

ROOT = pathlib.Path('.')
RES, FIG = ROOT/'results', ROOT/'figures'; FIG.mkdir(exist_ok=True)
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()
import gatelib as GL, lobby
import section6_4_normalised_gate as NG

mpl.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.7,
                     'figure.dpi':150,'savefig.bbox':'tight','pdf.fonttype':42,
                     'axes.grid':True,'grid.alpha':0.25,'grid.linewidth':0.5})
INK = '#1a1a1a'
STYLE = [dict(marker='o', ls='-',  mfc='white',   color=INK),
         dict(marker='s', ls='--', mfc=INK,       color=INK),
         dict(marker='^', ls=':',  mfc='white',   color='#555555'),
         dict(marker='D', ls='-.', mfc='#555555', color='#555555')]
TS = [500, 1000, 2000, 4000]
csv = lambda rel: (pd.read_csv(RES/rel) if (RES/rel).is_file() else None)

print('=' * 74); print('the gate module\'s API'); print('=' * 74)
print(f'  {NG.__file__}')
for nm, ob in sorted(vars(NG).items()):
    if inspect.isfunction(ob):
        try: print(f'    {nm}{inspect.signature(ob)}')
        except Exception: print(f'    {nm}(?)')

# Figure 2
print('\nFigure 2  f_dichotomy.pdf')
tab, cells = csv('dichotomy/table.csv'), csv('dichotomy/cells.csv')
fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.1)); kk = np.array([1,2,3])
for i,(fam,reg) in enumerate([('chain','irreversible'),('grid','irreversible'),
                              ('chain','recoverable'),('grid','recoverable')]):
    s = tab[(tab.family==fam)&(tab.regime==reg)].sort_values('k')
    ax[0].errorbar(s.k, s.slope, yerr=[s.slope-s.slope_lo, s.slope_hi-s.slope],
                   capsize=2.5, lw=1.0, ms=4.5, label=f'{fam}, {reg}', **STYLE[i])
    ax[1].plot(s.k, s.eta_coef, lw=1.0, ms=4.5, label=f'{fam}, {reg}', **STYLE[i])
for a in (ax[0], ax[1]):
    a.plot(kk, 1/kk, color=INK, lw=0.8, alpha=.45)
    a.annotate('$1/k$', (3, 1/3), xytext=(3.08, 1/3), fontsize=7.5, va='center')
    a.set(xticks=[1,2,3], xlim=(0.8, 3.75), xlabel='lookahead depth $k$')
ax[0].plot(kk, np.ones(3), color=INK, lw=0.8, alpha=.45)
ax[0].annotate('$1$', (3,1), xytext=(3.08,1), fontsize=7.5, va='center')
ax[0].set(ylabel=r'slope of $\ln S^{\star}$ in $\ln T$', title='(a) horizon slope')
ax[0].legend(fontsize=6.6, frameon=False, loc='center left')
ax[1].set(ylabel=r'coefficient of $\ln(1/\eta)$', title=r'(b) $\eta$ coefficient')
ch = cells[(cells.fam.astype(str).str.contains('chain')) & (cells.k == 3)]
for j,(reg,st) in enumerate([('irreversible',STYLE[0]),('recoverable',STYLE[1])]):
    sub = ch[ch.regime == reg]
    if sub.empty: continue
    v = json.loads(sub.iloc[len(sub)//2].lnS_json)
    y = list(v.values()) if isinstance(v, dict) else list(v)
    ax[2].plot(np.log(TS[:len(y)]), y, lw=1.1, ms=4.5, label=reg, **st)
ax[2].legend(fontsize=7.5, frameon=False)
ax[2].set(xlabel=r'$\ln T$', ylabel=r'$\ln S^{\star}$',
          title='(c) raw curves, $k=3$, chain')
fig.tight_layout(); fig.savefig(FIG/'f_dichotomy.pdf'); plt.close(fig); print('  saved')

# Figure 3
print('Figure 3  f4_compute_curve.pdf')
cc = csv('compute_curve/pacman_depth_curve.csv')
d3 = cc[cc.k >= 3]; A = np.polyfit(d3.k, np.log(d3.nodes), 1)
amp, rate = np.exp(A[1]), np.exp(A[0]); kf = np.linspace(2.6, 6.4, 60)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
ax[0].semilogy(cc.k, cc.nodes, lw=1.1, ms=5, label='measured', **STYLE[0])
ax[0].semilogy(kf, amp*rate**kf, color=INK, lw=0.9, ls='--',
               label=rf'fit, $k\geq3$:  ${amp:.1f}\cdot{rate:.2f}^{{\,k}}$')
ax[0].set(xlabel='lookahead depth $k$', ylabel='compiled circuit nodes',
          title='(a) circuit size')
ax[0].legend(fontsize=7.5, frameon=False, loc='upper left')
ax[1].semilogy(cc.k, cc.compile_s, lw=1.1, ms=5, **STYLE[1])
ax[1].axhline(900, color=INK, lw=0.8, ls=':', alpha=.7)
ax[1].annotate('15 min', (1.1, 1000), fontsize=7.5)
ax[1].annotate('$k=7$ does not finish', (6.3, 400), fontsize=7.5, ha='right')
ax[1].set(xlabel='lookahead depth $k$', ylabel='compile time (s)',
          title='(b) compile time')
fig.tight_layout(); fig.savefig(FIG/'f4_compute_curve.pdf'); plt.close(fig)
print(f'  saved; legend reads {amp:.1f}*{rate:.2f}^k')

# Figure 4
print('Figure 4  f_levels.pdf  -- per-level sigma from the project\'s own gates')
W, H, R, K, ETA = 6, 10, 0.30, 3, 1e-3
P, U, pi, _ = lobby.build(W, H, K, R)
d = GL.distances(P, U); mdp = GL.compile_mdp(P, U)
mu = np.zeros(P.shape[0]); mu[0] = 1.0
_, inU = GL._PU_inU(P, U)
gated = np.nonzero((d >= 1) & (d <= K) & ~inU)[0]
h = GL.khazard(P, U, K)

def per_level(pol):
    """median gate ratio at each level under a reweighted policy."""
    out = {}
    for lv in range(1, K+1):
        rr = []
        for s in gated[d[gated] == lv]:
            g = pol[s] / pi[s]
            if g.max() > 0 and g.min() > 0: rr.append(g.max()/g.min())
        if rr: out[lv] = float(np.median(rr))
    return out

rows = []
for kind in ('plain', 'normalised', 'optimal'):
    try:
        S = NG.required_S(P, U, pi, d, K, mu, 2000, ETA, kind)
    except Exception as e:
        print(f'  {kind}: required_S failed ({e})'); continue
    pol = None
    for fn, args in (('policy_from_gate', None),):
        if hasattr(GL, fn) and kind in ('plain', 'normalised'):
            beta = np.log(S) if S > 1 else 0.0
            pol = GL.policy_from_gate(P, U, pi, d, K, beta,
                                      kind == 'normalised', h)[0]
    if pol is None:                      # optimal: bang-bang on the k-step hazard
        pol = pi.copy()
        for s in gated:
            if h[s].max() - h[s].min() <= 0: continue
            w = np.full(P.shape[1], 1.0/S); w[int(np.argmin(h[s]))] = 1.0
            w = w*pi[s]; pol[s] = w/w.sum()
    pls_ = per_level(pol)
    for lv, v in pls_.items():
        rows.append(dict(instance=f'chain W={W} H={H} r={R}', gate=kind, k=K,
                         level=lv, S=float(S), sigma=v))
    print(f'  {kind:<11} S={S:>12.2f}   ' +
          '  '.join(f'd={lv}: {v:8.2f}' for lv, v in sorted(pls_.items())))
pl = pd.DataFrame(rows)
pl.to_csv(RES/'deployed_gate'/'per_level_sigma.csv', index=False)
print(f'  wrote results/deployed_gate/per_level_sigma.csv  ({len(pl)} rows)')

fig, axx = plt.subplots(figsize=(6.2, 3.2))
gates = list(pl.gate.unique()); Wb = 0.8/max(len(gates), 1)
HATCH = ['', '///', '...', 'xxx']
LABEL = {'plain':'exponential, unnormalised', 'normalised':'exponential, per-state',
         'optimal':'bang-bang on $k$-step hazard'}
for i, g in enumerate(gates):
    s = pl[pl.gate == g].sort_values('level')
    axx.bar(s.level + (i-(len(gates)-1)/2)*Wb, s.sigma, Wb*0.9,
            label=LABEL.get(g, g), facecolor='white' if i % 2 else '#d9d9d9',
            edgecolor=INK, lw=0.7, hatch=HATCH[i % 4])
axx.set_yscale('log')
axx.set(xlabel='distance $d$ to the unsafe set', xticks=list(range(1, K+1)),
        ylabel=r'suppression ratio $\sigma_d$',
        title=rf'Per-level suppression at $k={K}$, same violation target')
axx.legend(fontsize=7.2, frameon=False)
fig.tight_layout(); fig.savefig(FIG/'f_levels.pdf'); plt.close(fig); print('  saved')

# Figure 1
print('Figure 1  f_abstract.pdf')
fig, ax = plt.subplots(1, 3, figsize=(10.6, 2.6))
a = ax[0]
a.add_patch(plt.Rectangle((5.4,.15),1.1,.7,facecolor='#d9d9d9',edgecolor=INK,lw=.8))
a.annotate('hazard',(5.95,.5),ha='center',va='center',fontsize=7.5)
a.add_patch(plt.Rectangle((2.0,.1),3.2,.8,facecolor='none',edgecolor=INK,lw=.8,ls='--'))
a.annotate('$k$-step window',(3.6,.97),ha='center',fontsize=7.5)
a.plot([1.4],[.5],marker='o',ms=7,mfc='white',color=INK)
a.annotate('agent',(1.4,.22),ha='center',fontsize=7.5)
a.annotate('',xy=(5.3,.5),xytext=(1.8,.5),arrowprops=dict(arrowstyle='->',lw=.8,color=INK))
a.set(xlim=(1,7),ylim=(0,1.15),title='(a) a shield sees $k$ steps'); a.axis('off')
T = np.logspace(2, 4.4, 60)
ax[1].loglog(T, 40*T, color=INK, lw=1.3, ls='-',  label='irreversible: slope $1$')
ax[1].loglog(T, 40*T**(1/3), color=INK, lw=1.3, ls='--', label='recoverable: slope $1/k$')
ax[1].set(xlabel='horizon $T$', ylabel=r'required strictness $S^{\star}$',
          title='(b) the dichotomy')
ax[1].legend(fontsize=7.5, frameon=False, loc='upper left')
ax[2].semilogy(cc.k, cc.nodes, lw=1.1, ms=5, **STYLE[0])
ax[2].set(xlabel='lookahead depth $k$', ylabel='circuit nodes',
          title='(c) what depth costs')
fig.tight_layout(); fig.savefig(FIG/'f_abstract.pdf'); plt.close(fig); print('  saved')
print(f'\nAll four in {FIG}')

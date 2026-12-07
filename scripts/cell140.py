# notebook cell 140
# the four figures again, with shared legends, constrained layout and no annotation on a line
import sys, json, importlib, pathlib
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = pathlib.Path('.')
RES, FIG = ROOT/'results', ROOT/'figures'; FIG.mkdir(exist_ok=True)
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()
import gatelib as GL, lobby, section6_4_normalised_gate as NG

mpl.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.7,
                     'figure.dpi':150,'savefig.bbox':'tight','pdf.fonttype':42,
                     'axes.grid':True,'grid.alpha':0.22,'grid.linewidth':0.5,
                     'axes.titlesize':9,'axes.titlepad':6,
                     'xtick.labelsize':8,'ytick.labelsize':8,
                     'legend.handlelength':2.4,'legend.columnspacing':1.4})
INK='#1a1a1a'; GREY='#595959'
STYLE=[dict(marker='o',ls='-', mfc='white',color=INK,  ms=4.2,lw=1.0),
       dict(marker='s',ls='--',mfc=INK,    color=INK,  ms=4.0,lw=1.0),
       dict(marker='^',ls=':', mfc='white',color=GREY, ms=4.6,lw=1.0),
       dict(marker='D',ls='-.',mfc=GREY,   color=GREY, ms=3.8,lw=1.0)]
TS=[500,1000,2000,4000]
csv=lambda r:(pd.read_csv(RES/r) if (RES/r).is_file() else None)

# Figure 2
print('Figure 2  f_dichotomy.pdf')
tab, cells = csv('dichotomy/table.csv'), csv('dichotomy/cells.csv')
fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.35), constrained_layout=True)
kk = np.array([1,2,3]); SER = [('chain','irreversible'),('grid','irreversible'),
                               ('chain','recoverable'),('grid','recoverable')]
for i,(fam,reg) in enumerate(SER):
    s = tab[(tab.family==fam)&(tab.regime==reg)].sort_values('k')
    ax[0].errorbar(s.k, s.slope, yerr=[s.slope-s.slope_lo, s.slope_hi-s.slope],
                   capsize=2.5, **STYLE[i])
    ax[1].plot(s.k, s.eta_coef, **STYLE[i])
# reference lines carry no inline text -- they go in the shared legend
for a in (ax[0], ax[1]):
    a.plot(kk, 1/kk, color=GREY, lw=0.9, alpha=.55, zorder=0)
    a.set(xticks=[1,2,3], xlim=(0.78, 3.22), xlabel='lookahead depth $k$')
ax[0].plot(kk, np.ones(3), color=GREY, lw=0.9, alpha=.55, zorder=0)
ax[0].set(ylabel=r'slope of $\ln S^{\star}$ in $\ln T$', ylim=(0.25, 1.22),
          title='(a) horizon slope')
ax[1].set(ylabel=r'coefficient of $\ln(1/\eta)$', ylim=(0.25, 1.12),
          title=r'(b) coefficient of $\ln(1/\eta)$')
ch = cells[(cells.fam.astype(str).str.contains('chain')) & (cells.k==3)]
cser = []
for j,(reg,st) in enumerate([('irreversible',STYLE[0]),('recoverable',STYLE[1])]):
    sub = ch[ch.regime==reg]
    if sub.empty: continue
    v = json.loads(sub.iloc[len(sub)//2].lnS_json)
    y = list(v.values()) if isinstance(v,dict) else list(v)
    ax[2].plot(np.log(TS[:len(y)]), y, **st); cser.append(reg)
ax[2].set(xlabel=r'$\ln T$', ylabel=r'$\ln S^{\star}$',
          title='(c) raw curves, $k=3$, chain')
ax[2].legend([Line2D([],[],**STYLE[i]) for i in range(len(cser))], cser,
             fontsize=7.6, frameon=False, loc='upper left')
handles = [Line2D([],[],**STYLE[i]) for i in range(4)] + \
          [Line2D([],[],color=GREY,lw=0.9,alpha=.55)]
labels  = [f'{f}, {r}' for f,r in SER] + ['predicted $1$ and $1/k$']
fig.legend(handles, labels, loc='outside lower center', ncol=5,
           fontsize=7.8, frameon=False)
fig.savefig(FIG/'f_dichotomy.pdf'); plt.close(fig); print('  saved')

# Figure 3
print('Figure 3  f4_compute_curve.pdf')
cc = csv('compute_curve/pacman_depth_curve.csv')
d3 = cc[cc.k>=3]; A = np.polyfit(d3.k, np.log(d3.nodes), 1)
amp, rate = np.exp(A[1]), np.exp(A[0]); kf = np.linspace(2.7, 6.3, 60)
fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.25), constrained_layout=True)
ax[0].semilogy(cc.k, cc.nodes, label='measured', **STYLE[0])
ax[0].semilogy(kf, amp*rate**kf, color=GREY, lw=1.0, ls='--',
               label=rf'fit, $k\geq3$:  ${amp:.1f}\cdot{rate:.2f}^{{\,k}}$')
ax[0].set(xlabel='lookahead depth $k$', ylabel='compiled circuit nodes',
          xlim=(0.6, 6.5), title='(a) circuit size')
ax[0].legend(fontsize=7.6, frameon=False, loc='upper left')
ax[1].semilogy(cc.k, cc.compile_s, **STYLE[1])
ax[1].axhline(900, color=GREY, lw=0.9, ls=':')
ax[1].set(xlabel='lookahead depth $k$', ylabel='compile time (s)',
          xlim=(0.6, 7.4), ylim=(0.015, 4000), title='(b) compile time')
# the two labels sit in empty corners, not on the curve
ax[1].text(0.78, 1150, 'fifteen minutes', fontsize=7.6, color=GREY, va='bottom')
ax[1].plot([7], [900], marker='x', ms=6, color=INK, ls='none')
ax[1].text(6.88, 560, '$k=7$:\nno finish', fontsize=7.6, ha='right', va='top')
fig.savefig(FIG/'f4_compute_curve.pdf'); plt.close(fig)
print(f'  saved; legend reads {amp:.1f}*{rate:.2f}^k')

# Figure 4
print('Figure 4  f_levels.pdf')
W,H,R,K,ETA = 6,10,0.30,3,1e-3
P,U,pi,_ = lobby.build(W,H,K,R)
d = GL.distances(P,U); mdp = GL.compile_mdp(P,U)
mu = np.zeros(P.shape[0]); mu[0]=1.0
_,inU = GL._PU_inU(P,U)
gated = np.nonzero((d>=1)&(d<=K)&~inU)[0]
h = GL.khazard(P,U,K)
def per_level(pol):
    o={}
    for lv in range(1,K+1):
        rr=[]
        for s in gated[d[gated]==lv]:
            g = pol[s]/pi[s]
            if g.min()>0: rr.append(g.max()/g.min())
        if rr: o[lv]=float(np.median(rr))
    return o
rows=[]
for kind in ('plain','normalised','optimal'):
    try: S = NG.required_S(P,U,pi,d,K,mu,2000,ETA,kind)
    except Exception as e: print(f'  {kind}: {e}'); continue
    if kind in ('plain','normalised'):
        pol = GL.policy_from_gate(P,U,pi,d,K,np.log(S) if S>1 else 0.0,
                                  kind=='normalised', h)[0]
    else:
        pol = pi.copy()
        for s in gated:
            if h[s].max()-h[s].min()<=0: continue
            w=np.full(P.shape[1],1.0/S); w[int(np.argmin(h[s]))]=1.0
            w=w*pi[s]; pol[s]=w/w.sum()
    pls_=per_level(pol)
    for lv,v in pls_.items():
        rows.append(dict(instance=f'chain W={W} H={H} r={R}',gate=kind,k=K,
                         level=lv,S=float(S),sigma=v))
    print(f'  {kind:<11} S={S:>12.2f}   '+'  '.join(f'd={l}: {v:9.2f}'
          for l,v in sorted(pls_.items())))
pl = pd.DataFrame(rows); pl.to_csv(RES/'deployed_gate'/'per_level_sigma.csv',index=False)
print(f'  wrote results/deployed_gate/per_level_sigma.csv')

fig, axx = plt.subplots(figsize=(6.6,3.5), constrained_layout=True)
gates=list(pl.gate.unique()); Wb=0.78/max(len(gates),1)
HATCH=['','///','...']
FACE =['#e8e8e8','white','#c9c9c9']
LABEL={'plain':'exponential, unnormalised','normalised':'exponential, per-state',
       'optimal':'bang-bang on $k$-step hazard'}
for i,g in enumerate(gates):
    s=pl[pl.gate==g].sort_values('level')
    axx.bar(s.level+(i-(len(gates)-1)/2)*Wb, s.sigma, Wb*0.88,
            facecolor=FACE[i%3], edgecolor=INK, lw=0.7, hatch=HATCH[i%3])
axx.set_yscale('log')
top = pl.sigma.max()
axx.set(xlabel='distance $d$ to the unsafe set', xticks=list(range(1,K+1)),
        ylabel=r'suppression ratio $\sigma_d$ at that level',
        ylim=(0.7, top*40), title=rf'Per-level suppression at $k={K}$')
axx.legend([Patch(facecolor=FACE[i%3],edgecolor=INK,lw=0.7,hatch=HATCH[i%3])
            for i in range(len(gates))],
           [LABEL.get(g,g) for g in gates],
           fontsize=7.6, frameon=False, loc='upper right', ncol=1)
fig.savefig(FIG/'f_levels.pdf'); plt.close(fig); print('  saved')

# Figure 1
print('Figure 1  f_abstract.pdf')
fig, ax = plt.subplots(1, 3, figsize=(11.0, 2.9), constrained_layout=True)
a=ax[0]; a.set(xlim=(0.6,7.4), ylim=(-0.05,1.35)); a.axis('off')
a.add_patch(plt.Rectangle((5.5,.28),1.2,.62,facecolor='#d9d9d9',edgecolor=INK,lw=.8))
a.text(6.1,.59,'hazard',ha='center',va='center',fontsize=8)
a.add_patch(plt.Rectangle((2.1,.22),3.1,.74,facecolor='none',edgecolor=GREY,lw=.9,ls='--'))
a.text(3.65,1.05,'$k$-step window',ha='center',fontsize=8,color=GREY)
a.plot([1.5],[.59],marker='o',ms=8,mfc='white',color=INK)
a.text(1.5,.05,'agent',ha='center',fontsize=8)
a.annotate('',xy=(5.4,.59),xytext=(1.9,.59),
           arrowprops=dict(arrowstyle='->',lw=.9,color=INK))
a.set_title('(a) a shield sees $k$ steps')
T=np.logspace(2,4.4,60)
ax[1].loglog(T,40*T,color=INK,lw=1.4,ls='-',label='irreversible: slope $1$')
ax[1].loglog(T,40*T**(1/3),color=GREY,lw=1.4,ls='--',label='recoverable: slope $1/k$')
ax[1].set(xlabel='horizon $T$',ylabel=r'required strictness $S^{\star}$',
          title='(b) the dichotomy')
ax[1].legend(fontsize=7.6,frameon=False,loc='upper left')
ax[2].semilogy(cc.k,cc.nodes,**STYLE[0])
ax[2].set(xlabel='lookahead depth $k$',ylabel='circuit nodes',
          xlim=(0.6,6.5),title='(c) what depth costs')
fig.savefig(FIG/'f_abstract.pdf'); plt.close(fig); print('  saved')
print(f'\nAll four in {FIG}')

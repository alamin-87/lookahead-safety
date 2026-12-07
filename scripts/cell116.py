# notebook cell 116
import numpy as np, matplotlib.pyplot as plt, pathlib, json
FIG = pathlib.Path(BASE)/'figures'; FIG.mkdir(exist_ok=True)
OUT = pathlib.Path(BASE)/'paper_figures'; OUT.mkdir(exist_ok=True)

# Figure 3: where the suppression goes
lv = {'PLS gate':        [6.95e3, 6.36, 1.20],
      'exponential':     [4.17e3, 1.09e1, 1.28],
      'bang-bang':       [4.69e1, 4.69e1, 4.69e1]}
cols = {'PLS gate':'#d62728', 'exponential':'#ff7f0e', 'bang-bang':'#1f77b4'}
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))

a = ax[0]; x = np.arange(3); w = 0.26
for i,(nm,v) in enumerate(lv.items()):
    a.bar(x + (i-1)*w, v, w, color=cols[nm], label=nm)
a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([f'$d={d}$' for d in (1,2,3)])
a.set_ylabel(r'suppression ratio $\rho_d$'); a.set_xlabel('level, distance to the unsafe set')
a.set_title('(a) ratio applied at each level, $k=3$', fontsize=10)
a.legend(fontsize=8); a.grid(axis='y', alpha=.25, which='both')

a = ax[1]
nms = list(lv); prod = [np.prod(lv[n]) for n in nms]; S = [max(lv[n]) for n in nms]
geo = [p**(1/3) for p in prod]
xx = np.arange(len(nms))
a.bar(xx-0.19, prod, 0.36, color='0.75', label=r'product $\prod_d\rho_d$  (sets $\eta$)')
a.bar(xx+0.19, S,    0.36, color=[cols[n] for n in nms], label=r'maximum $S=\max_d\rho_d$  (the cost)')
for i,g in enumerate(geo):
    a.plot([xx[i]+0.01, xx[i]+0.37], [g,g], 'k--', lw=1.3,
           label=r'geometric mean $(\prod\rho_d)^{1/k}$' if i==0 else None)
a.set_yscale('log'); a.set_xticks(xx); a.set_xticklabels(nms, fontsize=9)
a.set_title('(b) same product, different maximum', fontsize=10)
a.legend(fontsize=7.5, loc='lower left'); a.grid(axis='y', alpha=.25, which='both')
for i,n in enumerate(nms):
    a.annotate(f'$\\times${S[i]/geo[i]:.0f}' if S[i]/geo[i] > 1.5 else 'equality',
               (xx[i]+0.19, S[i]), textcoords='offset points', xytext=(0,4),
               ha='center', fontsize=8)
fig.tight_layout()
for d in (FIG, OUT):
    fig.savefig(d/'f_levels.pdf', bbox_inches='tight'); fig.savefig(d/'f_levels.png', dpi=200, bbox_inches='tight')
plt.show()

# graphical abstract
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

a = ax[0]  # the setting
a.add_patch(plt.Rectangle((0,0), 3.2, 1, fc='#eaf2fb', ec='none'))
a.add_patch(plt.Rectangle((3.2,0), 1.6, 1, fc='#fde8e8', ec='none'))
a.add_patch(plt.Rectangle((4.8,0), .6, 1, fc='#d62728', ec='none'))
for xx,lab in [(1.6,'blind region\n$\\pi^{+}=\\pi$'), (4.0,'gated\n$k$ steps'), (5.1,'$U$')]:
    a.text(xx, .5, lab, ha='center', va='center', fontsize=9,
           color='white' if lab=='$U$' else 'black')
a.annotate('', xy=(3.6,1.25), xytext=(2.6,1.25), arrowprops=dict(arrowstyle='->', lw=1.4))
a.text(3.1, 1.4, 'suppress by $S$', ha='center', fontsize=9)
a.set_xlim(0,5.6); a.set_ylim(-.15,1.8); a.axis('off')
a.set_title(r'how large must $S$ be to hold $\eta$ over $T$ steps?', fontsize=10)

a = ax[1]  # the dichotomy
k = np.linspace(1, 3.2, 100)
a.plot(k, np.ones_like(k), '-', c='#d62728', lw=2, label='irreversible: slope $1$')
a.plot(k, 1/k, '-', c='#1f77b4', lw=2, label='recoverable: slope $1/k$')
a.scatter([1,2,3], [1.08,1.06,1.05], c='#d62728', s=30, zorder=3)
a.scatter([1,2,3], [1.04,0.527,0.362], c='#1f77b4', s=30, zorder=3)
a.set_xticks([1,2,3]); a.set_xlabel('lookahead depth $k$')
a.set_ylabel(r'$d\ln S\,/\,d\ln T$'); a.set_ylim(0,1.3)
a.legend(fontsize=8.5); a.grid(alpha=.25)
a.set_title('the dichotomy, and it is measured', fontsize=10)

a = ax[2]  # the gate gap
g = ['PLS', 'exp.', 'value-\naware', 'level-\nuniform']
v = [0.837, 0.777, 0.771, 0.345]
a.bar(range(4), v, color=['#d62728','#ff7f0e','#9467bd','#1f77b4'])
a.axhline(1/3, ls='--', c='k', lw=1.2); a.text(3.42, 0.35, r'$1/k$', fontsize=9)
a.set_xticks(range(4)); a.set_xticklabels(g, fontsize=8.5)
a.set_ylabel(r'slope at $k=3$'); a.set_ylim(0,1.0); a.grid(axis='y', alpha=.25)
a.set_title('smooth gates do not collect it', fontsize=10)
fig.tight_layout()
for d in (FIG, OUT):
    fig.savefig(d/'f_abstract.pdf', bbox_inches='tight'); fig.savefig(d/'f_abstract.png', dpi=200, bbox_inches='tight')
plt.show()
print('\nfour figures now in', OUT)
for f in sorted(OUT.glob('*.pdf')): print('  ', f.name)

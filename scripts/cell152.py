# notebook cell 152
# regenerate Figure 3 (f_levels.pdf) from Cell 21's own numbers
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pathlib
OUT = pathlib.Path('figures')
OUT.mkdir(parents=True, exist_ok=True)

# computed in Cell 21: 9x9 grid, r=0.25, p_adv=0.30, eta=1e-3 at T=2000
lv = {'PLS gate':    [2729.0, 5.229, 1.177],
      'exponential': [1739.5, 8.460, 1.247],
      'bang-bang':   [31.887, 31.887, 31.887]}
INK='#1a1a1a'; HATCH={'PLS gate':'///','exponential':'...','bang-bang':''}
FACE={'PLS gate':'#e8e8e8','exponential':'#c9c9c9','bang-bang':'white'}

fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
a=ax[0]; x=np.arange(3); w=0.26
for i,(nm,v) in enumerate(lv.items()):
    a.bar(x+(i-1)*w, v, w, facecolor=FACE[nm], edgecolor=INK,
          hatch=HATCH[nm], linewidth=0.9, label=nm)
a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([f'$d={d}$' for d in (1,2,3)])
a.set_ylabel(r'suppression ratio $\sigma_d$')
a.set_xlabel('level: distance to the unsafe set')
a.set_title(r'(a) ratio applied at each level, $k=3$', fontsize=9.5)
a.grid(axis='y', alpha=.25, which='both', lw=.5); a.set_axisbelow(True)

a=ax[1]; nms=list(lv)
prod=[float(np.prod(lv[n])) for n in nms]; S=[float(max(lv[n])) for n in nms]
geo=[pp**(1/3) for pp in prod]; xx=np.arange(len(nms))
a.bar(xx-0.19, prod, 0.36, facecolor='0.80', edgecolor=INK, lw=0.9,
      label=r'product $\prod_d\sigma_d$  (sets $\eta$)')
a.bar(xx+0.19, S, 0.36, facecolor='white', edgecolor=INK, lw=0.9, hatch='///',
      label=r'maximum $S=\max_d\sigma_d$  (the cost)')
for i,g in enumerate(geo):
    a.plot([xx[i]-0.37, xx[i]+0.37], [g,g], ls=(0,(4,2)), color=INK, lw=1.1,
           label='geometric mean' if i==0 else None)
a.set_yscale('log'); a.set_xticks(xx); a.set_xticklabels(nms, fontsize=9)
a.set_ylabel('strictness'); a.set_title('(b) product versus maximum', fontsize=9.5)
a.grid(axis='y', alpha=.25, which='both', lw=.5); a.set_axisbelow(True)

h0,l0=ax[0].get_legend_handles_labels(); h1,l1=ax[1].get_legend_handles_labels()
fig.legend(h0+h1, l0+l1, loc='outside lower center', ncol=3, frameon=False, fontsize=8.5)
fig.savefig(OUT/'f_levels.pdf', bbox_inches='tight')
print('wrote', OUT/'f_levels.pdf')
for nm,v in lv.items():
    print(f'  {nm:<12} S={max(v):<10.5g} prod={np.prod(v):<12.5g} '
          f'imbalance={max(v)/np.prod(v)**(1/3):.4g}')

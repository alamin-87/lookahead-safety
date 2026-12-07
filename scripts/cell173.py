# notebook cell 173
# the sharpening sweep on the instance Section 6.4 actually uses,
import ast, json, sys, glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from collections import deque
ROOT='.'
LS=f'{ROOT}/lookahead-safety'
for d in {os.path.dirname(p) for p in glob.glob(f'{LS}/**/*.py',recursive=True)}:
    if d not in sys.path: sys.path.insert(0,d)
import gatelib as E
cells=[''.join(c['source']) for c in
       json.load(open(f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'))['cells']
       if c['cell_type']=='code']
ns={'np':np,'pd':pd,'deque':deque,'E':E,'HOLD':0,'ADVANCE':1}
for i in (95,96,98,103,109,110,129):
    for nd in ast.parse('\n'.join(l for l in cells[i].split('\n')
            if not l.lstrip().startswith(('!','%','get_ipython')))).body:
        if isinstance(nd,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Import,ast.ImportFrom)):
            try: exec(compile(ast.fix_missing_locations(ast.Module(body=[nd],type_ignores=[])),
                              f'<nb{i}>','exec'), ns)
            except Exception: pass
NEED=('grid_r','logits_for','kstep_hazard')
missing=[f for f in NEED if f not in ns]
if missing:
    print('MISSING:', missing, '-- stop, the cell indices have shifted'); raise SystemExit
print('have:', [f for f in NEED if f in ns])

def dist(P,U):
    nS=P.shape[0]; d=np.full(nS,10**6,int)
    for u in U: d[int(u)]=0
    for _ in range(nS):
        ch=False
        for s in range(nS):
            for a in range(P.shape[1]):
                for t in np.nonzero(P[s,a])[0]:
                    if d[t]+1<d[s]: d[s]=d[t]+1; ch=True
        if not ch: break
    return d

K = 3
P,U,pi = ns['grid_r'](9,0.25,0.30)[:3]
Us={int(x) for x in (U if isinstance(U,(set,frozenset)) else np.ravel(U))}
d = dist(P,Us); nS=P.shape[0]

def profile(gate, beta, how):
    L,gated = ns['logits_for'](P,U,pi,K,gate,beta)
    g = np.exp(np.asarray(L))
    sig={}
    for lv in sorted({int(d[s]) for s in range(nS) if gated[s]}):
        rr=[g[s].max()/max(g[s].min(),1e-300)
            for s in range(nS) if gated[s] and d[s]==lv]
        sig[lv]=float(max(rr) if how=='max' else np.median(rr))
    vals=[sig[l] for l in sorted(sig)]
    pr=float(np.prod(vals)); S=float(max(vals))
    return sig, pr, S, S/pr**(1/len(vals))

# the tuned point, for continuity with the per-level numbers
pg = f'{LS}/results/deployed_gate/per_level_gates.csv'
tuned={}
if os.path.isfile(pg):
    t=pd.read_csv(pg)
    t=t[(t.instance=='2-action 9x9 r=.25 p=.30')&(t.mu=='corner')&(t.k==K)]
    for gt in ('pls','exp'):
        s=t[t.gate==gt]
        if len(s): tuned[gt]=float(s.beta.iloc[0])*np.e   # logits_for was called at beta=e
print('tuned effective beta:', {k_: round(v,3) for k_,v in tuned.items()})

BETAS=[5.0, 20.0, 100.0, 1000.0]
rows=[]
for how in ('max','median'):
    print('\n' + '='*74)
    print(f'sharpening, 2-action 9x9 r=.25 p=.30, k={K}, sigma_d = {how} over the level')
    print('='*74)
    print(f"{'gate':>5}{'beta':>11}{'product':>12}{'S':>12}{'imbalance':>12}   per level")
    for gate in ('pls','exp'):
        bs = sorted(BETAS + ([tuned[gate]] if gate in tuned else []))
        for beta in bs:
            sig,pr,S,imb = profile(gate,beta,how)
            tag = '  <-- the tuned point' if gate in tuned and abs(beta-tuned[gate])<1e-9 else ''
            print(f"{gate:>5}{beta:>11.4g}{pr:>12.4g}{S:>12.4g}{imb:>12.4g}   " +
                  ' '.join(f'd{l}:{sig[l]:.4g}' for l in sorted(sig)) + tag)
            rows.append(dict(statistic=how, gate=gate, beta=beta, product=pr, S=S,
                             imbalance=imb, tuned=bool(tag),
                             **{f'sigma_d{l}': sig[l] for l in sorted(sig)}))
sw=pd.DataFrame(rows)
dst=f'{LS}/results/deployed_gate/sharpening.csv'
sw.to_csv(dst,index=False); print(f'\nwrote {dst}  ({len(sw)} rows)')

# f_levels.pdf from the table
print('\n' + '='*74); print('f_levels.pdf from per_level_gates.csv'); print('='*74)
t=pd.read_csv(pg)
t=t[(t.instance=='2-action 9x9 r=.25 p=.30')&(t.mu=='corner')&(t.k==K)]
NAME={'pls':'PLS gate','exp':'exponential','bb':'bang-bang'}
lv={NAME[g]: [float(v) for _,v in sorted(zip(s.level, s.sigma))]
    for g,s in ((g, t[t.gate==g].sort_values('level')) for g in ('pls','exp','bb'))}
for k_,v in lv.items(): print(f'  {k_:<12} ' + ', '.join(f'{x:.4g}' for x in v))

INK='#1a1a1a'; HATCH={'PLS gate':'///','exponential':'...','bang-bang':''}
FACE={'PLS gate':'#e8e8e8','exponential':'#c9c9c9','bang-bang':'white'}
fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.6), constrained_layout=True)
a=ax[0]; x=np.arange(K); w=0.26
for i,(nm,v) in enumerate(lv.items()):
    a.bar(x+(i-1)*w, v, w, facecolor=FACE[nm], edgecolor=INK,
          hatch=HATCH[nm], linewidth=0.9, label=nm)
a.set_yscale('log'); a.set_xticks(x)
a.set_xticklabels([f'$d={dd}$' for dd in range(1,K+1)])
a.set_ylabel(r'suppression ratio $\sigma_d$')
a.set_xlabel('level: distance to the unsafe set')
a.set_title(r'(a) ratio applied at each level, $k=3$', fontsize=9.5)
a.grid(axis='y', alpha=.25, which='both', lw=.5); a.set_axisbelow(True)

a=ax[1]; nms=list(lv)
prod=[float(np.prod(lv[n])) for n in nms]; S=[float(max(lv[n])) for n in nms]
geo=[pp**(1/K) for pp in prod]; xx=np.arange(len(nms))
a.bar(xx-0.19, prod, 0.36, facecolor='0.80', edgecolor=INK, lw=0.9,
      label=r'product $\prod_d\sigma_d$  (sets $\eta$)')
a.bar(xx+0.19, S, 0.36, facecolor='white', edgecolor=INK, lw=0.9, hatch='///',
      label=r'maximum $S=\max_d\sigma_d$  (the cost)')
for i,gg in enumerate(geo):
    a.plot([xx[i]-0.37, xx[i]+0.37], [gg,gg], ls=(0,(4,2)), color=INK, lw=1.1,
           label='geometric mean' if i==0 else None)
a.set_yscale('log'); a.set_xticks(xx); a.set_xticklabels(nms, fontsize=9)
a.set_ylabel('strictness'); a.set_title('(b) product versus maximum', fontsize=9.5)
a.grid(axis='y', alpha=.25, which='both', lw=.5); a.set_axisbelow(True)
h0,l0=ax[0].get_legend_handles_labels(); h1,l1=ax[1].get_legend_handles_labels()
fig.legend(h0+h1, l0+l1, loc='outside lower center', ncol=3, frameon=False, fontsize=8.5)
OUT=f'{LS}/paper_figures/f_levels.pdf'
fig.savefig(OUT, bbox_inches='tight'); plt.close(fig)
print(f'\nwrote {OUT} from the table')
for nm,v in lv.items():
    print(f'  {nm:<12} S={max(v):<10.5g} prod={np.prod(v):<12.5g} '
          f'imbalance={max(v)/np.prod(v)**(1/K):.4g}')

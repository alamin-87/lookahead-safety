# notebook cell 172
# re-run Cell 21 and store what it computes
import ast, json, sys, glob, os, numpy as np, pandas as pd, importlib
from collections import deque
import matplotlib; matplotlib.use('Agg')
importlib.invalidate_caches()
ROOT='.'
for d in {os.path.dirname(p) for p in glob.glob(f'{ROOT}/lookahead-safety/**/*.py',recursive=True)}:
    if d not in sys.path: sys.path.insert(0,d)
import gatelib as E
NB = f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'
cells=[''.join(c['source']) for c in json.load(open(NB))['cells']
       if c['cell_type']=='code']

ns={'np':np,'pd':pd,'deque':deque,'E':E,'HOLD':0,'ADVANCE':1}
for i in (95,96,98,103,109,110,129):                 # defs only, in order
    for nd in ast.parse('\n'.join(l for l in cells[i].split('\n')
            if not l.lstrip().startswith(('!','%','get_ipython')))).body:
        if isinstance(nd,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Import,ast.ImportFrom)):
            try: exec(compile(ast.fix_missing_locations(ast.Module(body=[nd],type_ignores=[])),
                              f'<nb{i}>','exec'), ns)
            except Exception: pass
NEED=('grid_r','grid3_r','safe_gate','kstep_hazard','logits_for','viol_fixed',
      '_pol_from_logits')
have=[f for f in NEED if f in ns]
print('have:', have)
missing=[f for f in NEED if f not in ns]
if missing:
    print('MISSING:', missing)
    print('The notebook cell indices 95,96,98,103,109,110,129 no longer hold the '
          'definitions — cells were inserted or removed before index 129. Stop here '
          'and say so; do not let it compute with the wrong builders.')
    raise SystemExit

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

def per_level(P,U,pi,k,T,eta,gate,mu,bmax=400.0,iters=45):
    Us={int(x) for x in (U if isinstance(U,(set,frozenset)) else np.ravel(U))}
    d=dist(P,Us); nS=P.shape[0]
    L,gated = ns['logits_for'](P,U,pi,k,gate,np.e)   # returns (L, gated)
    L=np.asarray(L)
    pol=lambda b: ns['_pol_from_logits'](b*L,pi)
    if ns['viol_fixed'](P,U,pol(bmax),T,mu)>eta: return None,None,None
    lo,hi=0.0,bmax
    for _ in range(iters):
        m=(lo+hi)/2
        if ns['viol_fixed'](P,U,pol(m),T,mu)>eta: lo=m
        else: hi=m
    g=np.exp(hi*L)
    sig={}
    for lv in sorted({int(d[s]) for s in range(nS) if gated[s]}):
        sig[lv]=float(max(g[s].max()/max(g[s].min(),1e-300)
                          for s in range(nS) if gated[s] and d[s]==lv))
    return max(sig.values()), sig, hi

QUOTED = {'pls': [2729.0, 5.229, 1.177], 'exp': [1739.5, 8.460, 1.247],
          'bb':  [31.887, 31.887, 31.887]}
rows=[]
for label, fn, args in (('2-action 9x9 r=.25 p=.30','grid_r',(9,0.25,0.30)),
                        ('3-action 9x9 r=.25 p=.30','grid3_r',(9,0.25,0.30)),
                        ('3-action 9x9 r=.45 p=.40','grid3_r',(9,0.45,0.40))):
    P,U,pi = ns[fn](*args)[:3]
    nS=P.shape[0]
    for muname, mu in (('corner', np.eye(1,nS,0).ravel()),
                       ('uniform', np.ones(nS)/nS)):
        print(f'\n=== {label}   mu={muname}   T=2000 eta=1e-3 ===')
        for k in (2,3):
            print(f' k={k}')
            for gate in ('pls','exp','bb'):
                try: S,sig,b = per_level(P,U,pi,k,2000,1e-3,gate,mu)
                except Exception as e:
                    print(f'  {gate:>4}: {type(e).__name__}: {str(e)[:70]}'); continue
                if S is None: print(f'  {gate:>4}: unreachable'); continue
                vals=[sig[l] for l in sorted(sig)]
                pr=float(np.prod(vals)); imb=S/pr**(1/len(vals))
                q=QUOTED[gate]
                hit = (len(vals)==len(q) and
                       all(abs(a-c) <= max(1e-3, 2e-3*abs(c)) for a,c in zip(vals,q)))
                print(f'  {gate:>4}: S={S:<11.5g} ' +
                      ' '.join(f'd{l}:{sig[l]:.4g}' for l in sorted(sig)) +
                      f'   prod {pr:.5g}  imbalance {imb:.4g}'
                      + ('   <== MATCHES THE PAPER' if hit else ''))
                for l in sorted(sig):
                    rows.append(dict(instance=label, mu=muname, k=k, gate=gate,
                                     level=l, sigma=sig[l], S=S, beta=b,
                                     product=pr, imbalance=imb,
                                     matches_paper=bool(hit)))

B=pd.DataFrame(rows)
dst=f'{ROOT}/lookahead-safety/results/deployed_gate/per_level_gates.csv'
B.to_csv(dst, index=False)
print(f'\nwrote {dst}  ({len(B)} rows)')
m=B[B.matches_paper]
print('\nrows matching the paper:', 'none' if m.empty else
      ', '.join(sorted({f"{r.instance} mu={r.mu} k={r.k} {r.gate}" for r in m.itertuples()})))

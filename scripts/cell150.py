# notebook cell 150
# which grid builder makes the paper's (0.15, 0.60, 0.25) triple?
import ast, json, sys, glob, os, numpy as np, pandas as pd, importlib
from collections import deque
importlib.invalidate_caches()
ROOT='.'
for d in {os.path.dirname(p) for p in glob.glob(f'{ROOT}/lookahead-safety/**/*.py',recursive=True)}:
    if d not in sys.path: sys.path.insert(0,d)
import gatelib as E
cells=[''.join(c['source']) for c in
       json.load(open(f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'))['cells']
       if c['cell_type']=='code']

# capture every grid-ish builder SEPARATELY, cell by cell
import matplotlib; matplotlib.use('Agg')     # no stray figures
base={'np':np,'pd':pd,'deque':deque,'E':E,'HOLD':0,'ADVANCE':1}
def load(i, extra=None):
    ns=dict(base); ns.update(extra or {})
    try: tree=ast.parse('\n'.join(l for l in cells[i].split('\n')
                                  if not l.lstrip().startswith(('!','%','get_ipython'))))
    except SyntaxError: return ns
    for nd in tree.body:
        if isinstance(nd,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,
                          ast.Import,ast.ImportFrom)):
            try: exec(compile(ast.fix_missing_locations(ast.Module(body=[nd],type_ignores=[])),
                              f'<nb{i}>','exec'), ns)
            except Exception: pass
    return ns

def triple(P,U,pi,r,p):
    """base-policy (down, stay, up) mass at a gated state, as Section 6.1 reports it"""
    nS=P.shape[0]; d=np.full(nS,10**6,int)
    for u in U: d[int(u)]=0
    for _ in range(nS):
        ch=False
        for s in range(nS):
            for a in range(P.shape[1]):
                for t in np.nonzero(P[s,a])[0]:
                    if d[t]+1<d[s]: d[s]=d[t]+1; ch=True
        if not ch: break
    g=[s for s in range(nS) if 1<=d[s]<=3]
    if not g: return None
    s=g[0]; Pb=np.einsum('a,at->t', pi[s], P[s])
    dn=sum(Pb[t] for t in range(nS) if d[t]<d[s])
    st=sum(Pb[t] for t in range(nS) if d[t]==d[s])
    up=sum(Pb[t] for t in range(nS) if d[t]>d[s])
    return round(dn,4), round(st,4), round(up,4)

print('='*66); print('WHICH BUILDER GIVES THE PAPER\'S GRID TRIPLE (0.15, 0.60, 0.25)?')
print('='*66)
for i in range(len(cells)):
    if 'def grid_r' not in cells[i] and 'def grid' not in cells[i]: continue
    ns=load(i)
    for fn in [f for f in ns if f.startswith('grid') and callable(ns[f])]:
        for args in ((9,0.25,0.30),(9,0.25,0.30,2),(9,2,0.25,0.30)):
            try: out=ns[fn](*args)
            except Exception: continue
            if not (isinstance(out,tuple) and len(out)>=3): continue
            P,U,pi=out[0],out[1],out[2]
            U={int(x) for x in (U if isinstance(U,(set,frozenset)) else np.ravel(U))}
            tr=triple(P,U,pi,0.25,0.30)
            print(f'  cell {i:>3}  {fn}{args}: actions {P.shape[1]}  states {P.shape[0]}  triple {tr}'
                  + ('   <<< MATCHES THE PAPER' if tr and abs(tr[0]-0.15)<0.02
                     and abs(tr[1]-0.60)<0.02 else ''))
            break

print('\n'+'='*66); print('THREE-ACTION BUILDERS (nS,3,nS)'); print('='*66)
for i in range(len(cells)):
    if 'np.zeros((nS,3,nS))' in cells[i].replace(' ','') or \
       'np.zeros((nS, 3, nS))' in cells[i]:
        ns=load(i)
        fns=[f for f in ns if callable(ns[f]) and not f.startswith('_')
             and f not in base and getattr(ns[f],'__module__',None) is None]
        print(f'  cell {i}: {fns}')
        for f in fns:
            for args in ((9,0.25,0.30),(9,0.25,0.30,2),(7,0.25,0.30)):
                try:
                    o=ns[f](*args)
                    if isinstance(o,tuple) and len(o)>=3 and hasattr(o[0],'shape'):
                        print(f'      {f}{args} -> states {o[0].shape[0]} actions {o[0].shape[1]}')
                        break
                except Exception: pass

print('\n'+'='*66); print('logits_for SOURCE'); print('='*66)
ns110=load(110)
if 'logits_for' in ns110:
    for i,raw in enumerate(cells):
        for nd in ast.parse('\n'.join(l for l in raw.split('\n')
                 if not l.lstrip().startswith(('!','%','get_ipython')))).body \
                 if 'def logits_for' in raw else []:
            if isinstance(nd,ast.FunctionDef) and nd.name=='logits_for':
                print(f'[cell {i}]'); print(ast.unparse(nd)[:1800])

# notebook cell 155
# does the tree gate satisfy the SECOND half of clause (ii)?
import ast, json, sys, glob, os, numpy as np
from collections import deque
import matplotlib; matplotlib.use('Agg')
ROOT='.'
for d in {os.path.dirname(p) for p in glob.glob(f'{ROOT}/lookahead-safety/**/*.py',recursive=True)}:
    if d not in sys.path: sys.path.insert(0,d)
import gatelib as E
cells=[''.join(c['source']) for c in
       json.load(open(f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'))['cells']
       if c['cell_type']=='code']
ns={'np':np,'deque':deque,'E':E,'HOLD':0,'ADVANCE':1}
for i in (103,109,129):
    for nd in ast.parse('\n'.join(l for l in cells[i].split('\n')
            if not l.lstrip().startswith(('!','%','get_ipython')))).body:
        if isinstance(nd,(ast.FunctionDef,ast.Import,ast.ImportFrom)):
            try: exec(compile(ast.fix_missing_locations(ast.Module(body=[nd],type_ignores=[])),
                              f'<nb{i}>','exec'), ns)
            except Exception: pass
print('have:', [f for f in ('grid_r','grid3_r','kstep_hazard') if f in ns])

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

def exact_hazard(P,Uset,k):
    """probability of reaching U within k steps, MAXIMISED over continuations:
       zero iff the depth-k tree rooted at (s,a) contains no U node at all."""
    nS,nA,_=P.shape
    h=np.zeros(nS); h[sorted(Uset)]=1.0
    for _ in range(k-1):
        hn=np.array([max((P[s,a]@h) for a in range(nA)) for s in range(nS)])
        hn[sorted(Uset)]=1.0; h=hn
    G=P@h
    for u in Uset: G[u,:]=1.0
    return G                                   # (nS, nA)

print('\n' + '='*70)
print('gated states with TWO OR MORE zero-hazard actions  ->  clause (ii) fails')
print('='*70)
TOL=1e-15
rows=[]
for name, fn, args in (('7x7 2-action r=.25 p=.30','grid_r',(7,0.25,0.30)),
                       ('9x9 2-action r=.25 p=.30','grid_r',(9,0.25,0.30)),
                       ('7x7 3-action r=.25 p=.30','grid3_r',(7,0.25,0.30)),
                       ('9x9 3-action r=.25 p=.30','grid3_r',(9,0.25,0.30)),
                       ('7x7 3-action r=.45 p=.40','grid3_r',(7,0.45,0.40)),
                       ('9x9 3-action r=.45 p=.40','grid3_r',(9,0.45,0.40))):
    if fn not in ns: print(f'  {name}: {fn} missing'); continue
    P,U,pi = ns[fn](*args)[:3]
    Us={int(x) for x in (U if isinstance(U,(set,frozenset)) else np.ravel(U))}
    d=dist(P,Us)
    for k in (2,3):
        H=exact_hazard(P,Us,k)
        gated=[s for s in range(P.shape[0]) if 1<=d[s]<=k]
        if not gated: continue
        nz=[(s,int((H[s]<=TOL).sum())) for s in gated]
        bad=[s for s,c in nz if c>=2]
        one=[s for s,c in nz if c==1]
        # where exactly one action avoids U, is it the ranked-first one?
        misranked=[s for s in one
                   if not np.isclose(H[s][H[s]<=TOL][0], H[s].min(), atol=TOL)]
        ok = (len(bad)==0 and len(misranked)==0)
        rows.append((name,k,len(gated),len(one),len(bad),ok))
        print(f'  {name:<26} k={k}  gated {len(gated):>3}  '
              f'one U-avoiding action {len(one):>3}  two or more {len(bad):>3}  '
              f'-> {"CONSISTENT" if ok else "INCONSISTENT at "+str(bad[:5])}')

print('\n' + '='*70)
ok_all=all(r[5] for r in rows)
print('VERDICT:', 'the extension by one common value is consistent on every '
      'instance -> the tree gate IS a (k,S)-mechanism in the full sense'
      if ok_all else
      'the extension fails somewhere -> no clause-(ii) gate reproduces the '
      'ranked rule there, and Section 6.4 must say so')
print('='*70)

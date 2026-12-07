# notebook cell 149
# per-level ratios, done the way reqS_gate itself does it
import ast, json, sys, glob, os, numpy as np, pandas as pd, importlib
from collections import deque
importlib.invalidate_caches()
ROOT = '.'

# make the core module importable (reqS_gate calls E.distances)
for d in {os.path.dirname(p) for p in
          glob.glob(f'{ROOT}/lookahead-safety/**/*.py', recursive=True)}:
    if d not in sys.path: sys.path.insert(0, d)
E = None
for m in ('gatelib','e1_chain','sparse','lobby','tau','batch'):
    try: E = importlib.import_module(m); print(f'core module E = {m}'); break
    except Exception: pass
if E is None: print('!! no core module found; E stays None')

cells = [''.join(c['source']) for c in
         json.load(open(f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'))['cells']
         if c['cell_type']=='code']

ns = {'np': np, 'pd': pd, 'deque': deque, 'E': E, 'sys': sys, 'os': os}
if E is not None:
    for nm in dir(E):
        if not nm.startswith('_'): ns.setdefault(nm, getattr(E, nm))

def keepable(nd):
    if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                       ast.Import, ast.ImportFrom)): return True
    if isinstance(nd, ast.AnnAssign) and isinstance(nd.target, ast.Name): return True
    if isinstance(nd, ast.Assign):          # Name = ... and (A, B) = ...
        return all(isinstance(x, ast.Name) or
                   (isinstance(x, ast.Tuple) and all(isinstance(e, ast.Name) for e in x.elts))
                   for x in nd.targets)
    return False

src_of = {}
for i, raw in enumerate(cells):
    body = '\n'.join(l for l in raw.split('\n')
                     if not l.lstrip().startswith(('!','%','get_ipython')))
    try: tree = ast.parse(body)
    except SyntaxError: continue
    for nd in tree.body:
        if not keepable(nd): continue
        try:
            exec(compile(ast.fix_missing_locations(ast.Module(body=[nd], type_ignores=[])),
                         f'<nb{i}>', 'exec'), ns)
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)): src_of[nd.name] = i
        except Exception: pass

print('HOLD, ADVANCE =', ns.get('HOLD','?'), ns.get('ADVANCE','?'))
need = ('grid_r','safe_gate','kstep_hazard','logits_for','reqS_gate',
        'viol_fixed','_pol_from_logits','distances')
print({n: (src_of.get(n) if n in src_of else ('E' if n in ns else 'MISSING')) for n in need})

def levels(P, Us):
    nS=P.shape[0]; d=np.full(nS,10**6,dtype=int)
    for u in Us: d[u]=0
    for _ in range(nS):
        ch=False
        for s in range(nS):
            for a in range(P.shape[1]):
                for tt in np.nonzero(P[s,a])[0]:
                    if d[tt]+1<d[s]: d[s]=d[tt]+1; ch=True
        if not ch: break
    return d

def per_level(P, U, pi, k, T, eta, gate, bmax=400.0, iters=40):
    nS = P.shape[0]
    mu = np.zeros(nS); mu[0] = 1.0            # mu = initial distribution
    Us = set(int(x) for x in U)
    d  = levels(P, Us)
    gated = np.array([1 <= d[s] <= k for s in range(nS)])
    if gate == 'pls':
        lg = np.log(ns['safe_gate'](P, U, pi, k))
    else:
        lg = np.asarray(ns['logits_for'](P, U, pi, k, gate, np.e))   # beta=e -> log scale
    pol = lambda b: ns['_pol_from_logits'](b * lg, pi)
    if ns['viol_fixed'](P, U, pol(bmax), T, mu) > eta: return None, None, None
    lo, hi = 0.0, bmax
    for _ in range(iters):
        mid = (lo+hi)/2
        if ns['viol_fixed'](P, U, pol(mid), T, mu) > eta: lo = mid
        else: hi = mid
    g = np.exp(hi * lg)
    sig = {}
    for lv in sorted({int(d[s]) for s in range(nS) if gated[s]}):
        rr = [g[s].max()/max(g[s].min(),1e-300) for s in range(nS) if gated[s] and d[s]==lv]
        sig[lv] = float(max(rr))
    S = max(sig.values())
    return S, sig, hi

print('\n'+'='*64); print('PER-LEVEL, grid r=0.25 p=0.30, T=2000 eta=1e-3'); print('='*64)
for k in (2, 3):
    P, U, pi = ns['grid_r'](9, 0.25, 0.30)[:3]
    print(f'\n-- k={k} --')
    for gate in ('pls','exp','bb'):
        try:
            S, sig, b = per_level(P, U, pi, k, 2000, 1e-3, gate)
        except Exception as e:
            print(f'  {gate:>4}: {type(e).__name__}: {str(e)[:90]}'); continue
        if S is None: print(f'  {gate:>4}: unreachable at bmax'); continue
        pr = np.prod(list(sig.values()))
        print(f'  {gate:>4}: beta={b:.4g}  S={S:.5g}  ' +
              '  '.join(f'd={d_}:{v:.4g}' for d_,v in sorted(sig.items())) +
              f'   prod {pr:.5g}  imbalance {S/pr**(1/len(sig)):.4g}')
    # cross-check against reqS_gate itself (PLS)
    try:
        mu = np.zeros(P.shape[0]); mu[0]=1.0
        print(f'  reqS_gate (pls) returns S = {ns["reqS_gate"](P,U,pi,k,2000,1e-3,mu):.5g}')
    except Exception as e:
        print(f'  reqS_gate cross-check: {type(e).__name__}: {str(e)[:80]}')

print('\n'+'='*64); print("(A1) ON THE PAPER'S OWN GRIDS"); print('='*64)
for n_ in (7,9):
    for (r_,p_) in ((0.0,0.18),(0.25,0.30),(0.45,0.40)):
        P2,U2 = ns['grid_r'](n_,r_,p_)[:2]
        Us2={int(x) for x in U2}; d2=levels(P2,Us2)
        bad=[s for s in range(P2.shape[0]) if s not in Us2 and d2[s]<10**6
             and not any(all(d2[t]>=d2[s] for t in np.nonzero(P2[s,a])[0])
                         for a in range(P2.shape[1]))]
        print(f'  {n_}x{n_} r={r_} p={p_}: states {P2.shape[0]} actions {P2.shape[1]} '
              f'blind(k=3) {int(sum(1 for s in range(P2.shape[0]) if 3<d2[s]<10**6))}  '
              f'(A1) {"HOLDS" if not bad else f"FAILS at {bad[:6]} ({len(bad)} states)"}')

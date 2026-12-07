# notebook cell 148
# defs + module-level CONSTANTS (ADVANCE etc), then the two checks
import ast, json, numpy as np, pandas as pd, importlib
importlib.invalidate_caches()
ROOT = '.'
cells = [''.join(c['source']) for c in
         json.load(open(f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'))['cells']
         if c['cell_type']=='code']

# where is ADVANCE set, and to what?
print('--- every binding of ADVANCE (and friends) in the notebook ---')
for i, raw in enumerate(cells):
    for ln in raw.split('\n'):
        s = ln.strip()
        if ast.parse('0') and s and '=' in s and s.split('=')[0].strip().isupper() \
           and not s.startswith('#') and len(s.split('=')[0].strip()) < 24:
            print(f'  cell {i:>3}: {s[:90]}')

ns = {'np': np, 'pd': pd}
srctext, src_of = {}, {}
def simple(nd):                      # a constant-ish module-level assignment
    return isinstance(nd, (ast.Assign, ast.AnnAssign)) and all(
        isinstance(x, ast.Name) for x in
        ([nd.target] if isinstance(nd, ast.AnnAssign) else nd.targets))

for i, raw in enumerate(cells):
    body = '\n'.join(l for l in raw.split('\n')
                     if not l.lstrip().startswith(('!','%','get_ipython')))
    try: tree = ast.parse(body)
    except SyntaxError: continue
    for nd in tree.body:
        if not isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.Import, ast.ImportFrom)) and not simple(nd):
            continue
        try:
            exec(compile(ast.fix_missing_locations(ast.Module(body=[nd], type_ignores=[])),
                         f'<nb{i}>', 'exec'), ns)
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                src_of[nd.name] = i; srctext[nd.name] = ast.unparse(nd)
        except Exception:
            pass

print('\ncaptured:', {w: src_of.get(w, 'MISSING') for w in
      ('grid_r','safe_gate','kstep_hazard','reqS_gate','logits_for','wide_chain')})
print('ADVANCE =', ns.get('ADVANCE', 'STILL MISSING'))
for f in ('reqS_gate','safe_gate','grid_r'):
    if f in srctext:
        print(f'\n### {f}  [cell {src_of[f]}]\n' + srctext[f][:1700])

def as_set(U):
    return {int(x) for x in (U if isinstance(U,(set,frozenset))
            else np.atleast_1d(np.asarray(U)).ravel().tolist())}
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

print('\n'+'='*64); print('PER-LEVEL RATIOS, k=3, grid r=0.25 p=0.30'); print('='*64)
try:
    P,U,pi = ns['grid_r'](9,0.25,0.30)[:3]
    Us=as_set(U); k,T,eta=3,2000,1e-3; d=levels(P,Us)
    gated=[s for s in range(P.shape[0]) if 1<=d[s]<=k]
    print(f'  |S|={P.shape[0]} |A|={P.shape[1]} |U|={len(Us)} gated={len(gated)} '
          f'levels={sorted({int(d[s]) for s in gated})}')
    for gate in ('bb','pls','exp'):
        res=None; err=''
        for call in (lambda: ns['reqS_gate'](P,Us,pi,k,T,eta,gate),
                     lambda: ns['reqS_gate'](P,Us,pi,k,T,eta,gate,400.0,40)):
            try: res=call(); break
            except Exception as e: err=f'{type(e).__name__}: {str(e)[:100]}'
        if res is None: print(f'  {gate:>4}: {err}'); continue
        S=res[0] if isinstance(res,(tuple,list)) else res
        G=np.asarray(res[1]) if isinstance(res,(tuple,list)) and len(res)>1 else None
        if G is None:
            print(f'  {gate:>4}: S={float(S):.5g}  returns {type(res)} len '
                  f'{len(res) if isinstance(res,(tuple,list)) else 1}'); continue
        rows=[]
        for lv in sorted({int(d[s]) for s in gated}):
            v=np.concatenate([G[s][G[s]>0] for s in gated if int(d[s])==lv])
            rows.append(float(v.max()/v.min()))
        print(f'  {gate:>4}: S={float(S):.5g}  '+'  '.join(
              f'd={i+1}:{r:.4g}' for i,r in enumerate(rows))+
              f'   max {max(rows):.5g}  prod {np.prod(rows):.5g}'
              f'   imbalance {max(rows)/np.prod(rows)**(1/len(rows)):.4g}')
except Exception as e:
    print(f'  failed: {type(e).__name__}: {e}')

print('\n'+'='*64); print("(A1) ON THE PAPER'S OWN GRIDS"); print('='*64)
for n_ in (7,9):
    for (r_,p_) in ((0.0,0.18),(0.25,0.30),(0.45,0.40)):
        try: P2,U2 = ns['grid_r'](n_,r_,p_)[:2]
        except Exception as e: print(f'  {n_}x{n_} r={r_} p={p_}: {str(e)[:60]}'); continue
        Us2=as_set(U2); d2=levels(P2,Us2)
        bad=[s for s in range(P2.shape[0]) if s not in Us2 and d2[s]<10**6
             and not any(all(d2[tt]>=d2[s] for tt in np.nonzero(P2[s,a])[0])
                         for a in range(P2.shape[1]))]
        print(f'  {n_}x{n_} r={r_} p={p_}: states {P2.shape[0]}  actions {P2.shape[1]}  '
              f'blind(k=3) {int(sum(1 for s in range(P2.shape[0]) if 3<d2[s]<10**6))}  '
              f'(A1) {"HOLDS" if not bad else f"FAILS at {bad[:6]}"}')

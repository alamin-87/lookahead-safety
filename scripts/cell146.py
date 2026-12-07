# notebook cell 146
# (C'') per-level suppression ratios, COMPUTED
import os, json, inspect, importlib, numpy as np, pandas as pd
importlib.invalidate_caches()
ROOT = '.'
cells = [''.join(c['source']) for c in
         json.load(open(f'{ROOT}/Colab Notebooks/lookahead_safety_experiments.ipynb'))['cells']
         if c['cell_type']=='code']

ns = {'np': np, 'pd': pd}
import io, contextlib
for i in (64, 65, 104, 109, 110):          # grid_r, then safe_gate / reqS_gate / logits_for
    if i >= len(cells): continue
    src = '\n'.join(l for l in cells[i].split('\n')
                    if not l.strip().startswith(('!','%','pip','get_ipython'))
                    and 'to_csv' not in l and 'drive.mount' not in l)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, f'<nb{i}>', 'exec'), ns)
    except Exception as e:
        print(f'  cell {i}: {type(e).__name__}: {str(e)[:70]}')
have = [f for f in ('grid_r','safe_gate','kstep_hazard','reqS_gate','logits_for') if f in ns]
print('loaded:', have)

print('\n--- signatures and source, so the call is not guessed ---')
for f in ('reqS_gate', 'logits_for', 'safe_gate', 'kstep_hazard'):
    if f in ns:
        print(f'\n### {f}{inspect.signature(ns[f])}')
        try: print(inspect.getsource(ns[f])[:1500])
        except Exception: pass

# C''.
print('\n'+'='*64); print("C''. PER-LEVEL RATIOS, k=3, grid r=0.25 p=0.30"); print('='*64)
def bfs_levels(P, Uset):
    nS = P.shape[0]; d = np.full(nS, 10**6, dtype=int)
    for u in Uset: d[u] = 0
    for _ in range(nS):
        ch = False
        for s in range(nS):
            for a in range(P.shape[1]):
                for tt in np.nonzero(P[s, a])[0]:
                    if d[tt] + 1 < d[s]: d[s] = d[tt] + 1; ch = True
        if not ch: break
    return d

built = None
for args in ((9, 0.25, 0.30), (9, 4, 0.25, 0.30), (9, 2, 0.25, 0.30)):
    try:
        out = ns['grid_r'](*args); built = (out, args); break
    except Exception as e:
        print(f'  grid_r{args}: {type(e).__name__}: {str(e)[:60]}')
if built is None:
    print('  could not build the grid; print grid_r source:')
    print(inspect.getsource(ns['grid_r'])[:1200])
else:
    out, args = built
    print(f'  grid_r{args} -> {len(out)} returns')
    P, U, pi = out[0], out[1], out[2]
    Uset = set(np.atleast_1d(np.asarray(U)).ravel().tolist())
    k, T, eta = 3, 2000, 1e-3
    d = bfs_levels(P, Uset)
    gated = [s for s in range(P.shape[0]) if 1 <= d[s] <= k]
    print(f'  |S|={P.shape[0]} |A|={P.shape[1]} |U|={len(Uset)} gated={len(gated)} '
          f'levels={sorted(set(int(d[s]) for s in gated))}')

    sig = list(inspect.signature(ns['reqS_gate']).parameters)
    print(f'  reqS_gate params: {sig}')
    for gate in ('bb', 'pls', 'exp'):
        for call in (lambda: ns['reqS_gate'](P, Uset, pi, k, T, eta, gate),
                     lambda: ns['reqS_gate'](P, list(Uset), pi, k, T, eta, gate)):
            try:
                res = call()
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:70]}'; continue
            err = None
            S = res[0] if isinstance(res, (tuple, list)) else res
            G = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
            if G is None:
                print(f'  {gate:>4}: S={float(S):.4g}  (no gate matrix returned)'); break
            G = np.asarray(G); rows = []
            for lv in sorted(set(int(d[s]) for s in gated)):
                v = np.concatenate([G[s][G[s] > 0] for s in gated if int(d[s]) == lv])
                rows.append(float(v.max() / v.min()))
            print(f'  {gate:>4}: S={float(S):.4g}  per-level ' +
                  '  '.join(f'd={i+1}:{r:.4g}' for i, r in enumerate(rows)) +
                  f'   max {max(rows):.4g}  prod {np.prod(rows):.4g}'
                  f'   imbalance {max(rows)/np.prod(rows)**(1/len(rows)):.4g}')
            break
        else:
            print(f'  {gate:>4}: all call shapes failed -- {err}')

# E. (A1) on the paper's own instances
print('\n'+'='*64); print('E. (A1) ON THE 7x7 AND 9x9 GRIDS THE PAPER USES'); print('='*64)
for n_ in (7, 9):
    for (r_, p_) in ((0.0, 0.18), (0.25, 0.30), (0.45, 0.40)):
        try:
            o = ns['grid_r'](n_, r_, p_)
        except Exception:
            try: o = ns['grid_r'](n_, 4, r_, p_)
            except Exception as e:
                print(f'  {n_}x{n_} r={r_} p={p_}: build failed {str(e)[:50]}'); continue
        P, U = o[0], o[1]
        Uset = set(np.atleast_1d(np.asarray(U)).ravel().tolist())
        d = bfs_levels(P, Uset)
        bad = []
        for s in range(P.shape[0]):
            if s in Uset or d[s] >= 10**6: continue
            ok = any(all(d[tt] >= d[s] for tt in np.nonzero(P[s, a])[0])
                     for a in range(P.shape[1]))
            if not ok: bad.append(s)
        blind = int(sum(1 for s in range(P.shape[0]) if d[s] > 3 and d[s] < 10**6))
        print(f'  {n_}x{n_} r={r_} p={p_}: states {P.shape[0]}  blind(k=3) {blind}  '
              f'(A1) {"HOLDS" if not bad else f"FAILS at {bad[:6]}"}')

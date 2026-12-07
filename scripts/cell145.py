# notebook cell 145
# (B') stored slopes with the RIGHT columns
import os, re, json, glob, importlib, numpy as np, pandas as pd
importlib.invalidate_caches()
ROOT = '.'
NB   = os.path.join(ROOT, 'Colab Notebooks', 'lookahead_safety_experiments.ipynb')
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type']=='code']

# B'.
print('='*64); print("B'. STORED SLOPES  (slope_last = published)"); print('='*64)
df = pd.read_csv(f'{ROOT}/lookahead-safety/results/dichotomy/cells.csv')
ch = df[df.fam.astype(str).str.contains('chain', case=False, na=False)]
print(f'chain rows {len(ch)};  p values present: {sorted(ch.p.unique())}')
print(f'H values: {sorted(ch.H.unique())};  W: {sorted(ch.W.unique())};  k: {sorted(ch.k.unique())}')
rec = ch[ch.irrev == False] if 'irrev' in ch else ch
irr = ch[ch.irrev == True]  if 'irrev' in ch else ch
print(f'\nirreversible chain rows {len(irr)}, recoverable {len(irr)==0 and 0 or len(rec)}')

for col in ('slope_last', 'slope_all'):
    print(f'\n--- {col} ---')
    sub = irr if len(irr) else ch
    piv = sub.pivot_table(index=['H','p'], columns='k', values=col)
    print(piv.round(4).to_string())
    if piv.shape[1] >= 2:
        sp = (piv.max(axis=1) - piv.min(axis=1)).round(4)
        print(f'\n  spread over k:  max {sp.max():.4f} at {sp.idxmax()},  min {sp.min():.4f} at {sp.idxmin()}')
    print(f'  mean {sub[col].mean():.4f}   max {sub[col].max():.4f} at '
          f'{sub.loc[sub[col].idxmax(), ["H","p","k"]].to_dict()}   '
          f'min {sub[col].min():.4f} at {sub.loc[sub[col].idxmin(), ["H","p","k"]].to_dict()}')

# the three claims the paper still makes
print('\n--- the claims to check ---')
for (H, p) in [(6,0.02),(6,0.06),(6,0.12),(10,0.02)]:
    r = ch[(ch.H==H)&(np.isclose(ch.p,p))]
    if len(r): print(f'  H={H} p={p}: ' + '  '.join(
        f'k={int(x.k)} last={x.slope_last:.4f} all={x.slope_all:.4f}' for x in r.itertuples()))
    else: print(f'  H={H} p={p}: ABSENT from the sweep')
fast = ch[ch.p >= 0.35]
print(f'\n  fastest p in sweep = {ch.p.max()};  rows there:')
for x in fast[np.isclose(fast.p, ch.p.max())].itertuples():
    print(f'    H={x.H} k={int(x.k)} slope_last={x.slope_last:.4f}')

# D. is wide_chain the builder?
print('\n'+'='*64); print('D. REBUILD A STORED CELL WITH wide_chain'); print('='*64)
ns = {'np': np, 'pd': pd}
for i in (23, 24, 26, 30, 34, 51, 64, 65, 80, 82, 84):
    if i >= len(cells): continue
    src = '\n'.join(l for l in cells[i].split('\n')
                    if not l.strip().startswith(('!','%','pip','get_ipython'))
                    and 'to_csv' not in l and 'drive.mount' not in l)
    try: exec(compile(src, f'<nb{i}>', 'exec'), ns)
    except Exception as e: print(f'  cell {i}: {type(e).__name__}: {str(e)[:60]}')
have = [f for f in ('wide_chain','measure_cell','calib_wide','grid_r','required_S','reqS_gate',
                    'safe_gate','kstep_hazard','logits_for') if f in ns]
print('  loaded:', have)

if 'wide_chain' in ns and 'measure_cell' in ns:
    for (H,p) in [(6,0.12),(6,0.02),(10,0.02)]:
        row = ch[(ch.H==H)&(np.isclose(ch.p,p))&(ch.k==1)]
        if not len(row): continue
        stored = float(row.slope_last.iloc[0]); W = int(row.W.iloc[0]); r = float(row.r.iloc[0])
        try:
            out = ns['measure_cell'](H, W, r, p)
            got = out.get('slope_last', out.get('slope')) if isinstance(out, dict) else out
            flag = 'MATCH' if abs(float(got)-stored) < 5e-3 else 'DIFFERENT'
            print(f'  H={H} W={W} r={r} p={p} k=1: stored {stored:.4f}  wide_chain {float(got):.4f}  <- {flag}')
        except Exception as e:
            print(f'  H={H} p={p}: measure_cell failed: {type(e).__name__}: {str(e)[:70]}')

# C'.
print('\n'+'='*64); print("C'. PER-LEVEL SUPPRESSION RATIOS, COMPUTED"); print('='*64)
if 'grid_r' not in ns or 'reqS_gate' not in ns:
    print('  need grid_r and reqS_gate; loaded =', have)
else:
    def bfs(P, U):
        d = np.full(P.shape[0], 10**6); d[list(U)] = 0; ch_ = list(U)
        while ch_:
            nxt = []
            for s in range(P.shape[0]):
                if d[s] < 10**6: continue
                if any(P[s,a,t] > 0 for a in range(P.shape[1]) for t in ch_):
                    d[s] = min(d[int(t)] for a in range(P.shape[1])
                               for t in ch_ if P[s,a,t] > 0) + 1; nxt.append(s)
            if not nxt: break
            ch_ = nxt
        return d
    try:
        P, U, pi = ns['grid_r'](9, 0.25, 0.30)[:3]
    except Exception:
        P, U, pi = ns['grid_r'](9, 4, 0.25, 0.30)[:3]
    Uset = set(np.atleast_1d(U).tolist()); k = 3
    d = bfs(P, Uset)
    hz = ns['kstep_hazard'](P, Uset, pi, k)
    gated = [s for s in range(P.shape[0]) if 1 <= d[s] <= k]
    print(f'  gated states: {len(gated)};  levels present: {sorted(set(int(d[s]) for s in gated))}')
    for gate, beta in (('pls', None), ('exp', None), ('bb', None)):
        try:
            S, G = ns['reqS_gate'](P, Uset, pi, k, 2000, 1e-3, None)[:2]
        except Exception as e:
            print(f'  reqS_gate({gate}) needs different args: {str(e)[:80]}'); break
        rows = []
        for lv in sorted(set(int(d[s]) for s in gated)):
            ss = [s for s in gated if int(d[s]) == lv]
            vals = np.concatenate([G[s][G[s] > 0] for s in ss])
            rows.append(vals.max()/vals.min())
        print(f'  {gate:>4}: per-level ' + ' '.join(f'{v:.3g}' for v in rows) +
              f'   S=max {max(rows):.4g}   prod {np.prod(rows):.4g}')
print('\nIf reqS_gate needs a gate name, print its signature:')
if 'reqS_gate' in ns:
    import inspect; print(' ', inspect.signature(ns['reqS_gate']))
if 'logits_for' in ns:
    import inspect; print('  logits_for', inspect.signature(ns['logits_for']))

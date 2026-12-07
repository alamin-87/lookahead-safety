# notebook cell 168
# where do Section 6.4's per-level numbers live?
import glob, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path('.')
RES  = ROOT/'results'
pd.set_option('display.width', 220)

print('='*78); print('1. budget_profile.csv in full'); print('='*78)
bp = pd.read_csv(RES/'deployed_gate'/'budget_profile.csv')
print(bp.to_string(index=False))
print('\ngates:', sorted(bp.gate.unique()), ' depths:', sorted(bp.k.unique()),
      ' instances:', sorted(bp.inst.unique()))

print('\n' + '='*78); print('2. numeric hunt for the quoted values'); print('='*78)
TARGETS = [2729, 1740, 31.9, 5.23, 8.46, 1.18, 1.25,
           37.8, 107.0, 28.9, 66.0, 2.6e8, 3.6e5]
def tol(t): return max(5e-3, 2e-3*abs(t))
hits = {t: [] for t in TARGETS}
for p in sorted(glob.glob(str(RES/'**'/'*.csv'), recursive=True)):
    try: d = pd.read_csv(p)
    except Exception: continue
    rel = p.replace(str(ROOT)+'/', '')
    for c in d.columns:
        s = pd.to_numeric(d[c], errors='coerce').dropna()
        if not len(s): continue
        for t in TARGETS:
            m = s[(s - t).abs() <= tol(t)]
            if len(m): hits[t].append(f'{rel}:{c} ({len(m)}x, e.g. {m.iloc[0]:.6g})')
for t in TARGETS:
    print(f'  {t:>10g}: ' + ('; '.join(hits[t]) if hits[t] else 'NOT FOUND'))

print('\n' + '='*78); print('3. gate_shapes.csv coverage'); print('='*78)
gs = pd.read_csv(RES/'deployed_gate'/'gate_shapes.csv')
cells = gs.groupby(['n','r','p']).k.apply(lambda s: sorted(s.tolist()))
print(cells.to_string())
want = set(sorted(gs.k.unique()))
for key, ks in cells.items():
    miss = want - set(ks)
    if miss: print(f'  MISSING {key}: depth(s) {sorted(miss)}')
print(f'\n{len(gs)} rows; {len(cells)} instances x {len(want)} depths = '
      f'{len(cells)*len(want)} expected')

print('\n' + '='*78); print("4. do the section 6.2 table means come out?"); print('='*78)
for reg in sorted(gs.regime.unique()):
    for k in sorted(gs.k.unique()):
        s = gs[(gs.regime == reg) & (gs.k == k)]
        if not len(s): continue
        print(f'  {reg} k={k}  n={len(s)}  '
              f'opt {s.opt.mean():.3f}  pls {s.pls.mean():.3f}  '
              f'expo {s.expo.mean():.3f}  theory {s.theory.mean():.3f}')

print('\n' + '='*78); print('5. per_level_sigma: are the levels exactly equal?'); print('='*78)
pl = pd.read_csv(RES/'deployed_gate'/'per_level_sigma.csv')
for (g,k), s in pl.groupby(['gate','k']):
    v = s.sigma.values
    print(f'  {g:12s} k={k}: spread {v.max()-v.min():.3e}   '
          f'{"exactly equal" if v.max()==v.min() else "not equal"}')

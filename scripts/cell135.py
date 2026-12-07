# notebook cell 135
# three published numbers that the stored tables do not show, and the module-import fix.
import sys, pathlib, importlib
import numpy as np, pandas as pd
import importlib; importlib.invalidate_caches()
pd.set_option('display.width', 220, 'display.max_columns', 60, 'display.max_rows', 300)

ROOT = pathlib.Path('.')
RES  = ROOT/'results'

print('=' * 78)
print('0.  why section4_trap / section6_4_three_action would not import')
print('=' * 78)
for name in ('section4_trap.py', 'section6_4_three_action.py', 'section6_4_grid_gate.py'):
    hits = sorted(ROOT.rglob(name))
    print(f'  {name:<32} {[str(h.parent.relative_to(ROOT)) for h in hits] or "NOT FOUND"}')
    for h in hits:
        print(f'      {h}   {h.stat().st_size} bytes')
        sys.path.insert(0, str(h.parent))
print('\n  retrying the imports with those exact folders on the path:')
for m in ('section6_4_grid_gate', 'section4_trap', 'section6_4_three_action'):
    try:
        importlib.import_module(m); print(f'    {m}: ok')
    except Exception as e:
        print(f'    {m}: {type(e).__name__}: {e}')

def csv(rel):
    f = RES/rel
    return pd.read_csv(f) if f.is_file() else None

print('\n' + '=' * 78)
print('1.  The four-gate table. Paper, recoverable k=3: PLS 0.837, expo 0.777, opt 0.347')
print('=' * 78)
g = csv('deployed_gate/gate_shapes.csv')
if g is not None:
    rec = g[g.regime.astype(str).str.startswith('recov')]
    print(rec.to_string(index=False))
    print('\n  closest row to the published trio, by total absolute difference:')
    tgt = dict(pls=0.837, expo=0.777, opt=0.347)
    d = sum((rec[c] - v).abs() for c, v in tgt.items() if c in rec.columns)
    i = d.idxmin()
    print(f'    {dict(rec.loc[i])}')
    print(f'    total |diff| = {d.min():.4f}')
    print('    if no row is within ~0.002 the published trio is from a run not stored here')
    dup = g[g.duplicated(subset=[c for c in g.columns if c != "_seconds"], keep=False)]
    if len(dup):
        print(f'\n  NOTE: {len(dup)} duplicated rows in gate_shapes.csv:')
        print(dup.to_string(index=False))

print('\n' + '=' * 78)
print('2.  The value-aware gate. Paper quotes 1.323 at recoverable k=1')
print('=' * 78)
v = csv('deployed_gate/value_gate.csv')
if v is not None:
    print(v.to_string(index=False))
    if 'qgate' in v.columns:
        print(f'\n  qgate values present: {sorted(round(float(x),3) for x in v.qgate)}')
        print('  1.323 is in that list?  ', any(abs(float(x) - 1.323) < 2e-3 for x in v.qgate))

print('\n' + '=' * 78)
print('3.  Per-level suppression ratios. Paper quotes 6950 / 6.36 / 1.20 at k=3')
print('=' * 78)
print('  searching every stored CSV for a cell within 1% of 6950:')
found = False
for f in sorted(RES.rglob('*.csv')):
    try:
        df = pd.read_csv(f)
    except Exception:
        continue
    num = df.select_dtypes('number')
    hit = (num.sub(6950).abs() / 6950 < 0.01).any()
    if hit.any():
        found = True
        cols = list(hit[hit].index)
        print(f'    {f.relative_to(RES)}   columns {cols}')
        print(df[num[cols].sub(6950).abs().div(6950).lt(0.01).any(axis=1)].to_string(index=False))
if not found:
    print('    no stored cell is near 6950 -- the per-level ratios are not in results/')

print('\n' + '=' * 78)
print('4.  The instance-size drift table  <-  deployed_gate/slopes.csv')
print('=' * 78)
s = csv('deployed_gate/slopes.csv')
if s is not None:
    print(s.to_string(index=False))
    print('\n  paper, fixed window: irreversible 1.020/1.024/1.032 at 49 states,')
    print('  rising to 1.083/1.087/1.095 at 441; recoverable 1.026/0.927/0.861 at 49,')
    print('  1.151/1.053/0.986 at 225, and the 441 cell left empty.')

print('\n' + '=' * 78)
print('5.  Arrival times the paper quotes as 216 / 675 / 14482 and 33 / 47 / 87')
print('=' * 78)
if g is not None and 'tau' in g.columns:
    print(g[['n','r','p','k','regime','states','tau']].to_string(index=False))

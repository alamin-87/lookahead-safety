"""Section 6.2's chain instances and the stored slopes behind the irreversible entry.

Reads results/dichotomy/cells.csv and prints the distinct instances, the stored
slope by family, regime and depth, the spread across depths per instance, and
the blind-prefix condition T >= 4(H-k)/rho on each instance.
"""
import pathlib, sys
import numpy as np, pandas as pd

BASES = [str(pathlib.Path(__file__).resolve().parent.parent), str(pathlib.Path.cwd())]
BASE = next((pathlib.Path(b) for b in BASES if (pathlib.Path(b)/'results').is_dir()), None)
if BASE is None: sys.exit('no results/ directory found')
df = pd.read_csv(BASE/'results'/'dichotomy'/'cells.csv')
c = {x.lower(): x for x in df.columns}
print(f'cells.csv: {len(df)} rows, columns {list(df.columns)}\n')

fam, k, reg = c.get('fam'), c.get('k'), c.get('regime')
sl = c.get('slope_last') or c.get('slope')

# ---- 1. the full configuration of every distinct instance
print('1. Distinct instances of the sweep:')
cfg = [c[x] for x in ('fam','h','w','r','p','v','states') if x in c]
if cfg:
    u = df[cfg].drop_duplicates().sort_values(cfg)
    print(u.to_string(index=False).replace('\n','\n   '))
print()

# ---- 2. does the stored slope column reproduce the published table?
print('2. Stored slope by (family, regime, k) -- compare with the published table:')
PUB = {('chain','irreversible',1):1.129, ('grid','irreversible',1):1.027,
       ('chain','irreversible',2):1.104, ('grid','irreversible',2):1.022,
       ('chain','irreversible',3):1.085, ('grid','irreversible',3):1.018,
       ('chain','recoverable',1):1.015,  ('grid','recoverable',1):1.065,
       ('chain','recoverable',2):0.514,  ('grid','recoverable',2):0.539,
       ('chain','recoverable',3):0.352,  ('grid','recoverable',3):0.372}
if sl and fam and k and reg:
    print(f'   {"family":<8}{"regime":<15}{"k":>2}{"n":>5}{"mean":>9}{"median":>9}'
          f'{"min":>9}{"max":>9}{"published":>11}{"":>4}')
    for (f, rg, kk), pub in sorted(PUB.items()):
        s = df[(df[fam].astype(str).str.contains(f, case=False)) &
               (df[reg].astype(str).str.contains(rg, case=False)) &
               (df[k] == kk)][sl].astype(float).dropna()
        if s.empty:
            print(f'   {f:<8}{rg:<15}{kk:>2}{0:>5}{"":>38}{pub:>11}   no rows'); continue
        hit = min(abs(s.mean()-pub), abs(s.median()-pub)) < 0.004
        print(f'   {f:<8}{rg:<15}{kk:>2}{len(s):>5}{s.mean():>9.3f}{s.median():>9.3f}'
              f'{s.min():>9.3f}{s.max():>9.3f}{pub:>11}   {"ok" if hit else "<-- MISMATCH"}')
else:
    print('   missing a slope/fam/regime/k column; have', list(df.columns))
print()

# ---- 3. the spread across depths, which Section 6.2 says it cannot explain
print('3. Per-instance spread across k (0.044 in Section 6.2):')
idc = [c[x] for x in ('fam','h','w','r','p','v') if x in c]
if sl and idc and k:
    piv = df.pivot_table(index=idc, columns=k, values=sl, aggfunc='mean')
    if set([1,2,3]).issubset(piv.columns):
        piv['spread'] = piv[1] - piv[3]
        print('   per-instance k=1 minus k=3:')
        print(f'   mean {piv["spread"].mean():.4f}   max {piv["spread"].max():.4f}')
        print('   If this is near 0.003 while the pooled columns differ by 0.044,')
        print('   the pooled difference is NOT a per-instance effect and the')
        print('   aggregation is what produces it. Print piv to see which rows move.')
print()

# ---- 4. the blind-prefix condition on the real instances
print('4. The blind-prefix condition T >= 4*(distance to U - k)/rho:')
if 'h' in c:
    hs = sorted(set(df[c['h']].dropna()))
    ws = sorted(set(df[c['w']].dropna())) if 'w' in c else []
    print(f'   H present: {hs}')
    if ws:
        print(f'   W present: {ws}')
        dmax = max(hs) + max(ws)
        print(f'   largest distance from the start state = max H + max W = {dmax:.0f}')
        print(f'   so the condition asks T >= {4*(dmax-1)/0.5:.0f} at rho=0.5, k=1')
        print(f'   -- the paper currently says 752, from H ~ 95. That is wrong if')
        print(f'      these are the instances; the right figure is the one above.')
    else:
        print('   no W column; the condition needs distance-to-U, not H alone')

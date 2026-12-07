"""Check the published numbers that need the stored result tables.

Read-only. Prints PASS, FAIL or MISSING for each item; FAIL means the paper and
the stored output disagree.

    python code/verify_published_numbers.py
"""
import math, pathlib, sys

import numpy as np
import pandas as pd

BASES = [str(pathlib.Path(__file__).resolve().parent.parent),
         str(pathlib.Path.cwd()), str(pathlib.Path.cwd().parent)]
BASE = next((pathlib.Path(b) for b in BASES if (pathlib.Path(b)/'results').is_dir()), None)
if BASE is None:
    sys.exit('no results/ directory found; set BASES at the top of this file')
R = BASE/'results'
print(f'reading {R}\n')

ok = bad = miss = 0
def report(tag, state, detail=''):
    global ok, bad, miss
    ok, bad, miss = ok+(state=='PASS'), bad+(state=='FAIL'), miss+(state=='MISSING')
    print(f'  [{state:7}] {tag}' + (f'  -- {detail}' if detail else ''))

def load(rel):
    f = R/rel
    return pd.read_csv(f) if f.is_file() else None


# ---------------------------------------------------------------- 1
print('1. Section 6.5 -- was the bracket table shifted by ln2/k or ln4/k?')
df = load('dichotomy/recoverable_bracket.csv')
if df is None:
    report('recoverable_bracket.csv', 'MISSING', 'cannot settle the shift')
else:
    PAPER = {('chain',0.30,2):(2.584,2.590,2.586), ('chain',0.30,3):(2.329,2.355,2.338),
             ('chain',0.60,2):(1.883,1.897,1.889), ('chain',0.60,3):(1.616,1.660,1.635),
             ('grid', 0.25,2):(2.771,2.773,2.771), ('grid', 0.25,3):(2.525,2.539,2.528),
             ('grid', 0.45,2):(2.180,2.185,2.182), ('grid', 0.45,3):(1.928,1.950,1.936)}
    cols = {c.lower(): c for c in df.columns}
    wc = cols.get('width'); kc = cols.get('k'); ic = cols.get('inst')
    if not (wc and kc and ic):
        report('bracket columns', 'MISSING', f'have {list(df.columns)}')
    else:
        print('     stored width vs paper, per (instance, k):')
        for (fam, r, k), (lo, hi, pred) in sorted(PAPER.items()):
            sub = df[(df[kc] == k) & (df[ic].astype(str).str.contains(fam)) &
                     (df[ic].astype(str).str.contains(str(r).replace('0.', '.')) |
                      df[ic].astype(str).str.contains(str(r)))]
            if sub.empty:
                report(f'{fam} r={r} k={k}', 'MISSING'); continue
            w = sub[wc].astype(float)
            d2, d4 = lo - math.log(2)/k, lo - math.log(4)/k
            near = min((abs(w.min()-d2), 'ln2/k'), (abs(w.min()-d4), 'ln4/k'))
            report(f'{fam} r={r} k={k}', 'PASS' if near[0] < 5e-3 else 'FAIL',
                   f'stored lo={w.min():.4f}; paper lo-ln2/k={d2:.4f}, '
                   f'lo-ln4/k={d4:.4f} -> {near[1]} (gap {near[0]:.4f})')
        # the A >= ln4 test the shift actually needs
        print('     the shift is exact only if stored width = A/k + B with A >= ln4:')
        for fam, r in sorted({(f, rr) for f, rr, _ in PAPER}):
            w2 = [v for (f, rr, k), v in PAPER.items() if f == fam and rr == r and k == 2]
            w3 = [v for (f, rr, k), v in PAPER.items() if f == fam and rr == r and k == 3]
            if w2 and w3:
                A = (w2[0][2] - w3[0][2]) / (0.5 - 1/3.)
                report(f'A for {fam} r={r}', 'PASS' if A >= math.log(4) else 'FAIL',
                       f'A={A:.4f} vs ln4={math.log(4):.4f}')

# ---------------------------------------------------------------- 2
print('\n2. Section 6.4 -- the deployed-gate numbers, which no shipped code produces')
df = load('deployed_gate/gate_shapes.csv')
if df is None:
    report('gate_shapes.csv', 'MISSING',
           'the four-gate table, per-level ratios, imbalances and the beta sweep '
           'all rest on this file')
else:
    report('gate_shapes.csv', 'PASS', f'{len(df)} rows, columns {list(df.columns)}')
    print('     paper quotes, at k=3 on the recoverable 7x7: PLS 0.837, exponential 0.777,')
    print('     value-aware 0.771, optimal 0.347; per-level ratios 6950 / 6.36 / 1.20.')
    print('     Compare these against the rows above by eye -- the column names vary by run.')

df = load('deployed_gate/slopes.csv')
report('slopes.csv (instance-size drift table)',
       'PASS' if df is not None else 'MISSING',
       f'{len(df)} rows' if df is not None else
       'the 49/81/225/441 table and the +0.063 / +0.125 drift rest on this')

# ---------------------------------------------------------------- 3
print('\n3. Section 6.2 -- the per-instance sweep behind the headline table')
df = load('dichotomy/cells.csv')
if df is None:
    report('cells.csv', 'MISSING', 'cannot check the depth spread or the instance counts')
else:
    c = {x.lower(): x for x in df.columns}
    if 'k' in c and 'regime' in c and 'usable' in c:
        print('     usable instances per (regime, k) -- if these differ across k, that is')
        print('     the explanation Section 6.2 currently says it does not have:')
        g = df[df[c['usable']].astype(str).str.lower().isin(['true','1','yes'])]
        print(g.groupby([c['regime'], c['k']]).size().to_string().replace('\n','\n       '))
    if 'fam' in c and 'h' in c:
        print('     chain lengths H present:',
              sorted(set(df[df[c['fam']].astype(str).str.contains("chain")][c['h']].dropna())))
        print('     (Section 6.2 now says the longest reach H~95, needing T>=752.)')
    report('cells.csv', 'PASS', f'{len(df)} rows')

# ---------------------------------------------------------------- 4
print('\n4. Section 6.7 -- the (A3) reset table, which no shipped script computes')
f = R/'dichotomy'/'a3_reset.csv'
report('a3_reset.csv', 'PASS' if f.is_file() else 'MISSING',
       'the 28 reset probabilities are the sole empirical support for Proposition 3'
       if not f.is_file() else '')

# ---------------------------------------------------------------- 5
print('\n5. Section 5 -- the certification numbers')
for rel, what in [('certify/margins.csv', 'gamma 0.667..0.9998 and r*lnS -> 0.1275 / 0.1140'),
                  ('certify/families.csv', 'the eleven gate families, exponential at ratio 1.00')]:
    f = R/rel
    report(rel, 'PASS' if f.is_file() else 'MISSING', '' if f.is_file() else what)

# ---------------------------------------------------------------- 6
print('\n6. Appendix A -- the layered-MDP regression')
f = R/'appendix'/'layered.csv'
report('appendix/layered.csv', 'PASS' if f.is_file() else 'MISSING',
       '0.990 / 0.920 with R^2=0.9966 over 240 instances' if not f.is_file() else '')

print(f'\n{ok} pass, {bad} fail, {miss} missing.')
if miss:
    print('A MISSING line means the paper quotes a number this directory cannot')
    print('reproduce. Either point BASE at the right folder, or regenerate that')
    print('sweep and store it; otherwise those claims cannot be checked.')

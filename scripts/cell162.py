# notebook cell 162
# where Section 6.5's width table differs from the CSV
import glob, json, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path('.')
RES  = ROOT/'results'
pd.set_option('display.width', 200)

# 1. the width offset
print('='*78); print('1. Section 6.5 width table vs recoverable_bracket.csv'); print('='*78)
df = pd.read_csv(RES/'dichotomy'/'recoverable_bracket.csv')
print('columns:', list(df.columns))

PAPER = {   # exactly as the paper's table prints them
    ('chain', 0.30, 2): (2.584, 2.590, 2.586),
    ('chain', 0.30, 3): (2.329, 2.355, 2.338),
    ('chain', 0.60, 2): (1.883, 1.897, 1.889),
    ('chain', 0.60, 3): (1.616, 1.660, 1.635),
    ('grid',  0.25, 2): (2.771, 2.773, 2.771),
    ('grid',  0.25, 3): (2.525, 2.539, 2.528),
    ('grid',  0.45, 2): (2.180, 2.185, 2.182),
    ('grid',  0.45, 3): (1.928, 1.950, 1.936),
}
def key(inst):
    s = str(inst); fam = 'chain' if 'chain' in s else 'grid'
    r = float([t for t in s.replace('=', ' ').split() if t.startswith('.')][0])
    return fam, r

df['w_csv'] = df.hi - df.lo
df['S']     = np.exp(df.act)
df['rho']   = df.kappa / df.S
df['pred_formula'] = (np.log(4)/df.k + np.log(df.kappa/df.qhat)
                      - np.log(1 - df.rho)/df.k)
df['w_plus_ln2_k'] = df.w_csv + np.log(2)/df.k
df['w_plus_ln4_k'] = df.w_csv + np.log(4)/df.k

rows = []
for (inst, k), g in df.groupby(['inst', 'k']):
    fam, r = key(inst)
    p = PAPER.get((fam, r, int(k)))
    rows.append(dict(inst=inst, k=int(k),
        csv_lo=g.w_csv.min(), csv_hi=g.w_csv.max(),
        paper_lo=p[0] if p else np.nan, paper_hi=p[1] if p else np.nan,
        offset_mid=(np.mean(p[:2]) - g.w_csv.mean()) if p else np.nan,
        ln2_over_k=np.log(2)/k,
        plus_ln2_lo=g.w_plus_ln2_k.min(), plus_ln2_hi=g.w_plus_ln2_k.max(),
        formula=g.pred_formula.mean(), paper_pred=p[2] if p else np.nan))
cmp = pd.DataFrame(rows).sort_values(['inst', 'k'])
print()
print(cmp.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

print('\noffset minus ln2/k, per row:')
print((cmp.offset_mid - cmp.ln2_over_k).describe().to_string())
print('\ndoes w_csv + ln2/k reproduce the paper table?')
for r in cmp.itertuples():
    hit = (abs(r.plus_ln2_lo - r.paper_lo) < 5e-3 and
           abs(r.plus_ln2_hi - r.paper_hi) < 5e-3)
    print(f'  {r.inst} k={r.k}: csv+ln2/k = {r.plus_ln2_lo:.4f}-{r.plus_ln2_hi:.4f}'
          f'  paper = {r.paper_lo:.3f}-{r.paper_hi:.3f}   {"MATCH" if hit else "no"}')
print('\nthe formula the text states, computed from kappa, qhat and exp(act):')
for r in cmp.itertuples():
    print(f'  {r.inst} k={r.k}: formula = {r.formula:.4f}   '
          f'paper predicted = {r.paper_pred:.3f}   '
          f'csv width = {r.csv_lo:.4f}-{r.csv_hi:.4f}')

# 2. the T grid behind lnS_json
print('\n' + '='*78); print('2. what horizons lnS_json was evaluated on'); print('='*78)
cells = pd.read_csv(RES/'dichotomy'/'cells.csv')
lens = cells.lnS_json.dropna().map(lambda s: len(json.loads(s)) if str(s).strip() else 0)
print('lnS_json list lengths:', lens.value_counts().to_dict())
print('other columns that might carry the grid:',
      [c for c in cells.columns if any(t in c.lower() for t in ('t','w','n','pts'))])
print(cells.head(3).to_string())
nb = sorted(glob.glob(str(ROOT/'**'/'*.ipynb'), recursive=True))
print('\nnotebooks:', [p.replace(str(ROOT)+'/','') for p in nb])
for p in nb:
    src = ''.join(''.join(c.get('source', [])) + '\n'
                  for c in json.load(open(p)).get('cells', []))
    for i, line in enumerate(src.split('\n')):
        if 'lnS_json' in line or ('Tw' in line and '=' in line) or 'T_grid' in line:
            print(f'  [{pathlib.Path(p).name}:{i}] {line.strip()[:160]}')

# 3. the ratios Section 6.2 quotes
print('\n' + '='*78); print('3. irreversible / recoverable slope ratio, per k and family'); print('='*78)
tab = pd.read_csv(RES/'dichotomy'/'table.csv'); tab = tab[tab.family != 'both']
piv = tab.pivot_table(index=['family','k'], columns='regime', values='slope')
piv['ratio'] = piv['irreversible'] / piv['recoverable']
print(piv.to_string(float_format=lambda v: f'{v:.4f}'))
for k, g in piv.reset_index().groupby('k'):
    lo, hi = g.ratio.min(), g.ratio.max()
    print(f'  k={int(k)}: ratio {lo:.3f} to {hi:.3f}   '
          f'lowest on {g.loc[g.ratio.idxmin(),"family"]}, '
          f'highest on {g.loc[g.ratio.idxmax(),"family"]}')

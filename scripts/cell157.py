# notebook cell 157
import glob, os, numpy as np, pandas as pd, pathlib
ROOT = pathlib.Path('.')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)

print('='*70); print('A. where do 0.300 / 0.300 / 0.550 / 0.439 live?'); print('='*70)
TARGET = [0.300, 0.550, 0.439, 0.250, 0.450]
for p in glob.glob(str(ROOT/'**'/'*.csv'), recursive=True):
    try: df = pd.read_csv(p)
    except Exception: continue
    num = df.select_dtypes('number')
    if not len(num.columns): continue
    for c in num.columns:
        hit = np.isclose(num[c].values[:, None], TARGET, atol=1e-3).any(1)
        if hit.sum() >= 2:
            keep = [x for x in ('fam','family','inst','instance','k','r','p','S','T','eta')
                    if x in df.columns]
            print(f'\n  {p.replace(str(ROOT)+"/","")}   column "{c}"  ({hit.sum()} hits)')
            print('   ', df.loc[hit, keep + [c]].to_string(index=False).replace('\n','\n    '))

print('\n' + '='*70); print('B. chain r=0.30 single-instance recoverable slopes'); print('='*70)
cells = pd.read_csv(ROOT/'results'/'dichotomy'/'cells.csv')
ch = cells[(cells.fam.astype(str).str.contains('chain', case=False)) &
           (np.isclose(cells.r, 0.30))]
print(f'{len(ch)} rows at r=0.30:')
cols = [c for c in ('fam','H','W','r','p','k','slope_last','slope_all','usable') if c in ch.columns]
print(ch[cols].sort_values(['H','p','k']).to_string(index=False))
print('\nmean slope_last at r=0.30 by k:')
print(ch.groupby('k').slope_last.agg(['count','mean','min','max']).round(4).to_string())
print('\nThe (A3) table quotes 0.514 (k=2) and 0.352 (k=3), which are the')
print('29-instance means over ALL r.  If a single r=0.30 instance is wanted,')
print('pick one H and p above and we put that number in the table instead.')

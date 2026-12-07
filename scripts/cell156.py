# notebook cell 156
# where does each "measured slope" in the (A3) table come from?
import glob, os, pandas as pd, numpy as np, pathlib
ROOT = pathlib.Path('.')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)

print('=== every a3 / reset table on Drive ===')
for p in glob.glob(str(ROOT/'**'/'*.csv'), recursive=True):
    base = os.path.basename(p).lower()
    if 'a3' in base or 'reset' in base:
        df = pd.read_csv(p)
        print(f'\n--- {p.replace(str(ROOT)+"/","")}  ({len(df)} rows) ---')
        print('columns:', list(df.columns))
        print(df.to_string())

print('\n\n=== the five stored slopes the table quotes, and where each lives ===')
WANT = {0.514:'chain r=0.30 k=2', 0.358:'chain r=0.30 k=3',
        0.531:'grid r=0.25 k=2', 0.510:'three-action k=2',
        0.345:'three-action k=3', 1.008:'trapping k=2/k=3'}
for p in glob.glob(str(ROOT/'**'/'*.csv'), recursive=True):
    try: df = pd.read_csv(p)
    except Exception: continue
    num = df.select_dtypes('number')
    if not len(num.columns): continue
    for v, lbl in WANT.items():
        for c in num.columns:
            m = np.isclose(num[c].values, v, atol=5e-4)
            if m.any():
                keep = [x for x in ('fam','family','inst','instance','k','T','eta',
                                    'window','T_lo','T_hi','n','r','p') if x in df.columns]
                print(f'\n  {v}  ({lbl})  in {p.replace(str(ROOT)+"/","")}  column "{c}"')
                print('   ', df.loc[m, keep + [c]].to_string(index=False).replace('\n','\n    '))

print('\n\n=== Section 6.2 chain recoverable means, for the 0.358 vs 0.352 question ===')
d = pd.read_csv(ROOT/'results'/'dichotomy'/'table.csv')
print(d[(d.regime=='recoverable') & (d.family=='chain')]
      [['k','family','regime','n','slope','slope_lo','slope_hi']].to_string(index=False))
print('\nIf the table\'s 0.514 and 0.358 are these means, the k=3 entry should')
print('read whatever "slope" says at k=3 -- print it and we fix the paper to match.')

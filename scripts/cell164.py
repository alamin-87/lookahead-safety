# notebook cell 164
# can Section 6.5 be reconciled with the stored file at all?
import glob, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path('.')
RES  = ROOT/'results'
pd.set_option('display.width', 220)

PAPER = {('chain',0.30,2):(2.584,2.590,2.586), ('chain',0.30,3):(2.329,2.355,2.338),
         ('chain',0.60,2):(1.883,1.897,1.889), ('chain',0.60,3):(1.616,1.660,1.635),
         ('grid', 0.25,2):(2.771,2.773,2.771), ('grid', 0.25,3):(2.525,2.539,2.528),
         ('grid', 0.45,2):(2.180,2.185,2.182), ('grid', 0.45,3):(1.928,1.950,1.936)}
def key(inst):
    s=str(inst); f='chain' if 'chain' in s else 'grid'
    return f, float([t for t in s.replace('=',' ').split() if t.startswith('.')][0])

df = pd.read_csv(RES/'dichotomy'/'recoverable_bracket.csv')
df['rho']   = df.kappa/np.exp(df.act)
df['w_csv'] = df.hi - df.lo
df['w_ln4'] = np.log(4)/df.k + np.log(df.kappa/df.qhat) - np.log(1-df.rho)/df.k
df['w_ln2'] = np.log(2)/df.k + np.log(df.kappa/df.qhat) - np.log(1-df.rho)/df.k
df['lo_fix'] = df.hi - df.w_ln4

print('='*80); print('1. does the ln4/k lower edge reconcile the section?'); print('='*80)
print(f'stored width matches the ln2/k form: max |diff| = {np.abs(df.w_csv-df.w_ln2).max():.2e}')
print(f'stored width matches the ln4/k form: max |diff| = {np.abs(df.w_csv-df.w_ln4).max():.2e}')
print(f'\nwith lo moved to hi - ln4/k width, act >= lo on '
      f'{int((df.act>=df.lo_fix).sum())}/{len(df)} rows; '
      f'act <= hi on {int((df.act<=df.hi).sum())}/{len(df)}')
rows=[]
for (inst,k),g in df.groupby(['inst','k']):
    f,r = key(inst); p = PAPER[(f,r,int(k))]
    rows.append(dict(inst=inst,k=int(k),
        ln4_lo=g.w_ln4.min(), ln4_hi=g.w_ln4.max(),
        paper_lo=p[0], paper_hi=p[1], paper_pred=p[2],
        hit=(abs(g.w_ln4.min()-p[0])<6e-3 and abs(g.w_ln4.max()-p[1])<6e-3)))
rec=pd.DataFrame(rows).sort_values(['inst','k'])
print()
print(rec.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
print(f'\nrows where the ln4/k width reproduces the paper table: '
      f'{int(rec.hit.sum())}/{len(rec)}')

print('\n' + '='*80); print('2. hunting the back-solved rho quartet'); print('='*80)
TARGETS=[0.069,0.086,0.097,0.129]
found=0
for p in sorted(glob.glob(str(RES/'**'/'*.csv'), recursive=True)):
    try: d=pd.read_csv(p)
    except Exception: continue
    for c in d.columns:
        s=pd.to_numeric(d[c],errors='coerce').dropna()
        if not len(s): continue
        for tgt in TARGETS:
            m=s[(s-tgt).abs()<6e-4]
            if len(m):
                found+=1
                print(f'  {tgt}: {p.replace(str(ROOT)+"/","")} column {c!r}, '
                      f'{len(m)} value(s) e.g. {m.iloc[0]:.6f}')
if not found: print('  none of the four appears in any stored CSV, to 6e-4')

print('\nwhat rho the paper\'s predicted column implies, per instance:')
for (inst,k),g in df.groupby(['inst','k']):
    f,r = key(inst); pred = PAPER[(f,r,int(k))][2]
    kap = g.kappa.iloc[g['T'].values.argmax()]
    for name, c in (('ln4/k', np.log(4)), ('ln2/k', np.log(2))):
        resid = pred - c/k - np.log(kap/g.qhat.iloc[0])
        rho = 1-np.exp(-k*resid)
        print(f'  {inst} k={k} via {name}: rho = {rho:.5f}')

print('\nstored rho at the largest horizon, per instance and eta:')
big = df[df['T']==df['T'].max()]
print(big[['inst','k','eta','kappa','qhat','act','rho']].to_string(
    index=False,float_format=lambda v:f'{v:.5f}'))

print('\n' + '='*80); print('3. how close act sits to hi'); print('='*80)
df['gapln']=df.hi-df.act
print(df.groupby(['inst','k']).gapln.agg(['min','max']).to_string(
    float_format=lambda v:f'{v:.5f}'))
print(f'\noverall {df.gapln.min():.5f} .. {df.gapln.max():.5f}; '
      f'as a share of the ln4/k width {(df.gapln/df.w_ln4).min():.5f} .. '
      f'{(df.gapln/df.w_ln4).max():.5f}')

# notebook cell 133
# inventory.
import sys, subprocess, pathlib
import pandas as pd

pd.set_option('display.width', 200, 'display.max_columns', 50)
ROOT = pathlib.Path('.')
RES  = ROOT/'results'

print('=' * 78)
print('(a)  verify* folders and the modules in each')
print('=' * 78)
WANT = ['gatelib.py', 'lobby.py', 'e1_chain.py', 'sparse.py', 'batch.py', 'tau.py',
        'section4_trap.py', 'section6_4_three_action.py', 'section6_4_grid_gate.py',
        'section6_2_convergence.py', 'section6_5_bracket_check.py',
        'verify.py', 'design.py', 'frontier.py', 'thmA.py', 'general_mdp.py',
        'audit_against_csvs.py']
folders = sorted([d for d in ROOT.iterdir() if d.is_dir() and d.name.startswith('verify')])
print('folders:', [d.name for d in folders] or 'none starting with "verify"')
for d in folders:
    pys = sorted(p.name for p in d.glob('*.py'))
    print(f'\n  {d.name}/  ({len(pys)} .py)')
    for name in pys:
        print(f'      {name}')

print('\n  --- where each wanted module lives (first hit anywhere under the project) ---')
for name in WANT:
    hits = sorted(ROOT.rglob(name))
    print(f'    {name:<32} {hits[0].parent.name if hits else "** NOT ON DRIVE **"}'
          + (f'   (+{len(hits)-1} more)' if len(hits) > 1 else ''))

print('\n' + '=' * 78)
print('(b)  every stored CSV, with its columns')
print('=' * 78)
for f in sorted(RES.rglob('*.csv')):
    try:
        df = pd.read_csv(f)
        print(f'\n  {f.relative_to(RES)}   rows={len(df)}')
        print(f'      {list(df.columns)}')
    except Exception as e:
        print(f'\n  {f.relative_to(RES)}   unreadable: {e}')

print('\n' + '=' * 78)
print('(c)  table.csv in full -- the one FAIL came from its slope_lo/slope_hi')
print('=' * 78)
t = RES/'dichotomy'/'table.csv'
if t.is_file():
    df = pd.read_csv(t)
    print(df.to_string(index=False))
    if {'slope_lo', 'slope_hi'} <= set(df.columns):
        w = (df['slope_hi'] - df['slope_lo']).astype(float)
        print(f'\n  widest slope_hi - slope_lo is row {int(w.idxmax())}, width {w.max():.3f}')
        print('  paper quotes the widest bootstrap interval as [1.092, 1.171].')
else:
    print(f'  {t} not found; CSVs listed above are what exists')

print('\n' + '=' * 78)
print('(d)  the audit\'s own inventory')
print('=' * 78)
a = next(iter(sorted(ROOT.rglob('audit_against_csvs.py'))), None)
if a:
    o = subprocess.run([sys.executable, str(a), '--inventory'],
                       capture_output=True, text=True, timeout=600, cwd=str(a.parent))
    print(o.stdout[-6000:])
    if o.stderr.strip():
        print('--- stderr ---\n' + o.stderr[-1500:])
else:
    print('  audit_against_csvs.py not on Drive')

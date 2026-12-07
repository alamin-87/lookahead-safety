# notebook cell 174
# inventory before building the repository
import hashlib, json, pathlib, re, datetime, pandas as pd
LS = pathlib.Path('.')
NB = pathlib.Path('Colab Notebooks/lookahead_safety_experiments.ipynb')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)

def sha(p, n=1<<20):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        while (b := f.read(n)): h.update(b)
    return h.hexdigest()[:12]

print('='*86); print('1. python modules, grouped by filename'); print('='*86)
rows=[]
for p in sorted(LS.rglob('*.py')):
    rows.append(dict(name=p.name, path=str(p.relative_to(LS)), size=p.stat().st_size,
                     sha=sha(p),
                     mtime=datetime.datetime.fromtimestamp(p.stat().st_mtime)
                           .strftime('%Y-%m-%d %H:%M')))
py = pd.DataFrame(rows)
for name, g in py.groupby('name'):
    uniq = g.sha.nunique()
    mark = 'identical' if uniq == 1 else f'{uniq} DIFFERENT VERSIONS'
    print(f'\n{name}   ({len(g)} copies, {mark})')
    for r in g.sort_values(['mtime','size']).itertuples():
        print(f'    {r.sha}  {r.size:>7}  {r.mtime}   {r.path}')
print(f'\n{len(py)} files, {py.name.nunique()} distinct names, '
      f'{py.sha.nunique()} distinct contents')

print('\n' + '='*86); print('2. result tables'); print('='*86)
for p in sorted(LS.rglob('*.csv')):
    try: d = pd.read_csv(p)
    except Exception as e: print(f'  {p.relative_to(LS)}  <unreadable: {e}>'); continue
    print(f'  {str(p.relative_to(LS)):<52} {len(d):>5} rows  {sha(p)}  '
          f'{datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")}')

print('\n' + '='*86); print('3. notebook cells, and what each one writes'); print('='*86)
cells = [''.join(c.get('source',[])) for c in json.load(open(NB))['cells']
         if c.get('cell_type')=='code']
WRITE = re.compile(r"""to_csv\(\s*([^)]*?)\)|savefig\(\s*([^),]*)""", re.S)
for i, src in enumerate(cells):
    outs = []
    for m in WRITE.finditer(src):
        s = (m.group(1) or m.group(2) or '').strip()
        s = re.sub(r"\s+", ' ', s)[:90]
        if s: outs.append(s)
    if not outs: continue
    head = next((l.strip().lstrip('# ').strip() for l in src.split('\n')
                 if l.strip().startswith('#') and len(l.strip()) > 3), '')
    if not head:
        head = next((l.strip() for l in src.split('\n') if l.strip()), '')[:70]
    print(f'\n  cell {i:>3}  {head[:76]}')
    for o in outs: print(f'           -> {o}')

print('\n' + '='*86)
print(f'{len(cells)} code cells in {NB.name}')

# notebook cell 144
# (A) find the REAL chain builder, (B) stored k-spread,
import os, re, io, json, glob, importlib, numpy as np, pandas as pd
importlib.invalidate_caches()

ROOT = '.'
NB   = os.path.join(ROOT, 'Colab Notebooks', 'lookahead_safety_experiments.ipynb')

def nbcells(path):
    j = json.load(open(path))
    return [''.join(c['source']) for c in j['cells'] if c['cell_type']=='code']

cells = nbcells(NB)
print(f'notebook: {len(cells)} code cells\n')

# (A) the chain builder
print('='*62); print('A. CHAIN BUILDER'); print('='*62)
# the stored sweep uses W, H, p_adv, r.
pat = re.compile(r'^\s*def\s+(\w+)\s*\(([^)]*)\)', re.M)
hits = []
for i, src in enumerate(cells):
    for m in pat.finditer(src):
        name, args = m.group(1), m.group(2)
        if ('H' in args or 'h' in args) and ('W' in args or 'w' in args or 'lobby' in args.lower()):
            hits.append((i, name, args.replace('\n',' ')[:90]))
for i,name,args in hits:
    print(f'  cell {i:>3}  def {name}({args})')
if not hits:
    print('  none with (W,H) — widening to any def mentioning p_adv')
    for i,src in enumerate(cells):
        if 'p_adv' in src:
            for m in pat.finditer(src):
                print(f'  cell {i:>3}  def {m.group(1)}({m.group(2)[:80]})')

# which cell WRITES cells.csv -> that is the driver
print('\n  -- writers of cells.csv --')
for i,src in enumerate(cells):
    if 'cells.csv' in src:
        head = [l for l in src.split('\n') if 'cells.csv' in l or 'build' in l.lower()][:6]
        print(f'  cell {i}:'); [print('      '+l.strip()[:100]) for l in head]

# (B) stored per-cell slopes across k
print('\n'+'='*62); print('B. STORED SPREAD ACROSS k'); print('='*62)
cand = glob.glob(os.path.join(ROOT, '**', 'cells.csv'), recursive=True)
print('cells.csv found at:'); [print('   ', c) for c in cand]
if cand:
    df = pd.read_csv(cand[0])
    print('\ncolumns:', list(df.columns))
    ch = df[df.get('family', pd.Series(['chain']*len(df))).astype(str).str.contains('chain', case=False, na=False)]
    key = [c for c in ('p_adv','p','padv') if c in df.columns]
    kc  = [c for c in ('k','depth') if c in df.columns]
    sc  = [c for c in ('slope','slope_T','beta_T') if c in df.columns]
    hc  = [c for c in ('H','h','chain_H') if c in df.columns]
    print(f'using p={key} k={kc} slope={sc} H={hc}')
    if key and kc and sc:
        piv = ch.pivot_table(index=(hc[:1]+key[:1]), columns=kc[0], values=sc[0])
        print('\nslope by (H, p_adv) x k :'); print(piv.round(4).to_string())
        if piv.shape[1] >= 2:
            spread = (piv.max(axis=1) - piv.min(axis=1)).round(4)
            print('\nspread max_k - min_k :'); print(spread.to_string())
            print(f'\n  largest spread: {spread.max():.4f} at {spread.idxmax()}')
            print(f'  overall mean slope: {ch[sc[0]].mean():.4f}')
            print(f'  overall max  slope: {ch[sc[0]].max():.4f} at '
                  f'{ch.loc[ch[sc[0]].idxmax(), hc[:1]+key[:1]+kc[:1]].to_dict()}')
    # tau, if stored
    tc = [c for c in df.columns if 'tau' in c.lower() or 'arriv' in c.lower()]
    if tc: print(f'\narrival-time column {tc}: max {df[tc[0]].max():.1f}, '
                 f'at {df.loc[df[tc[0]].idxmax(), hc[:1]+key[:1]].to_dict()}')
    else:  print('\nNO arrival-time column stored.')

# (C) PLS per-level, using the notebook's own definitions
print('\n'+'='*62); print('C. PLS PER-LEVEL FROM THE NOTEBOOK'); print('='*62)
want = ('safe_gate', 'kstep_hazard', 'reqS_gate', 'logits_for', 'bfs_dist')
ns = {'np': np, 'pd': pd}
taken = []
for i, src in enumerate(cells):
    if any(re.search(rf'^\s*def\s+{w}\b', src, re.M) for w in want):
        clean = '\n'.join(l for l in src.split('\n')
                          if not l.strip().startswith(('!','%','pip','get_ipython')))
        try:
            exec(compile(clean, f'<nb{i}>', 'exec'), ns); taken.append(i)
        except Exception as e:
            print(f'  cell {i} skipped: {type(e).__name__}: {str(e)[:70]}')
print('executed notebook cells:', taken)
print('available:', [w for w in want if w in ns])

# the grid instance the paper's per-level table uses
try:
    import sys; sys.path.insert(0, ROOT)
    for m in ('gridlib', 'section6_4_three_action', 'envs'):
        try: ns[m] = importlib.import_module(m); print(f'  imported {m}')
        except Exception: pass
except Exception as e:
    print('  module import:', e)

print('\n>>> driver cells 116, 117, 119 and 123:')
for i in (116, 117, 119, 123):
    if i < len(cells):
        body = cells[i].strip()
        print(f'\n----- cell {i} -----')
        print(body[:1400])

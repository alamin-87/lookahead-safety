# notebook cell 169
# are Section 6.4's per-level numbers at least self-consistent,
import glob, json, pathlib, numpy as np
ROOT = pathlib.Path('.')

print('='*78); print('1. internal consistency of the quoted numbers'); print('='*78)
QUOTED = {   # exactly as Section 6.4 prints them
    'PLS':         dict(sigma=[2729, 5.23, 1.18], product=1.68e4, imb_k3=107.0),
    'exponential': dict(sigma=[1740, 8.46, 1.25], product=1.84e4, imb_k3=66.0),
    'bang-bang':   dict(sigma=[31.9, 31.9, 31.9], product=3.25e4, imb_k3=1.0),
}
for g, q in QUOTED.items():
    s = np.array(q['sigma'], float)
    prod = float(np.prod(s)); mx = float(s.max()); gm = prod**(1/len(s))
    imb  = mx/gm
    print(f'\n{g}')
    print(f'  sigma            : ' + ', '.join(f'{v:g}' for v in s))
    print(f'  product          : {prod:.6g}    prose says {q["product"]:.3g}    '
          f'{"ok" if abs(prod-q["product"]) <= 0.01*q["product"] else "MISMATCH"}')
    print(f'  max = S          : {mx:g}')
    print(f'  geometric mean   : {gm:.6g}')
    print(f'  imbalance S/gm   : {imb:.5g}    prose says {q["imb_k3"]:g}    '
          f'{"ok" if abs(imb-q["imb_k3"]) <= 0.01*max(1,q["imb_k3"]) else "MISMATCH"}')

print('\n' + '='*78); print('2. the cells that wrote the two files'); print('='*78)
NEEDLES = ['per_level_sigma', 'budget_profile', 'frac_tenth', 'frac_half']
hits = 0
try:
    hist = get_ipython().user_ns.get('In', [])
    for i, src in enumerate(hist):
        if any(nd in src for nd in NEEDLES) and 'CELL 3' not in src and 'CELL 4' not in src:
            hits += 1; print(f'\n----- session cell In[{i}] -----\n{src}')
except Exception as e:
    print('no cell history:', e)
for p in glob.glob('./**/*.ipynb', recursive=True):
    try: nb = json.load(open(p))
    except Exception: continue
    for j, c in enumerate(nb.get('cells', [])):
        src = ''.join(c.get('source', []))
        if any(nd in src for nd in NEEDLES):
            hits += 1; print(f'\n----- {p} cell {j} -----\n{src}')
if not hits:
    print('\nnot reachable from here.')

print('\n' + '='*78); print('3. are the builders still in memory?'); print('='*78)
ns = get_ipython().user_ns
for name in ('grid_r', 'grid3_r', 'wide_chain', 'safe_gate', 'reqS_gate',
             'logits_for', 'exact_hazard'):
    print(f'  {name:14s} {"present" if name in ns else "absent"}')

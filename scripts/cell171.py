# notebook cell 171
# find Cell 21, the computation behind f_levels
import glob, json, pathlib, re
NB = sorted(p for p in glob.glob('./**/*.ipynb', recursive=True)
            if '.ipynb_checkpoints' not in p)

def cells(p):
    try: nb = json.load(open(p))
    except Exception: return []
    return [(j, ''.join(c.get('source', [])))
            for j, c in enumerate(nb.get('cells', []))
            if c.get('cell_type') == 'code']

print('='*78); print('1. cells whose header names CELL 21'); print('='*78)
found = 0
for p in NB:
    for j, src in cells(p):
        if re.search(r'CELL\s*21\b', src):
            found += 1
            print(f'\n----- {pathlib.Path(p).name}  cell {j} -----\n{src}')

print('\n' + '='*78)
print('2. cells that compute a per-level median ratio for the three gates')
print('='*78)
for p in NB:
    for j, src in cells(p):
        low = src.lower()
        if 'median' in low and ('pls' in low) and ('level' in low or 'sigma' in low
                                                   or 'rho' in low):
            found += 1
            print(f'\n----- {pathlib.Path(p).name}  cell {j} -----\n{src}')

print('\n' + '='*78)
print('3. cells mentioning a 9x9 grid together with a gate name')
print('='*78)
for p in NB:
    for j, src in cells(p):
        if re.search(r'\b9\s*[x×]\s*9\b', src) or re.search(r'grid_r\(\s*9\b', src):
            if any(g in src.lower() for g in ('pls', 'bang', 'expo')):
                found += 1
                head = '\n'.join(src.split('\n')[:40])
                print(f'\n----- {pathlib.Path(p).name}  cell {j} (first 40 lines) -----\n{head}')

if not found:
    print('\nNOTHING FOUND. Then Cell 21 is gone from the notebook and the '
          'per-level numbers have to be recomputed from the modules.')
else:
    print(f'\n{found} candidate block(s) above.')

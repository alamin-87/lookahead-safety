# notebook cell 170
# find the cell that built the current two-panel f_levels.pdf,
import glob, inspect, json, pathlib, sys, importlib
ROOT = pathlib.Path('.')

NEEDLES = ['product versus maximum', 'ratio applied at each level',
           'geometric mean', 'PLS gate', 'maximum $S', 'maximum S',
           'the cost', 'sets ']
print('='*78); print('1. the cell behind the two-panel f_levels.pdf'); print('='*78)
hits = 0
for p in sorted(glob.glob('./**/*.ipynb', recursive=True)):
    if '.ipynb_checkpoints' in p: continue
    try: nb = json.load(open(p))
    except Exception as e: print(f'  [unreadable] {p}: {e}'); continue
    for j, c in enumerate(nb.get('cells', [])):
        if c.get('cell_type') != 'code': continue
        src = ''.join(c.get('source', []))
        got = [n for n in NEEDLES if n in src]
        if len(got) >= 2:
            hits += 1
            print(f'\n----- {p}  cell {j}   matched {got} -----\n{src}')
if not hits:
    print('\nnothing matched two or more needles. Cells mentioning f_levels at all:')
    for p in sorted(glob.glob('./**/*.ipynb', recursive=True)):
        if '.ipynb_checkpoints' in p: continue
        try: nb = json.load(open(p))
        except Exception: continue
        for j, c in enumerate(nb.get('cells', [])):
            src = ''.join(c.get('source', []))
            if 'f_levels' in src:
                head = '\n'.join(src.split('\n')[:6])
                print(f'  {pathlib.Path(p).name} cell {j}:\n{head}\n')

print('\n' + '='*78); print("2. the project's own modules"); print('='*78)
pys = sorted(ROOT.rglob('*.py'))
for f in pys: print(f'  {f.relative_to(ROOT)}  ({f.stat().st_size} bytes)')
for d in sorted({p.parent for p in pys}): sys.path.insert(0, str(d))
importlib.invalidate_caches()
for name in ('gatelib', 'lobby', 'section6_4_normalised_gate',
             'section6_4_three_action'):
    print(f'\n--- {name} ---')
    try: m = importlib.import_module(name)
    except Exception as e: print(f'  import failed: {e}'); continue
    for nm, ob in sorted(vars(m).items()):
        if inspect.isfunction(ob) and ob.__module__ == name:
            try: print(f'  {nm}{inspect.signature(ob)}')
            except Exception: print(f'  {nm}(?)')

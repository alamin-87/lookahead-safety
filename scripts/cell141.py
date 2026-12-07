# notebook cell 141
# find the PLS gate.
import json, pathlib, re

ROOT = pathlib.Path('.')

# also look one level up, in case notebooks live beside the project folder
SEARCH = [ROOT]
if ROOT.parent.is_dir():
    SEARCH.append(ROOT.parent)

KEYS = ['gate_shapes', 'budget_profile', 'p_safe', 'safe within', 'safe_within',
        "'pls'", '"pls"', 'pls =', 'pls=', 'def pls', 'PLS']

def sources():
    seen = set()
    for base in SEARCH:
        for f in sorted(base.rglob('*.py')) + sorted(base.rglob('*.ipynb')):
            if f in seen or '.ipynb_checkpoints' in str(f):
                continue
            seen.add(f)
            try:
                if f.suffix == '.py':
                    yield f, [('', f.read_text(errors='replace'))]
                else:
                    nb = json.loads(f.read_text(errors='replace'))
                    cells = nb.get('cells', [])
                    yield f, [(f'cell {i}', ''.join(c.get('source', [])))
                              for i, c in enumerate(cells)
                              if c.get('cell_type') == 'code']
            except Exception as e:
                print(f'  [unreadable] {f}: {e}')

print('=' * 78)
print('files searched')
print('=' * 78)
n_py = n_nb = 0
hits = []
for f, blocks in sources():
    n_py += f.suffix == '.py'; n_nb += f.suffix == '.ipynb'
    for where, src in blocks:
        got = [k for k in KEYS if k in src]
        if got:
            hits.append((f, where, got, src))
print(f'  {n_py} .py files, {n_nb} notebooks, under {[str(s) for s in SEARCH]}')

print('\n' + '=' * 78)
print(f'{len(hits)} blocks mention the PLS gate or the tables it wrote')
print('=' * 78)
for f, where, got, src in hits:
    try:    rel = f.relative_to(ROOT.parent)
    except Exception: rel = f
    print(f'\n--- {rel}  {where}   matched {got}')
    # print only the lines that matter, with a little context
    lines = src.splitlines()
    show = set()
    for i, ln in enumerate(lines):
        if any(k in ln for k in KEYS) or re.search(r'\bpls\b', ln, re.I):
            show.update(range(max(0, i-3), min(len(lines), i+4)))
    last = -2
    for i in sorted(show):
        if i != last + 1: print('      ...')
        print(f'  {i+1:5d}  {lines[i].rstrip()[:110]}')
        last = i

if not hits:
    print('\n  nothing matched. Every notebook:')
    for base in SEARCH:
        for f in sorted(base.rglob('*.ipynb')):
            if '.ipynb_checkpoints' in str(f): continue
            try:
                nb = json.loads(f.read_text(errors='replace'))
                nc = sum(c.get('cell_type') == 'code' for c in nb.get('cells', []))
            except Exception:
                nc = '?'
            print(f'    {f}   ({nc} code cells)')

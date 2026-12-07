# notebook cell 177
# requirements.txt, corrected
import ast, pathlib, sys
REPO = pathlib.Path('.')
files = sorted(REPO.rglob('*.py'))
local = {p.stem for p in (REPO/'code').glob('*.py')}

where = {}
for p in files:
    try: tree = ast.parse(p.read_text(errors='replace'))
    except Exception: continue
    for nd in ast.walk(tree):
        names = []
        if isinstance(nd, ast.Import):
            names = [a.name.split('.')[0] for a in nd.names]
        elif isinstance(nd, ast.ImportFrom) and nd.module and nd.level == 0:
            names = [nd.module.split('.')[0]]
        for nm in names:
            where.setdefault(nm, set()).add(f'{p.relative_to(REPO)}:{nd.lineno}')

STD = set(sys.stdlib_module_names)
print('='*76); print('every imported name, and what it is'); print('='*76)
third = []
for nm in sorted(where):
    if nm in STD:              kind = 'standard library'
    elif nm in local:          kind = 'a module in code/'
    elif nm == 'google':       kind = 'Colab only, not needed to re-run'
    else:                      kind = 'THIRD PARTY'; third.append(nm)
    print(f'  {nm:<16} {kind:<34} {sorted(where[nm])[0]}'
          + (f'  (+{len(where[nm])-1} more)' if len(where[nm]) > 1 else ''))

print('\n' + '='*76)
odd = [n for n in third if n not in ('numpy','pandas','matplotlib','scipy','pypdf',
                                     'PIL','fitz','pymupdf','networkx','sympy')]
if odd:
    print('names that look wrong -- every place each is imported:')
    for nm in odd:
        print(f'\n  {nm}')
        for w in sorted(where[nm]): print(f'      {w}')
else:
    print('nothing unexpected among the third-party imports')

PIN = {'numpy':'numpy>=1.24', 'pandas':'pandas>=2.0', 'matplotlib':'matplotlib>=3.7',
       'scipy':'scipy>=1.10'}
keep = [PIN.get(n, n) for n in sorted(third) if n in PIN]
(REPO/'requirements.txt').write_text('\n'.join(keep) + '\n')
print(f'\nwrote requirements.txt:\n  ' + '\n  '.join(keep))
if [n for n in third if n not in PIN]:
    print('\nleft out, as not needed to reproduce the tables: '
          + ', '.join(n for n in third if n not in PIN))

import zipfile
z = pathlib.Path('lookahead-safety-repo.zip')
if z.exists(): z.unlink()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REPO.rglob('*')):
        if p.is_file(): zf.write(p, p.relative_to(REPO))
print(f'\nre-zipped {z}  ({z.stat().st_size/1024:.1f} KB)')

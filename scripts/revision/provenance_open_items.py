"""Evidence for the open provenance items of Section 6.

Searches the repository and prints, for each item, the files and lines that bear on it.
Read-only. Writes logs/revision/provenance_open_items.txt.
"""
import os, re, io, sys, glob, contextlib
import pandas as pd

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
LOG  = os.path.join(REPO, 'logs', 'revision', 'provenance_open_items.txt')
os.makedirs(os.path.dirname(LOG), exist_ok=True)

TEXT_EXT = ('.py', '.ipynb', '.txt', '.md', '.log', '.json', '.csv', '.yaml', '.yml')
SKIP_DIRS = {'.git', '__pycache__', '.ipynb_checkpoints'}

def files(ext=TEXT_EXT):
    for root, dirs, fs in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in fs:
            if f.endswith(ext):
                yield os.path.join(root, f)

def grep(pattern, ext=('.py', '.ipynb', '.txt', '.log', '.md'), context=2, max_hits=12):
    rx = re.compile(pattern)
    hits = 0
    for path in files(ext):
        try:
            lines = open(path, encoding='utf-8', errors='ignore').read().splitlines()
        except Exception:
            continue
        for i, line in enumerate(lines):
            if rx.search(line):
                hits += 1
                rel = os.path.relpath(path, REPO)
                lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                print(f'--- {rel}:{i+1}')
                for j in range(lo, hi):
                    print(f'{j+1:6d}  {lines[j][:200]}')
                if hits >= max_hits:
                    print(f'(stopped after {max_hits} hits)')
                    return
    if hits == 0:
        print('(no match)')

def show_def(name, ext=('.py',), n_lines=45):
    """Print the full source of a function definition wherever it appears."""
    rx = re.compile(rf'^\s*def\s+{name}\s*\(')
    found = False
    for path in files(ext):
        lines = open(path, encoding='utf-8', errors='ignore').read().splitlines()
        for i, line in enumerate(lines):
            if rx.search(line):
                found = True
                print(f'=== {os.path.relpath(path, REPO)}:{i+1}')
                for j in range(i, min(len(lines), i + n_lines)):
                    print(f'{j+1:6d}  {lines[j]}')
    if not found:
        print(f'(def {name} not found in .py files; searching notebooks)')
        grep(rf'def\s+{name}\s*\(', ext=('.ipynb',), context=30, max_hits=3)

def csv_headers(pattern):
    paths = [p for p in files(('.csv',)) if re.search(pattern, os.path.basename(p), re.I)]
    if not paths:
        print('(no csv matched)')
    for p in sorted(paths)[:20]:
        try:
            df = pd.read_csv(p, nrows=3)
            print(f'--- {os.path.relpath(p, REPO)}  columns: {list(df.columns)}')
            print(df.to_string(index=False)[:600])
        except Exception as e:
            print(f'--- {p}: {e}')

buf = io.StringIO()
class Tee:
    def write(self, s): sys.__stdout__.write(s); buf.write(s)
    def flush(self): sys.__stdout__.flush()

with contextlib.redirect_stdout(Tee()):
    print('REPO =', REPO)

    print('\n================ 1. Which builder made the recoverable chain sweep of 6.2')
    print('\n-- 1a. definition of wide_chain (the builder the stored sweep names)')
    show_def('wide_chain')
    print('\n-- 1b. every call of wide_chain / lobby.build / build_chain')
    grep(r'wide_chain\(|lobby\.build\(|L\.build\(|build_chain\(', context=1, max_hits=25)
    print('\n-- 1c. headers of stored chain / dichotomy tables (look for a W or lobby column)')
    csv_headers(r'chain|dichotomy|recover|sweep|6_2|arrival')

    print('\n================ 2. How the PLS gate sharpness beta is parametrised')
    grep(r'(?i)pls.*beta|beta.*pls|def\s+pls|P\(safe|safe_prob|psafe', context=3, max_hits=15)

    print('\n================ 3. The value-aware anomaly check (1.530 / 1.566 / 1.586)')
    grep(r'1\.53[0-9]|1\.56[0-9]|1\.58[0-9]|1\.444|frozen|value.?aware', context=3, max_hits=15)

    print('\n================ 4. Source of the 1.85 factor in 5.3 (margins table)')
    csv_headers(r'margin')
    grep(r'1\.85|1\.97|0\.1275|margins', context=2, max_hits=10)

    print('\n================ 5. Source of the 1.07 to 27.6 factors after Proposition 2')
    grep(r'27\.6|1\.07\b|crossover|S_dagger|Sdagger|S_dag', context=3, max_hits=10)

    print('\n================ 6. Section 3 tightness sweep: family and statistic for 2.635 / 2.645')
    grep(r'2\.635|2\.645|slack|tightness', context=3, max_hits=12)

    print('\n================ 7. Bracket gap 0.030 vs 0.031 (6.5)')
    grep(r'0\.030|0\.031|bracket', ext=('.py', '.txt', '.log', '.csv'), context=2, max_hits=12)

open(LOG, 'w').write(buf.getvalue())
print(f'\nsaved to {LOG}')

"""Search for the source of Section 6.4's frozen-Q comparison.

On three grid instances the paper compares Q recomputed at every horizon with Q frozen at
T = 1000 (1.530 vs 1.529, 1.566 vs 1.564, 1.586 vs 1.444). Lists the scripts that freeze Q
and the stored tables holding these values; nothing is recomputed.
Writes logs/revision/value_gate_source_search.txt.
"""
import os, re, glob
import pandas as pd

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
LOG = os.path.join(REPO, 'logs', 'revision', 'value_gate_source_search.txt')
_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); _lines.append(s)

KEY = re.compile(r'frozen|freez|Q_fix|Qfix|1000|to_csv|savez|np\.save|open\(.*["\']w|results/|logs/|print\(', re.I)
written = set()
for n in ['147', '148', '150', '151', '155', '172', '173']:
    p = os.path.join(REPO, 'scripts', f'cell{n}.py')
    if not os.path.exists(p): say(f'--- cell{n}.py missing'); continue
    L = open(p, errors='ignore').read().splitlines()
    say('='*78); say(f'scripts/cell{n}.py  ({len(L)} lines); first comment lines:')
    for l in L[:6]:
        if l.strip().startswith('#'): say('   ', l[:150])
    say('  key lines:')
    for i, l in enumerate(L, 1):
        if KEY.search(l): say(f'  {i:4d}: {l.rstrip()[:160]}')
        for m in re.finditer(r"""['"]([^'"]*(?:results|logs)/[^'"]+)['"]""", l): written.add(m.group(1))

say(''); say('='*78); say('paths these scripts mention:'); [say('  ', w) for w in sorted(written)]

# numbers to two decimals so 1.5301 / 1.53 etc.
targets = {'1.530': r'1\.53[0-9]?', '1.529': r'1\.529', '1.566': r'1\.56[5-7]', '1.564': r'1\.564',
           '1.586': r'1\.58[5-7]', '1.444': r'1\.44[3-5]'}
say(''); say('='*78); say('result/log files holding >= 3 of the six values (2-3 decimal match):')
cands = []
for root, _, files in os.walk(REPO):
    if '/.git' in root or '/scripts' in root or root.endswith(os.path.join('logs', 'revision')): continue
    for f in files:
        if not f.endswith(('.csv', '.txt', '.log', '.json', '.npz', '.md')): continue
        p = os.path.join(root, f)
        try: t = open(p, errors='ignore').read()
        except Exception: continue
        found = [k for k, rx in targets.items() if re.search(r'(?<![\d.])' + rx, t)]
        if len(found) >= 3: cands.append((len(found), p, found))
for n, p, f in sorted(cands, reverse=True)[:20]: say(f'  {n}  {os.path.relpath(p, REPO)}  {f}')

for n, p, f in sorted(cands, reverse=True)[:3]:
    say(''); say(f'--- {os.path.relpath(p, REPO)}')
    if p.endswith('.csv'): say(pd.read_csv(p).to_string(index=False)[:3000])
    else:
        for l in open(p, errors='ignore').read().splitlines():
            if any(re.search(r'(?<![\d.])' + rx, l) for rx in targets.values()): say('   ', l[:200])

say(''); say('--- results/propA3_check.csv rows holding 1.529/1.530 (found by section3_proposition2_checks.py; probably unrelated):')
pa = os.path.join(REPO, 'results', 'propA3_check.csv')
if os.path.exists(pa):
    for l in open(pa).read().splitlines()[:1] + [l for l in open(pa).read().splitlines() if re.search(r'1\.529|1\.530', l)]:
        say('   ', l[:200])

open(LOG, 'w').write('\n'.join(_lines) + '\n')
say(''); say('saved to', LOG)

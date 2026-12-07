"""Inventory of the Section 6.2 sweep and the stored tables.

Lists the instances behind the dichotomy table and the columns of every stored table,
as needed by dichotomy_rescaled.py. Computes and writes no table; the stored
results/dichotomy_instances.csv is written by dichotomy_rescaled.py. Writes
logs/revision/inventory_stored_tables.log.
"""
import os, re, sys, inspect, importlib
import pandas as pd

PROJ = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
CODE = os.path.join(PROJ, 'code'); sys.path.insert(0, CODE)
out = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

# 1. every stored table whose path mentions the dichotomy sweep
say('===== stored tables =====')
cands = []
for root, _, files in os.walk(os.path.join(PROJ, 'results')):
    for fn in files:
        if fn.endswith('.csv'):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, PROJ)
            try:
                head = pd.read_csv(p, nrows=3)
            except Exception as e:
                say(f'{rel}: unreadable ({e!r})'); continue
            say(f'{rel}: {os.path.getsize(p)} bytes, columns {list(head.columns)}')
            if 'dichotomy' in rel.lower():
                cands.append(p)

# 2. the instances in the dichotomy table(s)
for p in cands:
    df = pd.read_csv(p)
    say(f'\n===== {os.path.relpath(p, PROJ)}: {len(df)} rows =====')
    say(df.head(8).to_string())
    inst_cols = [c for c in df.columns if c.lower() in
                 ('family', 'fam', 'kind', 'regime', 'instance', 'name', 'h', 'w', 'n', 'grid',
                  'r', 'p', 'p_adv', 'hz', 'retreat', 'usable')]
    say('instance columns found:', inst_cols)
    if inst_cols:
        inst = df[inst_cols].drop_duplicates().sort_values(inst_cols).reset_index(drop=True)
        say(f'{len(inst)} distinct instances:')
        say(inst.to_string())
    for c in ('k', 'T', 'eta'):
        if c in df.columns:
            say(f'distinct {c}:', sorted(df[c].dropna().unique().tolist())[:40])

# 3. how the sweep built its instances and solved them
def show(modname, names):
    try:
        m = importlib.import_module(modname)
    except Exception as e:
        say(f'[{modname}] import failed: {e!r}'); return
    for n in names:
        f = getattr(m, n, None)
        say(f'\n===== {modname}.{n} =====')
        try:
            say(inspect.getsource(f) if f is not None else '   (not found)')
        except Exception as e:
            say(f'   (no source: {e!r})')

show('sparse', ['chain_required'])
show('tau', ['tau'])
show('e1_chain', ['build_chain', 'required_S', 'violation_prob'])

say('\n===== where wide_chain, the sweep driver and the dichotomy table are written =====')
pat = re.compile(r'def wide_chain|def grid_r|dichotomy|run\.frame|usable|chain_required\(')
for root in (CODE, os.path.join(PROJ, 'scripts')):
    if not os.path.isdir(root): continue
    for fn in sorted(os.listdir(root)):
        if not fn.endswith('.py'): continue
        lines = open(os.path.join(root, fn), errors='replace').read().split('\n')
        hits = [i for i, l in enumerate(lines) if pat.search(l)]
        if hits:
            say(f'\n--- {os.path.basename(root)}/{fn} ---')
            for i in hits[:12]:
                say(f'{i+1:5d}: {lines[i].rstrip()[:170]}')

# the full text of the first script that defines wide_chain, and of runner.py's top
for root in (os.path.join(PROJ, 'scripts'), CODE):
    done = False
    for fn in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        src = open(os.path.join(root, fn), errors='replace').read() if fn.endswith('.py') else ''
        if 'def wide_chain' in src:
            say(f'\n===== full source: {os.path.basename(root)}/{fn} =====')
            say(src[:6000]); done = True; break
    if done: break
rp = os.path.join(CODE, 'runner.py')
if os.path.exists(rp):
    say('\n===== code/runner.py (first 200 lines) =====')
    say('\n'.join(open(rp, errors='replace').read().split('\n')[:200]))

os.makedirs(os.path.join(PROJ, 'logs', 'revision'), exist_ok=True)
open(os.path.join(PROJ, 'logs', 'revision', 'inventory_stored_tables.log'), 'w').write('\n'.join(out))
say('\nsaved logs/revision/inventory_stored_tables.log')

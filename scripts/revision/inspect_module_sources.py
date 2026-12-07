"""Print how the repository builds d and mu for grid instances and how its code calls required_S.

Read-only: prints the source of the builders and call sites that propA3_k3_threshold.py
follows. Writes logs/revision/inspect_module_sources.log.
"""
import os, re, sys, inspect, importlib

PROJ = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
CODE = os.path.join(PROJ, 'code')
sys.path.insert(0, CODE)
out = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

def show(modname, names):
    try:
        m = importlib.import_module(modname)
    except Exception as e:
        say(f'[{modname}] import failed: {e!r}'); return
    for n in names:
        f = getattr(m, n, None)
        say(f'\n===== {modname}.{n} =====')
        if f is None:
            say('   (not found)'); continue
        try:
            say(inspect.getsource(f))
        except Exception as e:
            say(f'   (no source: {e!r})')

show('section6_4_three_action', ['grid_r', '_distances_grid', 'slopes'])
show('arrival_time_and_window', ['tau'])
show('section6_4_normalised_gate', ['slopes', 'viol_opt'])
show('gatelib', ['required_S'])

# Every call site of required_S / grid_r / tau, with three lines of context, so the way d, mu and U are built for a grid is visible.
say('\n===== call sites =====')
pat = re.compile(r'required_S\(|grid_r\(|_distances_grid\(|\btau\(|\bmu\s*=|\bd\s*=')
for root in (CODE, os.path.join(PROJ, 'scripts')):
    if not os.path.isdir(root):
        continue
    for fn in sorted(os.listdir(root)):
        if not fn.endswith('.py'):
            continue
        lines = open(os.path.join(root, fn), errors='replace').read().split('\n')
        hits = [i for i, l in enumerate(lines) if pat.search(l) and not l.lstrip().startswith('def ')]
        if not hits:
            continue
        say(f'\n--- {os.path.basename(root)}/{fn} ---')
        for i in hits[:25]:
            say(f'{i+1:5d}: {lines[i].rstrip()[:160]}')

os.makedirs(os.path.join(PROJ, 'logs', 'revision'), exist_ok=True)
with open(os.path.join(PROJ, 'logs', 'revision', 'inspect_module_sources.log'), 'w') as f:
    f.write('\n'.join(out))
say('\nsaved logs/revision/inspect_module_sources.log')

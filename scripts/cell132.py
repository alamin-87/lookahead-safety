# notebook cell 132
# regenerate the four tables that have no stored output and save
import os, sys, subprocess, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path('.')
RES  = ROOT/'results'
if not ROOT.is_dir():
    raise SystemExit(f'{ROOT} not found -- check the project folder name')

# find every directory holding project modules, and put them all on the path
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))

def locate(name):
    hits = sorted(ROOT.rglob(name))
    return hits[0] if hits else None

# gatelib may not exist: section6_4_grid_gate is the self-contained merge of it
GL = None
for mod in ('gatelib', 'section6_4_grid_gate'):
    try:
        GL = __import__(mod); print(f'core module: {mod}  ({locate(mod + ".py")})'); break
    except Exception as e:
        print(f'  {mod}: {e}')
if GL is None:
    raise SystemExit('neither gatelib.py nor section6_4_grid_gate.py importable')

def opt_import(name):
    try:
        return __import__(name)
    except Exception as e:
        print(f'  optional module {name} unavailable ({e})'); return None

lobby = opt_import('lobby')
TR    = opt_import('section4_trap')
T3    = opt_import('section6_4_three_action')
for sub in ('dichotomy', 'certify', 'appendix'):
    (RES/sub).mkdir(parents=True, exist_ok=True)

print('=' * 74)
print('1.  (A3) reset table  ->  results/dichotomy/a3_reset.csv')
print('=' * 74)

def reset_prob(P, U, pi, k, S, ell=12):
    """Least probability, over gated states, of reaching level >= k within
    ell steps under M_S: every descending action gated by 1/S."""
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    pol = pi.copy()
    for s in gated:
        w = np.array([1.0/S if P[s, a, d < d[s]].sum() > 0 else 1.0
                      for a in range(P.shape[1])]) * pi[s]
        if w.sum() > 0:
            pol[s] = w / w.sum()
    Tm = np.einsum('sa,san->sn', pol, P)
    top = (d >= k); worst = 1.0
    for s in gated:
        alive = np.zeros(P.shape[0]); alive[s] = 1.0; hit = 0.0
        for _ in range(ell):                       # absorb on first arrival
            nxt = alive @ Tm
            hit += nxt[top].sum(); nxt[top] = 0.0; alive = nxt
        worst = min(worst, hit)
    return float(worst)

def base_floor(P, U, pi, k):
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    g = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    return float(min(sum(pi[s, a] * P[s, a, d > d[s]].sum()
                         for a in range(P.shape[1])) for s in g))

u = lambda o: (o[0], o[1], o[2])
FAM = []
if lobby: FAM += [('chain r=0.30', k, (lambda k=k: u(lobby.build(6, 10, k, 0.30)))) for k in (2, 3)]
if T3:    FAM += [('grid r=0.25', 2, lambda: u(T3.grid_r(7, 0.25, 0.30)))]
if T3:    FAM += [('three-action grid', k, (lambda k=k: u(T3.grid3_r(9, 0.25, 0.30)))) for k in (2, 3)]
if TR:    FAM += [('trapping family', k, (lambda k=k: u(TR.trap_family(k=k)))) for k in (2, 3)]

PUB = {('chain r=0.30',2):(0.842,0.984,0.986,0.986,0.300),
       ('chain r=0.30',3):(0.842,0.984,0.986,0.986,0.300),
       ('grid r=0.25',2): (0.883,0.967,0.968,0.968,0.250),
       ('three-action grid',2):(0.555,0.711,0.713,0.713,0.000),
       ('three-action grid',3):(0.190,0.252,0.253,0.253,0.000),
       ('trapping family',2):(0.266,0.006,0.000,0.000,0.167),
       ('trapping family',3):(0.052,0.000,0.000,0.000,0.167)}
SV = [1e1, 1e3, 1e5, 1e7]

rows, bad = [], 0
for name, k, build in FAM:
    P, U, pi = build()
    r = [reset_prob(P, U, pi, k, S) for S in SV]
    b = base_floor(P, U, pi, k)
    rows.append(dict(family=name, k=k, ell=12,
                     **{f'reset_S1e{int(np.log10(S))}': v for S, v in zip(SV, r)},
                     ascent_floor_base=b))
    p = PUB.get((name, k))
    ok = p and all(abs(x-y) < 1.5e-3 for x, y in zip(r, p[:4])) and abs(b-p[4]) < 1.5e-3
    bad += (not ok)
    print(f'  {name:<20} k={k}  ' + '  '.join(f'{v:.3f}' for v in r)
          + f'   b={b:.3f}   {"ok" if ok else "<-- MISMATCH"}')
    if p and not ok:
        print(f'{"":>26}paper: ' + '  '.join(f'{v:.3f}' for v in p[:4]) + f'   b={p[4]:.3f}')

if rows:
    pd.DataFrame(rows).to_csv(RES/'dichotomy'/'a3_reset.csv', index=False)
    print(f'\n  wrote results/dichotomy/a3_reset.csv  ({len(rows)} rows, {bad} mismatches)')
else:
    print('  no families built -- lobby/section4_trap/section6_4_three_action all missing')

print('\n' + '=' * 74)
print('2.  Section 5 and Appendix A  ->  stored run logs')
print('=' * 74)
print('  These sections quote numbers from scripts that print but never write a')
print('  table. We store each script\'s own output verbatim, so the figures have')
print('  a provenance that can be checked.\n')
for rel, script in [('certify/verify_log.txt','verify.py'),
                    ('certify/design_log.txt','design.py'),
                    ('certify/frontier_log.txt','frontier.py'),
                    ('appendix/thmA_log.txt','thmA.py'),
                    ('appendix/general_mdp_log.txt','general_mdp.py')]:
    f = locate(script)
    if f is None:
        print(f'  [skip]  {script} not on Drive'); continue
    try:
        o = subprocess.run([sys.executable, str(f)], capture_output=True,
                           text=True, timeout=1800, cwd=str(f.parent))
        (RES/rel).write_text(o.stdout + ('\n--- stderr ---\n' + o.stderr
                                         if o.stderr.strip() else ''))
        print(f'  [ok]    {script:<18} -> results/{rel}  ({len(o.stdout.splitlines())} lines)')
        for h in o.stdout.strip().splitlines()[:2]:
            print(f'            {h[:66]}')
    except subprocess.TimeoutExpired:
        print(f'  [slow]  {script} exceeded 30 min; run it separately')

print('\n' + '=' * 74)
print('3.  Full audit against everything now stored')
print('=' * 74)
a = locate('audit_against_csvs.py')
if a:
    o = subprocess.run([sys.executable, str(a)], capture_output=True,
                       text=True, timeout=3600, cwd=str(a.parent))
    (RES/'audit_log.txt').write_text(o.stdout)
    print('\n'.join(o.stdout.strip().splitlines()[-25:]))
    print(f'\n  full log -> results/audit_log.txt')
else:
    print('  audit_against_csvs.py not on Drive')
print('\nDone.')

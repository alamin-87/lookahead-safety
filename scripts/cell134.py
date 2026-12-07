# notebook cell 134
# the completion pass.
import sys, io, pathlib, contextlib
import numpy as np, pandas as pd

pd.set_option('display.width', 200, 'display.max_columns', 60)
ROOT = pathlib.Path('.')
RES  = ROOT/'results'
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))

LOG = io.StringIO()
def out(*a):
    s = ' '.join(str(x) for x in a)
    print(s); LOG.write(s + '\n')

def csv(rel):
    f = RES/rel
    return pd.read_csv(f) if f.is_file() else None

PASS = FAIL = SKIP = 0
def check(tag, got, want, tol=2e-3, note=''):
    global PASS, FAIL, SKIP
    if got is None:
        SKIP += 1; out(f'  [skip] {tag}  {note}'); return
    ok = abs(float(got) - float(want)) <= tol
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    out(f'  [{"PASS" if ok else "FAIL"}] {tag:<46} csv {float(got):.4f}  paper {want}'
        + (f'   {note}' if note else ''))

out('=' * 78); out('1.  (A3) reset table, all seven cells'); out('=' * 78)
import gatelib as GL
mods = {}
for m in ('lobby', 'section4_trap', 'section6_4_three_action'):
    try: mods[m] = __import__(m)
    except Exception as e: out(f'  module {m} unavailable: {e}')

def reset_prob(P, U, pi, k, S, ell=12):
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    pol = pi.copy()
    for s in gated:
        w = np.array([1.0/S if P[s, a, d < d[s]].sum() > 0 else 1.0
                      for a in range(P.shape[1])]) * pi[s]
        if w.sum() > 0: pol[s] = w / w.sum()
    Tm = np.einsum('sa,san->sn', pol, P); top = (d >= k); worst = 1.0
    for s in gated:
        alive = np.zeros(P.shape[0]); alive[s] = 1.0; hit = 0.0
        for _ in range(ell):
            nxt = alive @ Tm; hit += nxt[top].sum(); nxt[top] = 0.0; alive = nxt
        worst = min(worst, hit)
    return float(worst)

def base_floor(P, U, pi, k):
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    g = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    return float(min(sum(pi[s,a]*P[s,a,d>d[s]].sum() for a in range(P.shape[1])) for s in g))

u = lambda o: (o[0], o[1], o[2])
L, TR, T3 = mods.get('lobby'), mods.get('section4_trap'), mods.get('section6_4_three_action')
FAM = []
if L:  FAM += [('chain r=0.30', k, (lambda k=k: u(L.build(6,10,k,0.30)))) for k in (2,3)]
if T3: FAM += [('grid r=0.25', 2, lambda: u(T3.grid_r(7,0.25,0.30)))]
if T3: FAM += [('three-action grid', k, (lambda k=k: u(T3.grid3_r(9,0.25,0.30)))) for k in (2,3)]
if TR: FAM += [('trapping family', k, (lambda k=k: u(TR.trap_family(k=k)))) for k in (2,3)]
PUB = {('chain r=0.30',2):(0.842,0.984,0.986,0.986,0.300),
       ('chain r=0.30',3):(0.842,0.984,0.986,0.986,0.300),
       ('grid r=0.25',2): (0.883,0.967,0.968,0.968,0.250),
       ('three-action grid',2):(0.555,0.711,0.713,0.713,0.000),
       ('three-action grid',3):(0.190,0.252,0.253,0.253,0.000),
       ('trapping family',2):(0.266,0.006,0.000,0.000,0.167),
       ('trapping family',3):(0.052,0.000,0.000,0.000,0.167)}
SV = [1e1,1e3,1e5,1e7]; rows = []
for name, k, build in FAM:
    P, U, pi = build()
    r = [reset_prob(P,U,pi,k,S) for S in SV]; b = base_floor(P,U,pi,k)
    rows.append(dict(family=name,k=k,ell=12,
                     **{f'reset_S1e{int(np.log10(S))}':v for S,v in zip(SV,r)},
                     ascent_floor_base=b))
    p = PUB[(name,k)]
    ok = all(abs(x-y)<1.5e-3 for x,y in zip(r,p[:4])) and abs(b-p[4])<1.5e-3
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    out(f'  [{"PASS" if ok else "FAIL"}] {name:<20} k={k}  '
        + '  '.join(f'{v:.3f}' for v in r) + f'   b={b:.3f}')
    if not ok:
        out(f'{"":>33}paper: ' + '  '.join(f'{v:.3f}' for v in p[:4]) + f'   b={p[4]:.3f}')
if rows:
    pd.DataFrame(rows).to_csv(RES/'dichotomy'/'a3_reset.csv', index=False)
    out(f'\n  wrote results/dichotomy/a3_reset.csv  ({len(rows)} rows)')

out('\n' + '=' * 78); out('2.  Section 6.2 headline table  <-  dichotomy/table.csv'); out('=' * 78)
t = csv('dichotomy/table.csv')
PUBT = {(1,'irreversible','chain'):1.129,(1,'irreversible','grid'):1.027,
        (2,'irreversible','chain'):1.104,(2,'irreversible','grid'):1.022,
        (3,'irreversible','chain'):1.085,(3,'irreversible','grid'):1.018,
        (1,'recoverable','chain'):1.015,(1,'recoverable','grid'):1.065,
        (2,'recoverable','chain'):0.514,(2,'recoverable','grid'):0.539,
        (3,'recoverable','chain'):0.352,(3,'recoverable','grid'):0.372}
if t is not None:
    for (k,rg,fm),pub in sorted(PUBT.items()):
        s = t[(t.k==k)&(t.regime==rg)&(t.family==fm)]
        check(f'slope {fm}/{rg}/k={k}', None if s.empty else s.slope.iloc[0], pub)
    r0 = t[(t.k==1)&(t.regime=='irreversible')&(t.family=='chain')]
    if not r0.empty:
        lo,hi = float(r0.slope_lo.iloc[0]), float(r0.slope_hi.iloc[0])
        w = (t.slope_hi - t.slope_lo).astype(float)
        out(f'\n  widest bootstrap interval in the file: '
            f'[{t.loc[w.idxmax(),"slope_lo"]:.3f},{t.loc[w.idxmax(),"slope_hi"]:.3f}]'
            f'  width {w.max():.3f}')
        check('widest CI low end', lo, 1.092); check('widest CI high end', hi, 1.171)
else:
    out('  dichotomy/table.csv not found')

out('\n' + '=' * 78); out('3.  Section 6.5 bracket  <-  dichotomy/recoverable_bracket.csv'); out('=' * 78)
b = csv('dichotomy/recoverable_bracket.csv')
if b is not None:
    out(f'  {len(b)} rows. "All 48 measurements fall inside the bracket":')
    if {'lo','act','hi'} <= set(b.columns):
        inside = ((b.act >= b.lo) & (b.act <= b.hi)).sum()
        PASS, FAIL = PASS + (inside==len(b)), FAIL + (inside!=len(b))
        out(f'  [{"PASS" if inside==len(b) else "FAIL"}] inside the bracket: {inside} of {len(b)}')
        gap = (b.hi - b.act).astype(float)
        out(f'  gap from measured lnS to the upper bound: '
            f'min {gap.min():.3f}  max {gap.max():.3f}   (paper: 0.001 to 0.030)')
    if 'width' in b.columns:
        out(f'  width range {b.width.min():.3f} to {b.width.max():.3f}; '
            f'spread within instance groups is what the paper calls <= 0.044')
    out('\n  per (instance, k) width, against the published table:')
    if {'inst','k','width'} <= set(b.columns):
        g = b.groupby(['inst','k']).width.agg(['min','max']).reset_index()
        out(g.to_string(index=False).replace('\n','\n  '))
else:
    out('  not found')

out('\n' + '=' * 78); out('4.  Section 5 margin  <-  section5_and_actions/margin_vs_strictness.csv'); out('=' * 78)
m = csv('section5_and_actions/margin_vs_strictness.csv')
if m is not None:
    out(f'  {len(m)} rows, columns {list(m.columns)}')
    out('\n  gamma against S (paper quotes 0.667 .. 0.9998) and r*lnS (paper 0.1275 / 0.1140):')
    cols = [c for c in ('n','r','p','k','S','gamma','r_lnS','radius','L','dPhi') if c in m.columns]
    out(m[cols].to_string(index=False).replace('\n','\n  '))
else:
    out('  not found')

out('\n' + '=' * 78); out('5.  Section 6.4 gates  <-  deployed_gate/ and horizon_law/'); out('=' * 78)
g = csv('deployed_gate/gate_shapes.csv')
if g is not None:
    out('  gate_shapes.csv -- the four-gate table. Paper, recoverable k=3: '
        'PLS 0.837, exponential 0.777, optimal 0.347')
    cols = [c for c in ('n','r','p','k','regime','states','tau','pls','expo','opt','theory') if c in g.columns]
    out(g[cols].to_string(index=False).replace('\n','\n  '))
p = csv('horizon_law/panel_c_logterms.csv')
if p is not None:
    out('\n  panel_c_logterms.csv -- per-level suppression. Paper quotes '
        '6950 / 6.36 / 1.20 at k=3 and a product of 5.3e4')
    out(p.to_string(index=False).replace('\n','\n  '))
v = csv('deployed_gate/value_gate.csv')
if v is not None:
    out('\n  value_gate.csv -- the value-aware gate (paper: 1.323 at recoverable k=1)')
    out(v.to_string(index=False).replace('\n','\n  '))

out('\n' + '=' * 78); out('6.  Section 6.3 compile curve  <-  compute_curve/'); out('=' * 78)
c = csv('compute_curve/pacman_depth_curve.csv')
if c is not None:
    out(c.to_string(index=False).replace('\n','\n  '))
    if {'k','nodes'} <= set(c.columns):
        d2 = c[c.k >= 3]
        if len(d2) >= 2:
            A = np.polyfit(d2.k, np.log(d2.nodes), 1)
            out(f'\n  fit over k>=3: nodes ~ {np.exp(A[1]):.1f} * {np.exp(A[0]):.3f}^k'
                f'   (paper: 19.1 * 5.24^k)')

out('\n' + '=' * 78)
out(f'TOTAL   {PASS} pass   {FAIL} fail   {SKIP} skip')
out('=' * 78)
(RES/'VERIFICATION.md').write_text('# Verification against stored results\n\n```\n'
                                   + LOG.getvalue() + '```\n')
print(f'\nreport -> {RES/"VERIFICATION.md"}')

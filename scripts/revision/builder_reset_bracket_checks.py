"""Three provenance checks from the repository's own code and stored tables.

A. Which chain builder (e1_chain or wide_chain) reproduces the stored slopes of Section 6.2.
B. The (A3) reset probability of Section 6.7 on the Section 6.2 chain, next to the
   lobby.build chain behind the published row.
C. Section 6.5: the A/k + B fit per instance, in file order, from the stored bracket table.
Writes results/checks/*.csv and logs/revision/builder_reset_bracket_checks.txt.
"""
import os, sys, time
import numpy as np, pandas as pd

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
sys.path.insert(0, os.path.join(REPO, 'code'))
import e1_chain as E
import gatelib as GL
import lobby

LOG = os.path.join(REPO, 'logs', 'revision', 'builder_reset_bracket_checks.txt')
OUT = os.path.join(REPO, 'results', 'checks'); os.makedirs(OUT, exist_ok=True)
_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); _lines.append(s)

HOLD, ADVANCE = 0, 1
def wide_chain(H, W, r, p_adv):          # copied verbatim from scripts/cell084.py
    nS = H + W; P = np.zeros((nS, 2, nS)); lob = list(range(W)); entry = W
    for w in lob:
        others = [x for x in lob if x != w] or [w]
        P[w, HOLD, others] = 1.0/len(others)
        P[w, ADVANCE, entry] += p_adv
        P[w, ADVANCE, others] += (1-p_adv)/len(others)
    for j in range(H-1):
        i = W + j; prev = (i-1) if j > 0 else lob[0]
        P[i, HOLD, i] = 1-r; P[i, HOLD, prev] += r
        P[i, ADVANCE, i+1] = p_adv; P[i, ADVANCE, i] = max(0, 1-p_adv-r)
        P[i, ADVANCE, prev] += r; P[i, ADVANCE] /= P[i, ADVANCE].sum()
    P[nS-1, :, :] = 0.0
    return P, {nS-1}, np.tile(np.array([0.5, 0.5]), (nS, 1))

def req_lnS(P, U, pi, k, T, eta=1e-3, lo=0.0, hi=32.0, iters=45):
    """ln of the least strictness at which the optimal blind-identity mechanism meets eta (bisection on ln S)."""
    d = GL.distances(P, U); mu = np.zeros(P.shape[0]); mu[0] = 1.0
    mdp = GL.compile_mdp(P, U)
    v = lambda lnS: GL.viol_opt(P, U, pi, d, k, float(np.exp(lnS)), mu, T, mdp)
    if v(hi) > eta: return np.inf
    if v(lo) <= eta: return 0.0
    for _ in range(iters):
        mid = 0.5*(lo+hi)
        if v(mid) > eta: lo = mid
        else: hi = mid
    return hi

# A. builder check
say('='*78); say('A. Which builder reproduces the stored 6.2 chain slopes (k=1,2,3, slope over T=2000->4000, eta=1e-3)'); say('='*78)
inst = pd.read_csv(os.path.join(REPO, 'results', 'dichotomy_instances.csv'))
cells_path = os.path.join(REPO, 'results', 'dichotomy', 'cells.csv')
cells = pd.read_csv(cells_path) if os.path.exists(cells_path) else None
if cells is not None:
    say('stored results/dichotomy/cells.csv columns:', list(cells.columns))
    say(cells.head(8).to_string(index=False))
ch = inst[inst['fam'] == 'chain']
pick = pd.concat([ch[ch['regime'] == 'recoverable'].iloc[[0, 7, 15, 28]],
                  ch[ch['regime'] == 'irreversible'].iloc[[0, 26]]])
say('\ninstances checked:'); say(pick.to_string(index=False))
rows = []
for _, c in pick.iterrows():
    H, W, r, p = int(c['H']), int(c['W']), float(c['r']), float(c['p'])
    for k in (1, 2, 3):
        t0 = time.time()
        res = dict(regime=c['regime'], H=H, W=W, r=r, p=p, k=k)
        for name, build in (('e1_chain', lambda: E.build_chain(H, r, p, 0.5)),
                            ('wide_chain', lambda: wide_chain(H, W, r, p))):
            P, U, pi = build()
            a, b = req_lnS(P, U, pi, k, 2000), req_lnS(P, U, pi, k, 4000)
            res[f'slope_{name}'] = (b - a) / np.log(2)
        rows.append(res)
        say(f"  {c['regime']:>12} H={H} W={W} r={r:.2f} p={p:.2f} k={k}:  "
            f"e1_chain {res['slope_e1_chain']:.4f}   wide_chain {res['slope_wide_chain']:.4f}   ({time.time()-t0:.0f}s)")
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'builder_check.csv'), index=False)
say('  -> compare with the stored per-instance slopes printed above (match on H, W, r, p, k)')

# B. (A3) reset on the 6.2 chain
say('\n' + '='*78); say('B. (A3) reset probability, ell=12, min over gated states, under M_S'); say('='*78)
def reset_prob(P, U, pi, k, S, ell=12):          # same definition as colab_cell_3_verify_all.py
    d = GL.distances(P, U); _, inU = GL._PU_inU(P, U)
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    pol = pi.copy()
    for s in gated:
        w = np.array([1.0/S if P[s, a, d < d[s]].sum() > 0 else 1.0 for a in range(P.shape[1])]) * pi[s]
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
    return float(min(sum(pi[s, a]*P[s, a, d > d[s]].sum() for a in range(P.shape[1])) for s in g))
SV = [10.0, 1e3, 1e5, 1e7]
brows = []
r30 = ch[(ch['regime'] == 'recoverable') & (np.isclose(ch['r'], 0.30))]
say('6.2 chain instances at r=0.30:'); say(r30.to_string(index=False))
cases = [('lobby.build(W=6,H=10) [current 6.7 row]', lambda k: lobby.build(W=6, H=10, k=k, r=0.30)[:3])]
for _, c in r30.iterrows():
    H, W, p = int(c['H']), int(c['W']), float(c['p'])
    cases.append((f'wide_chain(H={H},W={W},r=0.30,p={p:.2f}) [6.2]', lambda k, H=H, W=W, p=p: wide_chain(H, W, 0.30, p)))
for name, build in cases:
    for k in (2, 3):
        P, U, pi = build(k)
        rs = [reset_prob(P, U, pi, k, S) for S in SV]
        b = base_floor(P, U, pi, k)
        brows.append(dict(case=name, k=k, **{f'S={S:g}': v for S, v in zip(SV, rs)}, base_floor=b))
        say(f'  {name:<48} k={k}  reset ' + '  '.join(f'{v:.3f}' for v in rs) + f'   base floor {b:.3f}')
pd.DataFrame(brows).to_csv(os.path.join(OUT, 'a3_reset_wide_chain.csv'), index=False)

# C. 6.5 A/k+B fit
say('\n' + '='*78); say('C. Section 6.5: W(k) = A/k + B per instance, file order'); say('='*78)
bf = pd.read_csv(os.path.join(REPO, 'results', 'dichotomy', 'recoverable_bracket_published.csv'))
crow = []
for inst_name in bf['inst'].drop_duplicates():
    g = bf[bf['inst'] == inst_name]
    w2, w3 = g[g['k'] == 2]['width'].mean(), g[g['k'] == 3]['width'].mean()
    A = (w2 - w3) / (1/2 - 1/3); B = w2 - A/2
    lnkq = float(np.log(g['kappa'] / g['qhat']).mean())
    rho_maxT = g[g['T'] == g['T'].max()]['rho'].mean()
    crow.append(dict(inst=inst_name, A=A, B=B, ln_kappa_over_qhat=lnkq, A_minus_ln4=A - np.log(4),
                     rho_at_maxT=rho_maxT, ln4_minus_ln1mrho=np.log(4) - np.log(1 - rho_maxT)))
cdf = pd.DataFrame(crow); say(cdf.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
cdf.to_csv(os.path.join(OUT, 'bracket_AB_fit.csv'), index=False)

open(LOG, 'w').write('\n'.join(_lines) + '\n')
print(f'\nsaved to {LOG}')

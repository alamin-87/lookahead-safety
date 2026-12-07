"""Appendix E.3: the level-1 multiplier on the two-action and three-action 9x9 grids.

Multiplies the bang-bang rule's suppression at level 1 by 1, 10 and 1000
(r = 0.25, p_adv = 0.30, T = 1000 -> 2000, eta = 1e-3). Before measuring, the
two-action optimum must reproduce Table 14 and the three-action bang-bang rule
Table 16 at factor 1. Writes results/revision/level1_multiplier.csv and
logs/revision/level1_multiplier.txt.
"""
NAME = 'level1_multiplier'
# shared by the revision scripts: paths, logging, the dichotomy_rescaled.py solver and the instance builders
import os, sys, ast, json, time, hashlib, math
from collections import deque
import numpy as np, pandas as pd

PROJ = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
if not os.path.isdir(PROJ):
    raise FileNotFoundError(f'repository not found at {PROJ}: set LS_PROJ to the repository root')
sys.path.insert(0, os.path.join(PROJ, 'code'))
import e1_chain as E                        # noqa: E402  (code/e1_chain.py; must exist)
import gatelib as GL                        # noqa: E402  (code/gatelib.py; must exist)
try:
    import section6_4_three_action as T3    # only used as one more grid_r candidate, as in dichotomy_rescaled.py
except Exception:
    T3 = None

RES = os.path.join(PROJ, 'results'); CHK = os.path.join(RES, 'revision'); LOGD = os.path.join(PROJ, 'logs', 'revision')
os.makedirs(CHK, exist_ok=True); os.makedirs(LOGD, exist_ok=True)
CSV_OUT = os.path.join(CHK, NAME + '.csv')
TXT_OUT = os.path.join(LOGD, NAME + '.txt')
_LOGF = open(TXT_OUT, 'a')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); _LOGF.write(s + '\n'); _LOGF.flush()
say(f'\n===== {NAME} start {time.ctime()} =====')

def require(rel):
    """Absolute path of a stored file; stops the cell if the file is missing."""
    p = os.path.join(PROJ, rel)
    if not os.path.exists(p):
        say(f'MISSING REQUIRED FILE: {rel}')
        raise FileNotFoundError(f'{p} is missing. It is written by code/dichotomy_rescaled.py or by the '
                                f'Section 6.2/6.5 sweeps; this cell cannot run without it.')
    return p

def read_csv_req(rel, need=()):
    df = pd.read_csv(require(rel))
    say(f'read {rel}: {len(df)} rows, columns {list(df.columns)}')
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise KeyError(f'{rel} lacks columns {miss}; columns are {list(df.columns)}')
    return df

FIXED_TS = [500, 1000, 2000, 4000]       # Section 6.2 main table
MULTS    = [20, 40, 80, 160]             # Section 6.2 arrival-time table
ETA      = 1e-3
T_CAP    = 400_000                       # dichotomy_rescaled.py's cap on the largest horizon
LNS_MAX  = 40.0
REB_TOL  = 0.01

# solver, verbatim from dichotomy_rescaled.py
def prep(P, U, pi, k):
    nS, nA, _ = P.shape
    Ul = sorted(U)
    d = np.asarray(GL.distances(P, U))
    inU = np.zeros(nS, bool); inU[Ul] = True
    blind = (d > k) & ~inU
    gated = (d >= 1) & (d <= k) & ~inU
    Pr = P.reshape(nS * nA, nS)
    if nS > 30:                                 # grids: ~5 successors per row
        from scipy import sparse
        Pr = sparse.csr_matrix(Pr)
    return dict(nS=nS, nA=nA, Pr=Pr, PU=P[:, :, Ul].sum(-1),
                pi=pi, d=d, blind=blind, gated=gated, inU=inU,
                pig=pi[gated], PUg=None)

def viol_batch(M, mu, Ts, lnS_per_T):
    """Least violation probability over the class, for each T in Ts and each
    lnS in lnS_per_T[T]; one backward pass of max(Ts) steps."""
    nS, nA = M['nS'], M['nA']
    cols, slices = [], {}
    for T in Ts:
        a = len(cols); cols += list(lnS_per_T[T]); slices[T] = (a, len(cols))
    S = np.exp(np.array(cols)); B = len(S); invS = 1.0 / S
    V = np.zeros((nS, B)); out = {}
    bl, ga, pi = M['blind'], M['gated'], M['pi']
    pig = pi[ga][:, :, None]                                   # (G, nA, 1)
    PU = M['PU'][:, :, None]
    Tmax = max(Ts); want = set(Ts)
    for t in range(1, Tmax + 1):
        Q = PU + (M['Pr'] @ V).reshape(nS, nA, B)
        Vn = np.zeros((nS, B))
        Vn[bl] = np.einsum('sa,sab->sb', pi[bl], Q[bl])
        Qg = Q[ga]                                             # (G, nA, B)
        order = np.argsort(Qg, axis=1)
        Qs = np.take_along_axis(Qg, order, axis=1)
        ps = np.take_along_axis(np.broadcast_to(pig, Qg.shape), order, axis=1)
        cn, cd = np.cumsum(ps * Qs, axis=1), np.cumsum(ps, axis=1)
        tn, td = cn[:, -1:, :], cd[:, -1:, :]
        num = cn + (tn - cn) * invS; den = cd + (td - cd) * invS
        Vn[ga] = (num / den).min(axis=1)
        V = Vn
        if t in want:
            a, b = slices[t]; out[t] = (mu @ V)[a:b]
    return out

def required_lnS(M, mu, Ts, eta=ETA, n=32, passes=3, lo0=0.0, hi0=LNS_MAX):
    """ln of the least S with violation <= eta, per T (0 if S=1 suffices,
    inf if even S = e^LNS_MAX does not).
    Verbatim from dichotomy_rescaled.py except that the starting bracket [lo0, hi0] is a parameter
    (defaults = dichotomy_rescaled.py's). Use required_lnS_near() for a narrowed bracket."""
    lo = {T: (lo0[T] if isinstance(lo0, dict) else lo0) for T in Ts}
    hi = {T: (hi0[T] if isinstance(hi0, dict) else hi0) for T in Ts}; res = {}
    live = list(Ts)
    for p in range(passes):
        grids = {T: np.linspace(lo[T], hi[T], n) for T in live}
        v = viol_batch(M, mu, live, grids)
        nxt = []
        for T in live:
            g, vv = grids[T], v[T]
            ok = np.nonzero(vv <= eta)[0]
            if p == 0 and vv[0] <= eta: res[T] = 0.0; continue
            if len(ok) == 0:
                if p == 0: res[T] = np.inf; continue
                i = len(g) - 1                                 # numerical edge: keep upper end
            else:
                i = ok[0]
            if i == 0: res[T] = g[0]; continue
            lo[T], hi[T] = g[i - 1], g[i]
            if p == passes - 1:                                # log-linear interpolation
                a, b = np.log(max(vv[i - 1], 1e-300)), np.log(max(vv[i], 1e-300))
                f = (np.log(eta) - a) / (b - a) if b != a else 1.0
                res[T] = g[i - 1] + min(max(f, 0.0), 1.0) * (g[i] - g[i - 1])
            else:
                nxt.append(T)
        live = nxt
    return [res[T] for T in Ts]

def required_lnS_near(M, mu, Ts, lo, hi, passes=2):
    """required_lnS on a narrowed per-T bracket (2 passes of 32 points over a bracket of width
    <= ~2.5 gives the same ~1e-3 grid as dichotomy_rescaled.py's 3 passes over [0, 40], before the same
    log-linear interpolation). Any T whose answer falls outside its bracket is redone with
    dichotomy_rescaled.py's full bracket and 3 passes."""
    got = required_lnS(M, mu, Ts, passes=passes, lo0=lo, hi0=hi)
    bad = [T for T, x in zip(Ts, got) if (x == 0.0) or (not np.isfinite(x))]
    if bad:
        say(f'      bracket missed at T={bad}; redoing with the full bracket')
        full = dict(zip(bad, required_lnS(M, mu, bad)))
        got = [full.get(T, x) for T, x in zip(Ts, got)]
    return got

def arrival_time(M, mu, P, pi):
    """Expected steps from the start state to the gated region, base policy
    (the computation of code/tau.py and arrival_time_and_window.tau)."""
    Pb = np.einsum('sa,sat->st', pi, P); idx = np.nonzero(M['blind'])[0]
    s0 = int(np.argmax(mu))
    if s0 not in idx: return float('nan')
    A = np.eye(len(idx)) - Pb[np.ix_(idx, idx)]
    t = np.linalg.solve(A, np.ones(len(idx)))
    return float(t[list(idx).index(s0)])

def checks(M):
    """The two assertions of Section 6.1: non-empty blind region, and a hold
    action ((A1)) at every gated state."""
    if not M['blind'].any(): return 'blind region empty'
    Pr = M['Pr'].toarray() if hasattr(M['Pr'], 'toarray') else M['Pr']
    d, P = M['d'], Pr.reshape(M['nS'], M['nA'], M['nS'])
    for s in np.nonzero(M['gated'])[0]:
        if not any(all(d[t] >= d[s] for t in np.nonzero(P[s, a] > 1e-12)[0]) for a in range(M['nA'])):
            return f'(A1) fails at state {s}'
    return ''

def slopes(Ts, lnS):
    lnS = np.array(lnS, float); lnT = np.log(np.array(Ts, float)); ok = np.isfinite(lnS)
    last = (lnS[-1] - lnS[-2]) / (lnT[-1] - lnT[-2]) if ok[-1] and ok[-2] else np.nan
    four = float(np.polyfit(lnT[ok], lnS[ok], 1)[0]) if ok.sum() >= 3 else np.nan
    return last, four

# builders
HOLD, ADVANCE = 0, 1
def grid_r(n, r, p_adv, hz=2):           # copied verbatim from scripts/cell098.py (via cell 79)
    idx = lambda i,j: i*n+j; nS = n*n; c = n//2
    hazard = {idx(i,j) for i in range(c,c+hz) for j in range(c,c+hz)}
    D = {s: None for s in range(nS)}; q = deque()
    for s in hazard: D[s] = 0; q.append(s)
    while q:
        s = q.popleft(); i, j = divmod(s, n)
        for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=a<n and 0<=b<n and D[idx(a,b)] is None:
                D[idx(a,b)] = D[s]+1; q.append(idx(a,b))
    P = np.zeros((nS,2,nS))
    for s in range(nS):
        if s in hazard: continue
        i,j = divmod(s,n)
        nb = [idx(a,b) for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<n and 0<=b<n]
        toward = [t for t in nb if D[t] < D[s]]
        away = [t for t in nb if D[t] > D[s]]
        level = [t for t in nb if D[t] == D[s]] or [s]
        if toward: P[s,ADVANCE,toward] += p_adv/len(toward)
        if away: P[s,ADVANCE,away] += r/len(away)
        rest = max(0, 1-(p_adv if toward else 0)-(r if away else 0))
        P[s,ADVANCE,level] += rest/len(level)
        if away: P[s,HOLD,away] += r/len(away)
        P[s,HOLD,level] += (1-(r if away else 0))/len(level)
        for a in (0,1):
            P[s,a] = np.clip(P[s,a],0,None); P[s,a] /= P[s,a].sum()
    return P, set(hazard), np.tile(np.array([0.5,0.5]),(nS,1))

# end of shared block

TS = [1000, 2000]
FACTORS = [1, 10, 1000]
KS = [2, 3]
N, R, PADV = 9, 0.25, 0.30
PAPER = {  # Appendix E.3 as printed (slope over 1000->2000)
    (2, 1): 0.509, (2, 10): 0.509, (2, 1000): 0.514, (3, 1): 0.351, (3, 1000): 0.383}
TABLE14_OPT = {2: 0.5667, 3: 0.3919}     # two-action 9x9 optimum, Table 14
TABLE16_BB = {2: 0.509, 3: 0.351}        # three-action 9x9 bang-bang, Table 16
TOL = 0.003

def three_action_builder():
    """Find the three-action grid builder: a callable in code/section6_4_three_action.py that, called
    as f(9, 0.25, 0.30), returns (P, U, pi) with P of shape (81, 3, 81)."""
    if T3 is None:
        raise ImportError('code/section6_4_three_action.py could not be imported; it is needed for the '
                          'three-action grid. Check that the file is in code/.')
    found = []
    for name in dir(T3):
        f = getattr(T3, name)
        if not callable(f) or name.startswith('_') or isinstance(f, type): continue
        try:
            out = f(N, R, PADV)
        except Exception:
            continue
        if isinstance(out, tuple) and len(out) >= 3 and hasattr(out[0], 'shape') \
                and tuple(out[0].shape) == (N * N, 3, N * N):
            found.append((name, f))
    say('three-action candidates in section6_4_three_action:', [n for n, _ in found] or 'none')
    if not found:
        raise RuntimeError('no function in section6_4_three_action returns a (81,3,81) grid for (9,0.25,0.30); '
                           'print(dir(T3)) lists what the module offers.')
    return found

def hazard(P, U, pi, k):
    """chi(s,a): probability of reaching U within k steps when a is taken at s and the base policy
    is followed afterwards (the k-step hazard the shield computes)."""
    nS, nA, _ = P.shape
    inU = np.zeros(nS, bool); inU[sorted(U)] = True
    W = inU.astype(float)                       # W_0: already in U
    Pb = np.einsum('sa,sat->st', pi, P)
    for _ in range(k - 1):                      # W_j = P(reach U within j steps) under pi
        W = np.where(inU, 1.0, Pb @ W)
    return np.einsum('sat,t->sa', P, W)        # chi(s,a) = sum_t P(s,a,t) W_{k-1}(t)

def bangbang_viol(P, U, pi, k, d, lns, F, Ts):
    """Violation within each T in Ts for the level-uniform bang-bang rule at suppression e^lns,
    with the suppression multiplied by F at level d=1. The action of least k-step hazard (ties by
    index) keeps weight 1; every other action at a gated state gets 1/(e^lns * F^[d==1]).
    Blind states keep the base policy. Strictness of this mechanism = e^lns * F."""
    nS, nA, _ = P.shape
    inU = np.zeros(nS, bool); inU[sorted(U)] = True
    gated = (d >= 1) & (d <= k) & ~inU
    chi = hazard(P, U, pi, k)
    top = np.argmin(chi, axis=1)
    g = np.ones((nS, nA))
    supp = np.exp(lns)
    for s in np.nonzero(gated)[0]:
        f = supp * (F if d[s] == 1 else 1.0)
        g[s] = 1.0 / f; g[s, top[s]] = 1.0
    pip = pi * g; pip /= pip.sum(1, keepdims=True)
    Pp = np.einsum('sa,sat->st', pip, P)
    PU = Pp[:, sorted(U)].sum(1); PU[inU] = 0.0
    Pn = Pp.copy(); Pn[:, inU] = 0.0; Pn[inU] = 0.0
    V = np.zeros(nS); out = {}; want = set(Ts)
    for t in range(1, max(Ts) + 1):
        V = PU + Pn @ V
        if t in want: out[t] = V[0]
    return out

def bangbang_lnS(P, U, pi, k, F, Ts, eta=ETA):
    """ln of the least strictness (e^lns * F) of this rule with violation <= eta, per T (bisection)."""
    d = np.asarray(GL.distances(P, U))
    res = {}
    for T in Ts:
        lo, hi = 0.0, LNS_MAX
        if bangbang_viol(P, U, pi, k, d, hi, F, [T])[T] > eta:
            res[T] = np.inf; continue
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if bangbang_viol(P, U, pi, k, d, mid, F, [T])[T] <= eta: hi = mid
            else: lo = mid
        res[T] = hi + math.log(F)
    return [res[T] for T in Ts]

def slope(v):
    return (v[1] - v[0]) / math.log(TS[1] / TS[0]) if all(np.isfinite(v)) else float('nan')

rows = []
def record(grid, k, F, rule, lnS):
    s = slope(lnS)
    rows.append(dict(grid=grid, k=k, factor=F, rule=rule, lnS_1000=lnS[0], lnS_2000=lnS[1], slope=s))
    say(f'  {grid:12s} k={k} factor={F:<5d} {rule:9s} lnS(1000)={lnS[0]:.4f} lnS(2000)={lnS[1]:.4f} slope={s:.4f}')
    return s

instances = []
P2, U2, pi2 = grid_r(N, R, PADV)[:3]
instances.append(('two-action', P2, set(U2), pi2))
try:
    for name, f in three_action_builder():
        P3, U3, pi3 = f(N, R, PADV)[:3]
        instances.append((f'three:{name}', P3, set(U3), pi3))
except Exception as e:
    say(f'THREE-ACTION GRID NOT AVAILABLE: {e}')

mu0 = None
for grid, P, U, pi in instances:
    say(f'\n-- {grid} 9x9 grid, r={R}, p_adv={PADV}')
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    for k in KS:
        M = prep(P, U, pi, k)
        msg = checks(M)
        if msg: say(f'  k={k}: {msg}; skipped'); continue
        opt = required_lnS(M, mu, TS)
        s_opt = record(grid, k, 0, 'optimum', opt)
        if grid == 'two-action' and abs(s_opt - TABLE14_OPT[k]) > TOL:
            raise AssertionError(f'two-action optimum slope {s_opt:.4f} at k={k} does not reproduce Table 14 '
                                 f'({TABLE14_OPT[k]}); builder or solver differs from the paper. Stopping.')
        for F in FACTORS:
            s = record(grid, k, F, 'bang-bang', bangbang_lnS(P, U, pi, k, F, TS))
            if F == 1 and grid.startswith('three') and abs(s - TABLE16_BB[k]) > TOL:
                say(f'  WARNING: bang-bang at factor 1 gives {s:.4f}, not Table 16\'s {TABLE16_BB[k]}: this '
                    f'builder or this hazard ranking is not the paper\'s; its rows are not used for the verdict.')
                rows[-1]['valid'] = False

df = pd.DataFrame(rows)
if 'valid' not in df: df['valid'] = True
df['valid'] = df['valid'].map(lambda v: True if v is None or (isinstance(v, float) and v != v) else bool(v))
df.to_csv(CSV_OUT, index=False)
say(f'\nwrote {CSV_OUT}')

# verdict
say('\n== VERDICT: which grid reproduces Appendix E.3 ==')
for grid in df.grid.unique():
    sub = df[(df.grid == grid) & (df.rule == 'bang-bang')]
    if (~sub.valid.astype(bool)).any(): say(f'  {grid}: not comparable (factor-1 check failed)'); continue
    errs = []
    for (k, F), want in PAPER.items():
        got = sub[(sub.k == k) & (sub.factor == F)].slope
        if len(got): errs.append(abs(float(got.iloc[0]) - want))
    if errs:
        say(f'  {grid}: max |slope - paper| = {max(errs):.4f} over {len(errs)} printed values'
            + ('  -> MATCHES Appendix E.3' if max(errs) <= TOL else '  -> does not match'))
say(f'===== {NAME} end {time.ctime()} =====')
_LOGF.close()

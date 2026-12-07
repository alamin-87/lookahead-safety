"""Recoverable slope at k = 3 (and k = 2) out to 640 arrival times (Section 6.2).

Extends the arrival-time windows of dichotomy_rescaled.py (20 to 160 t_arr) to 320
and 640 t_arr on every recoverable instance, within the 400,000-step cap, and
reports the slope over each doubling next to the slope of Theorem 2(ii)'s
measured-form bound and the stored Section 6.5 bracket.
Writes results/revision/recoverable_k3_trend{,_bracket}.csv and
logs/revision/recoverable_k3_trend.txt. Resumes after an interruption.
"""
NAME = 'recoverable_k3_trend'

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
def wide_chain(H, W, r, p_adv):          # copied verbatim from scripts/cell084.py (via cell 76)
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

def harvest(names=('wide_chain', 'grid_r')):
    """Verbatim from dichotomy_rescaled.py (the T3 line is guarded because T3 may be absent)."""
    cands = {n: {} for n in names}
    for sub in ('code', 'scripts'):
        root = os.path.join(PROJ, sub)
        for fn in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            if not fn.endswith('.py'): continue
            src = open(os.path.join(root, fn), errors='replace').read()
            if not any(f'def {n}' in src for n in names): continue
            try: tree = ast.parse(src)
            except SyntaxError: continue
            SAFE = {'numpy', 'math', 'collections', 'itertools', 'functools',
                    'e1_chain', 'gatelib', 'section6_4_three_action'}
            def safe_import(nd):
                if isinstance(nd, ast.Import):
                    return all(a.name.split('.')[0] in SAFE for a in nd.names)
                return (nd.module or '').split('.')[0] in SAFE
            keep = [nd for nd in tree.body if isinstance(nd, ast.FunctionDef)
                    or (isinstance(nd, (ast.Import, ast.ImportFrom)) and safe_import(nd))
                    or (isinstance(nd, ast.Assign) and isinstance(nd.value, ast.Constant))]
            ns = {'np': np, 'E': E, 'GL': GL, 'T3': T3, '__name__': 'harvest'}
            try:
                exec(compile(ast.Module(body=keep, type_ignores=[]), fn, 'exec'), ns)
            except Exception:
                continue
            for n in names:
                f = ns.get(n)
                if callable(f) and any(isinstance(nd, ast.FunctionDef) and nd.name == n for nd in keep):
                    body = ast.get_source_segment(src, next(nd for nd in keep if isinstance(nd, ast.FunctionDef) and nd.name == n))
                    h = hashlib.sha1(body.encode()).hexdigest()[:8]
                    cands[n].setdefault(h, (f'{sub}/{fn}', f))
    if T3 is not None:
        cands['grid_r'].setdefault('T3', ('code/section6_4_three_action.py', T3.grid_r))
    return cands

def build(fam, f, row):                  # verbatim from dichotomy_rescaled.py
    if fam == 'chain':
        out = f(int(row.H), int(row.W), float(row.r), float(row.p))
    else:
        out = f(int(row.grid), float(row.r), float(row.p))
    P, U, pi = out[0], set(out[1]), out[2]
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    return P, U, pi, mu

def load_cells():
    """The stored Section 6.2 sweep (results/dichotomy/cells.csv), usable rows, lnS parsed."""
    cells = read_csv_req('results/dichotomy/cells.csv',
                         need=('regime', 'fam', 'H', 'W', 'r', 'p', 'grid', 'k', 'lnS_json', 'usable'))
    cells = cells[cells.usable.astype(str).str.lower().isin(['true', '1'])].copy()
    cells['lnS'] = cells.lnS_json.apply(json.loads)
    say('usable cells per (regime, fam, k): ' +
        str(cells.groupby(['regime', 'fam', 'k']).size().to_dict()))
    return cells

def choose_builders(cells):
    """dichotomy_rescaled.py's stage A, shortened: try the builder dichotomy_rescaled.py recorded as best (builders.csv),
    then the verbatim copies above, then every other harvested definition, and keep the first
    that reproduces the stored lnS at T = 500..4000 (k = 1) on four stored instances per family
    to within REB_TOL. Stops the cell if none does."""
    order = {'chain': [], 'grid': []}
    bpath = os.path.join(RES, 'dichotomy_rescaled', 'builders.csv')
    cands = harvest()
    if os.path.exists(bpath):
        bdf = pd.read_csv(bpath)
        for fam, name in (('chain', 'wide_chain'), ('grid', 'grid_r')):
            g = bdf[bdf.family == fam].sort_values('max_abs_dlnS')
            for h in g.hash.astype(str):
                if h in cands[name]: order[fam].append((f'{name} {h} ({cands[name][h][0]}) [builders.csv]', cands[name][h][1]))
    else:
        say('note: results/dichotomy_rescaled/builders.csv not found; using the verbatim builders first')
    order['chain'].append(('wide_chain verbatim (scripts/cell084.py)', wide_chain))
    order['grid'].append(('grid_r verbatim (scripts/cell098.py)', grid_r))
    for fam, name in (('chain', 'wide_chain'), ('grid', 'grid_r')):
        for h, (where, f) in cands[name].items():
            order[fam].append((f'{name} {h} ({where})', f))
    chosen = {}
    for fam in ('chain', 'grid'):
        sub = cells[(cells.fam == fam) & (cells.k == 1)]
        if not len(sub): continue
        sample = pd.concat([sub[sub.regime == 'irreversible'].head(2), sub[sub.regime == 'recoverable'].head(2)])
        for label, f in order[fam]:
            try:
                worst = 0.0
                for r in sample.itertuples():
                    P, U, pi, mu = build(fam, f, r)
                    got = required_lnS(prep(P, U, pi, 1), mu, FIXED_TS)
                    worst = max(worst, float(np.max(np.abs(np.array(got) - np.array(r.lnS)))))
            except Exception as e:
                say(f'   {fam}: {label}: error {type(e).__name__}: {e}'); continue
            say(f'   {fam}: {label}: max |dlnS| on {len(sample)} stored instances = {worst:.2e}')
            if worst <= REB_TOL:
                chosen[fam] = f; say(f'>> {fam}: using {label}'); break
        if fam not in chosen:
            raise RuntimeError(f'no {fam} builder reproduces the stored Section 6.2 lnS to {REB_TOL}: stop')
    return chosen

def _norm(v):
    try:
        f = float(v)
        return 'nan' if f != f else f'{f:.10g}'
    except (TypeError, ValueError):
        return str(v)

def key_of(r):
    return tuple(_norm(x) for x in (r.fam, r.H, r.W, r.r, r.p, r.grid, int(r.k)))

def keys_in(df):
    cols = ['fam', 'H', 'W', 'r', 'p', 'grid', 'k']
    return set(tuple(_norm(x) for x in row) for row in df[cols].itertuples(index=False, name=None))

def label_of(r):
    return (f'{r.fam:5s} H={r.H} W={r.W} r={r.r} p={r.p}' if r.fam == 'chain'
            else f'{r.fam:5s} n={r.grid} r={r.r} p={r.p}') + f' k={int(r.k)}'
# end of shared block

# cell 86 proper
KS = tuple(int(x) for x in os.environ.get('LS_KS', '3,2').split(','))   # k=3 first; LS_KS=3 for k=3 only
NEW_MULTS = [320, 640]
BUDGET_MIN = float(os.environ.get('LS_BUDGET_MIN', '55'))
T_START = time.time()

cells = load_cells()
rs = read_csv_req('results/dichotomy_rescaled/rescaled.csv',
                  need=('fam', 'H', 'W', 'r', 'p', 'grid', 'k', 'regime', 'tau', 'status', 'slope_last', 'lnS'))
bracket_rel = ('results/dichotomy/recoverable_bracket_published.csv'
               if os.path.exists(os.path.join(RES, 'dichotomy', 'recoverable_bracket_published.csv'))
               else 'results/dichotomy/recoverable_bracket.csv')
bk = read_csv_req(bracket_rel, need=('inst', 'k', 'T', 'eta', 'act', 'hi', 'kappa'))
chosen = choose_builders(cells)

# M_S and Theorem 2(ii)'s bound
def ms_policy(P, d, gated, pi, S):
    """Suppressing bang-bang gate M_S, as reset_prob in cells 3/76."""
    pol = pi.copy()
    for s in np.nonzero(gated)[0]:
        w = np.array([1.0 / S if P[s, a, d < d[s]].sum() > 0 else 1.0 for a in range(P.shape[1])]) * pi[s]
        if w.sum() > 0: pol[s] = w / w.sum()
    return pol

def ms_constants(P, d, gated, pol, S):
    g = np.nonzero(gated)[0]
    desc = [float(sum(pol[s, a] * P[s, a, d < d[s]].sum() for a in range(P.shape[1]))) for s in g]
    asc  = [float(sum(pol[s, a] * P[s, a, d > d[s]].sum() for a in range(P.shape[1]))) for s in g]
    alpha, b = max(desc), min(asc)
    rho = alpha / b if b > 0 else np.inf
    return alpha, b, rho, rho * S

def sum_powers_vec(A, v, T):
    """v @ (sum_{t<T} A^t), by binary doubling (exact up to rounding; O(log T) matmuls)."""
    n = A.shape[0]; res = np.zeros(n); cur = v.copy()
    Apow = A.copy(); Ssum = np.eye(n)                    # A^(2^j), sum_{t<2^j} A^t
    while T > 0:
        if T & 1:
            res = res + cur @ Ssum; cur = cur @ Apow
        T >>= 1
        if T:
            Ssum = Ssum + Apow @ Ssum; Apow = Apow @ Apow
    return res

class Bound:
    def __init__(self, P, U, pi, mu, k, d, gated, blind):
        self.P, self.pi, self.mu, self.k, self.d = P, pi, mu, k, d
        self.gated, self.blind = gated, blind
        self.Ul = sorted(U); self.s0 = int(np.argmax(mu))
    def parts(self, T, lnS):
        S = float(np.exp(lnS)); P = self.P
        pol = ms_policy(P, self.d, self.gated, self.pi, S)
        A = np.einsum('sa,sat->st', pol, P)
        for u in self.Ul:                       # continued process: U -> start state
            A[u, :] = 0.0; A[u, self.s0] = 1.0
        e = np.where(self.blind, A[:, self.gated].sum(1), 0.0)
        mplus = float(sum_powers_vec(A, self.mu, T) @ e)
        alpha, b, rho, kappa = ms_constants(P, self.d, self.gated, pol, S)
        return mplus, alpha, b, rho, kappa
    def U(self, T, lnS):
        """Theorem 2(ii)'s right-hand side at horizon T, evaluated at strictness e^lnS."""
        mplus, alpha, b, rho, kappa = self.parts(T, lnS)
        if not (0 < rho < 1) or mplus <= 0 or not np.isfinite(kappa): return np.nan
        return np.log(mplus / ETA) / self.k + np.log(kappa) - np.log(1.0 - rho) / self.k
    def self_consistent(self, T, L0):
        """Root of h(L) = U(T, e^L) - L near the measured L0 (bisection on a widening bracket)."""
        h = lambda L: self.U(T, L) - L
        a, b = L0 - 0.5, L0 + 0.5
        ha, hb = h(a), h(b); w = 0.5
        while (not np.isfinite(ha) or not np.isfinite(hb) or ha * hb > 0) and w < 16:
            w *= 2; a, b = L0 - w, L0 + w; ha, hb = h(a), h(b)
        if not (np.isfinite(ha) and np.isfinite(hb)) or ha * hb > 0: return np.nan
        for _ in range(60):
            m = 0.5 * (a + b); hm = h(m)
            if not np.isfinite(hm): return np.nan
            if ha * hm <= 0: b, hb = m, hm
            else: a, ha = m, hm
            if b - a < 1e-10: break
        return 0.5 * (a + b)

def window_slopes(Ts, ys):
    out = []
    for i in range(len(Ts) - 1):
        y1, y2 = ys[i], ys[i + 1]
        out.append((y2 - y1) / np.log(Ts[i + 1] / Ts[i]) if np.isfinite(y1) and np.isfinite(y2) else np.nan)
    return out

def naive_transient(Ts, tau, k):
    """(1/k) x the paper's §6.2 transient formula, per window: (1/k) ln((T2-tau)/(T1-tau)) / ln(T2/T1)."""
    return [(np.log((Ts[i+1] - tau) / (Ts[i] - tau)) / np.log(Ts[i+1] / Ts[i])) / k for i in range(len(Ts) - 1)]

# PART 1 + 2: per (instance, k)
todo = rs[(rs.regime == 'recoverable') & (rs.status == 'ok') & rs.k.isin(KS)].copy()
if not len(todo):
    raise RuntimeError('rescaled.csv has no recoverable rows with status ok at k = 2 or 3')
todo['T640'] = (640 * todo.tau).round()
todo['korder'] = todo.k.map({kk: j for j, kk in enumerate(KS)})
todo = todo.sort_values(['korder', 'T640']).reset_index(drop=True)
say(f'recoverable (instance, k) rows to extend: {len(todo)} '
    f'({todo.groupby(["fam", "k"]).size().to_dict()}); 640 tau ranges {int(todo.T640.min())}..{int(todo.T640.max())}, '
    f'{int((todo.T640 > T_CAP).sum())} rows over the cap at 640 tau, '
    f'{int(((320 * todo.tau).round() > T_CAP).sum())} at 320 tau')

done = pd.read_csv(CSV_OUT) if os.path.exists(CSV_OUT) else pd.DataFrame()
done_keys = keys_in(done) if len(done) else set()
if done_keys: say(f'resuming: {len(done_keys)} rows already in {os.path.relpath(CSV_OUT, PROJ)}')

WNAMES = ['20-40', '40-80', '80-160', '160-320', '320-640']
stopped = False
for i, r in enumerate(todo.itertuples()):
    key = key_of(r)
    if key in done_keys: continue
    if (time.time() - T_START) / 60 > BUDGET_MIN:
        say(f'\nTIME BUDGET of {BUDGET_MIN:.0f} min reached after {i} rows: run again to resume.')
        stopped = True; break
    t0 = time.time(); k = int(r.k)
    P, U, pi, mu = build(r.fam, chosen[r.fam], r)
    M = prep(P, U, pi, k)
    tau = arrival_time(M, mu, P, pi)
    rec = dict(fam=r.fam, H=r.H, W=r.W, r=r.r, p=r.p, grid=r.grid, k=k, tau=tau, tau_stored=r.tau)
    if not np.isfinite(tau) or abs(tau - r.tau) > 1e-6 * max(1.0, abs(r.tau)):
        rec['status'] = f'tau mismatch: rebuilt {tau} vs stored {r.tau}'
        say(f'[{i+1}/{len(todo)}] {label_of(r)}: {rec["status"]} -- skipped')
        pd.DataFrame([rec]).to_csv(CSV_OUT, mode='a', header=not os.path.exists(CSV_OUT), index=False); continue
    Ts_old = [int(round(m * tau)) for m in MULTS]
    ln_old = [float(x) for x in json.loads(r.lnS)]
    Ts_new = [int(round(m * tau)) for m in NEW_MULTS if int(round(m * tau)) <= T_CAP]
    Tq = [Ts_old[-1]] + Ts_new
    base = ln_old[-1]
    lo = {Tq[0]: base - 0.3}; hi = {Tq[0]: base + 0.3}
    for j, T in enumerate(Ts_new, start=1):
        lo[T] = base - 0.3; hi[T] = base + j * np.log(2) + 0.3      # slope in [<0, 1] per doubling
    got = required_lnS_near(M, mu, Tq, lo, hi)
    recheck = got[0] - base
    Ts_all = Ts_old + Ts_new
    ln_all = ln_old + list(got[1:])
    sl = window_slopes(Ts_all, ln_all)
    nv = naive_transient(Ts_all, tau, k)

    B = Bound(P, U, pi, mu, k, M['d'], M['gated'], M['blind'])
    U_meas, mpl, rhos, kaps, bs, Lstar = [], [], [], [], [], []
    for T, L in zip(Ts_all, ln_all):
        mplus, alpha, b, rho, kappa = B.parts(T, L)
        mpl.append(mplus); rhos.append(rho); kaps.append(kappa); bs.append(b)
        U_meas.append(B.U(T, L))
        Lstar.append(B.self_consistent(T, L))
    sl_Umeas = window_slopes(Ts_all, U_meas)
    sl_Lstar = window_slopes(Ts_all, Lstar)
    sl_m = [x / k for x in window_slopes(Ts_all, list(np.log(mpl)))]
    sl_kap = window_slopes(Ts_all, list(np.log(kaps)))                         # d ln kappa / d ln T
    sl_rho = window_slopes(Ts_all, [-np.log(1 - x) / k for x in rhos])         # d[-(1/k)ln(1-rho)]/d ln T
    gap = [u - l for u, l in zip(U_meas, ln_all)]
    rec.update(status='ok', Ts=json.dumps(Ts_all), lnS=json.dumps(ln_all),
               recheck_160tau=recheck, n_windows=len(sl),
               slopes=json.dumps(sl), excess=json.dumps([s - 1.0 / k for s in sl]),
               naive_transient=json.dumps(nv),
               bound_at_measured_slopes=json.dumps(sl_Umeas), self_consistent_slopes=json.dumps(sl_Lstar),
               mplus_part_slopes=json.dumps(sl_m), gap_U_minus_lnS=json.dumps(gap),
               mplus=json.dumps(mpl), rho=json.dumps(rhos), kappa=json.dumps(kaps), ascent_floor=json.dumps(bs),
               lnS_selfconsistent=json.dumps(Lstar),
               rho_le_half_all=bool(np.all(np.array(rhos) <= 0.5)), seconds=round(time.time() - t0, 1))
    for w, s, e_, a_, b_, m_, kp, rp in zip(WNAMES, sl, nv, sl_Umeas, sl_Lstar, sl_m, sl_kap, sl_rho):
        rec[f'slope_{w}'] = s; rec[f'excess_{w}'] = s - 1.0 / k; rec[f'naive_{w}'] = e_
        rec[f'boundmeas_{w}'] = a_; rec[f'selfcons_{w}'] = b_; rec[f'mpart_{w}'] = m_
        rec[f'kappapart_{w}'] = kp; rec[f'rhopart_{w}'] = rp
    pd.DataFrame([rec]).to_csv(CSV_OUT, mode='a', header=not os.path.exists(CSV_OUT), index=False)
    flag = '' if abs(recheck) <= 1e-3 else f'   << 160tau recheck off by {recheck:+.2e}'
    say(f'[{i+1}/{len(todo)}] {label_of(r)} tau={tau:.1f} T up to {Ts_all[-1]}: excess over 1/k per doubling '
        + ' '.join(f'{s - 1.0/k:+.4f}' for s in sl)
        + ' | self-consistent bound slope - 1/k ' + ' '.join(f'{x - 1.0/k:+.4f}' for x in sl_Lstar)
        + f' | gap {gap[0]:.3f}->{gap[-1]:.3f}  ({rec["seconds"]}s){flag}')

# summary of PARTS 1-2
R = pd.read_csv(CSV_OUT)
R = R[R.status == 'ok'].copy()
say('\n' + '=' * 100)
say('Recoverable slope minus 1/k over successive doublings of T (arrival-time windows, eta=1e-3)')
say('mean over instances; n = number of instances with that window measured')
say('=' * 100)
summ = []
for (fam, k), g in R.groupby(['fam', 'k']):
    full = g.dropna(subset=['slope_320-640'])            # common subset: every window measured
    for w in WNAMES:
        c = f'slope_{w}'
        if c not in g: continue
        for subset, gg in (('all', g), ('common', full)):
            x = gg[c].dropna()
            if not len(x): continue
            summ.append(dict(fam=fam, k=int(k), window=w, subset=subset, n=len(x),
                             slope=x.mean(), excess=x.mean() - 1.0 / k,
                             excess_min=(x - 1.0 / k).min(), excess_max=(x - 1.0 / k).max(),
                             naive_excess=(gg.loc[x.index, f'naive_{w}'] - 1.0 / k).mean(),
                             boundmeas_excess=(gg.loc[x.index, f'boundmeas_{w}'] - 1.0 / k).mean(),
                             selfcons_excess=(gg.loc[x.index, f'selfcons_{w}'] - 1.0 / k).mean(),
                             mpart_excess=(gg.loc[x.index, f'mpart_{w}'] - 1.0 / k).mean(),
                             kappa_part=gg.loc[x.index, f'kappapart_{w}'].mean(),
                             rho_part=gg.loc[x.index, f'rhopart_{w}'].mean(),
                             resid_selfcons=(x - gg.loc[x.index, f'selfcons_{w}']).abs().max()))
S_ = pd.DataFrame(summ)
pd.set_option('display.width', 220)
for subset in ('all', 'common'):
    say(f'\n-- subset: {subset} ' + ('(instances whose 640 tau fits the cap; same instances in every window)' if subset == 'common' else ''))
    say(S_[S_.subset == subset].drop(columns='subset').to_string(index=False, float_format=lambda v: f'{v:+.4f}' if abs(v) < 10 else f'{v:.0f}'))
say('\ncolumns: excess = measured slope - 1/k; naive = (1/k)(paper transient formula); boundmeas = slope of')
say('Theorem 2(ii) bound at the measured S; selfcons = slope of the S solving the union bound = eta (no fit);')
say('mpart = (1/k) dln m_+/dlnT at the measured S; kappa_part = dln kappa/dlnT and rho_part = d[-(1/k)ln(1-rho)]/dlnT')
say('at the measured S (boundmeas excess = mpart excess + kappa_part + rho_part); resid_selfcons = max |measured - selfcons|.')
say('How to read the excess ratio per doubling below: about 0.5 = an arrival transient (excess ~ tau/T);')
say('about 2^(-1/k) (0.71 at k=2, 0.79 at k=3) = an O(1/S) finite-strictness correction (S ~ T^(1/k)), which is')
say('what the kappa(S) and rho(S) terms of Theorem 2(ii) produce; about 1 = a persistent offset in the rate.')
# successive-excess ratio: ~0.5 means a transient halving per doubling, ~1 a persistent offset
for (fam, k), g in S_[S_.subset == 'common'].groupby(['fam', 'k']):
    ex = g.set_index('window').excess
    ratios = [ex.iloc[j + 1] / ex.iloc[j] for j in range(len(ex) - 1) if ex.iloc[j] != 0]
    say(f'excess ratio per doubling, {fam} k={k} (common subset): ' + ' '.join(f'{x:.2f}' for x in ratios))
rc = R.recheck_160tau.abs().max()
say(f'\n160 tau recomputed vs stored: max |dlnS| = {rc:.2e} over {len(R)} rows ' + ('(OK)' if rc <= 1e-3 else '<< CHECK'))
say(f'rho <= 1/2 (Theorem 2(ii) needs S >= 2 kappa) at every T: {int(R.rho_le_half_all.sum())}/{len(R)} rows')

# PART 3: stored §6.5 table
say('\n' + '=' * 100)
say(f'PART 3. Slopes from the stored §6.5 table ({bracket_rel}): measured lnS (act) and Theorem 2(ii) bound (hi)')
say('=' * 100)
bk = bk.copy()
bk['rho_b'] = bk.kappa / np.exp(bk.act)
bk['ln_mplus'] = bk.k * (bk.hi - np.log(bk.kappa)) + np.log(1 - bk.rho_b) + np.log(bk.eta)
brow = []
for (inst, k, eta), g in bk.groupby(['inst', 'k', 'eta']):
    g = g.sort_values('T'); Tv = g['T'].values.astype(float)
    for j in range(len(g) - 1):
        dl = np.log(Tv[j + 1] / Tv[j])
        brow.append(dict(inst=inst, k=int(k), eta=eta, T1=int(Tv[j]), T2=int(Tv[j + 1]),
                         slope_act=(g.act.values[j + 1] - g.act.values[j]) / dl,
                         slope_hi=(g.hi.values[j + 1] - g.hi.values[j]) / dl,
                         dlnm_dlnT=(g.ln_mplus.values[j + 1] - g.ln_mplus.values[j]) / dl,
                         mplus_T1=float(np.exp(g.ln_mplus.values[j])), mplus_T2=float(np.exp(g.ln_mplus.values[j + 1]))))
BR = pd.DataFrame(brow)
BR['act_excess'] = BR.slope_act - 1.0 / BR.k
BR['hi_excess'] = BR.slope_hi - 1.0 / BR.k
BR['mplus_part_excess'] = BR.dlnm_dlnT / BR.k - 1.0 / BR.k
say(BR.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
BR.to_csv(CSV_OUT.replace('.csv', '_bracket.csv'), index=False)
say('note: ln m_+ is backed out of the stored hi assuming hi = (1/k)ln(m_+/eta) + ln kappa - (1/k)ln(1-rho)')
say('      with rho = kappa/e^act (cells 34-36). If the generator evaluated rho differently, only the mplus columns move.')

say(f'\nsaved: {os.path.relpath(CSV_OUT, PROJ)} (per instance and depth), '
    f'{os.path.relpath(CSV_OUT.replace(".csv", "_bracket.csv"), PROJ)} (stored §6.5 slopes), {os.path.relpath(TXT_OUT, PROJ)}')
if stopped: say('NOT FINISHED: time budget reached; re-run the cell to continue (finished rows are kept).')
say(f'===== {NAME} end {time.ctime()} ({(time.time() - T_START) / 60:.1f} min) =====')
_LOGF.close()

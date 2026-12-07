"""Predicted irreversible slope for every cell of Section 6.2, with nothing fitted.

For the 99 irreversible (instance, k) cells: the measured slope on each window,
the transient formula with the instance's own arrival time, and the k-th-moment
form, which uses the exact law of the blind hitting time N_1.
Writes results/revision/transient_prediction.csv and
logs/revision/transient_prediction.txt.
"""
NAME = 'transient_prediction'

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

# cell 87 proper
cells = load_cells()
rs = read_csv_req('results/dichotomy_rescaled/rescaled.csv',
                  need=('fam', 'H', 'W', 'r', 'p', 'grid', 'k', 'regime', 'tau', 'status', 'slope_last', 'lnS'))
chosen = choose_builders(cells)
T_START = time.time()

irr = cells[cells.regime == 'irreversible'].copy()
n_inst = len(irr.drop_duplicates(['fam', 'H', 'W', 'r', 'p', 'grid']))
say(f'irreversible cells in the stored table: {len(irr)} ({n_inst} instances); paper says 99 (33 x 3)')
if len(irr) != 99: say('WARNING: not 99 cells; the paper count and the stored table disagree, check before quoting')
rsi = rs[(rs.regime == 'irreversible')].copy()
rs_by_key = {key_of(r): r for r in rsi.itertuples()}

def n1_pmf(P, pi, M, mu, Tmax):
    """Exact law of N_1 = first time in the gated region, base policy, t = 0..Tmax."""
    A = np.einsum('sa,sat->st', pi, P)
    g, inU = M['gated'], M['inU']
    x = mu.copy(); pmf = np.zeros(Tmax + 1)
    pmf[0] = x[g].sum(); x[g] = 0.0
    for t in range(1, Tmax + 1):
        x = x @ A
        pmf[t] = x[g].sum(); x[g] = 0.0; x[inU] = 0.0
        if x.sum() < 1e-15: break
    return pmf

def e_binom(pmf, T, k):
    """E[C(T - N_1, k)] (zero where T - N_1 < k)."""
    n = np.arange(len(pmf)); x = (T - n).astype(float)
    c = np.ones_like(x)
    for j in range(k): c *= (x - j)
    c /= math.factorial(k)
    c[x < k] = 0.0
    return float((pmf * c).sum())

def pred_naive(T1, T2, tau):
    return np.log((T2 - tau) / (T1 - tau)) / np.log(T2 / T1) if T1 > tau else np.nan

def pred_kmom(pmf, T1, T2, k):
    a, b = e_binom(pmf, T1, k), e_binom(pmf, T2, k)
    return (np.log(b) - np.log(a)) / (k * np.log(T2 / T1)) if a > 0 and b > 0 else np.nan

rows = []
irr = irr.sort_values(['fam', 'H', 'grid', 'p', 'k']).reset_index(drop=True)
for i, r in enumerate(irr.itertuples()):
    t0 = time.time(); k = int(r.k)
    P, U, pi, mu = build(r.fam, chosen[r.fam], r)
    M = prep(P, U, pi, k)
    why = checks(M)
    tau = arrival_time(M, mu, P, pi)
    rsr = rs_by_key.get(key_of(r))
    tau_st = float(rsr.tau) if rsr is not None else np.nan
    if np.isfinite(tau_st) and abs(tau - tau_st) > 1e-6 * max(1.0, tau_st):
        raise RuntimeError(f'{label_of(r)}: rebuilt tau {tau} differs from stored {tau_st}: wrong instance, stop')
    wins = [(FIXED_TS[j], FIXED_TS[j + 1], 'fixed', f'{FIXED_TS[j]}-{FIXED_TS[j+1]}') for j in range(3)]
    meas = {}
    lnS = [float(x) for x in r.lnS]
    for j in range(3):
        a, b = lnS[j], lnS[j + 1]
        meas[wins[j][3]] = (b - a) / np.log(FIXED_TS[j + 1] / FIXED_TS[j]) if np.isfinite(a) and np.isfinite(b) else np.nan
    if rsr is not None and rsr.status == 'ok':
        T80, T160 = int(round(80 * tau_st)), int(round(160 * tau_st))
        wins.append((T80, T160, 'arrival', '80tau-160tau')); meas['80tau-160tau'] = float(rsr.slope_last)
    Tmax = max(w[1] for w in wins)
    pmf = n1_pmf(P, pi, M, mu, Tmax)
    rho_c = float(r.p) / 2 if r.fam == 'chain' else np.nan
    tau_Hk = (int(r.H) - k) / rho_c if r.fam == 'chain' else np.nan
    for (T1, T2, table, wname) in wins:
        pn, pk = pred_naive(T1, T2, tau), pred_kmom(pmf, T1, T2, k)
        ph = pred_naive(T1, T2, tau_Hk) if r.fam == 'chain' else np.nan
        m = meas[wname]
        rows.append(dict(fam=r.fam, H=r.H, W=r.W, r=r.r, p=r.p, grid=r.grid, k=k, table=table, window=wname,
                         T1=T1, T2=T2, tau=tau, tau_stored=tau_st, EN1_check=float((np.arange(len(pmf)) * pmf).sum()),
                         N1_mass_by_Tmax=float(pmf.sum()), T_ge_4tau_at_T1=bool(T1 >= 4 * tau),
                         measured=m, pred_naive=pn, pred_kmom=pk, pred_naive_tauHk=ph,
                         resid_naive=m - pn, resid_kmom=m - pk, assumptions=why or 'ok'))
    mine = rows[-len(wins):]
    w4 = next(x for x in mine if x['window'] == '2000-4000')
    wa = next((x for x in mine if x['table'] == 'arrival'), None)
    say(f'[{i+1}/{len(irr)}] {label_of(r)} tau={tau:.1f}: 2000-4000 measured {w4["measured"]:.4f} '
        f'naive {w4["pred_naive"]:.4f} kmom {w4["pred_kmom"]:.4f}'
        + (f' | 80-160tau measured {wa["measured"]:.4f} kmom {wa["pred_kmom"]:.4f}' if wa else '')
        + f'  ({time.time() - t0:.1f}s)')
    if (i + 1) % 10 == 0: pd.DataFrame(rows).to_csv(CSV_OUT, index=False)

D = pd.DataFrame(rows); D.to_csv(CSV_OUT, index=False)

# summary
say('\n' + '=' * 100)
say('Measured against predicted irreversible slope, per cell (no fitted quantity)')
say('=' * 100)
srows = []
for (table, wname), g in D.groupby(['table', 'window'], sort=False):
    for pred in ('naive', 'kmom'):
        res = g[f'resid_{pred}'].dropna()
        if not len(res): continue
        j = res.abs().idxmax()
        srows.append(dict(table=table, window=wname, predictor=pred, n=len(res),
                          max_abs=res.abs().max(), median=res.median(), min=res.min(), max=res.max(),
                          worst_cell=(f'chain H={D.H[j]:.0f} p={D.p[j]}' if D.fam[j] == 'chain' else f'grid n={D.grid[j]:.0f} p={D.p[j]}') + f' k={D.k[j]}'))
SM = pd.DataFrame(srows)
say(SM.to_string(index=False, float_format=lambda v: f'{v:+.4f}'))
say('\nPooled means per family and depth (the §6.2 table entries), measured against predicted:')
pm = (D.groupby(['table', 'window', 'fam', 'k'], sort=False)[['measured', 'pred_naive', 'pred_kmom']]
      .mean().reset_index())
say(pm.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
say('\nDepth spread (k=1 minus k=3) of the pooled mean, measured and predicted, main-table window 2000-4000:')
for fam, g in pm[pm.window == '2000-4000'].groupby('fam'):
    gg = g.set_index('k')
    if 1 in gg.index and 3 in gg.index:
        say(f'  {fam}: measured {gg.measured[1] - gg.measured[3]:.4f}  naive {gg.pred_naive[1] - gg.pred_naive[3]:.4f}  '
            f'kmom {gg.pred_kmom[1] - gg.pred_kmom[3]:.4f}')
ch1 = D[(D.fam == 'chain') & (D.k == 1) & (D.window == '2000-4000')]
if len(ch1):
    say('\nspot checks (chain, k=1, 2000-4000; quoted naive with tau=(H-k)/rho): '
        + '; '.join(f'H={int(x.H)} p={x.p}: meas {x.measured:.4f} naive {x.pred_naive:.4f} tauHk {x.pred_naive_tauHk:.4f}'
                    for x in ch1.itertuples() if (int(x.H), round(float(x.p), 2)) in {(6, 0.02), (6, 0.06), (6, 0.12), (10, 0.02)}))
bad = D[D.assumptions != 'ok']
if len(bad): say(f'\nWARNING: {len(bad)} rows fail the Section 6.1 assertions: {sorted(set(bad.assumptions))}')
say(f'\nN_1 mass captured by Tmax: min {D.N1_mass_by_Tmax.min():.6f} (should be ~1)')
say(f'\nsaved: {os.path.relpath(CSV_OUT, PROJ)} ({len(D)} rows), {os.path.relpath(TXT_OUT, PROJ)}')
say(f'===== {NAME} end {time.ctime()} ({(time.time() - T_START) / 60:.1f} min) =====')
_LOGF.close()

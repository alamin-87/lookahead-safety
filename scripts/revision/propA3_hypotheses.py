"""Proposition A.3's hypotheses per irreversible instance, depth and horizon.

With t0 = T/2, computes phi = Pr_base[tau_partial > T - t0] exactly, checks
phi < 0.8, qhat t0 <= S at the measured S and the horizon condition, and compares
the measured ln S with the bound. Also gives the Section 6.2 irreversible column
restricted to the cells that meet every hypothesis. The CSV column `delta` is phi.
Writes results/revision/propA3_hypotheses{,_compliant}.csv and
logs/revision/propA3_hypotheses.txt.
"""
NAME = 'propA3_hypotheses'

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

# cell 88 proper
cells = load_cells()
rs = read_csv_req('results/dichotomy_rescaled/rescaled.csv',
                  need=('fam', 'H', 'W', 'r', 'p', 'grid', 'k', 'regime', 'tau', 'status', 'slope_last', 'lnS'))
chosen = choose_builders(cells)
T_START = time.time()

def qhat_of(P, pi, d, k):                # verbatim from cell 72
    """(A2): zeta = least descent probability of a descending action at a gated
    state; q = least base mass on actions descending with prob >= zeta."""
    nS, nA, _ = P.shape; zs, qs = [], []
    for s in range(nS):
        if not (1 <= d[s] <= k): continue
        down = [P[s, a, d < d[s]].sum() for a in range(nA)]
        zs += [x for x in down if x > 0]
    zeta = min(zs)
    for s in range(nS):
        if not (1 <= d[s] <= k): continue
        qs.append(sum(pi[s, a] for a in range(nA) if P[s, a, d < d[s]].sum() >= zeta - 1e-15))
    return zeta * min(qs)

def is_monotone_at_gated(P, M):
    """Proposition A.3 needs only that no transition from a gated state increases d."""
    d = M['d']
    return all(P[s, a, d > d[s]].sum() == 0 for s in np.nonzero(M['gated'])[0] for a in range(P.shape[1]))

def survival(P, pi, M, mu, ns):
    """Pr_base[sigma > n] for each n in ns: mass still in the blind region after n steps."""
    A = np.einsum('sa,sat->st', pi, P)
    b = np.nonzero(M['blind'])[0]
    Q = A[np.ix_(b, b)]; v = mu[b]
    out = {}
    for n in sorted(set(ns)):
        out[n] = float(v @ np.linalg.matrix_power(Q, int(n)) @ np.ones(len(b)))
    return out

irr = cells[cells.regime == 'irreversible'].sort_values(['fam', 'H', 'grid', 'p', 'k']).reset_index(drop=True)
rs_by_key = {key_of(r): r for r in rs[rs.regime == 'irreversible'].itertuples()}
say(f'irreversible cells: {len(irr)}')
rows = []
for i, r in enumerate(irr.itertuples()):
    k = int(r.k)
    P, U, pi, mu = build(r.fam, chosen[r.fam], r)
    M = prep(P, U, pi, k)
    tau = arrival_time(M, mu, P, pi)
    mono = is_monotone_at_gated(P, M)
    qh = qhat_of(P, pi, M['d'], k)
    meas = [('fixed', T, float(x)) for T, x in zip(FIXED_TS, r.lnS)]
    rsr = rs_by_key.get(key_of(r))
    if rsr is not None and rsr.status == 'ok':
        if abs(tau - float(rsr.tau)) > 1e-6 * max(1.0, float(rsr.tau)):
            raise RuntimeError(f'{label_of(r)}: rebuilt tau {tau} differs from stored {rsr.tau}: stop')
        meas += [('arrival', int(round(m * float(rsr.tau))), float(x)) for m, x in zip(MULTS, json.loads(rsr.lnS))]
    surv = survival(P, pi, M, mu, [T - T // 2 for _, T, _ in meas])
    for table, T, lnS in meas:
        t0 = T // 2
        delta = surv[T - t0]
        thr = (1 - delta) * math.exp(-2) / k ** k
        S = float(np.exp(lnS)) if np.isfinite(lnS) else np.nan
        lb = (np.log(qh * t0 / k) + np.log((1 - delta) * math.exp(-2) / ETA) / k) if delta < 1 else -np.inf
        hyp_qt0 = bool(qh * t0 <= S) if np.isfinite(S) else False
        rows.append(dict(fam=r.fam, H=r.H, W=r.W, r=r.r, p=r.p, grid=r.grid, k=k, table=table, T=T, t0=t0,
                         tau=tau, delta=delta, delta_lt_0_8=bool(delta < 0.8), eta_threshold=thr,
                         discharged=bool(ETA < thr), qhat=qh, qhat_t0=qh * t0, lnS=lnS, S=S,
                         qt0_le_S=hyp_qt0, hyp_qt0_ok=bool(hyp_qt0 or ETA < thr),
                         chain_horizon=(4 * (int(r.H) - k) / (float(r.p) / 2)) if r.fam == 'chain' else np.nan,
                         horizon_ok=(bool(T >= 4 * (int(r.H) - k) / (float(r.p) / 2)) if r.fam == 'chain' else np.nan),
                         T_ge_4tau=bool(T >= 4 * tau), markov_delta_bound=min(1.0, 2 * tau / T),
                         lnS_lb_A3=lb, margin=lnS - lb, monotone_gated=mono))
    last = [x for x in rows if x['table'] == 'fixed' and x['T'] in (2000, 4000) and x['k'] == k][-2:]
    say(f'[{i+1}/{len(irr)}] {label_of(r)} tau={tau:.1f} qhat={qh:.4f}: delta at T=2000/4000 '
        + ' / '.join(f'{x["delta"]:.3g}' for x in last)
        + '; qhat t0 <= S: ' + ' / '.join(str(x['qt0_le_S']) for x in last)
        + '; margin over A.3 bound: ' + ' / '.join(f'{x["margin"]:.3f}' for x in last)
        + ('' if mono else '   << NOT monotone at gated states'))

D = pd.DataFrame(rows); D.to_csv(CSV_OUT, index=False)

# summary
say('\n' + '=' * 100)
say('Proposition A.3 hypotheses at t0 = T/2, eta = 1e-3: counts of cells meeting each, per family, k, T')
say('=' * 100)
agg = (D.groupby(['table', 'fam', 'k'])
       .apply(lambda g: pd.Series(dict(
           n=len(g), delta_max=g.delta.max(), delta_median=g.delta.median(),
           delta_lt_0_8=int(g.delta_lt_0_8.sum()), discharged=int(g.discharged.sum()),
           qt0_le_S=int(g.qt0_le_S.sum()), hyp_qt0_ok=int(g.hyp_qt0_ok.sum()),
           horizon_ok=int(g.horizon_ok.fillna(False).astype(bool).sum()), T_ge_4tau=int(g.T_ge_4tau.sum()),
           margin_min=g.margin.min()))).reset_index())
say(agg.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
byT = (D[D.table == 'fixed'].groupby(['fam', 'k', 'T'])
       .apply(lambda g: pd.Series(dict(n=len(g), delta_max=g.delta.max(), n_delta_lt_0_8=int(g.delta_lt_0_8.sum()),
                                       n_qt0_le_S=int(g.qt0_le_S.sum()),
                                       n_horizon_ok=int(g.horizon_ok.fillna(False).astype(bool).sum()),
                                       n_T_ge_4tau=int(g.T_ge_4tau.sum()))))
       .reset_index())
say('\nmain-table horizons, per T:'); say(byT.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
fails = D[(D.delta >= 0.8) | (~D.qt0_le_S)]
if len(fails):
    say(f'\ncells failing delta < 0.8 or qhat t0 <= S ({len(fails)}):')
    say(fails[['fam', 'H', 'grid', 'p', 'k', 'table', 'T', 'delta', 'discharged', 'qhat_t0', 'S', 'qt0_le_S']]
        .to_string(index=False, float_format=lambda v: f'{v:.4g}'))
ok_h = D[D.hyp_qt0_ok & (D.delta < 1)]
neg = ok_h[ok_h.margin < -1e-9]
say(f'\nProposition A.3 bound vs measured lnS where its hypotheses hold: {len(ok_h)} cells, '
    f'{len(neg)} with measured below the bound' + (' << CONTRADICTION, inspect' if len(neg) else ' (none: consistent)')
    + f'; margin min {ok_h.margin.min():.3f}, median {ok_h.margin.median():.3f}')
if not D.monotone_gated.all(): say('WARNING: some instances are not monotone at gated states; A.3 does not apply to them')

# Table 3's irreversible column on compliant cells (window 2000 -> 4000)
say('\n§6.2 main table, irreversible column: full mean vs cells meeting the hypotheses at BOTH T=2000 and T=4000')
fx = D[D.table == 'fixed']
keycols = ['fam', 'H', 'W', 'r', 'p', 'grid', 'k']
def comp(g, T):
    x = g[g['T'] == T].iloc[0]
    hz = x.horizon_ok if x.fam == 'chain' else x.T_ge_4tau
    return bool(hz) and bool(x.delta_lt_0_8) and bool(x.hyp_qt0_ok)
cmp_rows = []
for key, g in fx.groupby(keycols, dropna=False):
    gg = g.set_index('T')
    if 2000 not in gg.index or 4000 not in gg.index: continue
    sl = (gg.lnS[4000] - gg.lnS[2000]) / np.log(2)
    cmp_rows.append(dict(zip(keycols, key), slope=sl, compliant=comp(g, 2000) and comp(g, 4000)))
C = pd.DataFrame(cmp_rows)
for (fam, k), g in C.groupby(['fam', 'k']):
    gc = g[g.compliant]
    say(f'  {fam:5s} k={k}: full mean {g.slope.mean():.3f} (n={len(g)})   compliant mean '
        + (f'{gc.slope.mean():.3f} (n={len(gc)})' if len(gc) else 'none') + f'   excluded: {len(g) - len(gc)}')
C.to_csv(CSV_OUT.replace('.csv', '_compliant.csv'), index=False)
say(f'\nsaved: {os.path.relpath(CSV_OUT, PROJ)} ({len(D)} rows), '
    f'{os.path.relpath(CSV_OUT.replace(".csv", "_compliant.csv"), PROJ)}, {os.path.relpath(TXT_OUT, PROJ)}')
say(f'===== {NAME} end {time.ctime()} ({(time.time() - T_START) / 60:.1f} min) =====')
_LOGF.close()

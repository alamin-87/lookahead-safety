"""Section 6.2 rebuilt from the instance generators, then re-measured on arrival-time windows.

Stage A finds the chain and grid builders that reproduce the stored lnS values
in results/dichotomy/cells.csv and rebuilds every stored cell with them.
Stage B measures the same instances at horizons of 20, 40, 80 and 160 arrival
times. Stage C (RUN_K4 = True) adds k = 4 on a subset. Rows are appended as they
finish, so an interrupted run resumes.

Writes results/dichotomy_rescaled/{builders,rebuild,rescaled,k4}.csv and
logs/dichotomy_rescaled.log.
"""
import os, sys, ast, json, time, hashlib, inspect
import numpy as np, pandas as pd

PROJ = os.environ.get('LS_PROJ', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, 'code'))
import e1_chain as E
import gatelib as GL
import section6_4_three_action as T3

FIXED_TS = [int(x) for x in os.environ.get('LS_FIXED', '500,1000,2000,4000').split(',')]
MULTS    = [20, 40, 80, 160]
ETA      = 1e-3
T_CAP    = 400_000
LNS_MAX  = 40.0
RUN_K4   = False
REB_TOL  = 0.01            # largest |lnS stored - lnS rebuilt| accepted

OUT = os.path.join(PROJ, 'results', 'dichotomy_rescaled'); os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(PROJ, 'logs'), exist_ok=True)
LOG = open(os.path.join(PROJ, 'logs', 'dichotomy_rescaled.log'), 'a')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
log(f'\n===== cell 70 start {time.ctime()} =====')

# ------------------------------------------------------------------ solver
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

def required_lnS(M, mu, Ts, eta=ETA, n=32, passes=3):
    """ln of the least S with violation <= eta, per T (0 if S=1 suffices,
    inf if even S = e^LNS_MAX does not)."""
    lo = {T: 0.0 for T in Ts}; hi = {T: LNS_MAX for T in Ts}; res = {}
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

# ------------------------------------------------------- candidate builders
def harvest(names=('wide_chain', 'grid_r')):
    """Every definition of the named functions in code/ and scripts/, executed
    WITHOUT running the rest of the file: only imports, function definitions
    and constant assignments are kept."""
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
            def safe_import(nd):     # importing other repo modules can run their sweeps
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
    cands['grid_r'].setdefault('T3', ('code/section6_4_three_action.py', T3.grid_r))
    return cands

def build(fam, f, row):
    if fam == 'chain':
        out = f(int(row.H), int(row.W), float(row.r), float(row.p))
    else:
        out = f(int(row.grid), float(row.r), float(row.p))
    P, U, pi = out[0], set(out[1]), out[2]
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    return P, U, pi, mu

# ------------------------------------------------------------ stored sweep
cells = pd.read_csv(os.path.join(PROJ, 'results', 'dichotomy', 'cells.csv'))
cells = cells[cells.usable.astype(str).str.lower().isin(['true', '1'])].copy()
cells['lnS'] = cells.lnS_json.apply(json.loads)
inst_list = (cells[['regime', 'fam', 'H', 'W', 'r', 'p', 'grid']].drop_duplicates()
             .sort_values(['regime', 'fam', 'H', 'grid', 'r', 'p']).reset_index(drop=True))
# the instance list of the Section 6.2 sweep
inst_list.to_csv(os.path.join(PROJ, 'results', 'dichotomy_instances.csv'), index=False)
log(f'stored cells: {len(cells)}  instances: {len(inst_list)}  '
    f'({inst_list.groupby(["regime", "fam"]).size().to_dict()})  -> results/dichotomy_instances.csv')

# ----------------------------------------------- 0. solver against E itself
P0, U0, pi0 = E.build_chain(8, 0.0, 0.3)
mu0 = np.zeros(P0.shape[0]); mu0[0] = 1.0
for k in (1, 2):
    M0 = prep(P0, U0, pi0, k)
    mine = required_lnS(M0, mu0, [FIXED_TS[0]])[0]
    ref = np.log(E.required_S(P0, U0, pi0, P0.shape[0], 2, FIXED_TS[0], k, ETA, mu0))
    log(f'solver check  build_chain(8,0,0.3) k={k} T={FIXED_TS[0]}: vectorised {mine:.6f}  E.required_S {ref:.6f}  diff {mine-ref:+.2e}')
    assert abs(mine - ref) < 1e-3, 'vectorised solver disagrees with E.required_S: stop'

# ------------------------------------------------- A. which builder rebuilds
cands = harvest()
log(f'candidate builders: wide_chain {len(cands["wide_chain"])}, grid_r {len(cands["grid_r"])}')
chosen, brows = {}, []
for fam, name in (('chain', 'wide_chain'), ('grid', 'grid_r')):
    sub = cells[(cells.fam == fam) & (cells.k == 1)]
    sample = pd.concat([sub[sub.regime == 'irreversible'].head(2), sub[sub.regime == 'recoverable'].head(2)])
    best = None
    for h, (where, f) in cands[name].items():
        worst = 0.0
        try:
            for r in sample.itertuples():
                P, U, pi, mu = build(fam, f, r)
                got = required_lnS(prep(P, U, pi, 1), mu, FIXED_TS)
                worst = max(worst, float(np.max(np.abs(np.array(got) - np.array(r.lnS)))))
        except Exception as e:
            worst = np.inf; log(f'   {name} {h} ({where}): error {type(e).__name__}: {e}')
        brows.append(dict(family=fam, builder=name, hash=h, source=where, max_abs_dlnS=worst))
        log(f'   {fam:5s} {name} {h} from {where:32s} max |dlnS| on sample = {worst:.2e}')
        if best is None or worst < best[0]: best = (worst, h, where, f)
    if best and best[0] <= REB_TOL:
        chosen[fam] = best; log(f'>> {fam}: using {best[1]} from {best[2]}')
    else:
        log(f'>> {fam}: NO builder reproduces the stored numbers (best {best[0] if best else "none"}); '
            f'{fam} is not measured further')
pd.DataFrame(brows).to_csv(os.path.join(OUT, 'builders.csv'), index=False)

KEYCOLS = ['fam', 'H', 'W', 'r', 'p', 'grid', 'k']
COLS = {'rebuild': KEYCOLS + ['regime', 'max_abs_dlnS', 'stored_slope_last', 'rebuilt_slope_last', 'lnS_rebuilt', 'seconds'],
        'rescaled': KEYCOLS + ['regime', 'tau', 'T_first', 'T_last', 'status', 'slope_last', 'slope_four', 'lnS', 'seconds']}
def run_rows(path, rows_iter, fn):
    cols = COLS['rebuild' if path.endswith('rebuild.csv') else 'rescaled']
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    keys = set(map(tuple, done[['fam', 'H', 'W', 'r', 'p', 'grid', 'k']].astype(str).values)) if len(done) else set()
    for key, row in rows_iter:
        if tuple(map(str, key)) in keys: continue
        t0 = time.time(); rec = fn(row); rec['seconds'] = round(time.time() - t0, 1)
        rec.update(dict(zip(['fam', 'H', 'W', 'r', 'p', 'grid', 'k'], key)))
        pd.DataFrame([rec]).reindex(columns=cols).to_csv(path, mode='a', header=not os.path.exists(path), index=False)
        yield rec

# full rebuild of every stored cell on the fixed window
RB = os.path.join(OUT, 'rebuild.csv')
def rebuild_one(r):
    P, U, pi, mu = build(r.fam, chosen[r.fam][3], r)
    got = required_lnS(prep(P, U, pi, int(r.k)), mu, FIXED_TS)
    dl = np.array(got) - np.array(r.lnS)
    return dict(regime=r.regime, max_abs_dlnS=float(np.max(np.abs(dl))),
                stored_slope_last=r.slope_last, rebuilt_slope_last=slopes(FIXED_TS, got)[0],
                lnS_rebuilt=json.dumps([float(x) for x in got]))
todo = [(( r.fam, r.H, r.W, r.r, r.p, r.grid, int(r.k)), r) for r in cells.itertuples() if r.fam in chosen]
for rec in run_rows(RB, todo, rebuild_one):
    flag = '' if rec['max_abs_dlnS'] <= REB_TOL else '   << DOES NOT REPRODUCE'
    log(f'rebuild {rec["fam"]:5s} H={rec["H"]} r={rec["r"]} p={rec["p"]} grid={rec["grid"]} k={rec["k"]}: '
        f'max|dlnS| {rec["max_abs_dlnS"]:.1e}  slope stored {rec["stored_slope_last"]:.4f} rebuilt {rec["rebuilt_slope_last"]:.4f}{flag}')
rb = pd.read_csv(RB)
bad = rb[rb.max_abs_dlnS > REB_TOL]
log(f'\nREBUILD: {len(rb)} cells, {len(bad)} outside {REB_TOL}; largest |dlnS| {rb.max_abs_dlnS.max():.2e}')
if len(bad):
    log(bad[['fam', 'H', 'r', 'p', 'grid', 'k', 'max_abs_dlnS', 'stored_slope_last', 'rebuilt_slope_last']].to_string())
    log('STOPPING before stage B: the builders do not reproduce the stored values.'); LOG.close(); raise SystemExit

# ------------------------------------------------------ B. rescaled windows
RS = os.path.join(OUT, 'rescaled.csv')
def rescaled_one(r, k=None):
    k = int(r.k) if k is None else k
    P, U, pi, mu = build(r.fam, chosen[r.fam][3], r)
    M = prep(P, U, pi, k)
    why = checks(M)
    if why: return dict(regime=r.regime, tau=np.nan, status=why)
    tau = arrival_time(M, mu, P, pi)
    Ts = [int(round(m * tau)) for m in MULTS]
    if not np.isfinite(tau) or Ts[-1] > T_CAP:
        return dict(regime=r.regime, tau=tau, status=f'160 tau = {Ts[-1] if np.isfinite(tau) else "nan"} over cap')
    lnS = required_lnS(M, mu, Ts)
    last, four = slopes(Ts, lnS)
    return dict(regime=r.regime, tau=tau, T_first=Ts[0], T_last=Ts[-1], status='ok',
                slope_last=last, slope_four=four, lnS=json.dumps([float(x) for x in lnS]))
for regime in ('irreversible', 'recoverable'):
    todo = [((r.fam, r.H, r.W, r.r, r.p, r.grid, int(r.k)), r) for r in cells.itertuples()
            if r.fam in chosen and r.regime == regime]
    todo.sort(key=lambda kr: (kr[0][0] != 'grid', kr[0][1] if kr[0][1] == kr[0][1] else 0))
    for rec in run_rows(RS, todo, rescaled_one):
        log(f'rescaled {rec["regime"]:12s} {rec["fam"]:5s} H={rec["H"]} r={rec["r"]} p={rec["p"]} grid={rec["grid"]} '
            f'k={rec["k"]} tau={rec["tau"]:.1f}: ' +
            (f'slope last {rec["slope_last"]:.4f}  four-point {rec["slope_four"]:.4f}' if rec['status'] == 'ok' else rec['status']) +
            f'  ({rec["seconds"]}s)')

# ------------------------------------------------------------------ summary
def boot(x, B=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return (np.nan, np.nan)
    g = np.random.default_rng(seed); m = g.choice(x, (B, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))
rs = pd.read_csv(RS); ok = rs[rs.status == 'ok']
stored = pd.read_csv(os.path.join(PROJ, 'results', 'dichotomy', 'table.csv'))
log('\n' + '=' * 92)
log('SECTION 6.2 TABLE ON ARRIVAL-TIME WINDOWS (20-160 tau, last doubling), eta=1e-3, mean over instances')
log('=' * 92)
for regime in ('irreversible', 'recoverable'):
    for fam in ('chain', 'grid'):
        for k in (1, 2, 3):
            g = ok[(ok.regime == regime) & (ok.fam == fam) & (ok.k == k)]
            n_all = len(rs[(rs.regime == regime) & (rs.fam == fam) & (rs.k == k)])
            lo, hi = boot(g.slope_last)
            st = stored[(stored.regime == regime) & (stored.family == fam) & (stored.k == k)]
            sv = f'{st.slope.iloc[0]:.3f} [{st.slope_lo.iloc[0]:.3f}, {st.slope_hi.iloc[0]:.3f}]' if len(st) else 'n/a'
            pred = 1.0 if regime == 'irreversible' else 1.0 / k
            log(f'  {regime:12s} {fam:5s} k={k}  n={len(g)}/{n_all}  rescaled {g.slope_last.mean():.3f} '
                f'[{lo:.3f}, {hi:.3f}]  four-point {g.slope_four.mean():.3f}   fixed (stored) {sv}   pred {pred:.3f}')
skipped = rs[rs.status != 'ok']
if len(skipped):
    log(f'\nnot measured ({len(skipped)}): ' + '; '.join(sorted(set(skipped.status.str.replace(r"\d+", "#", regex=True)))))
log(f'longest single (instance, k): {rs.seconds.max():.0f}s')

# ------------------------------------------------------------ C. k = 4
if RUN_K4:
    K4 = os.path.join(OUT, 'k4.csv')
    inst = cells[cells.k == 1].drop_duplicates(['fam', 'H', 'W', 'r', 'p', 'grid'])
    subset = pd.concat([
        inst[(inst.fam == 'chain') & (inst.regime == 'irreversible') & inst.p.isin([0.06, 0.12])],
        inst[(inst.fam == 'chain') & (inst.regime == 'recoverable') & inst.r.isin([0.30])],
        inst[(inst.fam == 'grid') & inst.p.isin([0.18])]])
    todo = [((r.fam, r.H, r.W, r.r, r.p, r.grid, 4), r) for r in subset.itertuples() if r.fam in chosen]
    for rec in run_rows(K4, todo, lambda r: rescaled_one(r, k=4)):
        log(f'k=4 {rec["regime"]:12s} {rec["fam"]:5s} H={rec["H"]} r={rec["r"]} p={rec["p"]} grid={rec["grid"]}: ' +
            (f'slope last {rec["slope_last"]:.4f}  four-point {rec["slope_four"]:.4f}  pred '
             f'{1.0 if rec["regime"]=="irreversible" else 0.25:.3f}' if rec['status'] == 'ok' else rec['status']))
log(f'===== cell 70 end {time.ctime()} =====')
LOG.close()

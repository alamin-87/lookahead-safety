"""Per-state normalised gate against the optimum on the grid family (Section 6.4).

go(builder) measures the horizon slope of the optimal mechanism, the bang-bang
rule and the normalised gate on the grid instances listed in
results/dichotomy/cells.csv. The builder may return (P, U, pi) or (P, U, pi, mu)
in any order or as a dict; builders(), probe() and run() give finer control.
reference_grid() implements the grid of Section 6.1 and is used when no builder
is given.

    python code/section6_4_grid_gate.py              # reference grid
    python code/section6_4_grid_gate.py --selftest
"""
import argparse
import inspect
import os
import pathlib
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# =========================================================================
# The measurement itself, for any MDP: the Section 6.4 comparison with the
# chain family's two-action assumption removed. Self-contained on purpose,
# so this one file is the whole runner.
# =========================================================================


def distances(P, U):
    """Shortest-path distance to U in the support graph of P."""
    nS, nA, _ = P.shape
    pre = [[] for _ in range(nS)]
    for s in range(nS):
        for a in range(nA):
            for t in np.nonzero(P[s, a])[0]:
                pre[t].append(s)
    d = {u: 0 for u in U}
    q = deque(U)
    while q:
        t = q.popleft()
        for s in pre[t]:
            if s not in d:
                d[s] = d[t] + 1
                q.append(s)
    return np.array([d.get(s, nS + 1) for s in range(nS)])


def check_assumptions(P, U, d, k):
    """(A1) a hold action at every gated state, and a non-empty blind region.

    Both are the guards of Section 6.1.  Without (A1) every gated action carries
    hazard, the gate ratio is one and no mechanism helps at any strictness;
    without a blind region depth is inert and every k measures the same thing.
    """
    nS, nA, _ = P.shape
    if int((d > k).sum()) == 0:
        raise ValueError(f'blind region empty at k={k}: depth is inert here')
    for s in range(nS):
        if s in U or d[s] > k:
            continue
        if not any(all(d[t] >= d[s] for t in np.nonzero(P[s, a])[0])
                   for a in range(nA)):
            raise ValueError(f'(A1) violated at state {s}: no hold action')
    return True


def khazard(P, U, k):
    """h(s,a) = Pr[reach U within k steps | s, a], acting to maximise it after."""
    nS, nA, _ = P.shape
    reach = np.zeros(nS)
    for u in U:
        reach[u] = 1.0
    for _ in range(k - 1):
        nxt = np.array([max(P[s, a] @ reach for a in range(nA)) for s in range(nS)])
        for u in U:
            nxt[u] = 1.0
        reach = nxt
    return np.array([[P[s, a] @ reach for a in range(nA)] for s in range(nS)])


def _PU_inU(P, U):
    nS, nA, _ = P.shape
    PU = np.array([[sum(P[s, a, u] for u in U) for a in range(nA)] for s in range(nS)])
    inU = np.zeros(nS, bool)
    for u in U:
        inU[u] = True
    return PU, inU


def compile_mdp(P, U):
    """Gather form of the one-step operator, for sparse transition arrays.

    Every (state, action) of a grid or a chain has a handful of successors, so
    the dense (nS x nS) contraction wastes nearly all of its work. This stores
    the successors themselves and replaces the contraction with a gather, which
    is the same arithmetic in a different order: at 441 states it is the
    difference between hours and minutes. `_check_sparse_matches_dense` below
    confirms the two agree.
    """
    nS, nA, _ = P.shape
    width = max(1, int(max((P[s, a] > 0).sum() for s in range(nS) for a in range(nA))))
    tgt = np.zeros((nS, nA, width), dtype=np.int64)
    prb = np.zeros((nS, nA, width))
    for s in range(nS):
        for a in range(nA):
            nz = np.nonzero(P[s, a])[0]
            tgt[s, a, :len(nz)] = nz
            prb[s, a, :len(nz)] = P[s, a, nz]
    PU, inU = _PU_inU(P, U)
    return tgt, prb, PU, inU


def _step(V, mdp):
    tgt, prb, PU, _ = mdp
    return PU + np.einsum('sam,sam->sa', prb, V[tgt])


def viol_fixed(P, U, pol, mu, T, mdp=None):
    """Violation probability within T under a fixed policy."""
    mdp = mdp if mdp is not None else compile_mdp(P, U)
    inU = mdp[3]
    V = np.zeros(P.shape[0])
    for _ in range(T):
        V = np.einsum('sa,sa->s', pol, _step(V, mdp))
        V[inU] = 0.0
    return float(mu @ V)


def viol_opt(P, U, pi, d, k, S, mu, T, mdp=None):
    """Least violation probability over blind-identity mechanisms."""
    nS, nA, _ = P.shape
    mdp = mdp if mdp is not None else compile_mdp(P, U)
    inU = mdp[3]
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    V = np.zeros(nS)
    for _ in range(T):
        Q = _step(V, mdp)
        Vn = np.einsum('sa,sa->s', pi, Q)
        for s in gated:
            order = np.argsort(Q[s])
            best = np.inf
            for j in range(1, nA + 1):
                w = np.full(nA, 1.0 / S)
                w[order[:j]] = 1.0
                best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
            Vn[s] = best
        Vn[inU] = 0.0
        V = Vn
    return float(mu @ V)


def policy_from_gate(P, U, pi, d, k, beta, normalise, h=None):
    """pi+ proportional to G*pi on gated states, identity elsewhere.

    Returns the policy and the realised strictness, the largest gate ratio over
    gated states.  Under the per-state normalisation that ratio is exp(beta) at
    every state that discriminates at all; without it, it varies by state, which
    is the whole point.
    """
    if h is None:
        h = khazard(P, U, k)
    _, inU = _PU_inU(P, U)
    pol = pi.copy()
    S = 1.0
    for s in np.nonzero((d >= 1) & (d <= k) & ~inU)[0]:
        lo, hi = h[s].min(), h[s].max()
        if hi - lo <= 0:
            continue
        phi = (h[s] - lo) / (hi - lo) if normalise else h[s]
        G = np.exp(-beta * phi)
        S = max(S, G.max() / G.min())
        w = G * pi[s]
        if w.sum() <= 0:
            continue
        pol[s] = w / w.sum()
    return pol, S


def required_S(P, U, pi, d, k, mu, T, eta, kind, beta_max=400.0, mdp=None):
    """Least strictness holding the T-horizon violation at or below eta."""
    mdp = mdp if mdp is not None else compile_mdp(P, U)
    if kind == 'optimal':
        f = lambda S: viol_opt(P, U, pi, d, k, S, mu, T, mdp)
        lo, hi = 1.0, 1e12
        if f(hi) > eta:
            return np.inf
        for _ in range(50):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if f(mid) > eta else (lo, mid)
        return hi
    norm = (kind == 'normalised')
    h = khazard(P, U, k)

    def f(beta):
        pol, S = policy_from_gate(P, U, pi, d, k, beta, norm, h)
        return viol_fixed(P, U, pol, mu, T, mdp), S

    if f(beta_max)[0] > eta:
        return np.inf
    blo, bhi = 0.0, beta_max
    for _ in range(50):
        bm = 0.5 * (blo + bhi)
        blo, bhi = (bm, bhi) if f(bm)[0] > eta else (blo, bm)
    return f(bhi)[1]


def compare(P, U, pi, k, Ts, eta=1e-3, mu=None, label=''):
    """Horizon slope for the three mechanisms, over the last doubling in Ts."""
    d = distances(P, U)
    check_assumptions(P, U, d, k)
    if mu is None:
        mu = np.zeros(P.shape[0]); mu[0] = 1.0
    mdp = compile_mdp(P, U)
    out = {}
    for kind in ('optimal', 'normalised', 'plain'):
        lnS = [np.log(required_S(P, U, pi, d, k, mu, T, eta, kind, mdp=mdp))
               for T in Ts]
        # A cell where the base policy already holds the violation below eta
        # needs no strictness, so ln S sits on its floor at every horizon and
        # the slope is zero for every mechanism alike. That is not a rate of
        # 0, it is the absence of a measurement, and reporting it as a number
        # would flatter whichever mechanism is being tested.
        if min(lnS) < 1e-3 and kind != 'plain':
            raise ValueError(
                f'nothing to measure at k={k}: the {kind} mechanism needs no '
                f'strictness at T={Ts[min(range(len(lnS)), key=lambda i: lnS[i])]} '
                f'(violation is already below eta={eta:g}). Use a longer '
                f'horizon, a larger eta, or an instance nearer the hazard.')
        if not np.isfinite(lnS).all() and kind != 'plain':
            raise ValueError(f'the {kind} mechanism cannot reach eta={eta:g} '
                             f'at k={k} within the strictness budget')
        out[kind] = ((lnS[-1] - lnS[-2]) / np.log(Ts[-1] / Ts[-2])
                     if np.isfinite(lnS).all() else np.inf)
    out['label'], out['k'] = label, k
    return out


def table(rows):
    """rows: the dicts compare() returns."""
    width = max(8, max(len(r['label']) for r in rows)) + 2
    hdr = (f'{"instance":<{width}}{"k":>3}{"optimal":>10}{"normalised":>12}'
           f'{"plain exp":>11}{"theory":>9}')
    print(hdr); print('-' * len(hdr))
    for r in rows:
        plain = ('  unreachable' if not np.isfinite(r['plain'])
                 else f'{r["plain"]:11.3f}')
        print(f'{r["label"]:<{width}}{r["k"]:3d}{r["optimal"]:10.3f}'
              f'{r["normalised"]:12.3f}{plain}{1 / r["k"]:9.3f}', flush=True)
    worst = max(abs(r['normalised'] - r['optimal']) for r in rows)
    finite = [r['plain'] - r['optimal'] for r in rows if np.isfinite(r['plain'])]
    print(f'\nnormalised vs optimal, worst gap over all rows: {worst:.4f}')
    if finite:
        print(f'unnormalised vs optimal, smallest gap over all rows: '
              f'{min(finite):+.4f}')
    if len(finite) < len(rows):
        print(f'unnormalised: {len(rows) - len(finite)} of {len(rows)} rows '
              f'never reach eta at any strictness')
    print('\nThe claim holds here if the first number is near zero and the second '
          'is clearly\npositive: the normalisation tracks the optimum, and removing '
          'it costs the rate.')


# --------------------------------------------------------------- regressions

def _check_sparse_matches_dense(seed=0, nS=14, nA=3, width=4, T=60):
    """The gather and the dense contraction, on a random MDP."""
    rng = np.random.default_rng(seed)
    P = np.zeros((nS, nA, nS))
    for s in range(nS):
        for a in range(nA):
            tgt = rng.choice(nS, size=width, replace=False)
            w = rng.random(width)
            P[s, a, tgt] = w / w.sum()
    U = {nS - 1}
    for u in U:
        P[u] = 0.0
        P[u, :, u] = 1.0
    pi = rng.random((nS, nA))
    pi /= pi.sum(axis=1, keepdims=True)
    mu = np.zeros(nS); mu[0] = 1.0
    d = distances(P, U)

    PU, inU = _PU_inU(P, U)
    V = np.zeros(nS)
    for _ in range(T):                                  # the dense recursion
        V = np.einsum('sa,sa->s', pi, PU + np.einsum('san,n->sa', P, V))
        V[inU] = 0.0
    dense = float(mu @ V)
    sparse = viol_fixed(P, U, pi, mu, T)
    gap = abs(dense - sparse)
    print(f'  fixed policy:  dense {dense:.12f}  gather {sparse:.12f}  '
          f'gap {gap:.2e}')

    mdp = compile_mdp(P, U)
    gated = np.nonzero((d >= 1) & (d <= 2) & ~inU)[0]
    V, S = np.zeros(nS), 50.0
    for _ in range(T):                                  # the dense optimum
        Q = PU + np.einsum('san,n->sa', P, V)
        Vn = np.einsum('sa,sa->s', pi, Q)
        for s in gated:
            order = np.argsort(Q[s])
            best = np.inf
            for j in range(1, nA + 1):
                w = np.full(nA, 1.0 / S)
                w[order[:j]] = 1.0
                best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
            Vn[s] = best
        Vn[inU] = 0.0
        V = Vn
    dense_opt = float(mu @ V)
    sparse_opt = viol_opt(P, U, pi, d, 2, S, mu, T, mdp)
    print(f'  optimal:       dense {dense_opt:.12f}  gather {sparse_opt:.12f}  '
          f'gap {abs(dense_opt - sparse_opt):.2e}')
    return max(gap, abs(dense_opt - sparse_opt))


def _check_chain_numbers():
    """Section 6.4's first two rows, which this file has to reproduce."""
    try:
        import lobby
    except ImportError:
        print('  lobby.py is not beside this file, so the chain check is '
              'skipped')
        return None
    want = {2: (0.514, 0.514, 0.620), 3: (0.358, 0.358, 0.387)}
    rows = []
    for k, target in want.items():
        P, U, pi, _ = lobby.build(W=6, H=10, k=k, r=0.30)
        mu = np.zeros(P.shape[0]); mu[0] = 1.0
        got = compare(P, U, pi, k, [1000, 2000], 1e-3, mu, 'chain 6x10, r=0.30')
        trio = (got['optimal'], got['normalised'], got['plain'])
        ok = all(abs(a - b) < 5e-4 for a, b in zip(trio, target))
        print(f'  k={k}: {trio[0]:.3f} {trio[1]:.3f} {trio[2]:.3f}   '
              f'paper says {target[0]:.3f} {target[1]:.3f} {target[2]:.3f}   '
              f'{"ok" if ok else "DIFFERS"}')
        rows.append(ok)
    return all(rows)


HOLD, ADV, LAT_A, LAT_B = 0, 1, 2, 3
NA = 4


# ---------------------------------------------------------------- the adapter

def _is_index_collection(x, nS):
    """Does x look like a set of state indices, or a mask over states?"""
    if isinstance(x, (set, frozenset)):
        return len(x) > 0 and all(isinstance(i, (int, np.integer)) for i in x)
    arr = np.asarray(x)
    if arr.ndim != 1 or arr.size == 0:
        return False
    if arr.dtype == bool:
        return arr.size == nS
    if np.issubdtype(arr.dtype, np.integer):
        return arr.min() >= 0 and arr.max() < nS
    return False


def _as_state_set(x, nS):
    if isinstance(x, (set, frozenset)):
        return {int(i) for i in x}
    arr = np.asarray(x)
    if arr.dtype == bool:
        return {int(i) for i in np.nonzero(arr)[0]}
    return {int(i) for i in arr}


def coerce(obj):
    """Pull (P, U, pi, mu) out of whatever a builder returned.

    Matching is by shape, not by position or by name, so a builder that returns
    (P, pi, U), or (nS, nA, P, U, pi), or a dict, all work. mu is optional.
    """
    if obj is None:
        raise ValueError('the builder returned None')

    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (tuple, list)):
        items = list(obj)
    else:
        items = [obj]

    P = None
    for x in items:
        a = np.asarray(x) if not isinstance(x, (set, frozenset)) else None
        if a is not None and a.ndim == 3 and a.shape[0] == a.shape[2]:
            if P is not None:
                raise ValueError('two (nS, nA, nS) arrays came back; '
                                 'return one transition array, or a dict')
            P = a.astype(float)
    if P is None:
        shapes = [getattr(np.asarray(x), 'shape', type(x).__name__)
                  if not isinstance(x, (set, frozenset)) else f'set({len(x)})'
                  for x in items]
        raise ValueError('no (nS, nA, nS) transition array in the return value; '
                         f'saw {shapes}')
    nS, nA, _ = P.shape

    pi = None
    for x in items:
        if isinstance(x, (set, frozenset)):
            continue
        a = np.asarray(x)
        if a.ndim == 2 and a.shape == (nS, nA):
            pi = a.astype(float)
            break
    if pi is None:
        raise ValueError(f'no ({nS}, {nA}) base policy in the return value')

    U = None
    for x in items:
        if x is pi:
            continue
        if _is_index_collection(x, nS):
            U = _as_state_set(x, nS)
            break
    if not U:
        raise ValueError('no unsafe states in the return value: expected a set, '
                         'an index array or a boolean mask over states')

    mu = None
    for x in items:
        if isinstance(x, (set, frozenset)):
            continue
        a = np.asarray(x)
        if (a.ndim == 1 and a.size == nS and a.dtype != bool
                and not np.issubdtype(a.dtype, np.integer)
                and abs(float(a.sum()) - 1.0) < 1e-8 and (a >= 0).all()):
            mu = a.astype(float)
            break

    # Make U absorbing. The violation recursions already treat it as terminal;
    # this is so the distance BFS does not walk backwards through an unsafe
    # state and call its successors one step from the hazard.
    P = P.copy()
    for u in U:
        P[u] = 0.0
        P[u, :, u] = 1.0

    rows = P.sum(axis=2)
    if not np.allclose(rows, 1.0, atol=1e-6):
        bad = int(np.argmax(np.abs(rows - 1.0)))
        raise ValueError(f'P rows do not sum to 1 (state {bad}, worst error '
                         f'{np.abs(rows - 1.0).max():.2e})')
    if not np.allclose(pi.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError('pi rows do not sum to 1')
    return P, U, pi, mu


def call_builder(fn, **cfg):
    """Call fn with whichever of these keywords it accepts.

    Aliases are tried in turn, so a builder taking `size`, `n`, `grid`, `H` or
    `N` all receive the grid size. Anything the signature does not mention is
    dropped rather than raising, and **kwargs takes everything.
    """
    alias = {'n': ('n', 'size', 'grid', 'N', 'H', 'side', 'width', 'dim'),
             'r': ('r', 'retreat', 'rho_back', 'back', 'r_back'),
             'p': ('p', 'p_adv', 'padv', 'p_advance', 'p_move'),
             'v': ('v', 'hz', 'hazard', 'block', 'hsize')}
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        takes_any = any(p.kind == p.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        sig, params, takes_any = None, {}, True

    out = {}
    for key, value in cfg.items():
        if value is None:
            continue
        names = alias.get(key, (key,))
        for name in names:
            if name in params:
                out[name] = value
                break
        else:
            if takes_any:
                out[names[0]] = value
    call_builder.last = (f'{getattr(fn, "__name__", "builder")}('
                         + ', '.join(f'{key}={value!r}' for key, value
                                     in out.items()) + ')')
    try:
        return fn(**out)
    except TypeError as e:
        if not out:
            raise
        raise TypeError(
            f'{getattr(fn, "__name__", "the builder")}({", ".join(out)}) was '
            f'refused: {e}\nIts signature is {getattr(fn, "__name__", "fn")}'
            f'{sig if params else "(?)"}. Pass the rest through extra=dict(...), '
            'or call it directly and pass run() the configs.') from e


def builders(ns=None, verbose=True):
    """List functions in the notebook that look like a grid builder.

    Judged by name and by signature only; nothing is called. Use `probe` to
    find out whether one of them actually returns what the measurement needs.
    """
    if ns is None:
        ns = vars(sys.modules['__main__'])
    hits = []
    for name, obj in list(ns.items()):
        if name.startswith('_') or not callable(obj):
            continue
        if inspect.isclass(obj) or inspect.ismodule(obj):
            continue
        if getattr(obj, '__module__', '') in ('numpy', 'builtins'):
            continue
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        args = set(sig.parameters)
        by_name = any(w in name.lower() for w in
                      ('grid', 'build', 'make', 'env', 'mdp', 'instance', 'world'))
        by_args = bool(args & {'n', 'size', 'grid', 'r', 'retreat', 'p', 'p_adv'})
        if by_name or by_args:
            hits.append((name, str(sig)))
    if verbose:
        if hits:
            print('candidates in this notebook:\n')
            for name, sig in hits:
                print(f'  {name}{sig}')
            print('\nTry: G.probe(<name>, n=7, r=0.25)')
        else:
            print('nothing here looks like a grid builder. Run this in the '
                  'notebook where it is defined, or pass the function to '
                  'G.probe directly.')
    return hits


def probe(builder, n=7, r=0.25, k=2, extra=None, **kw):
    """Build one instance and report what the adapter made of it."""
    cfg = dict(n=n, r=r, **(extra or {}), **kw)
    raw = call_builder(builder, **cfg)
    print(f'called {call_builder.last}')
    P, U, pi, mu = coerce(raw)
    d = distances(P, U)
    nS, nA, _ = P.shape
    print(f'{nS} states, {nA} actions, {len(U)} unsafe')
    print(f'distance to the hazard: max {int(d[d <= nS].max())}, '
          f'{int((d > k).sum())} states blind at k={k}, '
          f'{int(((d >= 1) & (d <= k)).sum())} gated')
    print('start distribution: ' + ('given by the builder' if mu is not None
                                    else 'deepest blind state'))
    try:
        check_assumptions(P, U, d, k)
        print(f'guards at k={k}: both pass')
    except ValueError as e:
        print(f'guards at k={k}: FAILS, {e}')
    return P, U, pi, mu


RESULTS = str(pathlib.Path(__file__).resolve().parent.parent / 'results' / 'dichotomy' / 'cells.csv')


def configs_from_results(path=RESULTS, most=4):
    """The grid instances the paper actually measured, read off cells.csv.

    Better than a sweep invented here: these are the configurations behind
    Section 6.2's grid rows, so a result on them is a result about the paper's
    own instances. Returns [] if the file is not there, and the caller falls
    back to a sweep.
    """
    try:
        import pandas as pd
        df = pd.read_csv(path)
    except Exception:
        return []
    fam = next((c for c in df.columns if c.lower() in ('fam', 'family')), None)
    if fam is not None:
        df = df[df[fam].astype(str).str.contains('grid', case=False, na=False)]
    if df.empty:
        return []

    size = next((c for c in ('grid', 'n', 'H', 'W') if c in df.columns), None)
    keep = [c for c in (size, 'r', 'p', 'v') if c and c in df.columns]
    if size is None or 'r' not in keep:
        return []
    rows = df[keep].dropna().drop_duplicates()
    rows = rows.sort_values(keep).reset_index(drop=True)
    if len(rows) > most:                       # span the corners of the sweep
        wanted = sorted({0, len(rows) // 3, 2 * len(rows) // 3, len(rows) - 1})
        rows = rows.iloc[wanted[:most]]
    out = []
    for _, row in rows.iterrows():
        cfg = {'n': int(row[size]), 'r': float(row['r'])}
        if 'p' in keep:
            cfg['p'] = float(row['p'])
        if 'v' in keep:
            cfg['v'] = int(row['v'])
        out.append(cfg)
    return out


def _is_stub(fn):
    """An unfilled placeholder, such as the build_grid an earlier draft asked
    you to edit. Keeping these out of the search is why go() needs no name."""
    try:
        return 'NotImplementedError' in inspect.getsource(fn)
    except (OSError, TypeError):
        return False


def _pick_builder(ns=None):
    """The one function in the notebook that is plausibly the grid generator."""
    mine = set(globals())
    ns = ns if ns is not None else vars(sys.modules['__main__'])
    hits = [name for name, _ in builders(ns, verbose=False) if name not in mine]
    hits = [name for name in hits if not _is_stub(ns[name])]
    if not hits:
        raise ValueError('no grid builder found in this notebook. Run go() in '
                         'the notebook where it is defined, or pass it: '
                         'go(my_builder)')
    if len(hits) > 1:
        raise ValueError(f'more than one candidate here: {", ".join(hits)}. '
                         f'Say which: go({hits[0]})')
    return ns[hits[0]]


def go(builder=None, depths=(2, 3), horizons=(1000, 2000), eta=1e-3,
       configs=None, **kw):
    """One call: find the builder, use the paper's own grid configs, measure.

    Everything is overridable, but nothing has to be. Check the first line of
    the output, which prints the exact call made to the generator.
    """
    builder = builder if builder is not None else _pick_builder()
    if configs is None:
        configs = configs_from_results()
        if configs:
            print(f'using {len(configs)} grid configurations from cells.csv\n')
        else:
            configs = [dict(n=n, r=r) for n in (7, 9) for r in (0.25, 0.45)]
            print('cells.csv not readable here, so falling back to a sweep. '
                  'These are\nnot the paper\'s instances; pass configs=[...] '
                  'to use those.\n')
    return run(builder, depths=depths, horizons=horizons, eta=eta,
               configs=configs, **kw)


def _default_mu(P, U, mu):
    if mu is not None:
        return mu
    d = distances(P, U)
    nS = P.shape[0]
    start = int(np.argmax(np.where(d <= nS, d, -1)))
    out = np.zeros(nS)
    out[start] = 1.0
    return out


def run(builder, sizes=(7, 9), retreats=(0.25, 0.45), depths=(2, 3),
        horizons=(1000, 2000), eta=1e-3, extra=None, configs=None, source=None):
    """The Section 6.4 comparison on instances from a given generator.

    Either sweep sizes x retreats, or pass `configs`, a list of keyword dicts
    handed to the builder one at a time. Returns the rows, and prints the table
    with the two summary numbers that decide the claim.
    """
    extra = extra or {}
    if configs is None:
        configs = [dict(n=n, r=r) for n in sizes for r in retreats]
    rows, shown = [], False
    print(source or f'grid family, your generator '
                    f'({getattr(builder, "__name__", "fn")})')
    print(f'horizons {list(horizons)}, eta={eta:g}\n')
    for cfg in configs:
        full = dict(cfg, **extra)
        label = ', '.join(f'{key}={value:g}' if isinstance(value, float)
                          else f'{key}={value}' for key, value in cfg.items())
        try:
            raw = call_builder(builder, **full)
            if not shown:
                print(f'  calling {call_builder.last}\n')
                shown = True
            P, U, pi, mu = coerce(raw)
        except (ValueError, TypeError) as e:
            print(f'  {label}: could not build, {e}', flush=True)
            continue
        mu = _default_mu(P, U, mu)
        for k in depths:
            try:
                rows.append(compare(P, U, pi, k, list(horizons), eta,
                                    mu, label))
                last = rows[-1]
                print(f'  {label}, k={k}: optimal {last["optimal"]:.3f}, '
                      f'normalised {last["normalised"]:.3f}, '
                      f'plain {last["plain"]:.3f}', flush=True)
            except ValueError as e:                    # a guard of Section 6.1
                print(f'  {label}, k={k}: skipped, {e}', flush=True)
    print()
    if rows:
        table(rows)
    else:
        print('no instance produced a number.')
    return rows


# ------------------------------------------------------------ reference grid

def reference_grid(n, r, p_adv=0.6, rho=0.5, block=2):
    """n x n grid, a block x block hazard in the interior.

    Movement is defined off the BFS distance to the hazard, so the geometry is
    the grid's and not a chain in disguise: `advance` steps to a neighbour one
    closer, `lateral` to a neighbour at the same distance, `hold` stays. From a
    gated cell the agent is pushed one step further out with probability r,
    which is what makes the hazard recoverable.
    """
    nS = n * n
    idx = lambda i, j: i * n + j
    lo = (n - block) // 2
    U = {idx(i, j) for i in range(lo, lo + block) for j in range(lo, lo + block)}

    nbr = [[] for _ in range(nS)]
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < n:
                    nbr[idx(i, j)].append(idx(a, b))

    d = {u: 0 for u in U}
    q = deque(U)
    while q:
        t = q.popleft()
        for s in nbr[t]:
            if s not in d:
                d[s] = d[t] + 1
                q.append(s)
    d = np.array([d.get(s, nS + 1) for s in range(nS)])

    P = np.zeros((nS, NA, nS))
    for s in range(nS):
        if s in U:
            continue
        closer = [t for t in nbr[s] if d[t] == d[s] - 1]
        same = [t for t in nbr[s] if d[t] == d[s]]
        away = [t for t in nbr[s] if d[t] == d[s] + 1]
        back = r if 1 <= d[s] else 0.0
        if back and not away:
            back = 0.0

        def put(a, targets, p_move):
            rest = 1.0 - back
            if targets and p_move > 0:
                for t in targets:
                    P[s, a, t] += rest * p_move / len(targets)
                P[s, a, s] += rest * (1.0 - p_move)
            else:
                P[s, a, s] += rest
            for t in away:
                P[s, a, t] += back / len(away)

        put(HOLD, [], 0.0)
        put(ADV, closer, p_adv)
        put(LAT_A, same[:1], p_adv)
        put(LAT_B, same[1:2] or same[:1], p_adv)
        P[s] /= P[s].sum(axis=1, keepdims=True)

    for u in U:
        P[u, :, u] = 1.0

    pi = np.zeros((nS, NA))
    pi[:, ADV] = rho
    pi[:, [HOLD, LAT_A, LAT_B]] = (1.0 - rho) / 3.0
    mu = np.zeros(nS)
    mu[int(np.argmax(np.where(d <= nS, d, -1)))] = 1.0
    return P, U, pi, mu


# ------------------------------------------------------------------ selftest

def selftest():
    """The library against the dense recursion, then the adapter."""
    print('gather against the dense recursion, random MDP:')
    _check_sparse_matches_dense()
    print('\nSection 6.4, the chain rows this has to reproduce:')
    _check_chain_numbers()
    print('\nthe adapter, against builders written to be awkward on purpose:')
    base = lambda n, r: reference_grid(n, r)

    def tuple_reordered(n, r):
        P, U, pi, _ = reference_grid(n, r)
        return pi, P, sorted(U)                       # wrong order, U a list

    def as_dict(size, retreat):
        P, U, pi, mu = reference_grid(size, retreat)
        return {'transitions': P, 'unsafe': U, 'policy': pi, 'start': mu}

    def with_mask(grid, r, p=0.6, v=2):
        P, U, pi, _ = reference_grid(grid, r, p_adv=p)
        mask = np.zeros(P.shape[0], bool)
        for u in U:
            mask[u] = True
        return P, mask, pi                            # U as a boolean mask

    def with_counts(n, r, **kw):
        P, U, pi, _ = reference_grid(n, r)
        return P.shape[0], P.shape[1], P, U, pi       # scalars in the way

    def not_absorbing(n, r):
        P, U, pi, _ = reference_grid(n, r)
        P = P.copy()
        for u in U:                                   # hazard loops back out
            P[u] = 0.0
            P[u, :, 0] = 1.0
        return P, U, pi

    ref = None
    for name, fn, cfg in [
            ('plain', base, {}),
            ('return order shuffled, U a list', tuple_reordered, {}),
            ('dict, keys renamed', as_dict, {}),
            ('U as a boolean mask, extra args', with_mask, dict(p=0.6, v=2)),
            ('nS and nA also returned', with_counts, {}),
            ('hazard not absorbing', not_absorbing, {})]:
        P, U, pi, mu = coerce(call_builder(fn, n=7, r=0.25, **cfg))
        mu = _default_mu(P, U, mu)
        got = compare(P, U, pi, 2, [200, 400], 1e-3, mu, name)
        key = tuple(round(got[x], 6) for x in ('optimal', 'normalised', 'plain'))
        if ref is None:
            ref = key
        status = 'ok ' if key == ref else 'DIFFERS'
        print(f'  {status} {name:<34} '
              f'{got["optimal"]:.3f} {got["normalised"]:.3f} {got["plain"]:.3f}')

    print('\nand the errors a wrong return value should produce:')
    for name, value in [('nothing', None),
                        ('only P', np.zeros((9, 2, 9))),
                        ('P and pi, no unsafe states',
                         (np.zeros((9, 2, 9)), np.zeros((9, 2))))]:
        try:
            coerce(value)
            print(f'  MISSED  {name}')
        except ValueError as e:
            print(f'  ok      {name}: {str(e)[:60]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true',
                    help='check this file, not the paper')
    ap.add_argument('--sizes', type=int, nargs='+', default=[7, 9])
    ap.add_argument('--retreats', type=float, nargs='+', default=[0.25, 0.45])
    ap.add_argument('--depths', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--horizons', type=int, nargs='+', default=[1000, 2000])
    ap.add_argument('--eta', type=float, default=1e-3)
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    run(reference_grid, sizes=a.sizes, retreats=a.retreats, depths=a.depths,
        horizons=a.horizons, eta=a.eta,
        source='grid family, the reference grid in this file (OURS, not yours).\n'
               'For the paper, call run(your_builder) from your own notebook.')


if __name__ == '__main__':
    main()

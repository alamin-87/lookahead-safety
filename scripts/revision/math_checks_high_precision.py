"""The failing cases of math_checks.py redone in 60-digit arithmetic (mpmath).

A. Proposition 2: every failing draw, with the smallest base probability involved and the
   minimiser among prefixes of the Q-sorted actions as well as among all subsets
   (Dirichlet(0.2) draws give base probabilities near 1e-10, below double precision).
B. The invariant-set closed form, against a 400-step bisection in mpmath.
Same seed and draw order as math_checks.py. Writes logs/revision/math_checks_high_precision.txt.
"""
import os, itertools, math
import numpy as np
try:
    import mpmath as mp
except ImportError:
    os.system('pip -q install mpmath'); import mpmath as mp
mp.mp.dps = 60

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
LOG = os.path.join(REPO, 'logs', 'revision', 'math_checks_high_precision.txt')
_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); _lines.append(s)

# A. replay math_checks.py's draws exactly
rng = np.random.default_rng(20261123)       # same seed and draw order as math_checks.py
def v_set_f(S, pi, Q, B):
    w = np.where(B, S * pi, pi); return (w * Q).sum() / w.sum()
def v_set_m(S, pi, Q, B):
    num = mp.mpf(0); den = mp.mpf(0)
    for p, q, b in zip(pi, Q, B):
        w = mp.mpf(S) * p if b else mp.mpf(p)
        num += w * q; den += w
    return num / den
def s_bound(pi, Q):
    X = (pi[1:] * (Q[1:] - Q[0])).sum()
    return (pi[0] + pi[1]) * X / (pi[0] * pi[1] * (Q[1] - Q[0]))
Sgrid = np.exp(np.linspace(0, np.log(1e7), 200))
cases = []
for trial in range(3000):
    nA = int(rng.choice([2, 3, 4, 5, 6, 8]))
    kind = trial % 3
    if kind == 0:   Q = np.sort(rng.uniform(0, 1, nA))
    elif kind == 1: Q = np.sort(rng.beta(0.3, 0.3, nA))
    else:           Q = np.sort(np.r_[rng.uniform(0, .5), rng.uniform(.5, .5 + 1e-3, nA - 1)])
    if Q[1] - Q[0] <= 1e-12: continue
    pi = rng.dirichlet(np.ones(nA) * rng.choice([0.2, 1.0, 5.0]))
    if pi[0] < 1e-9 or pi[1] < 1e-9: continue
    Sb = s_bound(pi, Q)
    sets = [np.array(b, bool) for b in itertools.product([0, 1], repeat=nA) if any(b)]
    single = np.zeros(nA, bool); single[0] = True
    bad = False
    for S in (Sb * 1.0001, Sb * 2, Sb * 100):
        if min(v_set_f(S, pi, Q, b) for b in sets if not np.array_equal(b, single)) <= v_set_f(S, pi, Q, single): bad = True
    for S in Sb * np.exp(np.linspace(0, 6, 25)):
        if min(v_set_f(S, pi, Q, b) for b in sets if not np.array_equal(b, single)) <= v_set_f(S, pi, Q, single): bad = True
    if bad: cases.append((trial, nA, Q.copy(), pi.copy(), Sb))
say('=' * 78); say(f'A. Proposition 2: {len(cases)} instances failed in double precision; redone in 60 digits'); say('=' * 78)
genuine = 0
for trial, nA, Q, pi, Sb in cases:
    sets = [np.array(b, bool) for b in itertools.product([0, 1], repeat=nA) if any(b)]
    single = np.zeros(nA, bool); single[0] = True
    prefixes = [np.arange(nA) < j for j in range(2, nA + 1)]
    worst_all = mp.inf; worst_pre = mp.inf; arg = None
    for S in list(Sb * np.array([1.0001, 2, 100])) + list(Sb * np.exp(np.linspace(0, 6, 25))):
        v1 = v_set_m(S, pi, Q, single)
        for b in sets:
            if np.array_equal(b, single): continue
            gap = v_set_m(S, pi, Q, b) - v1
            # actions of (near-)zero base probability are excluded by the proposition's "uniquely up to"
            extra = [i for i in range(nA) if b[i] and i != 0]
            negligible = all(pi[i] < 1e-12 for i in extra) and b[0]
            if not negligible and gap < worst_all: worst_all, arg = gap, (S, b.astype(int).tolist())
        for b in prefixes:
            worst_pre = min(worst_pre, v_set_m(S, pi, Q, b) - v1)
    real = worst_all <= 0 or worst_pre <= 0
    genuine += int(real)
    say(f'  trial {trial}: nA={nA}, min pi={pi.min():.2e}, pi1={pi[0]:.2e}, pi2={pi[1]:.2e}, '
        f'Q2-Q1={Q[1]-Q[0]:.2e}, bound={Sb:.3e}')
    say(f'     60-digit min gap over prefixes {mp.nstr(worst_pre, 5)}, over all sets (excluding pi<1e-12 extras) '
        f'{mp.nstr(worst_all, 5)}  -> {"GENUINE COUNTEREXAMPLE" if real else "float artefact"}')
    if real: say('     worst set/S:', arg, 'Q=', np.round(Q, 6).tolist(), 'pi=', [f"{p:.3e}" for p in pi])
say(f'A verdict: {genuine} genuine counterexamples out of {len(cases)} double-precision failures')

# E. invariant-set closed form
say(''); say('=' * 78); say('E. invariant-set closed form vs 60-digit bisection'); say('=' * 78)
def p_violate_m(u, S, T):
    u = mp.mpf(u); S = mp.mpf(S)
    q = (u / S) / ((u / S) + (1 - u)); return 1 - (1 - q) ** T
def S_bisect_m(u, eta, T):
    lo, hi = mp.mpf(1), mp.mpf(10) ** 18
    for _ in range(400):
        mid = mp.sqrt(lo * hi)
        if p_violate_m(u, mid, T) > eta: lo = mid
        else: hi = mid
    return hi
worst = mp.mpf(0); worst_f = 0.0
for u in (0.05, 0.2, 0.5, 0.9):
    for eta in (mp.mpf('1e-2'), mp.mpf('1e-3'), mp.mpf('1e-5')):
        for T in (10, 100, 1000, 10**5):
            d = 1 - (1 - eta) ** (mp.mpf(1) / T)
            S_cf = mp.mpf(u) / (1 - mp.mpf(u)) * (1 - d) / d
            rel = abs(S_cf - S_bisect_m(u, eta, T)) / S_cf
            worst = max(worst, rel)
            # the double-precision version of the closed form, for comparison
            d_f = -math.expm1(math.log1p(-float(eta)) / T)
            S_f = u / (1 - u) * (1 - d_f) / d_f
            worst_f = max(worst_f, abs(S_f - float(S_cf)) / float(S_cf))
say(f'  max relative difference, closed form vs 60-digit bisection: {mp.nstr(worst, 3)}')
say(f'  max relative difference, double-precision closed form (expm1/log1p) vs 60-digit: {worst_f:.2e}')
say(f'E verdict: {"closed form exact; math_checks.py failures were double-precision bisection error" if worst < mp.mpf("1e-30") else "CHECK"}')

open(LOG, 'w').write('\n'.join(_lines) + '\n')
say(''); say('saved to', LOG)

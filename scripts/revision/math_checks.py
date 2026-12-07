"""Numerical checks of the stated mathematics; each block reports PASS or FAIL.

A. Proposition 2: the mediant step, uniqueness of the singleton above S-dagger (over all
   subsets), and S-dagger >= the true crossover.
B. Theorem 4 / Corollary 3: ess sup |d log G| >= ln S / Delta over many gate shapes, with
   equality for the exponential gate, and the radius bound r <= gamma / (ln S L_Phi / Delta + L_g).
C. Proposition A.2: G = S^-(k+1-D)_+ on M_H is a function of the k-step tree, is 1 on the
   blind region, and gives ratio S between stay and advance at every gated state.
D. Appendix A.1: over step-varying blind-identity gates on M_H, maximal suppression at
   every step is optimal, so the time-homogeneous S* is exact.
E. Appendix A.5: the invariant-set closed form S* = u/(1-u) (1-d)/d against bisection.
F. Proposition A.1's bound equals Proposition A.3's at qhat = rho, t0 = T/2, delta = 1/2.
G. Appendix B: the strict-containment witness moves the occupancy ratio to S times the base ratio.
Double-precision failures are redone in math_checks_high_precision.py.
Writes results/checks/math_checks.csv and logs/revision/math_checks.txt.
"""
import os, itertools, math
import numpy as np, pandas as pd

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
OUT = os.path.join(REPO, 'results', 'checks'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(REPO, 'logs', 'revision', 'math_checks.txt')
_lines, summary = [], []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); _lines.append(s)
def record(block, check, n, fails, worst=''):
    summary.append(dict(block=block, check=check, cases=n, failures=fails, worst=str(worst),
                        verdict='PASS' if fails == 0 else 'FAIL'))
    say(f'  [{"PASS" if fails == 0 else "FAIL"}] {check}: {n} cases, {fails} failures {worst}')

rng = np.random.default_rng(20261123)

# A. Proposition 2
say('=' * 78); say('A. Proposition 2'); say('=' * 78)
def v_set(S, pi, Q, B):
    w = np.where(B, S * pi, pi); return (w * Q).sum() / w.sum()
def s_bound(pi, Q):
    X = (pi[1:] * (Q[1:] - Q[0])).sum()
    return (pi[0] + pi[1]) * X / (pi[0] * pi[1] * (Q[1] - Q[0]))
Sgrid = np.exp(np.linspace(0, np.log(1e7), 200))
n_med = f_med = 0; n_uni = f_uni = 0; n_cr = f_cr = 0; worst_med = 0.0
for trial in range(3000):
    nA = int(rng.choice([2, 3, 4, 5, 6, 8]))
    kind = trial % 3
    if kind == 0:   Q = np.sort(rng.uniform(0, 1, nA))
    elif kind == 1: Q = np.sort(rng.beta(0.3, 0.3, nA))              # values near 0 and 1
    else:           Q = np.sort(np.r_[rng.uniform(0, .5), rng.uniform(.5, .5 + 1e-3, nA - 1)])  # near-tie above Q1
    if Q[1] - Q[0] <= 1e-12: continue
    pi = rng.dirichlet(np.ones(nA) * rng.choice([0.2, 1.0, 5.0]))
    if pi[0] < 1e-9 or pi[1] < 1e-9: continue
    c = pi[1] * (Q[1] - Q[0]) / (pi[0] + pi[1])
    for j in range(2, nA + 1):                     # mediant step: v_j - Q1 >= c for every S >= 1
        B = np.arange(nA) < j
        gaps = np.array([v_set(S, pi, Q, B) - Q[0] for S in Sgrid])
        n_med += 1
        if (gaps < c - 1e-12).any():
            f_med += 1; worst_med = min(worst_med, (gaps - c).min())
    Sb = s_bound(pi, Q)
    sets = [np.array(b, bool) for b in itertools.product([0, 1], repeat=nA) if any(b)]
    single = np.zeros(nA, bool); single[0] = True
    for S in (Sb * 1.0001, Sb * 2, Sb * 100):      # uniqueness above the bound, over all subsets
        v1 = v_set(S, pi, Q, single)
        others = [v_set(S, pi, Q, b) for b in sets if not np.array_equal(b, single)]
        n_uni += 1
        if min(others) <= v1: f_uni += 1
    # true crossover <= bound: singleton best at every S on a grid above the bound
    n_cr += 1
    for S in Sb * np.exp(np.linspace(0, 6, 25)):
        v1 = v_set(S, pi, Q, single)
        if min(v_set(S, pi, Q, b) for b in sets if not np.array_equal(b, single)) <= v1:
            f_cr += 1; break
record('A', 'mediant step v_j - Q1 >= c for all j>=2 and S in [1,1e7]', n_med, f_med, worst_med)
record('A', 'singleton unique minimiser over all subsets at S just above, 2x and 100x the bound', n_uni, f_uni)
record('A', 'singleton optimal at every S above the bound (bound >= true crossover)', n_cr, f_cr)
# tie example: Q=(0,0,1), pi uniform: v1/v2 -> 2
r = [v_set(S, np.ones(3)/3, np.array([0., 0., 1.]), np.array([1, 0, 0], bool)) /
     v_set(S, np.ones(3)/3, np.array([0., 0., 1.]), np.array([1, 1, 0], bool)) for S in (1e2, 1e4, 1e6)]
record('A', 'tie example v1/v2 -> 2 (paper: gap never closes)', 3, int(not (abs(r[-1] - 2) < 1e-4 and all(x > 1 for x in r))), [round(x, 6) for x in r])

# B. Theorem 4 / Corollary 3
say(''); say('=' * 78); say('B. Theorem 4 and Corollary 3'); say('=' * 78)
Delta = 1.0; x = np.linspace(0, Delta, 200001)
def gates(S):
    lnS = np.log(S)
    return {
        'exponential': np.exp(lnS * (x - Delta)),
        'sigmoid': 1 / S + (1 - 1 / S) / (1 + np.exp(-20 * (x - 0.5))),
        'floored-linear': 1 / S + (1 - 1 / S) * x,
        'piecewise-linear': np.interp(x, [0, .3, .7, 1], [1 / S, 1 / S, 1, 1]),
        'power': (1 / S) ** (1 - x) ** 2,
        'cosine': 1 / S + (1 - 1 / S) * (1 - np.cos(np.pi * x)) / 2,
        'tanh': 1 / S + (1 - 1 / S) * (np.tanh(8 * (x - .5)) + 1) / 2,
    }
n4 = f4 = 0; eqfail = 0; worst4 = np.inf
for S in (1.5, 3, 10, 100, 1e3, 1e5):
    for name, G in gates(S).items():
        Sg = G.max() / G.min()
        slope = np.abs(np.diff(np.log(G)) / np.diff(x)).max()
        bound = np.log(Sg) / Delta
        n4 += 1; worst4 = min(worst4, slope / bound)
        if slope < bound * (1 - 1e-6): f4 += 1
        if name == 'exponential' and abs(slope / bound - 1) > 1e-6: eqfail += 1
record('B', 'Theorem 4: ess sup |d log G| >= ln S / Delta (7 gate shapes x 6 strictnesses)', n4, f4, f'min ratio {worst4:.6f}')
record('B', 'exponential gate attains Theorem 4 with equality', 6, eqfail)
gamma, LPhi, Lg = 1.0, 4.0, 4.0
rows = []
for S in np.exp(np.linspace(np.log(10), np.log(1e12), 12)):
    lnS = np.log(S)
    r_exp = gamma / (lnS * LPhi / Delta + Lg)             # r = gamma / (2 L), L = (max|dlogG| L_Phi + L_g)/2
    rows.append(dict(S=S, r_exp=r_exp, r_exp_lnS=r_exp * lnS))
R = pd.DataFrame(rows)
lim = gamma * Delta / LPhi
trend_ok = bool(np.all(np.diff(R.r_exp_lnS) > 0) and abs(R.r_exp_lnS.iloc[-1] - lim) / lim < 0.2)
record('B', 'Corollary 3: r*ln S rises towards gamma*Delta/L_Phi for the exponential gate (Theta(1/ln S))', len(R), int(not trend_ok),
       f'r ln S at S=1e12: {R.r_exp_lnS.iloc[-1]:.4f} vs limit {lim:.4f}')
worse = 0
for S in (10, 1e3, 1e6):
    for name, G in gates(S).items():
        slope = np.abs(np.diff(np.log(G)) / np.diff(x)).max()
        r = gamma / (slope * LPhi + Lg); r_e = gamma / (np.log(S) / Delta * LPhi + Lg)
        if r > r_e * (1 + 1e-6): worse += 1
record('B', 'no gate shape beats the exponential gate on the radius bound', 21, worse)

# C. Proposition A.2 gate
say(''); say('=' * 78); say('C. Proposition A.2 gate G = S^{-(k+1-D)_+} on M_H'); say('=' * 78)
def tree_D(i, a, H, k):
    """Depth (1..k) of the first U node in (i,a)'s k-step future on M_H, inf if none.
       Actions: 'adv' moves i->i+1 w.p. rho (else stays), 'stay' keeps i. U = {H}.
       First step depth 1; U reachable first at depth = number of advances needed."""
    need = H - i                     # advances needed to reach H
    first = 1 if a == 'adv' else 2   # 'stay' cannot advance at step 1
    D = first + need - 1
    return D if D <= k else math.inf
nC = fC = 0
for H in (5, 8, 12, 30):
    for k in range(1, min(H, 7)):
        for S in (2.0, 10.0, 1e4):
            G = lambda i, a: S ** (-max(k + 1 - tree_D(i, a, H, k), 0)) if tree_D(i, a, H, k) != math.inf else 1.0
            for i in range(H):
                d = H - i
                if d > k:          # blind
                    nC += 1; fC += int(not (G(i, 'adv') == 1.0 and G(i, 'stay') == 1.0))
                else:              # gated, j = k - d
                    j = k - d
                    ok = (math.isclose(G(i, 'adv'), S ** (-(j + 1)), rel_tol=1e-12) and
                          math.isclose(G(i, 'stay'), S ** (-j), rel_tol=1e-12) and
                          math.isclose(G(i, 'stay') / G(i, 'adv'), S, rel_tol=1e-12))
                    nC += 1; fC += int(not ok)
            # (ii-a): actions whose futures are isomorphic get equal gates: (i,adv) ~ (i+1,stay)
            for i in range(H - 1):
                nC += 1
                fC += int(not math.isclose(G(i, 'adv'), G(i + 1, 'stay'), rel_tol=1e-12))
record('C', 'blind value 1, gated values S^-(j+1)/S^-j with ratio S, and equal gates on isomorphic trees', nC, fC)

# D. exactness of homogeneous S
say(''); say('=' * 78); say('D. Time-homogeneous maximal suppression is optimal over step-varying gates'); say('=' * 78)
def hit_prob_homog(H, k, rho, S, T):
    pS = rho / (rho + S * (1 - rho))
    p = np.array([rho if H - i > k else pS for i in range(H)])
    v = np.zeros(H + 1); v[0] = 1.0; hit = 0.0
    for _ in range(T):
        nv = np.zeros(H + 1)
        nv[:H] += v[:H] * (1 - p); nv[1:H + 1] += v[:H] * p
        hit += nv[H]; nv[H] = 0.0; v = nv
    return hit
def hit_prob_dp(H, k, rho, S, T):
    """Backward induction: at every gated (i,h) the mechanism picks the advance probability anywhere in
       [rho/(rho+S(1-rho)), rho*S/(rho*S+1-rho)] (gate ratio <= S); blind states use rho. Minimise."""
    lo = rho / (rho + S * (1 - rho)); hi = rho * S / (rho * S + 1 - rho)
    V = np.zeros(H + 1); V[H] = 1.0               # value with 0 steps left: 1 if already absorbed
    for _ in range(T):
        W = np.zeros(H + 1); W[H] = 1.0
        for i in range(H):
            if H - i > k:
                W[i] = rho * V[i + 1] + (1 - rho) * V[i]
            else:
                W[i] = min(p * V[i + 1] + (1 - p) * V[i] for p in (lo, hi))   # linear in p: an endpoint is optimal
        V = W
    return V[0]
nD = fD = 0; worstD = 0.0
for H in (4, 8, 14):
    for k in range(1, min(H, 5)):
        for rho in (0.1, 0.3, 0.5, 0.8):
            for S in (1.5, 10.0, 1e3):
                for T in (H, 3 * H, 60):
                    a, b = hit_prob_homog(H, k, rho, S, T), hit_prob_dp(H, k, rho, S, T)
                    nD += 1; diff = abs(a - b) / max(b, 1e-300); worstD = max(worstD, diff)
                    fD += int(diff > 1e-9)
record('D', 'homogeneous maximal suppression = backward-induction optimum over step-varying gates', nD, fD, f'max rel diff {worstD:.2e}')

# E. invariant-set closed form
say(''); say('=' * 78); say('E. Appendix A.5 invariant-set closed form'); say('=' * 78)
def p_violate(u, S, T):
    q = (u / S) / ((u / S) + (1 - u)); return 1 - (1 - q) ** T
def S_bisect(u, eta, T):
    lo, hi = 1.0, 1e18
    for _ in range(400):
        mid = math.sqrt(lo * hi)
        if p_violate(u, mid, T) > eta: lo = mid
        else: hi = mid
    return hi
nE = fE = 0; worstE = 0.0; resid = []
for u in (0.05, 0.2, 0.5, 0.9):
    for eta in (1e-2, 1e-3, 1e-5):
        for T in (10, 100, 1000, 10**5):
            d = 1 - (1 - eta) ** (1 / T)
            S_cf = u / (1 - u) * (1 - d) / d
            S_bs = S_bisect(u, eta, T)
            nE += 1; rel = abs(S_cf - S_bs) / S_bs; worstE = max(worstE, rel); fE += int(rel > 1e-9)
            resid.append(abs(math.log(S_cf) - (math.log(u * T / eta) + math.log(1 / (1 - u)))) / eta)
record('E', 'closed form S* equals bisection', nE, fE, f'max rel diff {worstE:.2e}')
record('E', '|ln S* - [ln(uT/eta)+ln(1/(1-u))]| / eta bounded (O(eta))', len(resid), int(max(resid) > 2.0), f'max ratio {max(resid):.3f}')

# F. A.1 is A.3 at t0=T/2, delta=1/2
say(''); say('=' * 78); say('F. Proposition A.1 = Proposition A.3 at q_hat=rho, t0=T/2, delta=1/2'); say('=' * 78)
nF = fF = 0
for rho in (0.1, 0.3, 0.5):
    for k in (1, 2, 3, 5):
        for T in (100, 400, 2000):
            for S in (rho * T / 2, rho * T, 10 * rho * T):
                a1 = (math.exp(-2) / 2) * (rho * T / (2 * k * S)) ** k
                a3 = (1 - 0.5) * math.exp(-2) * (rho * (T / 2) / (k * S)) ** k
                nF += 1; fF += int(not math.isclose(a1, a3, rel_tol=1e-12))
                # hypotheses coincide: rho T <= 2S <=> q_hat t0 <= S
                nF += 1; fF += int((rho * T <= 2 * S) != (rho * (T / 2) <= S))
record('F', 'equal bounds and equal hypotheses', nF, fF)

# G. Appendix B witness
say(''); say('=' * 78); say('G. Appendix B strict-containment witness'); say('=' * 78)
nG = fG = 0
for _ in range(200):
    p = rng.dirichlet(np.ones(2)); S = float(rng.choice([1.5, 4.0, 50.0]))
    G = np.array([S, 1.0]); pplus = G * p / (G * p).sum()      # blind-identity gate S on action a
    ratio_bi = pplus[0] / pplus[1]; ratio_base = p[0] / p[1]
    nG += 1; fG += int(not math.isclose(ratio_bi, S * ratio_base, rel_tol=1e-12) or math.isclose(ratio_bi, ratio_base))
    # a (k,S)-mechanism must give the two actions equal gates (ii-a / ii-b), so the ratio stays at base
    Gks = np.array([0.7, 0.7]); pk = Gks * p / (Gks * p).sum()
    nG += 1; fG += int(not math.isclose(pk[0] / pk[1], ratio_base, rel_tol=1e-12))
record('G', 'witness ratio = S x base (blind-identity) vs base ((k,S)), S>1', nG, fG)

# summary
D_ = pd.DataFrame(summary); D_.to_csv(os.path.join(OUT, 'math_checks.csv'), index=False)
say(''); say('=' * 78); say('SUMMARY'); say('=' * 78)
say(D_[['block', 'check', 'cases', 'failures', 'verdict']].to_string(index=False))
say(f'\nALL PASS: {bool((D_.verdict == "PASS").all())}')
open(LOG, 'w').write('\n'.join(_lines) + '\n')
say('saved to', LOG, 'and', os.path.join(OUT, 'math_checks.csv'))

"""Stored sources for three numbers in the paper.

A. Section 3, empirical tightness: the 72-configuration check and the slack 2.635 -> 2.645
   (band and req_S as in thmA.py).
B. Proposition 2: the explicit S-dagger bound against the true crossover on twenty random
   instances with 3, 4, 6 and 10 actions (fixed seed).
C. Section 6.4, value-aware gate: a search for the source of 1.530/1.529, 1.566/1.564 and
   1.586/1.444 (nothing recomputed).
Writes results/checks/*.csv and logs/revision/section3_proposition2_checks.txt.
"""
import os, re, itertools
import numpy as np, pandas as pd

REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
LOG = os.path.join(REPO, 'logs', 'revision', 'section3_proposition2_checks.txt')
OUT = os.path.join(REPO, 'results', 'checks'); os.makedirs(OUT, exist_ok=True)
_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); _lines.append(s)

# A. section 3 sweep
say('='*78); say('A. Section 3 empirical tightness (thmA.py, verbatim)'); say('='*78)

def band(k, r, S, T, q=0.5):
    p = (q/S)/((q/S)+(1-q)); n = k+2; blind = n-1
    M = np.zeros((n, n))
    for i in range(k):
        adv, ret = p, r*(1-p)
        M[i, i+1] = adv
        M[i, blind if i == 0 else i-1] = ret
        M[i, i] += 1-adv-ret
    M[k, k] = 1.0
    M[blind, 0] = 1.0
    v = np.zeros(n); v[blind] = 1.0
    hit = 0.0; entries = 0.0
    for _ in range(T):
        entries += v[blind]
        v = v @ M
        hit += v[k]; v[k] = 0.0
    return hit, entries

def req_S(k, r, eta, T, q=0.5, hi=1e14):
    f = lambda S: band(k, r, S, T, q)[0]
    if f(hi) > eta: return np.inf
    lo = 1.0
    for _ in range(50):
        mid = np.sqrt(lo*hi)
        if f(mid) > eta: lo = mid
        else: hi = mid
    return hi

rows = []
for k in [2, 3, 4]:
    for r in [0.0, 0.1, 0.4, 0.8]:
        for S in [5.0, 20.0, 100.0]:
            for T in [200, 800]:
                P, m = band(k, r, S, T)
                bd = 1-(1-(0.5/S)**k)**m
                rows.append(dict(k=k, r=r, S=S, T=T, m_entries=m, P_viol=P, bound=bd,
                                 holds=bool(P >= bd-1e-12)))
A1 = pd.DataFrame(rows); A1.to_csv(os.path.join(OUT, 'sec3_bound_72.csv'), index=False)
say(f'A1. bound holds in {A1.holds.sum()}/{len(A1)} configurations')

rows = []
for k in [2, 3, 4]:
    for r in [0.2, 0.5]:
        for T in [400, 1600]:
            eta = 1e-3; S = req_S(k, r, eta, T)
            if not np.isfinite(S): continue
            _, m = band(k, r, S, T)
            bd = np.log(m/(2*eta))/k + np.log(0.5)
            rows.append(dict(k=k, r=r, T=T, eta=eta, lnS_actual=np.log(S), bound=bd,
                             slack=np.log(S)-bd))
A2 = pd.DataFrame(rows); A2.to_csv(os.path.join(OUT, 'sec3_slack.csv'), index=False)
say('A2. slack table (thmA.py second block):'); say(A2.to_string(index=False, float_format='%.4f'))
say('A2. mean slack by T :', A2.groupby('T').slack.mean().round(4).to_dict())
say('A2. min/max slack by T:', A2.groupby('T').slack.agg(['min', 'max']).round(4).to_dict('index'))
say('A2. per (k,r) change T=400 -> 1600:')
piv = A2.pivot_table(index=['k', 'r'], columns='T', values='slack')
piv['change'] = piv[1600]-piv[400]; say(piv.round(4).to_string())
say('paper says: slack 2.635 -> 2.645 as T quadruples, constant to within 0.01')

# B. Proposition 2
say(''); say('='*78); say('B. Proposition 2: explicit S-dagger bound / true crossover, 20 instances'); say('='*78)

def v_set(S, pi, Q, B):
    """Value of boosting set B by factor S (Proposition 1's inner objective)."""
    w = np.where(B, S*pi, pi)
    return (w*Q).sum()/w.sum()

def true_crossover(pi, Q, lo=1.0, hi=1e9, ngrid=4000):
    """Smallest S_c such that for all S > S_c the singleton {a_1} is the unique minimiser
       over ALL nonempty sets. Grid in log S, then bisection at the last failure."""
    n = len(Q)
    sets = [np.array(b, bool) for b in itertools.product([0, 1], repeat=n) if any(b)]
    single = np.zeros(n, bool); single[0] = True
    others = [b for b in sets if not np.array_equal(b, single)]
    def gap(S):   # > 0 iff singleton strictly best
        return min(v_set(S, pi, Q, b) for b in others) - v_set(S, pi, Q, single)
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), ngrid))
    g = np.array([gap(S) for S in grid])
    if g[-1] <= 0: return np.inf
    bad = np.where(g <= 0)[0]
    if len(bad) == 0: return lo
    a, b = grid[bad[-1]], grid[bad[-1]+1]
    for _ in range(60):
        mid = np.sqrt(a*b)
        if gap(mid) <= 0: a = mid
        else: b = mid
    return b

def s_dagger_bound(pi, Q):
    X = (pi[1:]*(Q[1:]-Q[0])).sum()
    return (pi[0]+pi[1])*X/(pi[0]*pi[1]*(Q[1]-Q[0]))

rng = np.random.default_rng(20261118)
rows = []
for nA in [3, 4, 6, 10]:
    for rep in range(5):
        Q = np.sort(rng.uniform(0, 1, nA)); pi = rng.dirichlet(np.ones(nA))
        Sc = true_crossover(pi, Q); Sb = s_dagger_bound(pi, Q)
        rows.append(dict(nA=nA, rep=rep, S_cross=Sc, S_bound=Sb, ratio=Sb/Sc,
                         bound_valid=bool(Sb >= Sc*(1-1e-9)),
                         Q=' '.join(f'{x:.6f}' for x in Q), pi=' '.join(f'{x:.6f}' for x in pi)))
B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, 'prop2_sdagger_bound.csv'), index=False)
say(B[['nA', 'rep', 'S_cross', 'S_bound', 'ratio', 'bound_valid']].to_string(index=False, float_format='%.4f'))
say(f'B. bound >= true crossover on {B.bound_valid.sum()}/{len(B)} instances')
say(f'B. ratio bound/crossover: min {B.ratio.min():.3f}, max {B.ratio.max():.3f}')
say('B. per nA:', B.groupby('nA').ratio.agg(['min', 'max']).round(3).to_dict('index'))
say('paper says: factors from 1.07 to 27.6 (seed and distribution of the original run unknown;')
say('            this run: Q ~ U(0,1) sorted, pi ~ Dirichlet(1), seed 20261118)')

# C. value-aware search
say(''); say('='*78); say('C. Where do 1.530/1.529, 1.566/1.564, 1.586/1.444 come from? (search only)'); say('='*78)
targets = ['1.530', '1.529', '1.566', '1.564', '1.586', '1.444', '1.323']
pat = re.compile(r'(?<![\d.])(' + '|'.join(re.escape(t) for t in targets) + r')\d*')
hits = []
for root, _, files in os.walk(REPO):
    if '/.git' in root: continue
    for f in files:
        if not f.endswith(('.py', '.txt', '.csv', '.log', '.md', '.json', '.ipynb')): continue
        p = os.path.join(root, f)
        try: txt = open(p, errors='ignore').read()
        except Exception: continue
        found = sorted(set(m.group(1) for m in pat.finditer(txt)))
        if len(found) >= 2: hits.append((len(found), p, found))
hits.sort(reverse=True)
say(f'files containing >= 2 of the target numbers: {len(hits)}')
for n, p, found in hits[:25]: say(f'  {n}  {os.path.relpath(p, REPO)}  {found}')

vg = os.path.join(REPO, 'results', 'deployed_gate', 'value_gate.csv')
if os.path.exists(vg):
    d = pd.read_csv(vg); say('value_gate.csv columns:', list(d.columns)); say(d.to_string(index=False)[:4000])
src = os.path.join(REPO, 'scripts', 'cell098.py')
if os.path.exists(src):
    s = open(src).read().splitlines()
    say(f'scripts/cell098.py: {len(s)} lines; lines mentioning value / T / freeze / horizon:')
    for i, l in enumerate(s, 1):
        if re.search(r'value|freez|frozen|horizon|\bT\s*=|1000', l, re.I): say(f'  {i:4d}: {l[:150]}')
for root, _, files in os.walk(os.path.join(REPO, 'scripts')):
    for f in files:
        if f.endswith('.py'):
            t = open(os.path.join(root, f), errors='ignore').read()
            if re.search(r'frozen|freeze|Q_fix|Qfix|Q_T1000|T_?Q\s*=\s*1000', t):
                say('  freeze-Q candidate:', os.path.relpath(os.path.join(root, f), REPO))

open(LOG, 'w').write('\n'.join(_lines) + '\n')
say(''); say('saved to', LOG); say('and', OUT, '(sec3_bound_72.csv, sec3_slack.csv, prop2_sdagger_bound.csv)')

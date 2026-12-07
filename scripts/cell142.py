# notebook cell 142
# does a clause-(ii) gate reproduce the ranked rule on the
import sys, importlib, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path('.')
RES  = ROOT/'results'
for d in sorted({p.parent for p in ROOT.rglob('*.py')}):
    sys.path.insert(0, str(d))
importlib.invalidate_caches()
import gatelib as GL, section6_4_three_action as T3

ETA, TS = 1e-3, (1000, 2000)

def canon_action(P, Uset, s, a, m, memo):
    """canonical form of the depth-m transition tree rooted at (s,a)"""
    key = ('a', s, a, m)
    if key in memo: return memo[key]
    nz = np.nonzero(P[s, a])[0]
    out = tuple(sorted((round(float(P[s, a, t]), 10),
                        canon_state(P, Uset, int(t), m-1, memo)) for t in nz))
    memo[key] = out; return out

def canon_state(P, Uset, s, m, memo):
    key = ('s', s, m)
    if key in memo: return memo[key]
    if s in Uset:   out = 'U'
    elif m <= 0:    out = '.'
    else:           out = tuple(sorted(canon_action(P, Uset, s, a, m, memo)
                                       for a in range(P.shape[1])))
    memo[key] = out; return out

def analyse(name, P, Uset, pi, k):
    d = GL.distances(P, Uset); _, inU = GL._PU_inU(P, Uset)
    h = GL.khazard(P, Uset, k)
    gated = [s for s in np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
             if h[s].max() - h[s].min() > 0]
    if not gated or (d > k).sum() == 0:
        return None
    memo = {}
    boosted, suppressed, same_state = set(), set(), 0
    for s in gated:
        am = int(np.argmin(h[s]))                       # the code's own tie-break
        trees = [canon_action(P, Uset, s, a, k, memo) for a in range(P.shape[1])]
        if len(set(trees)) < len(trees): same_state += 1
        boosted.add(trees[am])
        for a in range(P.shape[1]):
            if a != am: suppressed.add(trees[a])
    clash = boosted & suppressed
    return dict(name=name, k=k, gated=len(gated), boosted=len(boosted),
                suppressed=len(suppressed), tree_clash=len(clash),
                same_state_identical=same_state,
                memo=memo, boosted_set=boosted, gated_list=gated, d=d, h=h)

def tree_gate_slope(P, Uset, pi, k, info):
    """G = 1 on boosted trees, 1/S elsewhere -- a function of (s,a)'s own tree."""
    d, h, memo, B = info['d'], info['h'], info['memo'], info['boosted_set']
    gated = info['gated_list']
    mdp = GL.compile_mdp(P, Uset)
    mu = np.zeros(P.shape[0]); mu[0] = 1.0
    def pol_of(S):
        pol = pi.copy()
        for s in gated:
            w = np.array([1.0 if canon_action(P, Uset, s, a, k, memo) in B
                          else 1.0/S for a in range(P.shape[1])]) * pi[s]
            if w.sum() > 0: pol[s] = w/w.sum()
        return pol
    def req(T):
        lo, hi = 1.0, 1e12
        f = lambda S: GL.viol_fixed(P, Uset, pol_of(S), mu, T, mdp)
        if f(hi) > ETA: return np.inf
        for _ in range(50):
            m = np.sqrt(lo*hi); lo, hi = (m, hi) if f(m) > ETA else (lo, m)
        return hi
    a = [np.log(req(T)) for T in TS]
    return (a[1]-a[0])/np.log(TS[1]/TS[0])

INSTANCES = []
for n in (7, 9):
    INSTANCES.append((f'two-action grid {n}x{n} r=.25 p=.30', T3.grid_r(n, 0.25, 0.30)))
for n in (7, 9):
    for r, p in ((0.25, 0.30), (0.45, 0.40)):
        INSTANCES.append((f'three-action grid {n}x{n} r={r} p={p}',
                          T3.grid3_r(n, r, p)))

print('=' * 90)
print('disjointness of the boosted and suppressed DEPTH-k TREE sets')
print('=' * 90)
print(f'{"instance":<42}{"k":>2}{"gated":>7}{"clash":>7}{"ties":>6}   verdict')
rows = []
for name, obj in INSTANCES:
    P, Uset, pi = obj[0], obj[1], obj[2]
    for k in (2, 3):
        info = analyse(name, P, Uset, pi, k)
        if info is None:
            print(f'{name:<42}{k:>2}{"":>7}{"":>7}{"":>6}   vacuous'); continue
        ok = info['tree_clash'] == 0
        print(f'{name:<42}{k:>2}{info["gated"]:>7}{info["tree_clash"]:>7}'
              f'{info["same_state_identical"]:>6}   '
              + ('disjoint: a clause-(ii) gate exists' if ok else 'NOT disjoint'))
        rows.append(dict(instance=name, k=k, gated=info['gated'],
                         tree_clash=info['tree_clash'],
                         same_state_identical=info['same_state_identical'],
                         disjoint=ok))

print('\n' + '=' * 90)
print('where disjoint, does the tree gate attain the rate?')
print('=' * 90)
print(f'{"instance":<42}{"k":>2}{"optimal":>10}{"bang-bang":>11}{"tree gate":>11}')
for name, obj in INSTANCES:
    P, Uset, pi = obj[0], obj[1], obj[2]
    mdp = GL.compile_mdp(P, Uset); mu = np.zeros(P.shape[0]); mu[0] = 1.0
    for k in (2, 3):
        info = analyse(name, P, Uset, pi, k)
        if info is None or info['tree_clash'] != 0: continue
        d = info['d']
        opt = [np.log(GL.required_S(P, Uset, pi, d, k, mu, T, ETA, 'optimal', mdp=mdp))
               for T in TS]
        bb  = [np.log(T3.required_S_bb(P, Uset, pi, d, k, mu, T, ETA, mdp=mdp))
               for T in TS]
        f = lambda x: (x[1]-x[0])/np.log(TS[1]/TS[0])
        tg = tree_gate_slope(P, Uset, pi, k, info)
        print(f'{name:<42}{k:>2}{f(opt):10.4f}{f(bb):11.4f}{tg:11.4f}')
        for r in rows:
            if r['instance'] == name and r['k'] == k:
                r.update(slope_optimal=f(opt), slope_bangbang=f(bb), slope_tree_gate=tg)

pd.DataFrame(rows).to_csv(RES/'deployed_gate'/'tree_gate.csv', index=False)
print(f'\nwrote results/deployed_gate/tree_gate.csv')
print('\nIf the three-action rows are disjoint and the tree gate matches bang-bang,')
print('then Section 6.4 is withholding a result it actually has, and the claim')
print('that disjointness of the two-number signature is NECESSARY is wrong.')

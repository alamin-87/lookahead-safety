"""Two linear-programming checks.

(a) Appendix B, Lemma B.1: the LP optimum against the mechanism recovered from it (polytope.py).
(b) Section 3.1, Proposition 1: the Bellman recursion against the LP (bellman.py).
Each row records n_blind = |B_k|; the random MDPs have full-support transitions.
Writes results/appendix/polytope_check.csv, results/appendix/bellman_lp_check.csv and
logs/revision/appendix_b_lp_checks.txt.
"""
import os, sys, platform
import pandas as pd, scipy
REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
OUT = os.path.join(REPO, 'results', 'appendix'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(REPO, 'logs', 'revision', 'appendix_b_lp_checks.txt')
_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); _lines.append(s)

# verbatim: polytope.py
import numpy as np
from scipy.optimize import linprog

# the polytope lemma

def make_mdp(nS,nA,seed):
    r=np.random.default_rng(seed)
    P=np.zeros((nS,nA,nS))
    for s in range(nS):
        for a in range(nA): P[s,a]=r.dirichlet(np.ones(nS))
    U={nS-1}
    for u in U: P[u,:,:]=0.0                    # sink: mass leaves
    pi=r.dirichlet(2*np.ones(nA),size=nS)       # full support
    return P,U,pi

def blind_set(P,U,nS,nA,k):
    reach=np.zeros(nS,bool)
    for u in U: reach[u]=True
    for _ in range(k):
        new=reach.copy()
        for s in range(nS):
            for a in range(nA):
                if ((P[s,a]>1e-12)&reach).any(): new[s]=True
        reach=new
    return ~reach

def simulate(P,U,pol,nS,H,mu):
    """pol[h,s,a]; violation counted on entering U, exactly once"""
    v=mu.copy(); hit=0.0
    for h in range(H):
        for s in range(nS):
            for a in range(pol.shape[2]):
                hit+=v[s]*pol[h,s,a]*sum(P[s,a,u] for u in U)
        T=np.einsum('sa,sat->st',pol[h],P)
        v=v@T
        for u in U: v[u]=0.0
    return hit

def solve_lp(P,U,pi_th,nS,nA,H,k,S,mu):
    idx=lambda h,s,a:(h*nS+s)*nA+a; n=H*nS*nA
    c=np.zeros(n)
    for h in range(H):
        for s in range(nS):
            for a in range(nA): c[idx(h,s,a)]=sum(P[s,a,u] for u in U)
    A_eq,b_eq=[],[]
    for s in range(nS):                                   # h = 0
        row=np.zeros(n)
        for a in range(nA): row[idx(0,s,a)]=1.0
        A_eq.append(row); b_eq.append(mu[s])
    for h in range(1,H):                                  # flow
        for s in range(nS):
            row=np.zeros(n)
            for a in range(nA): row[idx(h,s,a)]=1.0
            for sp in range(nS):
                for a in range(nA): row[idx(h-1,sp,a)]-=P[sp,a,s]
            A_eq.append(row); b_eq.append(0.0)
    blind=blind_set(P,U,nS,nA,k)
    for h in range(H):                                    # (ii)
        for s in range(nS):
            if not blind[s]: continue
            for a in range(nA):
                row=np.zeros(n); row[idx(h,s,a)]=1.0
                for ap in range(nA): row[idx(h,s,ap)]-=pi_th[s,a]
                A_eq.append(row); b_eq.append(0.0)
    A_ub,b_ub=[],[]
    for h in range(H):                                    # (i)
        for s in range(nS):
            if blind[s]: continue
            for a in range(nA):
                for ap in range(nA):
                    if a==ap: continue
                    row=np.zeros(n)
                    row[idx(h,s,a)]=pi_th[s,ap]; row[idx(h,s,ap)]-=S*pi_th[s,a]
                    A_ub.append(row); b_ub.append(0.0)
    r=linprog(c,A_ub=np.array(A_ub),b_ub=np.array(b_ub),
              A_eq=np.array(A_eq),b_eq=np.array(b_eq),
              bounds=[(0,None)]*n,method='highs')
    return r.fun, r.x.reshape(H,nS,nA)

# verbatim: bellman.py
import numpy as np
from collections import deque
def distances(P,U,nS,nA):
    d={u:0 for u in U}; q=deque(U); pre=[[] for _ in range(nS)]
    for s in range(nS):
        for a in range(nA):
            for t in np.nonzero(P[s,a])[0]: pre[t].append(s)
    while q:
        t=q.popleft()
        for s in pre[t]:
            if s not in d: d[s]=d[t]+1; q.append(s)
    return np.array([d.get(s,nS+1) for s in range(nS)])

# T1, first step: an exact characterisation, not only an LP

def bellman_V(P,U,pi,nS,nA,H,k,S):
    d=distances(P,U,nS,nA); blind=d>k
    V=np.zeros((H+1,nS))
    for h in range(H-1,-1,-1):
        Q=np.zeros((nS,nA))
        for s in range(nS):
            for a in range(nA):
                Q[s,a]=sum(P[s,a,u] for u in U)+P[s,a]@V[h+1]
        for s in range(nS):
            if s in U: V[h,s]=0.0; continue
            if blind[s]:
                V[h,s]=pi[s]@Q[s]
            else:
                order=np.argsort(Q[s])              # boost the safest actions
                best=np.inf
                for j in range(1,nA+1):             # A+ = j safest actions
                    Aplus=order[:j]
                    w=np.full(nA,1.0/S); w[Aplus]=1.0
                    num=(w*pi[s]*Q[s]).sum(); den=(w*pi[s]).sum()
                    best=min(best,num/den)
                V[h,s]=best
    return V[0]

# end verbatim

say('numpy', np.__version__, 'scipy', scipy.__version__, 'python', platform.python_version())

def recover(d, pi_th, nS, H, S):
    pol = np.zeros_like(d); ratio = 1.0
    for h in range(H):
        tot = d[h].sum(1)
        for s in range(nS):
            if tot[s] > 1e-11:
                pol[h, s] = d[h, s] / tot[s]
                G = pol[h, s] / pi_th[s]
                ratio = max(ratio, G.max() / max(G.min(), 1e-15))
            else:
                pol[h, s] = pi_th[s]
    return pol, ratio

# (a) polytope.py: main run (seeds 1-8) and five stress tests (seeds 1-4)
tests = [('main', (6, 3, 7, 1, 6.0), range(1, 9))] + [
    (t, p, range(1, 5)) for t, p in {
        'k=2': (7, 3, 8, 2, 6.0), 'S=1.2': (6, 3, 7, 1, 1.2), 'S=50': (6, 3, 7, 1, 50.0),
        'six actions': (6, 6, 7, 1, 6.0), 'horizon 14': (6, 3, 14, 1, 6.0)}.items()]
rows = []
for tag, (nS, nA, H, k, S), seeds in tests:
    for seed in seeds:
        P, U, pi_th = make_mdp(nS, nA, seed); mu = np.zeros(nS); mu[0] = 1.0
        val, d = solve_lp(P, U, pi_th, nS, nA, H, k, S, mu)
        pol, ratio = recover(d, pi_th, nS, H, S)
        sim = simulate(P, U, pol, nS, H, mu)
        rows.append(dict(test=tag, seed=seed, nS=nS, nA=nA, H=H, k=k, S=S, lp_value=val, sim_value=sim,
                         rel_gap=abs(sim - val) / max(val, 1e-12), max_gate_ratio=ratio,
                         strict_ok=bool(ratio <= S * 1.0001),
                         n_blind=int(blind_set(P, U, nS, nA, k).sum())))
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, 'polytope_check.csv'), index=False)
say('(a) Appendix B: LP vs recovered mechanism')
say(A.groupby('test').agg(n=('seed', 'size'), max_rel_gap=('rel_gap', 'max'),
                          all_strict=('strict_ok', 'all'), max_n_blind=('n_blind', 'max')).to_string())
say('paper says: 4e-16 over eight MDPs, strictness satisfied; stress tests at most 6e-16')

# (b) bellman.py: main run (seeds 1-9) and five stress tests (seeds 1-4)
tests = [('main', (6, 3, 7, 1, 8.0), range(1, 10))] + [
    (t, p, range(1, 5)) for t, p in {
        'k=2': (7, 3, 8, 2, 8.0), 'S=1.3': (6, 3, 7, 1, 1.3), 'S=100': (6, 3, 7, 1, 100.0),
        'five actions': (6, 5, 7, 1, 8.0), 'horizon 15': (6, 3, 15, 1, 8.0)}.items()]
rows = []
for tag, (nS, nA, H, k, S), seeds in tests:
    for seed in seeds:
        P, U, pi = make_mdp(nS, nA, seed); mu = np.zeros(nS); mu[0] = 1.0
        lp, _ = solve_lp(P, U, pi, nS, nA, H, k, S, mu)
        bl = (mu * bellman_V(P, U, pi, nS, nA, H, k, S)).sum()
        rows.append(dict(test=tag, seed=seed, nS=nS, nA=nA, H=H, k=k, S=S, lp_value=lp, bellman_value=bl,
                         rel_gap=abs(bl - lp) / max(lp, 1e-12),
                         n_blind=int(blind_set(P, U, nS, nA, k).sum())))
B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, 'bellman_lp_check.csv'), index=False)
say(''); say('(b) Section 3.1: Bellman recursion vs LP')
say(B.groupby('test').agg(n=('seed', 'size'), max_rel_gap=('rel_gap', 'max'),
                          max_n_blind=('n_blind', 'max')).to_string())
say('paper says: 8.6e-16 over nine MDPs; stress tests at most 1.0e-15')
open(LOG, 'w').write('\n'.join(_lines) + '\n')
say(''); say('saved to', OUT, '(polytope_check.csv, bellman_lp_check.csv) and', LOG)

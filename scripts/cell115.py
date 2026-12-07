# notebook cell 115
# is the optimal boosted set always a singleton once S is large?
import numpy as np
rng = np.random.default_rng(0)

def best_j(Q, pi, S):
    o = np.argsort(Q); Qs, ps = Q[o], pi[o]
    best, bj = np.inf, 1
    for j in range(1, len(Q)+1):
        w = np.full(len(Q), 1.0/S); w[:j] = 1.0
        v = (w*ps*Qs).sum()/(w*ps).sum()
        if v < best - 1e-15: best, bj = v, j
    return bj, best

print("random (Q, pi) over nA actions: fraction of states where j>1 is optimal\n")
print(f"{'nA':>4}" + "".join(f"{f'S={S:g}':>12}" for S in (2,5,20,100,1000,1e4)))
for nA in (2,3,4,6,10):
    row = []
    for S in (2.0,5.0,20.0,100.0,1000.0,1e4):
        c = 0
        for _ in range(4000):
            Q = np.sort(rng.random(nA)); pi = rng.dirichlet(np.ones(nA))
            c += best_j(Q, pi, S)[0] > 1
        row.append(c/4000)
    print(f"{nA:>4}" + "".join(f"{v:>12.3f}" for v in row))

print("\nnow the threshold: smallest S above which j=1 is optimal, vs the gap")
print(f"{'Q2-Q1':>8}{'pi1':>7}{'empirical S*':>14}{'predicted':>12}")
for gap in (0.3, 0.1, 0.03, 0.01):
    for p1 in (0.5, 0.1):
        Q = np.array([0.2, 0.2+gap, 0.9]); pi = np.array([p1, (1-p1)/2, (1-p1)/2])
        Ss = np.logspace(0, 6, 400)
        js = [best_j(Q, pi, S)[0] for S in Ss]
        star = next((S for S, j in zip(Ss, js) if all(x == 1 for x in
                     [best_j(Q, pi, s)[0] for s in Ss[Ss >= S][:40]])), np.inf)
        # predicted: boosting a2 helps iff Q2 < average under j=1
        avg1 = (pi[0]*Q[0] + (pi[1]*Q[1]+pi[2]*Q[2])/1e9)/(pi[0] + (pi[1]+pi[2])/1e9)
        pred = 'never helps' if Q[1] > avg1 else 'helps at large S'
        print(f"{gap:>8.2f}{p1:>7.2f}{star:>14.1f}   {pred}")

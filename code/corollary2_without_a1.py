"""Theory F1: does Corollary 2 fail when (A1) fails but (A3) holds?

States b(d=3) g2(d=2) g1(d=1) U(d=0), k=2.  Every action at a gated state is
descending, so no hold exists: (A1) fails.  The ascent floor is still 0.5.
"""
import sys, numpy as np
sys.path.insert(0, __import__('pathlib').Path(__file__).resolve().parent.as_posix())
import gatelib as GL

B, G2, G1, U = 0, 1, 2, 3
nS, nA = 4, 2
P = np.zeros((nS, nA, nS))
P[B, :, G2] = 1.0
P[G2, 0, G1] = .5; P[G2, 0, B] = .5
P[G2, 1, G1] = .1; P[G2, 1, B] = .9
P[G1, 0, U]  = .5; P[G1, 0, B] = .5
P[G1, 1, U]  = .1; P[G1, 1, B] = .9
P[U, :, U]   = 1.0
Uset = {U}
pi = np.tile(np.full(nA, .5), (nS, 1))
mu = np.zeros(nS); mu[B] = 1.0
k = 2

d = GL.distances(P, Uset)
print('distances', d)
mdp = GL.compile_mdp(P, Uset)
for T in (500, 1000, 4000):
    row = []
    for S in (1.0, 10.0, 1e3, 1e6, 1e12):
        v = GL.viol_opt(P, Uset, pi, d, k, S, mu, T, mdp=mdp)
        row.append(f'{v:.6f}')
    print(f'T={T:5d}  ' + '  '.join(row))

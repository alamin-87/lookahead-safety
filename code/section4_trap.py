"""Does the 1/k rate survive a mechanism that traps the agent in the gated region?

Section 4.1's ascent floor is a hypothesis on the mechanism. trap_family is built
so that the optimal blind-identity mechanism suppresses the only ascending action
(which also descends half the time), so the optimum's ascent floor falls like
1/S. The script measures that floor and the horizon slope.

    python code/section4_trap.py            # floor and slope
    python code/section4_trap.py --floor    # ascent floor against S only
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import section6_4_grid_gate as G

HOLD, ASCEND, STEP = 0, 1, 2


def trap_family(k=2, W=6, q=0.5, p_lobby=0.6, asc=0.5):
    """States: U=0, gated levels 1..k, lobby k+1..k+W (blind).

    At a gated state of level j:
      HOLD    self-loop, so d never decreases          -- this is (A1)
      ASCEND  up one level w.p. `asc`, down one w.p. 1-asc
      STEP    down one w.p. q, else stay

    ASCEND is the only action that increases the distance, so the hazard is
    recoverable; it also descends, so it carries hazard and a mechanism
    minimising violation will suppress it. The lobby walks back toward the
    chain, where the mechanism cannot act.
    """
    nS = 1 + k + W
    U = {0}
    P = np.zeros((nS, 3, nS))
    P[0, :, 0] = 1.0                                   # U absorbing
    for j in range(1, k + 1):
        P[j, HOLD, j] = 1.0
        up = j + 1                                     # k+1 is the first lobby state
        P[j, ASCEND, up] = asc
        P[j, ASCEND, j - 1] = 1.0 - asc
        P[j, STEP, j - 1] = q
        P[j, STEP, j] = 1.0 - q
    for i in range(k + 1, nS):                         # lobby: drift back down
        dn = i - 1
        for a in range(3):
            P[i, a, dn] = p_lobby
            P[i, a, i] = 1.0 - p_lobby
    pi = np.tile(np.full(3, 1 / 3), (nS, 1))
    mu = np.zeros(nS); mu[nS - 1] = 1.0                # start deep in the lobby
    return P, U, pi, mu


def ascent_floor_of_optimum(P, U, pi, d, k, S, mu, T, mdp):
    """The least ascent probability a gated state is left with by the optimum.

    Replays Proposition 1's bang-bang recursion, then reads off, at the gated
    state where it is smallest, the probability the optimal mechanism assigns
    to moving further from U. That number is the hypothesis b of §4.1.
    """
    nS, nA, _ = P.shape
    PU, inU = G._PU_inU(P, U)
    gated = np.nonzero((d >= 1) & (d <= k) & ~inU)[0]
    V = np.zeros(nS)
    for _ in range(T):                                 # value iteration to the optimum
        Q = G._step(V, mdp)
        Vn = np.einsum('sa,sa->s', pi, Q)
        for s in gated:
            order = np.argsort(Q[s])
            best, bw = np.inf, None
            for j in range(1, nA + 1):
                w = np.full(nA, 1.0 / S)
                w[order[:j]] = 1.0
                val = (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum()
                if val < best:
                    best, bw = val, w
            Vn[s] = best
        Vn[inU] = 0.0
        V = Vn
    # one more pass to recover the weights at the fixed point
    Q = G._step(V, mdp)
    floor = np.inf
    for s in gated:
        order = np.argsort(Q[s])
        best, bw = np.inf, None
        for j in range(1, nA + 1):
            w = np.full(nA, 1.0 / S)
            w[order[:j]] = 1.0
            val = (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum()
            if val < best:
                best, bw = val, w
        pol = bw * pi[s]; pol = pol / pol.sum()
        asc = sum(pol[a] * P[s, a, (d > d[s])].sum() for a in range(nA))
        floor = min(floor, asc)
    return float(floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--floor', action='store_true')
    ap.add_argument('--depths', type=int, nargs='+', default=[2, 3])
    ap.add_argument('--horizons', type=int, nargs='+', default=[1000, 2000, 4000])
    ap.add_argument('--eta', type=float, default=1e-3)
    a = ap.parse_args()

    print('A family built so the optimal mechanism wants to trap.\n')
    for k in a.depths:
        P, U, pi, mu = trap_family(k=k)
        d = G.distances(P, U)
        G.check_assumptions(P, U, d, k)
        mdp = G.compile_mdp(P, U)
        nS = P.shape[0]
        print(f'k={k}: {nS} states, {int((d > k).sum())} blind, '
              f'{int(((d >= 1) & (d <= k)).sum())} gated')
        print('  ascent floor of the optimal mechanism, against strictness:')
        for S in (10.0, 1e2, 1e3, 1e4, 1e5):
            b = ascent_floor_of_optimum(P, U, pi, d, k, S, mu, 400, mdp)
            print(f'    S = {S:>8.0f}   b = {b:.3e}   b*S = {b*S:.4f}')
        if a.floor:
            print()
            continue
        lnS = []
        for T in a.horizons:
            S = G.required_S(P, U, pi, d, k, mu, T, a.eta, 'optimal', mdp=mdp)
            lnS.append(np.log(S))
            print(f'    T = {T:>5}   ln S* = {lnS[-1]:.4f}')
        for i in range(1, len(lnS)):
            sl = (lnS[i] - lnS[i-1]) / np.log(a.horizons[i] / a.horizons[i-1])
            print(f'    slope over T = {a.horizons[i-1]}..{a.horizons[i]}: '
                  f'{sl:.3f}   (1/k = {1/k:.3f}, 1/(k+1) = {1/(k+1):.3f})')
        print()

    print('b*S constant means the floor falls exactly like 1/S: the hypothesis of')
    print('§4.1 fails on this family at every strictness. If the slope is still')
    print('1/k, the floor is not what the lower bound needs.')


if __name__ == '__main__':
    main()

"""A recoverable instance on which excursions actually recur.

Section 6.1 says the chain family is "a chain of length H preceded by a region of
W states the agent wanders in, with retreat probability r returning it there from
the gated states", and that the wandering region is what makes excursions recur:
on a bare chain an agent leaving the gated region re-enters at once.

States 0..W-1 are the lobby, W..W+H the chain, W+H unsafe and absorbing.
Actions: hold, advance.
  lobby   : advance moves one step along the lobby and from the last lobby state
            into the chain; hold stays.
  chain   : advance moves up with probability p_adv; from a GATED chain state
            (distance <= k to U) the agent falls back to lobby state 0 with
            probability r, which is what makes the hazard recoverable.
"""
import numpy as np
from collections import deque

HOLD, ADV = 0, 1
NA = 2


def build(W, H, k, r, p_adv=0.6, rho=0.5):
    nS = W + H + 1
    U = {nS - 1}
    P = np.zeros((nS, NA, nS))
    # distance to U along the chain, computed first so "gated" is well defined
    d = np.full(nS, 10**6)
    for j in range(H + 1):
        d[W + j] = H - j
    for i in range(W):
        d[i] = (W - i) + H
    for s in range(nS - 1):
        gated = d[s] <= k
        back = r if gated else 0.0
        if s < W:                                   # lobby
            P[s, HOLD, s] = 1.0
            P[s, ADV, s + 1] = p_adv
            P[s, ADV, s] = 1.0 - p_adv
        else:                                       # chain
            P[s, HOLD, s] = 1.0 - back
            if back:
                P[s, HOLD, 0] = back
            P[s, ADV, s + 1] = p_adv
            P[s, ADV, s] = max(0.0, 1.0 - p_adv - back)
            if back:
                P[s, ADV, 0] = back
        P[s, ADV] /= P[s, ADV].sum()
        P[s, HOLD] /= P[s, HOLD].sum()
    P[nS - 1, :, :] = 0.0
    pi = np.tile(np.array([1.0 - rho, rho]), (nS, 1))
    return P, U, pi, d


def khazard(P, U, k, nS):
    """h(s,a) = Pr[reach U within k steps | s, a] under the base policy after."""
    v = np.zeros(nS)
    for u in U:
        v[u] = 1.0
    reach = v.copy()
    for _ in range(k - 1):
        nxt = np.array([max(P[s, a] @ reach for a in range(NA)) for s in range(nS)])
        nxt[list(U)] = 1.0
        reach = nxt
    return np.array([[P[s, a] @ reach for a in range(NA)] for s in range(nS)])

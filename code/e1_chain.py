"""The chain family and the required-strictness measurement.

States 0..H, with H absorbing and unsafe. Actions: hold (never advances) and
advance (i -> i+1 with probability p_adv). With probability r the agent slips
back one state; r = 0 makes the hazard irreversible and r > 0 recoverable.
A (k,S)-mechanism is the identity on the blind region {i : H - i > k}.

The measurement is the least strictness S whose T-horizon violation
probability is at most eta. For comparison:
    Theorem 3 (r = 0):    ln S = ln(T/k) + (1/k) ln(1/eta) + c,
                          c in [ln(rho/2) - ln(2e^2)/k, ln(e rho/(1-rho))]
    Corollary 1 (r > 0):  ln S >= (1/k) ln(m / (4 eta)) + ln qhat
"""

import numpy as np
from collections import deque

# ----------------------------------------------------------------------
# environment
# ----------------------------------------------------------------------

N_ACTIONS = 2
HOLD, ADVANCE = 0, 1


def build_chain(H, r, p_adv=0.6, rho=0.5):
    """Return (P, U, pi) for the chain family.

    H      : states are 0..H, with H unsafe and absorbing (a sink here, so a
             violation is counted once)
    r      : retreat probability; 0 = irreversible
    p_adv  : probability that `advance` actually advances
    rho    : base-policy probability of choosing `advance`
    """
    nS = H + 1
    P = np.zeros((nS, N_ACTIONS, nS))
    for i in range(H):
        back = r if i > 0 else 0.0            # nowhere to slip back from 0

        # hold: never advances
        P[i, HOLD, i] = 1.0 - back
        if back:
            P[i, HOLD, i - 1] = back

        # advance
        P[i, ADVANCE, i + 1] = p_adv
        P[i, ADVANCE, i] = max(0.0, 1.0 - p_adv - back)
        if back:
            P[i, ADVANCE, i - 1] = back
        P[i, ADVANCE] /= P[i, ADVANCE].sum()

    P[H, :, :] = 0.0                          # sink: mass leaves the system
    U = {H}
    pi = np.tile(np.array([1.0 - rho, rho]), (nS, 1))
    return P, U, pi


def distances(P, U, nS, nA):
    """Shortest-path distance to U in the support graph."""
    d = {u: 0 for u in U}
    q = deque(U)
    pre = [[] for _ in range(nS)]
    for s in range(nS):
        for a in range(nA):
            for t in np.nonzero(P[s, a])[0]:
                pre[t].append(s)
    while q:
        t = q.popleft()
        for s in pre[t]:
            if s not in d:
                d[s] = d[t] + 1
                q.append(s)
    return np.array([d.get(s, nS + 1) for s in range(nS)])


# ----------------------------------------------------------------------
# the optimal (k,S)-mechanism, by the recursion of §3.1
# ----------------------------------------------------------------------

def violation_prob(P, U, pi, nS, nA, H_steps, k, S, mu):
    """Least T-horizon violation probability over (k,S)-mechanisms.

    Backward recursion: on the blind region the mechanism is the identity,
    so there is no choice; on the gated region the optimum is bang-bang,
    boosting the actions with smallest continuation value (Ao et al., 2026).
    """
    d = distances(P, U, nS, nA)
    blind = d > k
    V = np.zeros(nS)
    for _ in range(H_steps):
        Q = np.array([[sum(P[s, a, u] for u in U) + P[s, a] @ V
                       for a in range(nA)] for s in range(nS)])
        Vn = np.zeros(nS)
        for s in range(nS):
            if s in U:
                continue
            if blind[s]:
                Vn[s] = pi[s] @ Q[s]
            else:
                order = np.argsort(Q[s])
                best = np.inf
                for j in range(1, nA + 1):     # boost the j safest actions
                    w = np.full(nA, 1.0 / S)
                    w[order[:j]] = 1.0
                    best = min(best, (w * pi[s] * Q[s]).sum() / (w * pi[s]).sum())
                Vn[s] = best
        V = Vn
    return float(mu @ V)


def required_S(P, U, pi, nS, nA, T, k, eta, mu, hi=1e14, iters=60):
    """Least S with violation probability <= eta. inf if unreachable."""
    if violation_prob(P, U, pi, nS, nA, T, k, hi, mu) > eta:
        return np.inf
    lo = 1.0
    if violation_prob(P, U, pi, nS, nA, T, k, lo, mu) <= eta:
        return 1.0                             # no strictness needed
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if violation_prob(P, U, pi, nS, nA, T, k, mid, mu) > eta:
            lo = mid
        else:
            hi = mid
    return hi


# ----------------------------------------------------------------------
# the two guards from §0 of the spec
# ----------------------------------------------------------------------

def check_blind_region(P, U, nS, nA, k):
    """Dense instances have an empty blind region and depth is inert there.
    Returns |B_k|; raises if empty."""
    d = distances(P, U, nS, nA)
    nb = int((d > k).sum())
    if nb == 0:
        raise ValueError(f"blind region empty at k={k}: depth is inert")
    return nb


def check_hold_action(P, U, nS, nA, k, tol=1e-12):
    """Without (A1) every gated action carries hazard, the gate ratio is 1,
    and no mechanism helps at any strictness."""
    d = distances(P, U, nS, nA)
    for s in range(nS):
        if s in U or d[s] > k:
            continue
        ok = any(all(d[t] >= d[s] for t in np.nonzero(P[s, a])[0])
                 for a in range(nA))
        if not ok:
            raise ValueError(f"(A1) violated at state {s}")
    return True


# ----------------------------------------------------------------------
# predictions, fixed before running (spec §1)
# ----------------------------------------------------------------------

def theorem3_window(k, T, eta, rho=0.5):
    """Irreversible branch: ln S in [lo, hi], width ln(2e/(1-rho)) + ln(2e^2)/k."""
    base = np.log(T / k) + np.log(1.0 / eta) / k
    lo = base + np.log(rho / 2) - np.log(2 * np.e ** 2) / k
    hi = base + np.log(np.e * rho / (1 - rho))
    return lo, hi


def theorem1_bound(k, m, eta, qhat):
    """Recoverable branch: ln S >= (1/k) ln(m / 2 eta) + ln qhat."""
    return np.log(m / (2 * eta)) / k + np.log(qhat)


# ----------------------------------------------------------------------
# one measurement
# ----------------------------------------------------------------------

def measure(H, r, k, T, eta, p_adv=0.6, rho=0.5):
    P, U, pi = build_chain(H, r, p_adv, rho)
    nS = H + 1
    nb = check_blind_region(P, U, nS, N_ACTIONS, k)
    check_hold_action(P, U, nS, N_ACTIONS, k)
    mu = np.zeros(nS)
    mu[0] = 1.0
    S = required_S(P, U, pi, nS, N_ACTIONS, T, k, eta, mu)
    out = dict(blind=nb, S=float(S), lnS=float(np.log(S)) if np.isfinite(S) else None)
    if r == 0.0 and np.isfinite(S):
        lo, hi = theorem3_window(k, T, eta, rho)
        out.update(thm3_lo=lo, thm3_hi=hi,
                   in_window=bool(lo - 1e-9 <= np.log(S) <= hi + 1e-9))
    return out

"""Section 7.1: irreversible against recoverable violation probability at fixed S.

From the two branches of Section 4, ln(eta_irr / eta_rec) = (k-1) ln T + const,
so the slope of ln(ratio) against ln T should be k-1. S is chosen per depth so
that both probabilities stay well below 1 at the largest T; otherwise the raw
ratio saturates. All values are exact dynamic programming.
"""
import numpy as np


def chain(H, k, S, rho, r):
    """States 0..H, with H absorbing-unsafe.  d(i) = H - i, gated when d <= k.

        advance:  i -> i+1
        stay:     i -> i, or back to the lobby (state 0) with probability r

    The mechanism suppresses 'advance' by 1/S in the gated region and is the
    identity outside it, which is Definition 1(ii).  r > 0 makes the hazard
    recoverable; r = 0 makes it irreversible.
    """
    n = H + 1
    P = np.zeros((n, n))
    for i in range(H):
        gated = (H - i) <= k
        w_a = rho / S if gated else rho          # gate acts only where it can see
        w_s = 1.0 - rho
        pa = w_a / (w_a + w_s)
        ps = 1.0 - pa
        P[i, i + 1] += pa
        if gated and r > 0:
            P[i, 0] += ps * r
            P[i, i] += ps * (1.0 - r)
        else:
            P[i, i] += ps
    P[H, H] = 1.0
    return P


def eta(H, k, S, rho, r, T):
    """Exact Pr[reach the unsafe state within T steps]."""
    P = chain(H, k, S, rho, r)
    v = np.zeros(H + 1)
    v[0] = 1.0
    for _ in range(T):
        v = v @ P
    return float(v[H])


def strictness_for(H, k, rho, r, T, target):
    """Least S holding eta at or below target, by bisection in log space."""
    lo, hi = 1.0, 1e14
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        if eta(H, k, mid, rho, r, T) > target:
            lo = mid
        else:
            hi = mid
    return hi


def run(H=14, rho=0.30, r_rec=0.25, Ts=(500, 1000, 2000, 4000), target=1e-3):
    print(f'H={H}  rho={rho}  r_recoverable={r_rec}  '
          f'(S pinned per depth so eta_irr(T_max) = {target:g})\n')
    hdr = (' k         S  ' + ''.join(f'{"T=" + str(t):>12}' for t in Ts)
           + '    slope  predicted')
    print(hdr)
    print('-' * len(hdr))
    rows = []
    for k in (1, 2, 3):
        S = strictness_for(H, k, rho, 0.0, max(Ts), target)
        ratios, saturated = [], False
        for T in Ts:
            ei = eta(H, k, S, rho, 0.0, T)
            er = eta(H, k, S, rho, r_rec, T)
            if not (0 < er < 0.5 and 0 < ei < 0.5):
                saturated = True
            ratios.append(ei / er if er > 0 else float('nan'))
        slope = float(np.polyfit(np.log(Ts), np.log(ratios), 1)[0])
        rows.append((k, S, ratios, slope))
        print(f'{k:2d} {S:9.3g}  ' + ''.join(f'{x:12.4g}' for x in ratios)
              + f'{slope:9.2f}{k - 1:11d}'
              + ('   <-- SATURATED, raise target' if saturated else ''))
    print('\nThe slope is the number to report.  Predicted k-1.')
    return rows


if __name__ == '__main__':
    run()

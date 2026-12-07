"""Section 7.1: store the slopes 0.02, 1.04 and 2.01.

Runs code/section7_1_ratio.py's run() with its own defaults and saves the output.
Writes results/checks/sec71_ratio_slopes.csv and logs/revision/section7_1_ratio_slopes.txt.
"""
import os, io, contextlib
import pandas as pd
REPO = os.environ.get('LS_PROJ') or (os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))) if '__file__' in globals() else os.getcwd())
OUT = os.path.join(REPO, 'results', 'checks'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(REPO, 'logs', 'revision', 'section7_1_ratio_slopes.txt')

# verbatim: section7_1_ratio.py
"""Section 7.1: reversibility is invisible to a one-step mechanism, and its
effect grows as T^(k-1) with depth.

WHY THIS IS THE RIGHT QUANTITY
------------------------------
Solving the two branches of Section 4 for eta at fixed strictness S:

    recoverable    ln S = (1/k) ln T  + (1/k) ln(1/eta) + O(1)
    irreversible   ln S = ln(T/k)     + (1/k) ln(1/eta) + c

Subtracting gives

    ln( eta_irr / eta_rec ) = (k-1) ln T + const,

so the ratio scales as T^(k-1): flat at k=1, linear at k=2, quadratic at k=3.
The reportable number is therefore the SLOPE of ln(ratio) against ln T, which
should equal k-1, not the raw ratios -- the raw ratio depends on the arbitrary
choice of S and carries no prediction of its own.

TWO TRAPS, BOTH OF WHICH BITE
-----------------------------
1. Saturation.  Section 7.1 says it directly: the raw ratio of violation
   probabilities saturates because both tend to one as the horizon grows.  If S
   is too small, eta_irr hits the ceiling and the measured slope comes out
   NEGATIVE.  S must be large enough that both probabilities stay well below 1
   at the largest T.  This script pins S per depth by bisection to do that.

2. One S for all depths.  At fixed S the three depths sit at wildly different
   eta, and the k=1 case saturates long before k=3 does.  S is chosen per depth.
   That is legitimate: the claim is about how the ratio scales in T at fixed S,
   measured separately for each k.

Everything here is exact dynamic programming on an explicitly constructed
transition matrix.  Nothing is sampled, so re-running returns identical values.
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

# end verbatim

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rows = run()
text = buf.getvalue(); print(text)
Ts = (500, 1000, 2000, 4000); recs = []
for k, S, ratios, slope in rows:
    d = dict(k=k, S=S, slope=slope, predicted=k-1, H=14, rho=0.30, r_recoverable=0.25, target_eta_irr_Tmax=1e-3)
    for T, x in zip(Ts, ratios): d[f'ratio_T{T}'] = x
    for T in Ts:
        d[f'eta_irr_T{T}'] = eta(14, k, S, 0.30, 0.0, T); d[f'eta_rec_T{T}'] = eta(14, k, S, 0.30, 0.25, T)
    recs.append(d)
D = pd.DataFrame(recs); D.to_csv(os.path.join(OUT, 'sec71_ratio_slopes.csv'), index=False)
print(D[['k', 'S', 'slope', 'predicted']].to_string(index=False))
print('max eta_irr, eta_rec over all T:', float(D.filter(like='eta_irr').values.max()), float(D.filter(like='eta_rec').values.max()))
open(LOG, 'w').write(text + '\n' + D.to_string(index=False) + '\n')
print('saved to', LOG, 'and', os.path.join(OUT, 'sec71_ratio_slopes.csv'))
print('paper says: slopes 0.02 (k=1), 1.04 (k=2), 2.01 (k=3)')

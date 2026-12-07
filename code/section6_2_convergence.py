"""Does the slope excess of Section 6.2 shrink with the horizon?

The theorems are asymptotic in T.  At finite T the agent spends an expected
tau steps crossing the blind region before any excursion can begin, so the
horizon actually at risk is T - tau and the measured quantity is ln(T - tau),
not ln T.  Over a window [T, 2T] that predicts

    slope  =  [ln(2T - tau) - ln(T - tau)] / ln 2  =  1 + ln(1 + tau/(2(T-tau)))/ln 2,

which exceeds 1 and halves with each doubling.  This script measures the slope
over five successive doublings and compares it with that prediction.  tau is
computed exactly, by a linear solve, not fitted.
"""
import numpy as np, sparse, tau as TAU

H, ETA = 90, 1e-3
Ts = [500, 1000, 2000, 4000, 8000, 16000]

print(f'irreversible chain, H={H}, p_adv=0.6, rho=0.5, eta={ETA:g}\n')
rows = {}
for k in (1, 2, 3):
    d = sparse.chain_required(H, 0.0, k, Ts, ETA, n_grid=250)
    rows[k] = np.diff([np.log(d[T]) for T in Ts]) / np.log(2)

hdr = f'{"":>22}' + ''.join(f'{f"{a}-{2*a}":>11}' for a in Ts[:-1])
print(hdr); print('-' * len(hdr))
for k in (1, 2, 3):
    print(f'{"measured slope, k=%d" % k:<22}' + ''.join(f'{x:11.3f}' for x in rows[k]))
t = TAU.tau(H, 0.0, 1)
pred = [1 + np.log(1 + t / (2 * (T - t))) / np.log(2) for T in Ts[:-1]]
print(f'{"predicted, tau=%.0f" % t:<22}' + ''.join(f'{x:11.3f}' for x in pred))
print(f'{"theory, T -> infinity":<22}' + ''.join(f'{1:11.3f}' for _ in pred))
print('\nlargest gap between measured and predicted, over k and over the '
      f'last three windows: {max(abs(rows[k][i]-pred[i]) for k in (1,2,3) for i in (2,3,4)):.3f}')

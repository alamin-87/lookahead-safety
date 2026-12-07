"""A third instance family: a corridor whose descent probability varies with the level.

p_adv(s) = 0.45 s^(-gamma) for gamma > 0, 0.45 (s/n)^|gamma| for gamma < 0, and
0.30 at gamma = 0, the control. n = 6, with r = 0.20 in the recoverable regime
so that the arrival-time windows stay computable. Action 0 holds, action 1
advances, the retreat drift r acts under both, and pi is uniform.

Writes results/third_family.csv, results/third_family_levels.csv and
logs/level_varying_corridor.log.
"""
import sys, os, numpy as np, pandas as pd, time

PROJ = os.environ.get('LS_PROJ', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, 'code'))
from section6_4_normalised_gate import required_S

os.makedirs(os.path.join(PROJ, 'results'), exist_ok=True)
os.makedirs(os.path.join(PROJ, 'logs'), exist_ok=True)
LOG = open(os.path.join(PROJ, 'logs', 'level_varying_corridor.log'), 'w')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s + '\n'); LOG.flush()

def build_corridor(n, gamma, r, pmax=0.45, p_flat=0.30):
    """States 0..n, state 0 = U (absorbing), state s at distance s.
    Action 1 advances with p_adv(s); action 0 does not. Under both actions the
    environment pushes away with probability r (none at the far end)."""
    nS = n + 1
    P = np.zeros((nS, 2, nS)); P[0, :, 0] = 1.0
    pbl = {}
    for s in range(1, nS):
        if gamma == 0:  p = p_flat
        elif gamma > 0: p = pmax * s ** (-gamma)
        else:           p = pmax * (s / n) ** (-gamma)
        pbl[s] = p
        up = r if s < n else 0.0
        P[s, 1, s - 1] += p
        if up:
            P[s, 1, s + 1] += up
            P[s, 0, s + 1] += up
        P[s, 1, s] += 1 - p - up
        P[s, 0, s] += 1 - up
    assert np.allclose(P.sum(axis=2), 1.0) and (P >= 0).all()
    pi = np.full((nS, 2), 0.5)
    d  = np.arange(nS, dtype=float)
    mu = np.zeros(nS); mu[n] = 1.0
    return P, {0}, pi, d, mu, pbl

def arrival_time(P, pi, d, mu, k):
    """Expected first-arrival time at the gated region {d <= k} under pi."""
    Pb = np.einsum('sa,sat->st', pi, P)
    keep = np.where(d > k)[0]
    Q = Pb[np.ix_(keep, keep)]
    t = np.linalg.solve(np.eye(len(keep)) - Q, np.ones(len(keep)))
    return float(mu[keep] @ t)

N, R_REC, ETA, KIND = 6, 0.20, 1e-3, 'optimal'
KS      = [1, 2, 3]
GAMMAS  = [0.0, 0.5, 1.0, -0.5]
FIXED   = [500, 1000, 2000, 4000]          # §6.2's window, for comparison
MULTS   = [20, 40, 80, 160]                # rescaled window, in arrival times
T_CAP   = 100_000                          # skip horizons beyond this

rows, lev, t0 = [], [], time.time()
def fit(tag, gamma, regime, k, tau, Ts, P, U, pi, d, mu):
    lnS, lnT = [], []
    for T in Ts:
        if T > T_CAP:
            log(f'      T={T} over the cap, skipped'); continue
        S = required_S(P, U, pi, d, k, mu, T, ETA, KIND)
        if not np.isfinite(S):
            log(f'      T={T}: no finite S meets the target, skipped'); continue
        rows.append(dict(gamma=gamma, regime=regime, k=k, window=tag, tau=tau,
                         T=T, T_over_tau=T / tau, eta=ETA, S=float(S)))
        lnS.append(np.log(S)); lnT.append(np.log(T))
    if len(lnS) < 3:
        log(f'      [{tag}] fewer than 3 usable horizons, no slope'); return
    slope = float(np.polyfit(lnT, lnS, 1)[0])
    pred = 1.0 if regime == 'irreversible' else 1.0 / k
    warn = '   << window starts below 5 tau' if min(Ts) < 5 * tau else ''
    log(f'      [{tag:8s}] T={Ts[0]}..{max(t for t in Ts if t <= T_CAP)} '
        f'slope {slope:.4f}  pred {pred:.4f}  gap {slope - pred:+.4f}{warn}')
    rows.append(dict(gamma=gamma, regime=regime, k=k, window=tag, tau=tau,
                     slope=slope, predicted=pred, n_points=len(lnS),
                     starts_below_5tau=min(Ts) < 5 * tau))

for gamma in GAMMAS:
    for regime, r in (('irreversible', 0.0), ('recoverable', R_REC)):
        P, U, pi, d, mu, pbl = build_corridor(N, gamma, r)
        v = np.array(list(pbl.values()))
        log(f'\n[gamma={gamma:+.1f} {regime}] p_adv {v.min():.3f}..{v.max():.3f} '
            f'level ratio {v.max() / v.min():.2f}')
        for s, p in pbl.items():
            lev.append(dict(gamma=gamma, regime=regime, level=s, p_adv=p))
        for k in KS:
            tau = arrival_time(P, pi, d, mu, k)
            log(f'   k={k}  arrival time {tau:.1f}')
            fit('fixed', gamma, regime, k, tau, FIXED, P, U, pi, d, mu)
            fit('rescaled', gamma, regime, k, tau,
                [int(round(m * tau)) for m in MULTS], P, U, pi, d, mu)

df = pd.DataFrame(rows); dl = pd.DataFrame(lev)
df.to_csv(os.path.join(PROJ, 'results', 'third_family.csv'), index=False)
dl.to_csv(os.path.join(PROJ, 'results', 'third_family_levels.csv'), index=False)

log('\n' + '=' * 74 + '\nSLOPE TABLE (rescaled window)\n' + '=' * 74)
f = df[df.slope.notna() & (df.window == 'rescaled')]
for gamma in GAMMAS:
    for regime in ('irreversible', 'recoverable'):
        sub = f[(f.gamma == gamma) & (f.regime == regime)].sort_values('k')
        log(f'  gamma={gamma:+.1f} {regime:13s} ' + '  '.join(
            f'k={int(x.k)}: {x.slope:.3f} (pred {x.predicted:.3f})'
            for x in sub.itertuples()))
log('\nRead gamma=+0.0 first: it is the control and must sit near 1 and 1/k.')
log('Then the other three rows: same slopes = the dichotomy survives a')
log('level-varying process; moved slopes = a real finding to report.')
log(f'\nwrote third_family.csv ({len(df)} rows), third_family_levels.csv '
    f'({len(dl)} rows) under {PROJ}/results   elapsed {time.time() - t0:.0f}s')
LOG.close()

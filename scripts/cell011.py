# notebook cell 11
def measure_rel(H, r, k, T, c=100.0, p_adv=0.6, rho=0.5):
    """Required S to improve on the base policy by a factor c in hazard rate."""
    P, U, pi = E.build_chain(H, r, p_adv, rho)
    nS = H + 1
    nb = E.check_blind_region(P, U, nS, 2, k)
    E.check_hold_action(P, U, nS, 2, k)
    mu = np.zeros(nS); mu[0] = 1.0

    eta0 = E.violation_prob(P, U, pi, nS, 2, T, k, 1.0, mu)
    if not (1e-9 < eta0 < 1 - 1e-9):
        return dict(blind=nb, eta0=float(eta0), S=None, lnS=None, degenerate=True)

    # target: same multiplicative reduction in hazard rate everywhere
    lam0   = -np.log(1 - eta0)
    target = 1 - np.exp(-lam0 / c)

    S = E.required_S(P, U, pi, nS, 2, T, k, target, mu)
    return dict(blind=nb, eta0=float(eta0), target=float(target),
                S=float(S), lnS=float(np.log(S)) if np.isfinite(S) else None,
                degenerate=False)

print(f"{'r':>5}{'k':>3}{'T':>6}{'eta0':>10}{'target':>11}{'lnS':>9}")
for r in [0.0, 0.05, 0.15, 0.3, 0.5, 0.8]:
    for T in [200, 400]:
        o = measure_rel(12, r, k=2, T=T)
        ln = f"{o['lnS']:.3f}" if o['lnS'] is not None else 'degenerate'
        tg = f"{o['target']:.2e}" if not o['degenerate'] else '--'
        print(f"{r:>5}{2:>3}{T:>6}{o['eta0']:>10.4f}{tg:>11}{ln:>9}")

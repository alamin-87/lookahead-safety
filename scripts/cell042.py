# notebook cell 42
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

# F1: horizon coefficient vs alpha_0
ax = axes[0]
irr = R2f[R2f.a0 == 0]; rec = R2f[R2f.a0 > 0]
ax.scatter(rec.a0, rec.coef, s=34, c='#1f77b4', label='recoverable', zorder=3)
ax.scatter(irr.a0, irr.coef, s=44, c='#d62728', marker='s',
           label='irreversible', zorder=3)
xs = np.linspace(-0.02, 1.1, 50)
ax.plot(xs, 1-xs, 'k--', lw=1.3, label=r'theory  $1-\alpha_0$')
A, C = R2f.a0.values, R2f.coef.values
sl, ic = np.polyfit(A, C, 1)
ax.plot(xs, sl*xs+ic, color='#888', lw=1.1,
        label=f'fit  {sl:.2f}$\\alpha_0${ic:+.2f}')
ax.axhline(0, color='0.85', lw=.8, zorder=0)
ax.set_xlabel(r'$\alpha_0$  (excursion exponent of the base policy)')
ax.set_ylabel('measured horizon coefficient')
ax.set_title(r'(a) the horizon law', fontsize=10)
ax.legend(fontsize=7.5, loc='lower left')

# F2: cycle length converges, so alpha_k = 1
ax = axes[1]
Ts = [200, 320, 480, 700]
for _, x in Q.head(5).iterrows():
    st = cycle_stats(int(x.H), 4, x.r, x.p, Ts=tuple(Ts))
    cyc = [c for _, _, _, c in st]
    ax.plot(Ts, np.array(cyc)/cyc[0], 'o-', ms=4, lw=1.1,
            label=f'$r$={x.r:.2f}, $p$={x.p:.2f}')
ax.axhline(1.0, color='0.85', lw=.8, zorder=0)
ax.set_xlabel('horizon $T$'); ax.set_ylabel('cycle length, relative to $T=200$')
ax.set_title(r'(b) cycle length is $T$-free $\Rightarrow\ \alpha_k=1$', fontsize=10)
ax.legend(fontsize=7)

# F3: the log-term carries no horizon
ax = axes[2]
for _, x in Q.head(6).iterrows():
    P, U, pi = wide_chain(int(x.H), 4, x.r, x.p); nS = P.shape[0]
    gated, blind, _ = gated_sets(P, U, nS, 2, 2)
    s0 = absorption_sigma(P, U, pi, nS, 2, gated)
    vals = []
    for T in Ts:
        pol = optimal_policy(P, U, pi, nS, 2, T, 2, 50.0)
        sk = absorption_sigma(P, U, pol[0], nS, 2, gated)
        vals.append(lg(min(sk.values()))/lg(max(s0.values())))
    ax.plot(Ts, np.array(vals)/vals[0], 'o-', ms=4, lw=1.1,
            label=f'$r$={x.r:.2f}, $p$={x.p:.2f}')
ax.axhline(1.0, color='0.85', lw=.8, zorder=0)
ax.set_ylim(0.97, 1.03)
ax.set_xlabel('horizon $T$'); ax.set_ylabel('log-term, relative to $T=200$')
ax.set_title(r'(c) the log-term is $T$-free', fontsize=10)
ax.legend(fontsize=7)

fig.tight_layout()
fig.savefig(f'{BASE}/figures/f1_horizon_law.pdf', bbox_inches='tight')
fig.savefig(f'{BASE}/figures/f1_horizon_law.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"fit: {sl:.3f}*alpha0 {ic:+.3f}   theory: -1.000*alpha0 +1.000")
print(f"irreversible mean coef {irr.coef.mean():.3f} (n={len(irr)});  "
      f"alpha0>0.9 mean {R2f[R2f.a0>0.9].coef.mean():.3f} "
      f"(n={len(R2f[R2f.a0>0.9])})")

# notebook cell 43
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
rng = np.random.default_rng(0)

# (a)
ax = axes[0]
irr = R2f[R2f.a0 == 0]; rec = R2f[R2f.a0 > 0]
ax.scatter(rec.a0, rec.coef, s=34, c='#1f77b4', label='recoverable', zorder=3)
ax.scatter(irr.a0 + rng.normal(0, .012, len(irr)), irr.coef, s=46, c='#d62728',
           marker='s', label=f'irreversible ($n$={len(irr)})', zorder=4)
xs = np.linspace(-0.04, 1.12, 50)
ax.plot(xs, 1-xs, 'k--', lw=1.4, label=r'theory  $1-\alpha_0$', zorder=2)
ax.fill_between(xs, sl*xs+ic-1.96*se, sl*xs+ic+1.96*se, color='0.8',
                alpha=.45, lw=0, zorder=1, label='fit, 95% band')
ax.axhline(0, color='0.85', lw=.8, zorder=0)
ax.set_xlabel(r'$\alpha_0$  (excursion exponent of the base policy)')
ax.set_ylabel('measured horizon coefficient')
ax.set_title('(a) the horizon law', fontsize=10)
ax.legend(fontsize=7.5, loc='lower left')

# (b)
ax = axes[1]
Ts = [200, 320, 480, 700]
tail = []
for _, x in Q.head(5).iterrows():
    cyc = [c for _, _, _, c in cycle_stats(int(x.H), 4, x.r, x.p, Ts=tuple(Ts))]
    ax.plot(Ts, np.array(cyc)/cyc[-1], 'o-', ms=4, lw=1.1,
            label=f'$r$={x.r:.2f}, $p$={x.p:.2f}')
    tail.append(cyc[-2]/cyc[-1] - 1)
ax.axhline(1.0, color='k', ls=':', lw=1)
ax.set_xlabel('horizon $T$')
ax.set_ylabel('cycle length, relative to $T=700$')
ax.set_title(r'(b) cycle length converges $\Rightarrow\ \alpha_k=1$', fontsize=10)
ax.text(.97, .93, f'change over last step:\n$\\leq$ {100*max(tail):.1f}%',
        transform=ax.transAxes, ha='right', va='top', fontsize=8,
        bbox=dict(fc='white', ec='0.7', lw=.6))
ax.legend(fontsize=7, loc='lower left')

# (c)
ax = axes[2]
spread = []
for _, x in Q.head(6).iterrows():
    P, U, pi = wide_chain(int(x.H), 4, x.r, x.p); nS = P.shape[0]
    gated, blind, _ = gated_sets(P, U, nS, 2, 2)
    s0 = absorption_sigma(P, U, pi, nS, 2, gated)
    vals = []
    for T in Ts:
        pol = optimal_policy(P, U, pi, nS, 2, T, 2, 50.0)
        sk = absorption_sigma(P, U, pol[0], nS, 2, gated)
        vals.append(lg(min(sk.values()))/lg(max(s0.values())))
    v = np.array(vals)/vals[0]
    spread.append(np.abs(v-1).max())
    ax.plot(Ts, v, 'o-', ms=4, lw=1.1, label=f'$r$={x.r:.2f}, $p$={x.p:.2f}')
ax.axhline(1.0, color='k', ls=':', lw=1)
ax.set_ylim(1-3e-5, 1+3e-5)
ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0), useOffset=1.0)
ax.set_xlabel('horizon $T$')
ax.set_ylabel('log-term, relative to $T=200$')
ax.set_title('(c) the log-term is $T$-free', fontsize=10)
ax.text(.5, .5, f'max deviation\n{max(spread):.1e}', transform=ax.transAxes,
        ha='center', va='center', fontsize=9,
        bbox=dict(fc='white', ec='0.7', lw=.6))

fig.tight_layout()
fig.savefig(f'{BASE}/figures/f1_horizon_law.pdf', bbox_inches='tight')
fig.savefig(f'{BASE}/figures/f1_horizon_law.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'(b) worst last-step change {100*max(tail):.2f}%   '
      f'(c) worst deviation {max(spread):.2e}')

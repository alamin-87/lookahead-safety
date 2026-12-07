# notebook cell 63
import matplotlib.pyplot as plt
df4 = pd.DataFrame(rowsE4)
df4['node_ratio'] = df4.nodes/df4.nodes.shift(1)
df4.to_csv(RES4/'pacman_depth_curve.csv', index=False)

b = np.polyfit(df4.k, np.log(df4.nodes), 1)
summary4 = dict(
    encoding='PLS pacman shield (examples/train_a_policy/data/pacman_ghosts.pl), '
             'extended to k-step lookahead in the same style',
    k_measured=df4.k.tolist(), nodes=df4.nodes.tolist(),
    compile_seconds=df4.compile_s.tolist(),
    node_ratios=[None]+[float(x) for x in df4.node_ratio.dropna()],
    growth_base=float(np.exp(b[0])), prefactor=float(np.exp(b[1])),
    fit=f'nodes ~ {np.exp(b[1]):.1f} * {np.exp(b[0]):.2f}^k',
    k7='did not compile within 900 s',
    pls_table1_reference=dict(k=[1,2,3,4], nodes=[116,1073,8246,373676]),
    note=('node count is machine-independent and is the primary measure; '
          'wall-clock appears only as ratios within one session, since Colab '
          'hardware is shared and throttled'))
(RES4/'summary.json').write_text(json.dumps(summary4, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))

a = ax[0]
a.semilogy(df4.k, df4.nodes, 'o-', ms=6, lw=1.4, c='#1f77b4', label='this work')
a.semilogy([1,2,3,4], [116,1073,8246,373676], 's--', ms=5, lw=1.2,
           c='#d62728', alpha=.8, label='PLS, Table 1')
kk = np.linspace(1, 7, 30)
a.semilogy(kk, np.exp(b[1])*np.exp(b[0]*kk), ':', c='0.4', lw=1.1,
           label=f'${np.exp(b[1]):.0f}\\cdot{np.exp(b[0]):.1f}^k$')
a.set_xlabel('lookahead depth $k$'); a.set_ylabel('compiled circuit nodes')
a.set_title('(a) circuit size', fontsize=10); a.legend(fontsize=8)

a = ax[1]
a.semilogy(df4.k, df4.compile_s, 'o-', ms=6, lw=1.4, c='#2ca02c')
a.axhline(900, ls='--', c='0.5', lw=1)
a.annotate('$k=7$: no compile in 900 s', xy=(6.05, 900), fontsize=8,
           va='bottom', color='0.35')
a.set_xlabel('lookahead depth $k$'); a.set_ylabel('compile time (s)')
a.set_title('(b) compile time', fontsize=10)
a.set_xlim(0.7, 7.4)

fig.tight_layout()
for d in [RES4, pathlib.Path(BASE)/'figures']:
    fig.savefig(d/'f4_compute_curve.pdf', bbox_inches='tight')
    fig.savefig(d/'f4_compute_curve.png', dpi=200, bbox_inches='tight')
plt.show()
print(df4.to_string(index=False))
print('\n', summary4['fit'], '| k=7:', summary4['k7'])

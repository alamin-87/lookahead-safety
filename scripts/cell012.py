# notebook cell 12
print(f"{'r':>5}{'T':>5}{'eta0':>10}{'lnS':>9}")
for r in [0.0, 0.05, 0.15, 0.3]:
    for T in [20, 30, 45, 60]:
        o = measure_rel(12, r, k=2, T=T)
        ln = f"{o['lnS']:.3f}" if o['lnS'] is not None else 'degen'
        print(f"{r:>5}{T:>5}{o['eta0']:>10.5f}{ln:>9}")
    print()

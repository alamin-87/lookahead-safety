# notebook cell 9
cols = ['k','T','eta','S','lnS']
print("--- r = 0.5 ---")
print(df[df.r==0.5][cols].sort_values(['k','T','eta']).to_string(index=False))

print("\n--- r = 0.0, for scale ---")
print(df[df.r==0.0][cols].sort_values(['k','T','eta']).to_string(index=False))

# is the unshielded chain even dangerous at r=0.5?
print("\nbase-policy violation probability (S = 1, no suppression):")
for r in [0.0, 0.5]:
    P, U, pi = E.build_chain(12, r)
    mu = np.zeros(13); mu[0] = 1.0
    for T in [200, 400]:
        v = E.violation_prob(P, U, pi, 13, 2, T, k=2, S=1.0, mu=mu)
        print(f"  r={r}, T={T}:  eta_0 = {v:.6f}")

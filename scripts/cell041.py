# notebook cell 41
print(f"{'r':>6}{'p':>6}{'blind':>10}{'r/p':>8}{'(r/p)^d':>11}{'ratio':>10}")
d_blind = 6 - 2          # H - k, the depth of the blind region
for _,x in Q.iterrows():
    st = cycle_stats(int(x.H),4,x.r,x.p,Ts=(700,))[0]
    blind_t = st[3]-st[2]
    dd = int(x.H) - 2
    pred = (x.r/x.p)**dd if x.r>0 else 1.0
    print(f"{x.r:>6.2f}{x.p:>6.2f}{blind_t:>10.2f}{x.r/x.p:>8.3f}"
          f"{pred:>11.3f}{blind_t/max(pred,1e-9):>10.2f}")

print("\nif the last column is roughly constant within each H, then")
print("blind sojourn ~ C(H) * (r/p)^(H-k)  and everything is analytic.")

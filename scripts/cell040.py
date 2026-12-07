# notebook cell 40
print(f"{'r':>6}{'p':>6}{'cyc(T=700)':>12}{'1/p':>8}{'gated':>8}{'blind':>9}"
      f"{'blind*p':>9}")
for _,x in Q.head(8).iterrows():
    st = cycle_stats(int(x.H),4,x.r,x.p,Ts=(700,))[0]
    T,m,gpc,cyc = st
    print(f"{x.r:>6.2f}{x.p:>6.2f}{cyc:>12.2f}{1/x.p:>8.2f}{gpc:>8.2f}"
          f"{cyc-gpc:>9.2f}{(cyc-gpc)*x.p:>9.2f}")
print("\nif blind*p is roughly constant, blind sojourn ~ 1/p and the cycle")
print("length is predictable from (p, r) alone -- then alpha_0 is derived too.")

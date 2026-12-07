# notebook cell 22
print(f"{'r':>6}" + "".join(f"{f'm(T={T})':>10}" for T in [160,220,320,480,700]))
raw={}
for r,p in cal6.items():
    ms=[excursions(6,r,p,2,T) for T in [160,220,320,480,700]]
    raw[r]=ms
    print(f"{r:>6}" + "".join(f"{v:>10.3f}" for v in ms))

print(f"\n{'r':>6}{'alpha (late T)':>16}{'m growth 320->700':>20}{'coef':>10}")
for r in cal6:
    Ts=np.array([320,480,700]); ms=np.array(raw[r][2:])
    a=np.polyfit(np.log(Ts), np.log(ms), 1)[0]
    print(f"{r:>6}{a:>16.3f}{raw[r][4]/raw[r][2]:>20.3f}{coefs[r]:>10.3f}")

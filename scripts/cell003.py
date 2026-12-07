# notebook cell 3
configs = [
    dict(H=12, r=r, k=k, T=T, eta=eta)
    for r in [0.0, 0.5]
    for k in [1, 2, 3]
    for T in [200, 400]
    for eta in [1e-2, 1e-3]
]
print(len(configs), 'configs')

run = Runner('e1_chain_pilot')
for cfg in configs:
    with run.job(cfg) as job:
        if job.skipped:
            continue
        job.result = E.measure(**cfg)

df = run.frame()
print(df.shape)
df.head(10)

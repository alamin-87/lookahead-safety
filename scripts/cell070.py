# notebook cell 70
# failed jobs carry status='failed'; clear them so they rerun, keep the good ones
import pathlib, json
shard_dir = pathlib.Path(BASE)/'results'/'e1_grid'
removed = 0
for f in shard_dir.glob('*.json'):
    try:
        if json.loads(f.read_text()).get('status') != 'ok':
            f.unlink(); removed += 1
    except json.JSONDecodeError:
        f.unlink(); removed += 1
print(f'cleared {removed} failed shards; {len(list(shard_dir.glob("*.json")))} kept')

cfgs = [dict(n=n, r=r, p=p) for n in (7,9)
        for r in (0.0,0.05,0.10,0.15,0.25,0.35,0.45,0.55)
        for p in (0.12,0.18,0.25,0.30,0.40)]
rung = Runner('e1_grid')
for cfg in cfgs:
    with rung.job(cfg) as job:
        if job.skipped: continue
        job.result = measure_grid(**cfg)

G = rung.frame(); Gok = G[G.usable == True]
print(f'\nusable {len(Gok)}/{len(G)}   alpha0 {Gok.alpha0.min():.3f}..{Gok.alpha0.max():.3f}')
print(f'  alpha0<=0.05: {int((Gok.alpha0<=0.05).sum())}   '
      f'alpha0>=0.90: {int((Gok.alpha0>=0.90).sum())}')
print(f'  failures remaining: {len(rung.failures())}')

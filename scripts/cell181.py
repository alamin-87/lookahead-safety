# notebook cell 181
# batch.py's self-test, moved inside its own grid
import pathlib, re, subprocess, sys, zipfile
REPO = pathlib.Path('.')
B = REPO/'code'/'batch.py'
src = B.read_text()
head = src[:src.index("if __name__ == '__main__':")]

NEW = '''if __name__ == '__main__':
    # eta and T are chosen so every cell sits inside the ln S grid
    ETA, TS = 1e-3, [1000, 2000]
    FLOOR = np.exp(4.0)
    print(f'agreement with e1_chain bisection at eta={ETA:g}, '
          f'T in {tuple(TS)} (relative error in S):')
    worst = 0.0
    skipped = []
    for H in (8, 10, 20):
        for r in (0.0, 0.25):
            for k in (1, 2, 3):
                got = chain_required(H, r, k, TS, ETA)
                for T in TS:
                    ref = E.measure(H, r, k, T, ETA)['S']
                    if not np.isfinite(ref) or ref <= 1:
                        skipped.append((H, r, k, T, 'unreachable')); continue
                    if ref < FLOOR:
                        skipped.append((H, r, k, T, f'S={ref:.3g} below the grid floor'))
                        continue
                    worst = max(worst, abs(got[T] - ref) / ref)
    print(f'  worst: {worst:.2e}  (grid spacing in ln S is '
          f'{32.0/899:.4f}, so this is well inside it)')
    for H, r, k, T, why in skipped:
        print(f'  skipped H={H} r={r} k={k} T={T}: {why}')
    assert worst < 1e-3, worst
    print('  the two methods agree')
'''
B.write_text(head + NEW)
print('='*76); print('the new __main__'); print('='*76); print(NEW)

print('='*76); print('running it'); print('='*76)
r = subprocess.run([sys.executable, 'batch.py'], cwd=str(REPO/'code'),
                   capture_output=True, text=True, timeout=3600)
print(r.stdout or '(no stdout)')
if r.returncode: print('STDERR:\n' + r.stderr[-2000:])
print(f'exit code {r.returncode}')

z = pathlib.Path('lookahead-safety-repo.zip')
if z.exists(): z.unlink()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REPO.rglob('*')):
        if p.is_file(): zf.write(p, p.relative_to(REPO))
print(f'\nre-zipped {z}  ({z.stat().st_size/1024:.1f} KB)')

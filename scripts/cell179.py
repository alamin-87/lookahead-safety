# notebook cell 179
# e1_chain.measure returns a dict, not a number
import pathlib, re, subprocess, sys, zipfile
REPO = pathlib.Path('.')
B = REPO/'code'/'batch.py'
src = B.read_text()
old = "ref = E.measure(H, r, k, T, 1e-2)"
if old not in src:
    print('not where expected; stopping'); raise SystemExit
B.write_text(src.replace(old, "ref = E.measure(H, r, k, T, 1e-2)['S']"))
print('patched: ref = E.measure(...)[\'S\']\n')

print('='*76); print('running it'); print('='*76)
r = subprocess.run([sys.executable, 'batch.py'], cwd=str(REPO/'code'),
                   capture_output=True, text=True, timeout=1800)
print(r.stdout or '(no stdout)')
if r.returncode: print('STDERR:\n' + r.stderr[-2000:])
print(f'exit code {r.returncode}')

m = re.search(r'worst:\s*([0-9.]+e?[-+]?[0-9]*)', r.stdout or '')
if m:
    v = float(m.group(1))
    print(f'\nworst relative difference in S: {v:.3e}')
    print(f'the paper says the two agree to 2.5e-05 in ln S; a relative '
          f'difference in S is the same quantity to first order.')
    print('batch.py tests H in (8,10), r in (0,0.25), k in (1,2,3), T in '
          '(120,240) at eta=1e-2, a smaller setting than the sweep the paper '
          'quotes, so this is a check that the two methods agree, not a '
          'reproduction of that exact number.')

z = pathlib.Path('lookahead-safety-repo.zip')
if z.exists(): z.unlink()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REPO.rglob('*')):
        if p.is_file(): zf.write(p, p.relative_to(REPO))
print(f'\nre-zipped {z}  ({z.stat().st_size/1024:.1f} KB)')

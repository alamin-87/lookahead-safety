# notebook cell 178
# make batch.py's self-test run again, and run it
import pathlib, subprocess, sys, re
REPO = pathlib.Path('.')
B = REPO/'code'/'batch.py'
src = B.read_text()

print('='*76); print('the __main__ block as it stands'); print('='*76)
print(src[src.index("if __name__ == '__main__':"):])

old_imp = "    import fast\n"
old_ref = "ref = fast.measure_fast(H, r, k, T, 1e-2)"
new_ref = "ref = E.measure(H, r, k, T, 1e-2)"
if old_ref not in src:
    print('\nthe reference call is not where it was; stopping rather than guessing')
    raise SystemExit
src2 = src.replace(old_imp, "")
src2 = src2.replace(old_ref, new_ref)
src2 = src2.replace(
    "Validated against e1_chain's own bisection in __main__.",
    "Validated against e1_chain's own bisection in __main__.\n\n"
    "The reference was once a faster re-implementation in a module `fast`,\n"
    "which was lost; the call now goes to e1_chain.measure, the bisection the\n"
    "line above names.")
B.write_text(src2)
print('\n' + '='*76); print('patched'); print('='*76)
for l in src2[src2.index("if __name__ == '__main__':"):].split('\n'): print(l)

print('\n' + '='*76); print('running it'); print('='*76)
r = subprocess.run([sys.executable, 'batch.py'], cwd=str(REPO/'code'),
                   capture_output=True, text=True, timeout=1800)
print(r.stdout or '(no stdout)')
if r.returncode: print('STDERR:\n' + r.stderr[-2500:])
print(f'exit code {r.returncode}')

m = re.search(r'worst:\s*([0-9.]+e?[-+]?[0-9]*)', r.stdout or '')
if m:
    v = float(m.group(1))
    print(f'\nworst relative difference {v:.3e}; the paper says 2.5e-05 '
          f'-> {"the same order" if 2e-6 <= v <= 2e-4 else "DIFFERENT -- the claim needs rechecking"}')
    print('note: batch.py tests H in (8,10), r in (0,0.25), k in (1,2,3), '
          'T in (120,240) at eta=1e-2, which is a smaller setting than the '
          'sweep the paper quotes, so exact agreement is not expected.')

import zipfile
z = pathlib.Path('lookahead-safety-repo.zip')
if z.exists(): z.unlink()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REPO.rglob('*')):
        if p.is_file(): zf.write(p, p.relative_to(REPO))
print(f'\nre-zipped {z}  ({z.stat().st_size/1024:.1f} KB)')

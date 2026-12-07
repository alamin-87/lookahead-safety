# notebook cell 176
# assemble the repository that goes with the paper
import ast, datetime, hashlib, json, pathlib, re, shutil, zipfile
import pandas as pd

LS   = pathlib.Path('.')
NB   = pathlib.Path('Colab Notebooks/lookahead_safety_experiments.ipynb')
REPO = pathlib.Path('.')
if REPO.exists(): shutil.rmtree(REPO)
for sub in ('code','results','figures','scripts'): (REPO/sub).mkdir(parents=True)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while (b:=f.read(1<<20)): h.update(b)
    return h.hexdigest()[:12]

# 1. modules
print('='*78); print('code/'); print('='*78)
by_name={}
for p in sorted(LS.rglob('*.py')):
    by_name.setdefault(p.name, []).append(p)
dupnotes=[]
for name, ps in sorted(by_name.items()):
    shas={sha(p) for p in ps}
    pick=max(ps, key=lambda q: (q.stat().st_mtime, q.stat().st_size))
    shutil.copy2(pick, REPO/'code'/name)
    if len(shas) > 1:
        dupnotes.append((name, pick, ps))
        print(f'  {name:<32} {len(ps)} copies, {len(shas)} VERSIONS -> took '
              f'{pick.relative_to(LS)}')
    else:
        print(f'  {name:<32} {len(ps)} copies, identical')
if dupnotes:
    with open(REPO/'code'/'DUPLICATES.md','w') as f:
        f.write('# Files that existed in more than one version\n\n'
                'The project drive carried several working directories. Where copies '
                'of a file differed, the most recent was taken. The others are listed '
                'so the choice is on the record.\n')
        for name, pick, ps in dupnotes:
            f.write(f'\n## {name}\n\ntaken: `{pick.relative_to(LS)}` '
                    f'(sha256 {sha(pick)}, {datetime.datetime.fromtimestamp(pick.stat().st_mtime):%Y-%m-%d %H:%M})\n\n')
            for q in sorted(ps, key=lambda z: z.stat().st_mtime):
                f.write(f'- `{q.relative_to(LS)}` sha256 {sha(q)}, '
                        f'{q.stat().st_size} bytes, '
                        f'{datetime.datetime.fromtimestamp(q.stat().st_mtime):%Y-%m-%d %H:%M}\n')
    print(f'  wrote code/DUPLICATES.md ({len(dupnotes)} file(s))')

# 2. results
print('\n' + '='*78); print('results/'); print('='*78)
man=[]
for p in sorted(LS.rglob('*.csv')):
    rel = p.relative_to(LS/'results') if (LS/'results') in p.parents else pathlib.Path(p.name)
    dst = REPO/'results'/rel; dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)
    try: n=len(pd.read_csv(p)); cols=list(pd.read_csv(p, nrows=0).columns)
    except Exception: n, cols = -1, []
    man.append(dict(file=str(rel), rows=n, sha256=sha(p), columns=';'.join(cols)))
    print(f'  {str(rel):<48} {n:>5} rows')
pd.DataFrame(man).to_csv(REPO/'results'/'MANIFEST.csv', index=False)
print(f'  wrote results/MANIFEST.csv ({len(man)} tables)')

# 3. figures
print('\n' + '='*78); print('figures/'); print('='*78)
for f in ('f_dichotomy.pdf','f4_compute_curve.pdf','f_levels.pdf','f_bracket.pdf'):
    s = LS/'figures_final'/f
    if not s.exists(): s = LS/'paper_figures'/f
    if s.exists(): shutil.copy2(s, REPO/'figures'/f); print(f'  {f}  from {s.parent.name}/')
    else: print(f'  {f}  MISSING -- run cell 46 first')

# 4. scripts
print('\n' + '='*78); print('scripts/'); print('='*78)
cells=[''.join(c.get('source',[])) for c in json.load(open(NB))['cells']
       if c.get('cell_type')=='code']
WRITE=re.compile(r"to_csv\(|savefig\(")
def slug(src):
    for l in src.split('\n'):
        s=l.strip().lstrip('#').strip()
        if s and not set(s) <= set('=-# ') and len(s) > 4:
            return re.sub(r'[^a-z0-9]+','_', s.lower())[:48].strip('_')
    return 'cell'
kept=0
for i,src in enumerate(cells):
    if not WRITE.search(src): continue
    name=f'cell{i:03d}_{slug(src)}.py'
    (REPO/'scripts'/name).write_text(
        f'# exported from "{NB.name}", code cell {i}\n'
        f'# runs against the modules in ../code and writes into ../results\n\n' + src)
    kept+=1
print(f'  {kept} cells exported')

# 5. requirements
mods=set()
for p in list((REPO/'code').glob('*.py')) + list((REPO/'scripts').glob('*.py')):
    try: tree=ast.parse(p.read_text(errors='replace'))
    except Exception: continue
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            for al in nd.names: mods.add(al.name.split('.')[0])
        elif isinstance(nd, ast.ImportFrom) and nd.module and nd.level==0:
            mods.add(nd.module.split('.')[0])
STD={'ast','collections','contextlib','csv','datetime','functools','glob','hashlib',
     'inspect','io','itertools','json','math','os','pathlib','pickle','random','re',
     'shutil','subprocess','sys','time','typing','warnings','zipfile','copy','textwrap'}
local={p.stem for p in (REPO/'code').glob('*.py')} | {'google','lookahead'}
third=sorted(m for m in mods if m not in STD and m not in local and not m.startswith('_'))
(REPO/'requirements.txt').write_text('\n'.join(third)+'\n')
print('\nrequirements.txt:', ', '.join(third))

# 6. README
README = f"""# The Value of Lookahead for Safety: A Reversibility Dichotomy

Code, result tables and figures for the paper. Everything quoted in the paper is
produced by a script here and stored in a table here, and this file says which.

Generated {datetime.date.today().isoformat()} from the project drive.

# # Layout

| directory | what is in it |
|---|---|
| `code/` | the modules the measurements import |
| `results/` | every result table, with `MANIFEST.csv` giving rows, columns and sha256 |
| `figures/` | the four figures in the paper |
| `scripts/` | the notebook cells that write a table or a figure, one file each |

Install with `pip install -r requirements.txt`. The scripts expect the modules in
`code/` on the import path and write into `results/`.

# # Where each claim comes from

| paper | table | produced by |
|---|---|---|
| 6.2, the dichotomy table and Figure 2 | `results/dichotomy/table.csv`, `cells.csv` | `scripts/cell082_*.py` |
| 6.2, convergence of the irreversible slope | printed, not stored | `code/section6_2_convergence.py`, `code/section6_2_chain_instances.py` |
| 6.2, four gates at the same target | `results/deployed_gate/gate_shapes.csv` | `scripts/cell094_*.py` … `cell097_*.py` |
| 6.3, compile cost and Figure 3 | `results/compute_curve/pacman_depth_curve.csv` | `scripts/cell062_*.py`, `cell063_*.py` |
| 6.4, per-level ratios and Figure 4 | `results/deployed_gate/per_level_gates.csv` | `scripts/cell*_per_level*.py` |
| 6.4, sharpening against beta | `results/deployed_gate/sharpening.csv` | same |
| 6.4, how the budget is spread | `results/deployed_gate/budget_profile.csv` | `scripts/cell110_*.py` |
| 6.4, the per-state normalised gate | `results/deployed_gate/per_level_sigma.csv` | `scripts/cell137_*.py` |
| 6.4, three-action grids | `results/section5_and_actions/three_action_subset.csv` | `scripts/cell108_*.py`, `code/section6_4_three_action.py` |
| 6.5, the recoverable bracket and Figure 5 | `results/dichotomy/recoverable_bracket_published.csv` | `scripts/cell090_*.py` … `cell092_*.py`, `code/section6_5_bracket_check.py` |
| 6.6, arrival times across grids | `results/deployed_gate/grid_tau.csv` | `scripts/cell136_*.py`, `code/tau.py` |
| 6.7, (A3) and the reset probability | `results/dichotomy/a3_reset.csv` | `scripts/cell132_*.py`, `cell134_*.py`, `cell136_*.py` |
| 6, per-depth grid exponents | `results/grid_perk/grid_perk.csv` | `scripts/cell080_*.py` |
| 5.3, margin against strictness | `results/section5_and_actions/margin_vs_strictness.csv` | `scripts/cell108_*.py` |
| appendix, tree-gate and tie audits | `results/deployed_gate/tree_gate.csv`, `results/dichotomy/tie_audit.csv`, `chain_rebuild.csv` | `scripts/cell142_*.py`, `cell143_*.py` |

`results/horizon_law/` holds the tables of an earlier draft whose "horizon law"
the paper withdraws and explains; they are kept so that account can be checked.

# # Three things to know about the tables

**`recoverable_bracket.csv` is superseded.** Its `lo` column was built as
`hi` minus a band of width `ln2/k + ln(kappa/qhat) - ln(1-rho)/k`, where the
paper's stated width, its own table and the appendix all use `ln4/k`: one of the
two factors of two, a Markov factor and a union bound, was dropped when the file
was written. `recoverable_bracket_published.csv` moves the lower edge down by
`ln2/k`, which reproduces the paper's width table on all eight rows and leaves
all 48 measurements inside the bracket. The figure and Section 6.5 use the
corrected file; the original is kept, with its stored lower edge in
`lo_stored`, so the correction can be checked.

**`gate_shapes.csv` has 17 rows where six instances at three depths would give
18.** The 81-state instance at r=0.45 did not complete at k=3, so the
recoverable k=3 row of Section 6.2's gate table is a mean over three instances
where k=1 and k=2 are means over four. The table's caption says so.

**`per_level_gates.csv` and `sharpening.csv` were written after the paper
quoted them.** The per-level ratios and imbalances of Section 6.4 were computed
in a session whose output was never saved to a table, and the figure was drawn
from the numbers rather than from a file. The computation was re-run unchanged
and reproduces every quoted value: 2729, 5.229, 1.177 for the PLS gate and
1739.5, 8.460, 1.247 for the exponential at k=3, 31.887 flat for bang-bang,
imbalances 37.78 and 106.6 against 28.92 and 65.95 at k=2 and k=3, and 2.636,
48.26, 2.616e8 against 1.896, 12.94, 3.622e5 across beta. All of it is on the
two-action 9x9 grid at r=0.25, p_adv=0.30, started at the corner, with
eta=1e-3 at T=2000, and sigma_d is the largest ratio among the gated states at
that level.
"""
(REPO/'README.md').write_text(README + """
# # Licence

MIT. See `LICENSE`.
""")
print('\nwrote README.md')

LICENSE = """MIT License

Copyright (c) 2026 Md. Al-Amin, Md Yeasir Arafat Toufick, S.K.M Shadekul Islam and Abdus Sattar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
(REPO/'LICENSE').write_text(LICENSE)
(REPO/'.gitignore').write_text('__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.DS_Store\n')
print('wrote LICENSE (MIT) and .gitignore')

# 7. zip
z = pathlib.Path('lookahead-safety-repo.zip')
if z.exists(): z.unlink()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(REPO.rglob('*')):
        if p.is_file(): zf.write(p, p.relative_to(REPO))   # includes .gitignore
nfiles=sum(1 for p in REPO.rglob('*') if p.is_file())
print('\n' + '='*78)
print(f'{nfiles} files under {REPO}')
print(f'zipped to {z}  ({z.stat().st_size/1024:.1f} KB)')
print('\nTo publish the unpacked repository:')
print('  git init && git add . && git commit -m "code and data for the paper"')
print('  git branch -M main')
print('  gh repo create <name> --private --source=. --push')

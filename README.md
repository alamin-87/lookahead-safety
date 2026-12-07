# The Value of Lookahead for Safety: A Reversibility Dichotomy

Code: <https://github.com/alamin-87/lookahead-safety>

Code, result tables, figures and run logs for the paper, by Md. Al-Amin, Md Yeasir Arafat Toufick, S.K.M Shadekul Islam and Abdus Sattar (Daffodil International University).

Every number the paper quotes is produced by something in here and held in a table in here. The table under *Where each number comes from* says which, file by file.

`logs/audit_against_csvs.log` is the short answer to whether the paper and these tables agree: **86 checks pass, 0 fail, 0 skipped**.

## Contents

| directory | what is in it |
|---|---|
| `code/` | the modules the measurements import, and the self-contained checks. `FILENAMES.md` maps the working names used during revision to the names here |
| `results/` | every result table. `MANIFEST.csv` gives each one's rows, columns and sha256 |
| `figures/` | the figures in the paper, as PDF |
| `logs/` | the output of each runnable module, captured as it ran, with `INDEX.md` giving status and duration; `logs/revision/` holds the logs of the checks run during review |
| `scripts/` | every code cell of the notebook, one file each, numbered as in the notebook. `INDEX.md` says what each one is and what it writes |
| `scripts/revision/` | the checks added during review, with their tables in `results/revision/` and logs in `logs/revision/` |
| `notebook/` | the notebook itself, outputs stripped |

## Running it

The runs were made with Python 3.13 on Linux, on one CPU of a Google Colaboratory runtime (`logs/environment.txt` records the machine and package versions). No GPU is needed.

```sh
git clone https://github.com/alamin-87/lookahead-safety.git
cd lookahead-safety
python3 -m venv .venv && . .venv/bin/activate      # optional
pip install -r requirements.txt
sh reproduce.sh
```

`reproduce.sh` runs the checks that finish in a minute or two: the audit of the published numbers against the tables, the agreement between the two ways of computing required strictness, the agreement between the sparse and dense recursions, and the bracket of Theorem 2. It should end with `86 pass, 0 fail, 0 skipped`, the same as `logs/audit_against_csvs.log`.

Everything else is run from the repository root with `code/` on the import path:

```sh
export PYTHONPATH=$PWD/code
python3 code/clause_ii_tree_disjointness.py          # a module in code/
python3 scripts/revision/math_checks.py              # a check added during review
```

The scripts in `scripts/revision/` find the repository from their own location (or from `LS_PROJ`, if set); the rest expect to be started from the repository root. Each writes to the tables and logs named in its docstring, so rerunning one replaces the stored file with a fresh copy; `git diff` then shows whether anything changed.

Run times on that machine: most checks in `scripts/revision/` finish within a few minutes; `recoverable_k3_trend.py` takes about three hours and resumes where it stopped if interrupted. Two modules, `code/section6_4_three_action.py` and `code/section6_4_grid_gate.py`, run full sweeps and take longer than the hour they were given when these logs were made; their logs hold the output up to that point and say so.

The notebook, `notebook/lookahead_safety_experiments.ipynb`, holds the same cells as `scripts/` in order. The cells are a record of the runs rather than independent programs: many use names defined in earlier cells, so a single `scripts/cellNNN.py` will not in general run on its own. To rerun one, open the notebook in Jupyter or Colab from the repository root and run the cells in order up to it; *Where each number comes from* below names the cells behind each table. A few cells need packages outside `requirements.txt`: the Section 6.3 shield compilation (`scripts/cell054.py`, `scripts/cell057.py`) clones the PLS code from <https://github.com/wenchiyang/pls> and installs `problog`, and three figure-inspection cells (`cell160`, `cell166`, `cell175`) use `pymupdf`, `pypdf` and `pillow`. Lines starting with `!` or `%` are shell or notebook commands and run only in the notebook.

## Where each number comes from

| § | what it is | file | written by |
|---|---|---|---|
| 6.2 | the dichotomy, slope and eta coefficient by depth | `results/dichotomy/table.csv` | `scripts/cell082.py` |
|  |  | `results/dichotomy/cells.csv` | `scripts/cell082.py` |
|  |  | `figures/f_dichotomy.pdf` | `scripts/cell082.py`, `scripts/cell137.py`, `scripts/cell138.py`, `scripts/cell139.py`, `scripts/cell140.py`, `scripts/cell158.py`, `scripts/cell159.py`, `scripts/cell161.py` |
| 6.2 | convergence of the irreversible slope | `code/section6_2_convergence.py` | — |
| 6.2 | four gates at the same violation target | `results/deployed_gate/gate_shapes.csv` | `scripts/cell094.py`, `scripts/cell095.py`, `scripts/cell096.py`, `scripts/cell097.py` |
| 6.2 | the k-step-measurable comparator | `results/deployed_gate/kstep_opt.csv` | `scripts/cell102.py` |
| 6.3 | compiled circuit size and compile time | `results/compute_curve/pacman_depth_curve.csv` | `scripts/cell062.py`, `scripts/cell063.py` |
|  |  | `figures/f4_compute_curve.pdf` | `scripts/cell063.py`, `scripts/cell137.py`, `scripts/cell139.py`, `scripts/cell140.py` |
| 6.4 | per-level suppression at k=3 | `results/deployed_gate/per_level_gates.csv` | `scripts/cell172.py` |
|  |  | `figures/f_levels.pdf` | `scripts/cell116.py`, `scripts/cell137.py`, `scripts/cell139.py`, `scripts/cell140.py`, `scripts/cell152.py`, `scripts/cell173.py` |
| 6.4 | imbalance against the gate sharpness beta | `results/deployed_gate/sharpening.csv` | `scripts/cell173.py` |
| 6.4 | how the strictness budget is spread | `results/deployed_gate/budget_profile.csv` | `scripts/cell110.py` |
| 6.4 | the per-state normalised gate | `results/deployed_gate/per_level_sigma.csv` | `scripts/cell137.py`, `scripts/cell139.py`, `scripts/cell140.py` |
| 6.4 | two-level, hazard and value-aware gates | `results/deployed_gate/twolevel.csv` | `scripts/cell099.py` |
|  |  | `results/deployed_gate/twolevel_hazard.csv` | `scripts/cell100.py` |
|  |  | `results/deployed_gate/value_gate.csv` | `scripts/cell098.py` |
| 6.4 | the three-action grids | `results/section5_and_actions/three_action_subset.csv` | `scripts/cell108.py` |
| 6.5 | the recoverable bracket | `results/dichotomy/recoverable_bracket_published.csv` | `scripts/cell165.py` |
|  |  | `results/dichotomy/recoverable_bracket.csv` | `scripts/cell090.py`, `scripts/cell091.py`, `scripts/cell092.py` |
|  |  | `figures/f_bracket.pdf` | `scripts/cell154.py`, `scripts/cell158.py`, `scripts/cell161.py`, `scripts/cell163.py`, `scripts/cell165.py` |
| 6.6 | arrival times across grid sizes | `results/deployed_gate/grid_tau.csv` | `scripts/cell136.py` |
| 6.7 | (A3) and the reset probability | `results/dichotomy/a3_reset.csv` | `scripts/cell132.py`, `scripts/cell134.py`, `scripts/cell136.py` |
| 6 | per-depth grid exponents | `results/grid_perk/grid_perk.csv` | `scripts/cell080.py` |
| 6 | the deployed gate across instance sizes | `results/deployed_gate/slopes.csv` | `scripts/cell086.py` |
| 5.3 | certified margin against strictness | `results/section5_and_actions/margin_vs_strictness.csv` | `scripts/cell108.py` |
| app. | tree-gate, tie and chain-rebuild audits | `results/deployed_gate/tree_gate.csv` | `scripts/cell142.py` |
|  |  | `results/dichotomy/tie_audit.csv` | `scripts/cell143.py` |
|  |  | `results/dichotomy/chain_rebuild.csv` | `scripts/cell143.py` |
| — | the withdrawn horizon law, kept so that account can be checked | `results/horizon_law/all_cells.csv` | `scripts/cell053.py` |
|  |  | `results/horizon_law/endpoints_with_se.csv` | `scripts/cell052.py`, `scripts/cell053.py` |
|  |  | `results/horizon_law/panel_a_cells.csv` | `scripts/cell044.py`, `scripts/cell047.py` |
|  |  | `results/horizon_law/panel_a_exponents.csv` | `scripts/cell044.py` |
|  |  | `results/horizon_law/panel_b_cycles.csv` | `scripts/cell044.py` |
|  |  | `results/horizon_law/panel_c_logterms.csv` | `scripts/cell044.py` |

`results/horizon_law/` belongs to an earlier draft whose "horizon law" the paper withdraws and explains. It is kept so that account can be checked rather than taken on trust.

## What to know about the tables

**`recoverable_bracket.csv` predates a restatement.** Its widths are the paper's Section 6.5 table minus `ln2/k`, because Corollary 1's constant moved from `ln2/k` to `ln4/k` during revision and the table was shifted analytically rather than regenerated from the instances. Section 6.5 says so, and the audit checks the shift per instance by solving `W(k) = A/k + B` against the stored columns. `recoverable_bracket_published.csv` carries the shifted widths, so it matches the published table directly and the figure is drawn from it; it also keeps the stored lower edge and width in `lo_stored` and `width_stored`.

**`gate_shapes.csv` has 17 rows where six instances at three depths would give 18.** The 81-state instance at r=0.45 did not finish at k=3, so the recoverable k=3 row of Section 6.2's gate table is a mean over three instances where k=1 and k=2 are means over four. The table's caption in the paper says this.

**`per_level_gates.csv` and `sharpening.csv` were written after the paper quoted them.** Section 6.4's per-level ratios and imbalances were computed in a session whose output was never saved to a table, and the figure was drawn from the numbers rather than from a file. The computation was re-run unchanged and reproduces every quoted value: 2729, 5.229 and 1.177 for the PLS gate and 1739.5, 8.460 and 1.247 for the exponential at k=3, 31.887 at every level for bang-bang, imbalances 37.78 and 106.6 against 28.92 and 65.95 at k=2 and k=3, and 2.636, 48.26, 2.616e8 against 1.896, 12.94, 3.622e5 across beta. All of it is on the two-action 9x9 grid at r=0.25, p_adv=0.30, started at the corner, with eta=1e-3 at T=2000, and sigma_d is the largest ratio among the gated states at that level.

**Nine figures and one table named in `scripts/INDEX.md` are marked *not stored*.** Those are the figures of the withdrawn horizon law, the PNG twins of the PDFs that ship here, the graphical abstract that was dropped, and one window check whose output was never saved and which the paper does not cite.

## Licence and citation

MIT, see `LICENSE`. `CITATION.cff` carries the citation metadata.

## Checks added during review

Each script below rebuilds the stored instances it needs, stops if they do not reproduce the stored values, and writes its table without overwriting anything stored. Run them from the repository root (or set `LS_PROJ` to it).

| § | what it checks | script | table |
|---|---|---|---|
| 6.2 | recoverable slope at k = 3 out to 640 arrival times | `scripts/revision/recoverable_k3_trend.py` | `results/revision/recoverable_k3_trend.csv`, `results/revision/recoverable_k3_trend_bracket.csv` |
| 6.2 | predicted irreversible slope per cell, nothing fitted | `scripts/revision/transient_prediction.py` | `results/revision/transient_prediction.csv` |
| 6.2, 6.8 | Proposition A.3's hypotheses per cell (phi, t0) | `scripts/revision/propA3_hypotheses.py` | `results/revision/propA3_hypotheses.csv`, `results/revision/propA3_hypotheses_compliant.csv` |
| E.3 | the level-1 multiplier on both 9x9 grids | `scripts/revision/level1_multiplier.py` | `results/revision/level1_multiplier.csv` |
| 6.2 | the sweep rebuilt and re-measured on arrival-time windows | `code/dichotomy_rescaled.py` | `results/dichotomy_rescaled/` |
| — | the level-varying corridor family | `code/level_varying_corridor.py` | `results/third_family.csv`, `results/third_family_levels.csv` |
| — | the k = 3 irreversible slope on both sides of eta = 3.1e-4 | `code/propA3_k3_threshold.py`, `code/propA3_k3_threshold_81_states.py` | `results/propA3_k3_threshold.csv`, `results/propA3_k3_threshold_81_states.csv` |

These tables come from further checks run during review. Each script rewrites its own table and its log in `logs/revision/`; rerun on the released repository, every one reproduces its stored table (the LP gaps agree to within 1e-15, all else exactly).

| § | what it is | script | table | log |
|---|---|---|---|---|
| A.4 | Theorem 3's bracket on the chain, exact | `chain_bracket_theorem3.py` | `results/appendix/chain_bracket.csv` | `chain_bracket_theorem3.txt` |
| A.5 | Proposition A.3 on 40 random monotone MDPs, 5600 checks | `propA3_random_mdp_check.py` | `results/propA3_check.csv` | `propA3_random_mdp_check.log` |
| B, 3.1 | the occupancy LP against the recursion and the recovered mechanism | `appendix_b_lp_checks.py` | `results/appendix/bellman_lp_check.csv`, `results/appendix/polytope_check.csv` | `appendix_b_lp_checks.txt` |
| D.3 | the explicit crossover bound of Proposition 2 | `section3_proposition2_checks.py` | `results/checks/prop2_sdagger_bound.csv` | `section3_proposition2_checks.txt` |
| D.8 | Corollary 1 in 72 configurations, and its slack | `section3_proposition2_checks.py` | `results/checks/sec3_bound_72.csv`, `results/checks/sec3_slack.csv` | `section3_proposition2_checks.txt` |
| 6.2, 6.7, C | builder check, reset probability, and the A/k + B fit of the bracket widths | `builder_reset_bracket_checks.py` | `results/checks/builder_check.csv`, `results/checks/a3_reset_wide_chain.csv`, `results/checks/bracket_AB_fit.csv` | `builder_reset_bracket_checks.txt` |
| 7.1 | ratio of violation probabilities against T | `section7_1_ratio_slopes.py` | `results/checks/sec71_ratio_slopes.csv` | `section7_1_ratio_slopes.txt` |
| E.3 | the value-aware gate with Q frozen at longer horizons | `value_gate_frozen_q.py` | `results/checks/value_gate_frozen_q.csv` | `value_gate_frozen_q.txt` |
| B, D, A | numerical checks of Propositions 2, A.1–A.3, Theorem 4 and Lemma B.1's containment | `math_checks.py`, `math_checks_high_precision.py` | `results/checks/math_checks.csv` | `math_checks.txt`, `math_checks_high_precision.txt` |

All scripts are in `scripts/revision/`. Four more only read the repository and print what they find, so their output changes with its contents: `inspect_module_sources.py`, `inventory_stored_tables.py`, `provenance_open_items.py` and `value_gate_source_search.py`. `math_checks_high_precision.py` needs `mpmath`.

`math_checks.csv` records seven failures of one Proposition 2 check in double precision; `math_checks_high_precision.txt` redoes those cases in 60-digit arithmetic and finds them to be rounding artefacts.

## MIT License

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

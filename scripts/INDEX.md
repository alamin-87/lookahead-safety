# Notebook cells

Every code cell of `../notebook/lookahead_safety_experiments.ipynb`, one file each, numbered as in the notebook. Paths in the cells are relative to the repository root; the cells were run in Colab against a copy of this layout.

The **writes** column lists only what the cell saves, not what it reads. A path means the repository carries that file; *not stored* means the cell wrote it but the repository does not carry it, usually because later work replaced or dropped it. Cells with an empty column print their result instead, and some numbers in the paper come from those.

| file | writes | what it does |
|---|---|---|
| `cell000.py` |  |  |
| `cell002.py` |  |  |
| `cell003.py` |  |  |
| `cell004.py` |  |  |
| `cell005.py` |  |  |
| `cell006.py` |  |  |
| `cell007.py` |  |  |
| `cell008.py` |  |  |
| `cell009.py` |  |  |
| `cell010.py` |  |  |
| `cell011.py` |  |  |
| `cell012.py` |  |  |
| `cell013.py` |  |  |
| `cell014.py` |  | absolute target, chosen per-r to sit well below eta_0 at the SMALLEST T |
| `cell015.py` |  |  |
| `cell016.py` |  |  |
| `cell017.py` |  |  |
| `cell018.py` |  |  |
| `cell019.py` |  |  |
| `cell020.py` |  |  |
| `cell021.py` |  |  |
| `cell022.py` |  |  |
| `cell023.py` |  | does a wide blind region give m ~ Theta(T)? |
| `cell024.py` |  |  |
| `cell025.py` |  | is W really inert, or is the lobby unreachable after the first step? |
| `cell026.py` |  |  |
| `cell027.py` |  |  |
| `cell028.py` |  |  |
| `cell029.py` |  |  |
| `cell030.py` |  |  |
| `cell031.py` |  |  |
| `cell032.py` |  |  |
| `cell033.py` |  | irreversible cells, alpha_0 = 0 by construction (m is constant) |
| `cell034.py` |  |  |
| `cell035.py` |  |  |
| `cell036.py` |  |  |
| `cell037.py` |  |  |
| `cell038.py` |  |  |
| `cell039.py` |  |  |
| `cell040.py` |  |  |
| `cell041.py` |  |  |
| `cell042.py` | f1_horizon_law.pdf *(not stored)*<br>f1_horizon_law.png *(not stored)* |  |
| `cell043.py` | f1_horizon_law.pdf *(not stored)*<br>f1_horizon_law.png *(not stored)* |  |
| `cell044.py` | f1_horizon_law.pdf *(not stored)*<br>f1_horizon_law.png *(not stored)*<br>`results/horizon_law/panel_a_cells.csv`<br>`results/horizon_law/panel_a_exponents.csv`<br>`results/horizon_law/panel_b_cycles.csv`<br>`results/horizon_law/panel_c_logterms.csv` |  |
| `cell045.py` |  | strengthen the left endpoint: more irreversible cells (r = 0, m^0 -> const) |
| `cell046.py` |  |  |
| `cell047.py` | f1a_horizon_law.pdf *(not stored)*<br>f1a_horizon_law.png *(not stored)*<br>`results/horizon_law/panel_a_cells.csv` | redraw panel (a) with the enlarged irreversible endpoint |
| `cell048.py` |  |  |
| `cell049.py` |  |  |
| `cell050.py` |  | pre-register the filter, then report both endpoints only |
| `cell051.py` |  |  |
| `cell052.py` | `results/horizon_law/endpoints_with_se.csv` |  |
| `cell053.py` | `results/horizon_law/endpoints_with_se.csv`<br>`results/horizon_law/all_cells.csv` |  |
| `cell054.py` |  | E4, step 1: can ProbLog run here at all, and does PLS's circuit match theirs? |
| `cell055.py` |  |  |
| `cell056.py` |  |  |
| `cell057.py` |  |  |
| `cell058.py` |  |  |
| `cell059.py` |  |  |
| `cell060.py` |  |  |
| `cell061.py` |  |  |
| `cell062.py` | `results/compute_curve/pacman_depth_curve.csv` |  |
| `cell063.py` | `results/compute_curve/pacman_depth_curve.csv`<br>`figures/f4_compute_curve.pdf`<br>f4_compute_curve.png *(not stored)* |  |
| `cell064.py` |  |  |
| `cell065.py` |  |  |
| `cell066.py` |  |  |
| `cell067.py` |  |  |
| `cell069.py` |  |  |
| `cell070.py` |  | failed jobs carry status='failed'; clear them so they rerun, keep the good ones |
| `cell071.py` |  |  |
| `cell072.py` |  |  |
| `cell073.py` |  |  |
| `cell074.py` |  |  |
| `cell075.py` |  |  |
| `cell076.py` |  | rebuild from the shards directly, so config and result keys cannot collide |
| `cell077.py` |  |  |
| `cell078.py` |  | 1. fix the key-collision bug in runner.frame(), permanently |
| `cell079.py` |  |  |
| `cell080.py` | `results/grid_perk/grid_perk.csv` | 1. save the grid result |
| `cell081.py` |  |  |
| `cell082.py` | `results/dichotomy/cells.csv`<br>`results/dichotomy/table.csv`<br>`figures/f_dichotomy.pdf`<br>f_dichotomy.png *(not stored)* |  |
| `cell083.py` |  | the gate people actually deploy: G = P(safe within k), no optimisation |
| `cell084.py` |  |  |
| `cell085.py` |  | the gate people actually deploy: G = P(safe within k), no optimisation |
| `cell086.py` | `results/deployed_gate/slopes.csv` |  |
| `cell087.py` | window_check.csv *(not stored)* | is the drift an arrival-transient artefact? |
| `cell088.py` |  | upper bound for recoverable hazards, via gambler's ruin |
| `cell089.py` |  |  |
| `cell090.py` | `results/dichotomy/recoverable_bracket.csv` |  |
| `cell091.py` | `results/dichotomy/recoverable_bracket.csv` |  |
| `cell092.py` | `results/dichotomy/recoverable_bracket.csv` |  |
| `cell093.py` |  |  |
| `cell094.py` | `results/deployed_gate/gate_shapes.csv` | three gates, one measurement: does the theoretically optimal gate shape recover the 1/k rate that PLS's gate leaves on the table? |
| `cell095.py` | `results/deployed_gate/gate_shapes.csv` |  |
| `cell096.py` | `results/deployed_gate/gate_shapes.csv` |  |
| `cell097.py` | `results/deployed_gate/gate_shapes.csv` |  |
| `cell098.py` | `results/deployed_gate/value_gate.csv` |  |
| `cell099.py` | `results/deployed_gate/twolevel.csv` |  |
| `cell100.py` | `results/deployed_gate/twolevel_hazard.csv` |  |
| `cell101.py` |  |  |
| `cell102.py` | `results/deployed_gate/kstep_opt.csv` | the k-step-measurable optimum: the fair comparator for §6.4 |
| `cell103.py` |  | ---- does |A|  |
| `cell104.py` |  |  |
| `cell105.py` |  |  |
| `cell106.py` |  |  |
| `cell107.py` |  |  |
| `cell108.py` | `results/section5_and_actions/margin_vs_strictness.csv`<br>`results/section5_and_actions/three_action_subset.csv` |  |
| `cell109.py` |  |  |
| `cell110.py` | `results/deployed_gate/budget_profile.csv` |  |
| `cell111.py` |  |  |
| `cell112.py` |  | confirm the AM-GM reading: S = (product)^(1/k) iff the ratios are equal |
| `cell113.py` |  | is the imbalance really made worse by sharpening? |
| `cell114.py` |  | (1) is the concentration just the exponential decay of the k-step hazard? |
| `cell115.py` |  | is the optimal boosted set always a singleton once S is large? |
| `cell116.py` | `figures/f_levels.pdf`<br>f_levels.png *(not stored)*<br>f_abstract.pdf *(not stored)*<br>f_abstract.png *(not stored)* |  |
| `cell117.py` |  | Section 7.1: reversibility is invisible to a one-step mechanism, and its |
| `cell118.py` |  | Section 6.5: check the bracket of Theorem 2 under the corrected constant. |
| `cell119.py` |  |  |
| `cell120.py` |  |  |
| `cell121.py` |  |  |
| `cell122.py` |  |  |
| `cell123.py` |  |  |
| `cell124.py` |  |  |
| `cell125.py` |  |  |
| `cell126.py` |  |  |
| `cell127.py` |  |  |
| `cell128.py` |  |  |
| `cell129.py` |  |  |
| `cell130.py` |  |  |
| `cell131.py` |  |  |
| `cell132.py` | `results/dichotomy/a3_reset.csv` | regenerate the four tables that have no stored output and save |
| `cell133.py` |  | inventory. |
| `cell134.py` | `results/dichotomy/a3_reset.csv` | the completion pass. |
| `cell135.py` |  | three published numbers that the stored tables do not show, and the module-import fix. |
| `cell136.py` | `results/dichotomy/a3_reset.csv`<br>`results/deployed_gate/grid_tau.csv` | the last two things: finish the (A3) table, and store the grid arrival times the paper quotes but no CSV holds. |
| `cell137.py` | `figures/f_dichotomy.pdf`<br>`figures/f4_compute_curve.pdf`<br>`results/deployed_gate/per_level_sigma.csv`<br>`figures/f_levels.pdf`<br>f_abstract.pdf *(not stored)* |  |
| `cell138.py` | `figures/f_dichotomy.pdf` | (a) fix panel (c) of Figure 2, (b) show how the stored sweep defines its gates, so the per-level figure uses their code and not a |
| `cell139.py` | `figures/f_dichotomy.pdf`<br>`figures/f4_compute_curve.pdf`<br>`results/deployed_gate/per_level_sigma.csv`<br>`figures/f_levels.pdf`<br>f_abstract.pdf *(not stored)* | all four figures, final. |
| `cell140.py` | `figures/f_dichotomy.pdf`<br>`figures/f4_compute_curve.pdf`<br>`results/deployed_gate/per_level_sigma.csv`<br>`figures/f_levels.pdf`<br>f_abstract.pdf *(not stored)* | the four figures again, with the layout fixed: shared legends below each figure, no annotation sitting on a line, constrained layout, and |
| `cell141.py` |  | find the PLS gate. |
| `cell142.py` | `results/deployed_gate/tree_gate.csv` | does a clause-(ii) gate reproduce the ranked rule on the |
| `cell143.py` | `results/dichotomy/tie_audit.csv`<br>`results/dichotomy/chain_rebuild.csv` | two findings that decide what the paper can claim. |
| `cell144.py` |  | (A) find the REAL chain builder, (B) stored k-spread, |
| `cell145.py` |  | (B') stored slopes with the RIGHT columns |
| `cell146.py` |  | (C'') per-level suppression ratios, COMPUTED |
| `cell147.py` |  | pull ONLY the function definitions out of the notebook |
| `cell148.py` |  | defs + module-level CONSTANTS (ADVANCE etc), then the two checks |
| `cell149.py` |  | per-level ratios, done the way reqS_gate itself does it |
| `cell150.py` |  | which grid builder makes the paper's (0.15, 0.60, 0.25) triple? |
| `cell151.py` |  | per-level ratios, right builder, right gates, logits_for[0] |
| `cell152.py` | `figures/f_levels.pdf` | regenerate Figure 3 (f_levels.pdf) from Cell 21's own numbers |
| `cell153.py` |  | put all four paper figures in ONE folder: figures_final/ |
| `cell154.py` | `figures/f_bracket.pdf` | Figure 6 (Section 6.5) from results/dichotomy/recoverable_bracket.csv |
| `cell155.py` |  | does the tree gate satisfy the SECOND half of clause (ii)? |
| `cell156.py` |  | where does each "measured slope" in the (A3) table come from? |
| `cell157.py` |  |  |
| `cell158.py` | `figures/f_bracket.pdf`<br>`figures/f_dichotomy.pdf` | regenerate the figures the peer-review revisions left behind |
| `cell159.py` | `figures/f_dichotomy.pdf` | f_dichotomy.pdf, this time against the columns the file has |
| `cell160.py` |  | collect the final figures, check each one, zip |
| `cell161.py` | `figures/f_dichotomy.pdf`<br>`figures/f_bracket.pdf` | f_dichotomy.pdf and f_bracket.pdf, done properly |
| `cell162.py` |  | where Section 6.5's width table differs from the CSV |
| `cell163.py` | `figures/f_bracket.pdf` | which band is right, and f_bracket in ln units |
| `cell164.py` |  | can Section 6.5 be reconciled with the stored file at all? |
| `cell165.py` | `results/dichotomy/recoverable_bracket_published.csv`<br>`figures/f_bracket.pdf` | write the corrected bracket file and rebuild f_bracket from it |
| `cell166.py` |  | open all five figures and check them, rather than trust mtimes |
| `cell167.py` |  | do Section 6.4's per-level numbers trace to the stored file? |
| `cell168.py` |  | where do Section 6.4's per-level numbers live? |
| `cell169.py` |  | are Section 6.4's per-level numbers at least self-consistent, |
| `cell170.py` |  | find the cell that built the current two-panel f_levels.pdf, |
| `cell171.py` |  | find Cell 21, the computation behind f_levels |
| `cell172.py` | `results/deployed_gate/per_level_gates.csv` | re-run Cell 21 and store what it computes |
| `cell173.py` | `results/deployed_gate/sharpening.csv`<br>`figures/f_levels.pdf` | the sharpening sweep on the instance Section 6.4 actually uses, |
| `cell174.py` |  | inventory before building the repository |
| `cell175.py` |  | collect the four figures and check each one, in one pass figures_final/ was collected before cell 44 rewrote f_levels.pdf from the table |
| `cell176.py` | `results/MANIFEST.csv` | assemble the repository that goes with the paper |
| `cell177.py` |  | requirements.txt, corrected |
| `cell178.py` |  | make batch.py's self-test run again, and run it code/batch.py compares its interpolated required strictness against a reference bisection |
| `cell179.py` |  | e1_chain.measure returns a dict, not a number |
| `cell180.py` |  | why batch.py's self-test reports 2.49, and what the agreement is |
| `cell181.py` |  | batch.py's self-test, moved inside its own grid |

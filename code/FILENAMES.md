# Filenames

Files written under working names during the revision rounds were renamed after what they do. Each is renamed after what its own docstring says it does; the old name is kept here so anything that refers to it can still be followed.

| was | is | what it checks |
|---|---|---|
| `count.py` | `count_singleton_boosts.py` | in how many gated decisions the optimum boosts a single action |
| `section6_2_chain_instances.py` | `section6_2_chain_instances.py` | which chain instances Section 6.2 ran, and whether the stored slopes give 1.129 |
| `empf1.py` | `chain_length_and_blind_prefix.py` | which chain length produces the published irreversible slopes, and what the blind-prefix condition asks there |
| `f1.py` | `corollary2_without_a1.py` | whether Corollary 2 fails when (A1) fails but (A3) holds |
| `f1b.py` | `ascent_floor_and_a1.py` | the ascent floor and the descent floor on that family, and whether (A1) holds at each gated state |
| `f2f3.py` | `proposition2_ties.py` | Proposition 2 with a tie at the bottom of the ranking |
| `floors.py` | `base_policy_ascent_floor.py` | the base policy's ascent floor across the families |
| `gaps.py` | `hazard_gap_by_level.py` | median k-step hazard gap between actions, by level |
| `kstep.py` | `kstep_gate_vs_optimum.py` | the k-step bang-bang gate against the full-horizon optimum |
| `levels.py` | `grid_vs_chain_distance_process.py` | whether the grid and the chain induce the same distance process |
| `r5gaps.py` | `hazard_gap_single_builder.py` | the hazard-gap table rebuilt from one builder at one size |
| `r6v.py` | `singleton_count_convergence.py` | convergence of the singleton counts in sweeps, and how many gated states have no ascending action |
| `r7a.py` | `signature_disjointness_under_ties.py` | signature disjointness under the code's own tie convention |
| `r8c.py` | `level_uniformity_and_ranking.py` | breaking level-uniformity alone, and whether the optimum ranks as the hazard does |
| `r8v.py` | `arrival_time_and_window.py` | arrival times and the rescaled horizon window |
| `t5f1.py` | `clause_ii_gate_attainment.py` | whether a gate reading only its own k-step tree attains the rate |
| `t5f1c.py` | `clause_ii_tree_disjointness.py` | whether any function of a k-step tree can reproduce the bang-bang ranking |
| `t5f1e.py` | `clause_ii_lookup_gate.py` | the clause-(ii) gate given directly by its signature lookup table |
| `verify_published_numbers.py` | `verify_published_numbers.py` | the published numbers that need the stored result tables |
| `k3_threshold_check.py` | `propA3_k3_threshold.py` | the k = 3 irreversible slope on both sides of eta = 3.1e-4 |
| `k3_threshold_check_81.py` | `propA3_k3_threshold_81_states.py` | the same on the 81-state grid |

Results and scripts renamed at the same time:

| was | is |
|---|---|
| `notebook/final_next_one.ipynb` | `notebook/lookahead_safety_experiments.ipynb` |
| `scripts/cell86_recoverable_k3_trend.py` | `scripts/revision/recoverable_k3_trend.py` |
| `scripts/cell87_transient_prediction.py` | `scripts/revision/transient_prediction.py` |
| `scripts/cell88_propA3_delta_t0.py` | `scripts/revision/propA3_hypotheses.py` |
| `scripts/cell89_level1_multiplier.py` | `scripts/revision/level1_multiplier.py` |
| `results/checks/cell86_…` to `cell89_…` | `results/revision/` under the script names above |
| revision notebook cell 65a | `scripts/revision/inspect_module_sources.py` |
| revision notebook cell 69 | `scripts/revision/inventory_stored_tables.py` |
| revision notebook cell 72 | `scripts/revision/propA3_random_mdp_check.py` |
| revision notebook cell 75 | `scripts/revision/provenance_open_items.py` |
| revision notebook cell 76 | `scripts/revision/builder_reset_bracket_checks.py` |
| revision notebook cell 77 | `scripts/revision/section3_proposition2_checks.py` |
| revision notebook cell 78 | `scripts/revision/value_gate_source_search.py` |
| revision notebook cell 79 | `scripts/revision/value_gate_frozen_q.py` |
| revision notebook cell 80 | `scripts/revision/section7_1_ratio_slopes.py` |
| revision notebook cell 81 | `scripts/revision/chain_bracket_theorem3.py` |
| revision notebook cell 82 | `scripts/revision/appendix_b_lp_checks.py` |
| revision notebook cell 83 | `scripts/revision/math_checks.py` |
| revision notebook cell 85 | `scripts/revision/math_checks_high_precision.py` |
| `results/checks/new_math_checks.csv` | `results/checks/math_checks.csv` |
| `results/k3_discharge.csv`, `results/k3_discharge_81.csv` | `results/propA3_k3_threshold.csv`, `results/propA3_k3_threshold_81_states.csv` |
| `results/dichotomy/recoverable_bracket_fixed.csv` | `results/dichotomy/recoverable_bracket_published.csv` |

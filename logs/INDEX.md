# Run logs

Each module in `code/` with a `__main__`, run from `code/`, output captured verbatim. Failures and timeouts are recorded as they happened.

| script | status | seconds | first line |
|---|---|---|---|
| `audit_against_csvs.py` | ok | 1.3 | base: . |
| `tau.py` | ok | 0.2 | chain H=90, irreversible: expected arrival time at the gat |
| `sparse.py` | ok | 20.7 | sparse vs dense, worst relative difference: 0.00e+00 |
| `section6_5_bracket_check.py` | ok | 0.5 | 48 measurements, 4 instances |
| `section7_1_ratio.py` | ok | 9.0 | H=14  rho=0.3  r_recoverable=0.25  (S pinned per depth so  |
| `batch.py` | ok | 341.6 | agreement with e1_chain bisection at eta=0.001, T in (1000 |
| `section6_4_normalised_gate.py` | ok | 91.9 | lobby chain  W=6 H=10 r=0.3  eta=0.001 |
| `section4_trap.py` | ok | 69.3 | A family built so the optimal mechanism wants to trap. |
| `gatelib.py` | ok | 28.1 | gather against the dense recursion, random MDP: |
| `section6_4_three_action.py` | timed out at 900s | 900.1 | The Section 6.1 grid with three actions (hold, advance, le |
| `section6_4_grid_gate.py` | timed out at 900s | 900.1 | grid family, the reference grid in this file (implemented in this fi |

`logs/revision/` holds the output of the checks run during review, one file per check; the README's last section lists which table each one belongs to.

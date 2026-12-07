#!/bin/sh
# Re-run the checks that do not need a long sweep, from the repository root.
set -e
export PYTHONPATH="$PWD/code:$PYTHONPATH"
echo "--- the published numbers against the stored tables ---"
python3 code/audit_against_csvs.py --base "$PWD"
echo
echo "--- the two paths to required strictness agree ---"
python3 code/batch.py
echo
echo "--- the sparse and dense recursions agree ---"
python3 code/sparse.py
echo
echo "--- the bracket of Theorem 2 ---"
python3 code/section6_5_bracket_check.py
echo
echo "Everything above is also in logs/, as it ran when the repository was made."

# Nonogram solver (@berkahmuse)

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/berkahmuse/nonogram-solver-berkahmuse/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/berkahmuse/nonogram-solver-berkahmuse/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for the make.fun [nonogram solver](https://make.fun/c/nonogram-solver-01-run-20261202)
competition. `main.ts` (Node 22, no dependencies) reads each
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`.

How it works: exact line reasoning via dynamic programming over a
clue-automaton, propagated across rows and columns with a dirty-line
queue; depth-first search with propagation at every node for what
logic leaves open; and a marginal-probability decimation fallback.
Budgets are node counts, never the clock, so two runs of the same
input produce byte-identical output.

Practice set: 5 of 10 instances solved exactly, about 7 seconds for
all ten locally, well inside the 60 second wall.

MIT licensed, see `LICENSE`.

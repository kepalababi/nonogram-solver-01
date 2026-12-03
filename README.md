[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/kepalababi/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/kepalababi/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram (picture logic) solver for [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202): one program, `main.ts`, that reads a set of 10 puzzles and writes a solved grid for each. It runs as `node /bot/main.ts` with Node 22, using only Node built-ins.

## How it works

- **Exact line solving.** Each row and column is solved by a forward/backward placement-feasibility DP: a cell is forced only when every placement of the clue consistent with the known cells agrees on it.
- **Propagation to a fixed point.** Solved lines dirty their crossing lines, which are re-solved until nothing changes. Propagation is incremental: a trial that sets one cell only re-solves that cell's row and column, so a trial costs a handful of line solves instead of a full pass.
- **Full probing.** At every search node, every unknown cell is tried both ways (filled and empty); a value that contradicts is ruled out, and cells both trials agree on are kept. This collapses medium puzzles almost entirely — line solving alone leaves thousands of unknowns on them.
- **Depth-first search.** When probing stalls, the search branches on one cell of the most-constrained line (filled first, then empty) and backtracks.
- **Work budget, never the clock.** The whole set shares a budget of 700,000 line solves, split equally across the puzzles still to run, with leftovers rolling forward. Budgeting by work (not wall time) keeps the entry deterministic: two runs on the same set produce byte-identical output.

A puzzle the search cannot finish still gets a complete, correctly formatted grid (unknowns written empty), so the entry always passes the format check.

## Practice result

`grade-local --driver process` on the practice set: **6/10 solved, score 600,000 / 1,000,000** in ~22 s (house baseline line-guess: 200,000). Solved: i001–i006. The four 60–70 puzzles (i007–i010) are probe-resistant — single-cell probing sets almost nothing on them — and remain unsolved.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Each `out/<id>/solution.txt` holds one line per row, `#` for a filled cell and `.` for an empty one.

# Nonogram Solver

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/feriyansyahlubis/nonogram-solver-20261202/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/feriyansyahlubis/nonogram-solver-20261202/reward.svg)

A fast, deterministic nonogram solver written from scratch for the
[make.fun](https://make.fun) bounty
**nonogram-solver-01-run-20261202** ("Build the best nonogram solver").
Node 22 runs `node main.ts`; it answers all 10 instances of a set in one
run, writing `/output/<id>/solution.txt` for each.

## How it works

- **Exact line solving.** Each row/column is solved with a forward/backward
  dynamic program over block placements (placement counts, capped), which
  deduces every cell forced by that line alone. The forced-cell test runs
  in O(n·k) via the forward/backward counts plus a difference array over
  each block's valid start positions. Lines are propagated incrementally
  to a fixed point, only re-solving lines that touch a changed cell, with
  shared scratch buffers (no per-call allocation).
- **Soft divide-and-concur (RRR).** The core solver for the big puzzles:
  two continuous copies of the grid are projected onto the row-valid and
  column-valid sets, where each line's projection is the *marginal*
  probability of each cell being filled under a Gibbs distribution over
  that line's valid patterns, weighted by closeness to the current
  estimate (temperature τ). The relaxed-reflect-reflect update moves the
  estimate toward the projections' difference. Hard (nearest-pattern)
  projections stall in limit cycles on the 60–70 puzzles; the soft
  marginal projections converge in a few hundred iterations. Restarts
  cycle through (β, τ) configs — (0.5, 0.15), (0.3, 0.15), (0.5, 0.2),
  (0.7, 0.15), (0.2, 0.15) — since no single pair fits every puzzle; a
  restart is abandoned early when its error stops improving. The warm
  start comes from exact per-line fill marginals.
- **Confident-cell search.** Interleaved with the RRR restarts, a
  depth-first search branches on the single unknown cell whose fill
  probability (from the tighter of its row/column line marginals) is
  closest to 0 or 1, trying the likely value first — most fixes are
  right, so the tree stays shallow. A quick capped run (300 nodes) runs
  between restarts; a larger run (60,000 nodes) is the last resort.
- **Deterministic work budget.** Iteration caps and node caps are
  work-based, never the clock, so two executions write byte-identical
  outputs. Seeded RNG only (xorshift32). No clock reads, no network, no
  files outside `/input`, `/output`, `/bot`.

## Practice-set results

Scored with the kit's own scorer on the practice set
(`score: 1000000, passed: 1, answered: 10`):

| instance | size | result |
|----------|------|--------|
| i001 | 22×17 | 1,000 |
| i002 | 23×20 | 1,000 |
| i003 | 30×24 | 1,000 |
| i004 | 26×21 | 1,000 |
| i005 | 44×43 | 1,000 |
| i006 | 49×40 | 1,000 |
| i007 | 61×66 | 1,000 |
| i008 | 60×67 | 1,000 |
| i009 | 65×69 | 1,000 |
| i010 | 65×68 | 1,000 |

**Practice score: 1,000,000 / 1,000,000.** Total wall time ≈ 22 s
locally for the whole set; two runs produce byte-identical outputs.

Out-of-sample robustness was measured on four extra sets drawn from the
kit's own generator with different draw indices (k = 1–4, 40 fresh
puzzles): **10/10 on every set** (walls 27 s, 16 s, 28 s, 7 s). The
previous revision scored 600,000 (i007–i010 unsolved).

## Layout

- `main.ts` — the whole solver (single file, erasable TypeScript only)
- `LICENSE` — MIT

## License

MIT. See `LICENSE`.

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
  deduces every cell forced by that line alone. Lines are propagated
  incrementally to a fixed point, only re-solving lines that touch a
  changed cell, with shared scratch buffers (no per-call allocation).
- **Probing.** At the root, every unknown cell is trial-assigned both ways
  with propagation; a value whose trial contradicts is impossible, so the
  other value is forced. The probe is iterated to a fixpoint — on hard
  random puzzles a single pass barely dents the grid, but repeated passes
  compound into a cascade that collapses it.
- **Search.** Depth-first search branches on the placements of the most
  constrained line (fewest consistent placements), falling back to the
  single most balanced cell, chosen from exact per-cell fill
  probabilities computed with float forward/backward placement counts
  (`P(filled) = 1 − placements-with-cell-empty / total`), taking the
  estimate from the tighter of the cell's row/column. Placement counts
  are cached per line under a content hash, so branch selection only
  recomputes lines whose cells changed.
- **Deterministic work budget.** A per-puzzle node cap (work-based, never
  the clock) guarantees the run always terminates well inside the 60 s
  wall; two executions write byte-identical outputs. No clock reads, no
  randomness, no network, no files outside `/input`, `/output`, `/bot`.

## Practice-set results

Scored with the kit's own scorer on the practice set:

| instance | size | result | notes |
|----------|------|--------|-------|
| i001 | 22×17 | 1,000 | solved |
| i002 | 23×20 | 1,000 | solved |
| i003 | 30×24 | 1,000 | solved |
| i004 | 26×21 | 1,000 | solved |
| i005 | 44×43 | 1,000 | solved (probe cascade, 7 nodes) |
| i006 | 49×40 | 1,000 | solved (probe cascade, 6 nodes) |
| i007 | 61×66 | 0 | node budget reached, partial grid |
| i008 | 60×67 | 0 | node budget reached, partial grid |
| i009 | 65×69 | 0 | node budget reached, partial grid |
| i010 | 65×68 | 0 | node budget reached, partial grid |

**Practice score: 600,000 / 1,000,000** (house baseline line-guess 1.0.0
scores 200,000 on the same set). Total wall time ≈ 23 s locally for the
whole set; two runs produce byte-identical outputs.

The four 60–70 puzzles are the hard core of the set: even pair probing
finds no forced cell on them, and their search trees run far past any
budget that fits the wall. The solver answers them with its best partial
grid instead of timing the run out.

## Layout

- `main.ts` — the whole solver (single file, erasable TypeScript only)
- `LICENSE` — MIT

## License

MIT. See `LICENSE`.

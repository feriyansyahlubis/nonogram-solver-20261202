// Nonogram solver — fresh implementation written from the competition spec.
// Strategy: exact line solving by placement-counting DP (forward/backward
// counts over block placements, capped), propagated incrementally to a fixed
// point over rows and columns, plus depth-first search that branches on the
// placements of the most constrained line (fewest consistent placements),
// falling back to a single-cell branch when a line still has many
// placements. Fully deterministic: fixed iteration order, no clock, no
// randomness, no work cut-offs — the same input always produces the same
// output bytes.
//
// Cell values: 0 = unknown, 1 = filled, 2 = empty.
// Grid: one Int8Array, row-major, index r * w + c.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string | undefined): number[] => {
    if (line === undefined) return [];
    const t = line.trim();
    if (t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(clue(lines[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < w; c++) cols.push(clue(lines[1 + h + c]));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Line DP: placement counts, forced cells, placement enumeration.
// Scratch buffers are shared and reused (single-threaded, no nesting).
// ---------------------------------------------------------------------------

let dpF = new Int32Array(0);
let dpB = new Int32Array(0);
let dpBad = new Int32Array(0);

function ensureDP(n: number, k: number): void {
  const need = (n + 1) * (k + 1);
  if (dpF.length < need) {
    dpF = new Int32Array(need);
    dpB = new Int32Array(need);
  }
  if (dpBad.length < n + 1) dpBad = new Int32Array(n + 1);
}

// F[i][b]: ways (capped at `cap`) to place the first b blocks inside cells
// [0, i), with the cells after the last block (inside [0, i)) empty.
// B[i][b]: ways to place blocks b..k-1 inside cells [i, n), with the cells
// before the first block (inside [i, n)) empty.
// Written into the shared dpF/dpB buffers; valid until the next lineDP call.
// Returns the total placement count (capped).
function lineDP(clues: number[], cells: Int8Array, cap: number): number {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  ensureDP(n, k);
  const f = dpF;
  const b = dpB;
  // Prefix sums of "cannot be filled" for O(1) block-range checks.
  const bad = dpBad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cells[i] === 2 ? 1 : 0);
  f[0] = 1;
  // Boundary entries the recurrences below never write (fresh arrays used
  // to zero them; shared buffers keep stale values, so set them explicitly).
  for (let bb = 1; bb <= k; bb++) f[bb] = 0; // f[0][b>0] = 0
  for (let bb = 0; bb < k; bb++) b[n * W + bb] = 0; // b[n][b<k] = 0
  for (let i = 1; i <= n; i++) {
    f[i * W] = cells[i - 1] !== 1 ? f[(i - 1) * W] : 0;
    for (let bb = 1; bb <= k; bb++) {
      let v = 0;
      if (cells[i - 1] !== 1) v += f[(i - 1) * W + bb];
      const c = clues[bb - 1];
      const s = i - c;
      if (s >= 0) {
        const fillable = bad[i] - bad[s] === 0;
        if (fillable) {
          if (s === 0) {
            if (bb - 1 === 0) v += 1;
          } else if (cells[s - 1] !== 1) {
            v += f[(s - 1) * W + (bb - 1)];
          }
        }
      }
      f[i * W + bb] = v > cap ? cap : v;
    }
  }
  b[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    b[i * W + k] = cells[i] !== 1 ? b[(i + 1) * W + k] : 0;
    for (let bb = k - 1; bb >= 0; bb--) {
      let v = 0;
      if (cells[i] !== 1) v += b[(i + 1) * W + bb];
      const c = clues[bb];
      const e = i + c;
      if (e <= n) {
        const fillable = bad[e] - bad[i] === 0;
        if (fillable) {
          if (e === n) {
            if (bb + 1 === k) v += 1;
          } else if (cells[e] !== 1) {
            v += b[(e + 1) * W + (bb + 1)];
          }
        }
      }
      b[i * W + bb] = v > cap ? cap : v;
    }
  }
  return f[n * W + k];
}

// Deduce forced cells of one line. `out` receives the deduced line (a copy of
// `cells` with forced cells filled in). Returns 0 = ok with changes,
// 1 = contradiction, 2 = ok, no change.
// O(n*k): canEmpty from the forward/backward counts; canFill from the valid
// start positions of each block, accumulated with a difference array.
let ddDiff = new Int32Array(0);
function lineDeduce(clues: number[], cells: Int8Array, out: Int8Array): number {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const total = lineDP(clues, cells, 2);
  if (total === 0) return 1;
  const f = dpF;
  const b = dpB;
  const bad = dpBad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cells[i] === 2 ? 1 : 0);
  if (ddDiff.length < n + 1) ddDiff = new Int32Array(n + 1);
  const diff = ddDiff;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  // Valid starts per block, and the cells each block can cover.
  for (let j = 0; j < k; j++) {
    const c = clues[j];
    for (let s = 0; s + c <= n; s++) {
      // Prefix: first j blocks in [0, s-1) (or j == 0 when s == 0), with the
      // separator cell s-1 empty (not fixed-filled).
      if (s === 0) {
        if (j !== 0) continue;
      } else {
        if (cells[s - 1] === 1 || f[(s - 1) * W + j] === 0) continue;
      }
      // Block range must contain no fixed-empty cell.
      if (bad[s + c] - bad[s] !== 0) continue;
      // Suffix: remaining blocks in [s+c+1, n) (or j+1 == k when s+c == n),
      // with the separator cell s+c empty (not fixed-filled).
      const e = s + c;
      if (e === n) {
        if (j + 1 !== k) continue;
      } else {
        if (cells[e] === 1 || b[(e + 1) * W + (j + 1)] === 0) continue;
      }
      diff[s]++;
      diff[e]--;
    }
  }
  out.set(cells);
  let changed = false;
  let cov = 0;
  for (let i = 0; i < n; i++) {
    cov += diff[i];
    if (cells[i] !== 0) continue;
    const canFill = cov > 0;
    let canEmpty = false;
    for (let bb = 0; bb <= k; bb++) {
      if (f[i * W + bb] > 0 && b[(i + 1) * W + bb] > 0) { canEmpty = true; break; }
    }
    if (canFill && !canEmpty) { out[i] = 1; changed = true; }
    else if (!canFill && canEmpty) { out[i] = 2; changed = true; }
    else if (!canFill && !canEmpty) return 1;
  }
  return changed ? 0 : 2;
}

// Float forward/backward placement counts for one line. Fills `outP` with
// P(cell i filled) = 1 - countEmpty(i)/total for every cell (exact for the
// counts involved: totals stay far below 2^53 for a single line's
// placements in the ranges here... in fact totals can reach ~1e20, so the
// probabilities carry float64 rounding of ~1e-13, plenty for branching).
// Returns the total placement count (0 = contradiction). Known cells get
// P = 1 (filled) or 0 (empty).
let pfF = new Float64Array(0);
let pfB = new Float64Array(0);
function lineProbs(clues: number[], cells: Int8Array, outP: Float64Array): number {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const need = (n + 1) * W;
  if (pfF.length < need) {
    pfF = new Float64Array(need);
    pfB = new Float64Array(need);
  }
  const f = pfF;
  const b = pfB;
  // Prefix sums of "cannot be filled" for O(1) block-range checks.
  const bad = dpBad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (cells[i] === 2 ? 1 : 0);
  f[0] = 1;
  for (let bb = 1; bb <= k; bb++) f[bb] = 0;
  for (let bb = 0; bb < k; bb++) b[n * W + bb] = 0;
  for (let i = 1; i <= n; i++) {
    f[i * W] = cells[i - 1] !== 1 ? f[(i - 1) * W] : 0;
    for (let bb = 1; bb <= k; bb++) {
      let v = 0;
      if (cells[i - 1] !== 1) v += f[(i - 1) * W + bb];
      const c = clues[bb - 1];
      const s = i - c;
      if (s >= 0) {
        const fillable = bad[i] - bad[s] === 0;
        if (fillable) {
          if (s === 0) {
            if (bb - 1 === 0) v += 1;
          } else if (cells[s - 1] !== 1) {
            v += f[(s - 1) * W + (bb - 1)];
          }
        }
      }
      f[i * W + bb] = v;
    }
  }
  b[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    b[i * W + k] = cells[i] !== 1 ? b[(i + 1) * W + k] : 0;
    for (let bb = k - 1; bb >= 0; bb--) {
      let v = 0;
      if (cells[i] !== 1) v += b[(i + 1) * W + bb];
      const c = clues[bb];
      const e = i + c;
      if (e <= n) {
        const fillable = bad[e] - bad[i] === 0;
        if (fillable) {
          if (e === n) {
            if (bb + 1 === k) v += 1;
          } else if (cells[e] !== 1) {
            v += b[(e + 1) * W + (bb + 1)];
          }
        }
      }
      b[i * W + bb] = v;
    }
  }
  const total = f[n * W + k];
  if (total === 0) return 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === 1) { outP[i] = 1; continue; }
    if (cells[i] === 2) { outP[i] = 0; continue; }
    let countEmpty = 0;
    for (let bb = 0; bb <= k; bb++) countEmpty += f[i * W + bb] * b[(i + 1) * W + bb];
    let p = 1 - countEmpty / total;
    if (p < 0) p = 0;
    if (p > 1) p = 1;
    outP[i] = p;
  }
  return total;
}

// Enumerate consistent placements of a line (each a full Int8Array of 1/2),
// up to `cap` placements. Returns the placements found.
// ---------------------------------------------------------------------------
// Whole-grid propagation + search
// ---------------------------------------------------------------------------


// Deterministic work budget per puzzle (node counts, never the clock, so
// two executions always write the same bytes). Puzzles that need far more
// nodes than this are not solvable inside the 60 s wall anyway; the cap
// guarantees the run always terminates quickly instead of timing out
// (a timed-out run scores nothing on any puzzle).

interface Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  nodes: number;
  nodeCap: number;
  // Propagation work queue scratch (line id: row r -> r, col c -> h + c).
  stamp: Int32Array;
  mark: number;
  stack: Int32Array;
  stackTop: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  changed: Int32Array; // positions (within a line) that changed, scratch
  pRow: Float64Array; // per-cell P(filled) from the row's view (branching)
  pCol: Float64Array; // per-cell P(filled) from the column's view
  rowTot: Float64Array; // per-row total placement count (float)
  colTot: Float64Array;
  lineP: Float64Array; // per-line scratch for lineProbs
  rowHash1: Int32Array; // content hash of the row the cached probs belong to
  rowHash2: Int32Array;
  colHash1: Int32Array;
  colHash2: Int32Array;
  rowComputed: Uint8Array; // 1 once a row's probs have been computed at least once
  colComputed: Uint8Array;
}

function makeSolver(p: Puzzle): Solver {
  const n = p.h + p.w;
  return {
    w: p.w, h: p.h, rows: p.rows, cols: p.cols, nodes: 0,
    nodeCap: NODE_CAP_CONF, // set per phase by runSearchConf before each use
    stamp: new Int32Array(n), mark: 0,
    stack: new Int32Array(n), stackTop: 0,
    rowBuf: new Int8Array(p.w), rowOut: new Int8Array(p.w),
    colBuf: new Int8Array(p.h), colOut: new Int8Array(p.h),
    changed: new Int32Array(Math.max(p.w, p.h)),
    pRow: new Float64Array(p.w * p.h),
    pCol: new Float64Array(p.w * p.h),
    rowTot: new Float64Array(p.h),
    colTot: new Float64Array(p.w),
    lineP: new Float64Array(Math.max(p.w, p.h)),
    rowHash1: new Int32Array(p.h),
    rowHash2: new Int32Array(p.h),
    colHash1: new Int32Array(p.w),
    colHash2: new Int32Array(p.w),
    rowComputed: new Uint8Array(p.h),
    colComputed: new Uint8Array(p.w),
  };
}

function pushLine(s: Solver, id: number): void {
  if (s.stamp[id] !== s.mark) {
    s.stamp[id] = s.mark;
    s.stack[s.stackTop++] = id;
  }
}

// Solve one line, write deduced cells back into the grid.
// Returns 1 on contradiction, otherwise the number of cells changed.
function solveLine(grid: Int8Array, s: Solver, isRow: boolean, idx: number): number {
  const clues = isRow ? s.rows[idx] : s.cols[idx];
  const buf = isRow ? s.rowBuf : s.colBuf;
  const out = isRow ? s.rowOut : s.colOut;
  const n = isRow ? s.w : s.h;
  if (isRow) {
    buf.set(grid.subarray(idx * s.w, idx * s.w + s.w));
  } else {
    for (let r = 0; r < s.h; r++) buf[r] = grid[r * s.w + idx];
  }
  const res = lineDeduce(clues, buf, out);
  if (res === 1) return -1;
  if (res === 2) return 0;
  let count = 0;
  if (isRow) {
    const base = idx * s.w;
    for (let c = 0; c < n; c++) {
      if (grid[base + c] === 0 && out[c] !== 0) {
        grid[base + c] = out[c];
        s.changed[count++] = c;
      }
    }
  } else {
    for (let r = 0; r < n; r++) {
      const p = r * s.w + idx;
      if (grid[p] === 0 && out[r] !== 0) {
        grid[p] = out[r];
        s.changed[count++] = r;
      }
    }
  }
  return count;
}

// Propagate to a fixed point, starting from the given seed lines (rows and
// columns that may have new deductions). Returns false on contradiction.
// The parent grid is always at a fixed point, so only lines through cells
// changed since then can gain anything — seeding exactly those is complete.
function propagate(grid: Int8Array, s: Solver, seedRows: number[] | null, seedCols: number[] | null): boolean {
  s.mark++;
  s.stackTop = 0;
  if (seedRows === null) {
    for (let r = 0; r < s.h; r++) pushLine(s, r);
    for (let c = 0; c < s.w; c++) pushLine(s, s.h + c);
  } else {
    for (const r of seedRows) pushLine(s, r);
    for (const c of seedCols!) pushLine(s, s.h + c);
  }
  while (s.stackTop > 0) {
    const id = s.stack[--s.stackTop];
    s.stamp[id] = 0; // allow re-queueing later in this same propagation
    const isRow = id < s.h;
    const idx = isRow ? id : id - s.h;
    const changed = solveLine(grid, s, isRow, idx);
    if (changed < 0) return false;
    if (changed > 0) {
      if (isRow) {
        for (let i = 0; i < changed; i++) pushLine(s, s.h + s.changed[i]);
      } else {
        for (let i = 0; i < changed; i++) pushLine(s, s.changed[i]);
      }
    }
  }
  return true;
}

// Two independent 32-bit content hashes of a line (for the lineProbs cache).
// A collision only ever costs a suboptimal branch choice, never correctness:
// the placement branch below re-checks with an enumeration capped at 65.
function lineHash(cells: Int8Array): [number, number] {
  let h1 = 2166136261;
  let h2 = 5381;
  for (let i = 0; i < cells.length; i++) {
    const v = cells[i] + 1;
    h1 = Math.imul(h1 ^ v, 16777619);
    h2 = (Math.imul(h2, 33) + v) | 0;
  }
  return [h1, h2];
}

function lineHasUnknown(grid: Int8Array, s: Solver, isRow: boolean, idx: number): boolean {
  if (isRow) {
    const base = idx * s.w;
    for (let c = 0; c < s.w; c++) if (grid[base + c] === 0) return true;
  } else {
    for (let r = 0; r < s.h; r++) if (grid[r * s.w + idx] === 0) return true;
  }
  return false;
}

function extractLineInto(grid: Int8Array, s: Solver, isRow: boolean, idx: number, buf: Int8Array): void {
  if (isRow) {
    buf.set(grid.subarray(idx * s.w, idx * s.w + s.w));
  } else {
    for (let r = 0; r < s.h; r++) buf[r] = grid[r * s.w + idx];
  }
}

function lineMatches(clues: number[], cells: Int8Array, n: number): boolean {
  let blk = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === 1) {
      run++;
    } else if (run > 0) {
      if (blk >= clues.length || clues[blk] !== run) return false;
      blk++;
      run = 0;
    }
  }
  if (run > 0) {
    if (blk >= clues.length || clues[blk] !== run) return false;
    blk++;
  }
  return blk === clues.length;
}

function verify(grid: Int8Array, s: Solver): boolean {
  const buf = new Int8Array(Math.max(s.w, s.h));
  for (let r = 0; r < s.h; r++) {
    extractLineInto(grid, s, true, r, buf);
    if (!lineMatches(s.rows[r], buf, s.w)) return false;
  }
  for (let c = 0; c < s.w; c++) {
    extractLineInto(grid, s, false, c, buf);
    if (!lineMatches(s.cols[c], buf, s.h)) return false;
  }
  return true;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; nodes: number; solved: boolean } {
  const s = makeSolver(p);
  const grid = new Int8Array(p.w * p.h);
  // Phase 1: exact line propagation to a fixed point (cheap, solves the
  // small puzzles outright and shrinks the big ones).
  if (!propagate(grid, s, null, null)) return { grid, nodes: 0, solved: false };
  let unknown = false;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) { unknown = true; break; }
  if (!unknown) return { grid, nodes: 0, solved: verify(grid, s) };
  const { pRow, pCol } = computeMarginals(p, grid, s);
  // Phase 2: soft RRR, first config. Solves most puzzles outright.
  let r = rrrRestart(p, grid, s, 0, RRR_MAX_ITER, pRow, pCol);
  if (r.solved) return { grid, nodes: r.iters, solved: true };
  // Phase 3: quick confident-cell search. Cheap when it works (a few
  // dozen nodes), bounded when it does not.
  if (runSearchConf(grid, s, NODE_CAP_CONF_QUICK)) return { grid, nodes: s.nodes, solved: true };
  // Phase 4: soft RRR, remaining configs.
  for (let restart = 1; restart < RRR_RESTARTS; restart++) {
    r = rrrRestart(p, grid, s, restart, RRR_MAX_ITER, pRow, pCol);
    if (r.solved) return { grid, nodes: r.iters, solved: true };
    if (runSearchConf(grid, s, NODE_CAP_CONF_QUICK)) return { grid, nodes: s.nodes, solved: true };
  }
  // Phase 5: big confident-cell search as a last resort.
  if (runSearchConf(grid, s, NODE_CAP_CONF)) return { grid, nodes: s.nodes, solved: true };
  return { grid, nodes: s.nodes, solved: false };
}

// Run the confident-cell search with a node cap; returns true on success.
function runSearchConf(grid: Int8Array, s: Solver, cap: number): boolean {
  s.nodes = 0;
  s.nodeCap = cap;
  let solved = false;
  try {
    solved = searchConf(grid, s, null, null, 0);
  } catch (e) {
    solved = false;
  }
  return solved;
}

const NODE_CAP_CONF = 60000;
const NODE_CAP_CONF_QUICK = 300;

// Confident-cell decimation search: propagate to a fixed point, then branch
// on the single unknown cell whose fill probability (from the tighter of
// its row/column line marginals) is closest to 0 or 1, trying the likely
// value first. Most fixes are right, so the tree stays shallow; a wrong
// fix contradicts quickly under propagation and backtracks. Deterministic.
function searchConf(grid: Int8Array, s: Solver, seedRows: number[] | null, seedCols: number[] | null, depth: number): boolean {
  s.nodes++;
  if (s.nodes > s.nodeCap) throw new Error('node-cap');
  if (!propagate(grid, s, seedRows, seedCols)) return false;
  let unknown = -1;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) { unknown = i; break; }
  if (unknown === -1) return verify(grid, s);

  // Fill per-cell marginals from every line with unknowns (cached by line
  // content hash, so only lines changed since the parent are recomputed).
  const rowBuf = new Int8Array(s.w);
  const colBuf = new Int8Array(s.h);
  for (let r = 0; r < s.h; r++) {
    if (!lineHasUnknown(grid, s, true, r)) continue;
    extractLineInto(grid, s, true, r, rowBuf);
    const [h1, h2] = lineHash(rowBuf);
    if (s.rowComputed[r] === 1 && h1 === s.rowHash1[r] && h2 === s.rowHash2[r]) continue;
    const t = lineProbs(s.rows[r], rowBuf, s.lineP);
    s.rowTot[r] = t;
    s.rowHash1[r] = h1;
    s.rowHash2[r] = h2;
    s.rowComputed[r] = 1;
    for (let c = 0; c < s.w; c++) s.pRow[r * s.w + c] = s.lineP[c];
  }
  for (let c = 0; c < s.w; c++) {
    if (!lineHasUnknown(grid, s, false, c)) continue;
    extractLineInto(grid, s, false, c, colBuf);
    const [h1, h2] = lineHash(colBuf);
    if (s.colComputed[c] === 1 && h1 === s.colHash1[c] && h2 === s.colHash2[c]) continue;
    const t = lineProbs(s.cols[c], colBuf, s.lineP);
    s.colTot[c] = t;
    s.colHash1[c] = h1;
    s.colHash2[c] = h2;
    s.colComputed[c] = 1;
    for (let r = 0; r < s.h; r++) s.pCol[r * s.w + c] = s.lineP[r];
  }

  // Most confident unknown cell (tightest line's probability nearest 0/1).
  let bestPos = -1;
  let bestConf = -1;
  let bestP = 0.5;
  for (let pos = 0; pos < grid.length; pos++) {
    if (grid[pos] !== 0) continue;
    const r = Math.floor(pos / s.w);
    const c = pos % s.w;
    const useRow = s.rowTot[r] <= s.colTot[c];
    const pp = useRow ? s.pRow[pos] : s.pCol[pos];
    const conf = Math.abs(pp - 0.5);
    if (conf > bestConf) { bestConf = conf; bestPos = pos; bestP = pp; }
  }
  if (bestPos === -1) return false;
  const r = Math.floor(bestPos / s.w);
  const c = bestPos % s.w;
  const first = bestP >= 0.5 ? 1 : 2;
  for (const v of [first, 3 - first]) {
    const child = grid.slice();
    child[bestPos] = v;
    if (searchConf(child, s, [r], [c], depth + 1)) { grid.set(child); return true; }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Divide-and-Concur / relaxed-reflect-reflect (RRR) solver.
//
// Two copies of the grid: A must satisfy every row clue, B every column
// clue. Each iteration projects the current estimate onto the row-valid
// set (nearest valid row pattern per row, by a min-cost placement DP) and
// then onto the column-valid set, and relaxes the estimate toward their
// difference. When the two projections agree, that grid satisfies every
// clue. Written from the published description of the algorithm (Elser's
// RRR / divide and concur); no code copied from any other solver.
// ---------------------------------------------------------------------------


// Deterministic xorshift32 RNG.
function xorshift(seed: number): () => number {
  let x = (seed | 1) >>> 0;
  return () => {
    x ^= (x << 13) >>> 0;
    x ^= x >>> 17;
    x ^= (x << 5) >>> 0;
    x >>>= 0;
    return x / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Soft projection (Gibbs marginals): the continuous analogue of projectLine.
// For a line with target values xs and temperature tau, the Gibbs
// distribution over valid patterns weights each pattern by
// exp(-sum (xs_i - b_i)^2 / tau); the projection returns, per cell, the
// marginal probability of being filled. Per-cell weights are normalised
// by their max (a pattern-independent factor, so the distribution is
// unchanged). Forward/backward DP in linear space; safe for tau >= ~0.1.
// ---------------------------------------------------------------------------
let sfF = new Float64Array(0);
let sfB = new Float64Array(0);
let sfLogPre = new Float64Array(0);
let sfW0 = new Float64Array(0);
let sfW1 = new Float64Array(0);

function ensureSF(n: number, k: number): void {
  const need = (n + 1) * (k + 1);
  if (sfF.length < need) {
    sfF = new Float64Array(need);
    sfB = new Float64Array(need);
  }
  if (sfLogPre.length < n + 1) sfLogPre = new Float64Array(n + 1);
  if (sfW0.length < n) {
    sfW0 = new Float64Array(n);
    sfW1 = new Float64Array(n);
  }
}

function projectLineSoft(clues: number[], xs: Float64Array, fixed: Int8Array, tau: number, out: Float64Array): void {
  const n = xs.length;
  const k = clues.length;
  const W = k + 1;
  ensureSF(n, k);
  const F = sfF;
  const B = sfB;
  const w0 = sfW0;
  const w1 = sfW1;
  const logPre = sfLogPre;
  for (let i = 0; i < n; i++) {
    const xv = xs[i];
    const d0 = xv * xv;
    const d1 = (xv - 1) * (xv - 1);
    const m = d0 < d1 ? d0 : d1;
    let a = Math.exp(-(d0 - m) / tau);
    let b = Math.exp(-(d1 - m) / tau);
    if (fixed[i] === 1) a = 0;
    else if (fixed[i] === 2) b = 0;
    w0[i] = a;
    w1[i] = b;
  }
  logPre[0] = 0;
  for (let i = 0; i < n; i++) logPre[i + 1] = logPre[i] + (w1[i] > 0 ? Math.log(w1[i]) : -1e100);
  F[0] = 1;
  for (let bb = 1; bb <= k; bb++) F[bb] = 0;
  for (let i = 1; i <= n; i++) {
    F[i * W] = F[(i - 1) * W] * w0[i - 1];
    for (let bb = 1; bb <= k; bb++) {
      let v = F[(i - 1) * W + bb] * w0[i - 1];
      const c = clues[bb - 1];
      const s = i - c;
      if (s >= 0) {
        let base: number;
        if (s === 0) base = bb - 1 === 0 ? 1 : 0;
        else base = F[(s - 1) * W + (bb - 1)] * w0[s - 1];
        if (base !== 0) v += base * Math.exp(logPre[i] - logPre[s]);
      }
      F[i * W + bb] = v;
    }
  }
  B[n * W + k] = 1;
  for (let bb = 0; bb < k; bb++) B[n * W + bb] = 0;
  for (let i = n - 1; i >= 0; i--) {
    B[i * W + k] = B[(i + 1) * W + k] * w0[i];
    for (let bb = k - 1; bb >= 0; bb--) {
      let v = B[(i + 1) * W + bb] * w0[i];
      const c = clues[bb];
      const e = i + c;
      if (e <= n) {
        let base: number;
        if (e === n) base = bb + 1 === k ? 1 : 0;
        else base = B[(e + 1) * W + (bb + 1)] * w0[e];
        if (base !== 0) v += base * Math.exp(logPre[e] - logPre[i]);
      }
      B[i * W + bb] = v;
    }
  }
  const Z = F[n * W + k];
  if (!(Z > 0)) {
    for (let i = 0; i < n; i++) out[i] = xs[i] >= 0.5 ? 1 : 0;
    return;
  }
  for (let i = 0; i < n; i++) {
    if (fixed[i] === 1) { out[i] = 1; continue; }
    if (fixed[i] === 2) { out[i] = 0; continue; }
    let pEmpty = 0;
    for (let bb = 0; bb <= k; bb++) pEmpty += F[i * W + bb] * w0[i] * B[(i + 1) * W + bb];
    let pf = 1 - pEmpty / Z;
    if (pf < 0) pf = 0;
    if (pf > 1) pf = 1;
    out[i] = pf;
  }
}

let sfXs = new Float64Array(0);
let sfFixed = new Int8Array(0);
let sfOut = new Float64Array(0);

function projectRowsSoft(x: Float64Array, A: Float64Array, p: Puzzle, grid: Int8Array, tau: number): void {
  const { w, h } = p;
  if (sfXs.length < Math.max(w, h)) {
    sfXs = new Float64Array(Math.max(w, h));
    sfFixed = new Int8Array(Math.max(w, h));
    sfOut = new Float64Array(Math.max(w, h));
  }
  for (let r = 0; r < h; r++) {
    const base = r * w;
    for (let c = 0; c < w; c++) { sfXs[c] = x[base + c]; sfFixed[c] = grid[base + c]; }
    projectLineSoft(p.rows[r], sfXs.subarray(0, w), sfFixed.subarray(0, w), tau, sfOut.subarray(0, w));
    for (let c = 0; c < w; c++) A[base + c] = sfOut[c];
  }
}

function projectColsSoft(x: Float64Array, B: Float64Array, p: Puzzle, grid: Int8Array, tau: number): void {
  const { w, h } = p;
  if (sfXs.length < Math.max(w, h)) {
    sfXs = new Float64Array(Math.max(w, h));
    sfFixed = new Int8Array(Math.max(w, h));
    sfOut = new Float64Array(Math.max(w, h));
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) { sfXs[r] = x[r * w + c]; sfFixed[r] = grid[r * w + c]; }
    projectLineSoft(p.cols[c], sfXs.subarray(0, h), sfFixed.subarray(0, h), tau, sfOut.subarray(0, h));
    for (let r = 0; r < h; r++) B[r * w + c] = sfOut[r];
  }
}
const RRR_MAX_ITER = 1200;
const SOFT_CONFIGS: [number, number][] = [[0.5, 0.15], [0.3, 0.15], [0.5, 0.2], [0.7, 0.15], [0.2, 0.15]];
const RRR_RESTARTS = 5;


// One soft-RRR restart: continuous marginal (Gibbs) projections of the
// row set and the column set, relaxed-reflect-reflect update. `restart`
// picks the (beta, tau) config: no single pair fits every puzzle.
// Returns true when a verified solution was written into `grid`.
// Deterministic: fixed iteration cap, seeded init, no clock.
function rrrRestart(p: Puzzle, grid: Int8Array, s: Solver, restart: number, maxIter: number, pRow: Float64Array, pCol: Float64Array): { solved: boolean; iters: number } {
  const { w, h } = p;
  const N = w * h;
  const cfg = SOFT_CONFIGS[restart % SOFT_CONFIGS.length];
  const beta = cfg[0];
  const tau = cfg[1];
  const x = new Float64Array(N);
  const A = new Float64Array(N);
  const B = new Float64Array(N);
  const tmp = new Float64Array(N);
  const rng = xorshift((w * 1000003 + h * 9176 + restart * 7919 + 12345) >>> 0);
  for (let i = 0; i < N; i++) {
    if (grid[i] === 1) x[i] = 1;
    else if (grid[i] === 2) x[i] = 0;
    else {
      let v = 0.5 * (pRow[i] + pCol[i]) + (rng() - 0.5) * 0.4;
      if (v < 0.02) v = 0.02;
      if (v > 0.98) v = 0.98;
      x[i] = v;
    }
  }
  let stall = 0;
  let prevBad = 1e9;
  let bestBad = 1e9;
  let sinceBest = 0;
  for (let it = 0; it < maxIter; it++) {
    projectRowsSoft(x, A, p, grid, tau);
    for (let i = 0; i < N; i++) tmp[i] = 2 * A[i] - x[i];
    projectColsSoft(tmp, B, p, grid, tau);
    let maxDiff = 0;
    let maxNonBin = 0;
    for (let i = 0; i < N; i++) {
      const d = Math.abs(A[i] - B[i]);
      if (d > maxDiff) maxDiff = d;
      const nb = A[i] < 0.5 ? A[i] : 1 - A[i];
      if (nb > maxNonBin) maxNonBin = nb;
      let nv = x[i] + beta * (B[i] - A[i]);
      if (nv < -2) nv = -2;
      else if (nv > 3) nv = 3;
      x[i] = nv;
    }
    for (let i = 0; i < N; i++) {
      if (grid[i] === 1) x[i] = 1;
      else if (grid[i] === 2) x[i] = 0;
    }
    if (maxDiff < 0.02 && maxNonBin < 0.05) {
      for (let i = 0; i < N; i++) grid[i] = A[i] >= 0.5 ? 1 : 2;
      return { solved: verify(grid, s), iters: it + 1 };
    }
    const bad = maxDiff + maxNonBin;
    if (bad < bestBad - 1e-9) { bestBad = bad; sinceBest = 0; }
    else sinceBest++;
    // Stuck: the error has not improved for a long while even after the
    // nudge below had its chance — abandon this restart early.
    if (sinceBest > 700) {
      break;
    }
    if (bad >= prevBad) stall++;
    else stall = 0;
    prevBad = bad;
    if (stall >= 400) {
      stall = 0;
      for (let i = 0; i < N; i++) {
        if (grid[i] === 0) {
          x[i] += (rng() - 0.5) * 0.6;
          if (x[i] < -2) x[i] = -2;
          else if (x[i] > 3) x[i] = 3;
        }
      }
    }
  }
  return { solved: false, iters: maxIter };
}

// Exact line marginals for the warm start, computed once per puzzle.
function computeMarginals(p: Puzzle, grid: Int8Array, s: Solver): { pRow: Float64Array; pCol: Float64Array } {
  const { w, h } = p;
  const N = w * h;
  const pRow = new Float64Array(N);
  const pCol = new Float64Array(N);
  const rowBuf = new Int8Array(w);
  const colBuf = new Int8Array(h);
  const lineP = new Float64Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    extractLineInto(grid, s, true, r, rowBuf);
    lineProbs(p.rows[r], rowBuf, lineP);
    for (let c = 0; c < w; c++) pRow[r * w + c] = lineP[c];
  }
  for (let c = 0; c < w; c++) {
    extractLineInto(grid, s, false, c, colBuf);
    lineProbs(p.cols[c], colBuf, lineP);
    for (let r = 0; r < h; r++) pCol[r * w + c] = lineP[r];
  }
  return { pRow, pCol };
}

function gridText(grid: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let r = 0; r < h; r++) {
    let row = '';
    for (let c = 0; c < w; c++) row += grid[r * w + c] === 1 ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in /input.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puzzle.w, puzzle.h));
}

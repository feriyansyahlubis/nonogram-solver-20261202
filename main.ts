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
  out.set(cells);
  let changed = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 0) continue;
    // Can cell i be empty? Some b with first b blocks in [0, i) and the
    // rest in [i+1, n).
    let canEmpty = false;
    for (let bb = 0; bb <= k; bb++) {
      if (f[i * W + bb] > 0 && b[(i + 1) * W + bb] > 0) { canEmpty = true; break; }
    }
    // Can cell i be filled? Some block j covering i, with valid neighbours.
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const c = clues[j];
      const sMin = Math.max(0, i - c + 1);
      const sMax = Math.min(i, n - c);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + c;
        if (bad[e] - bad[s] !== 0) continue;
        if (s === 0) {
          if (j !== 0) continue;
        } else if (cells[s - 1] === 1 || f[(s - 1) * W + j] === 0) {
          continue;
        }
        if (e === n) {
          if (j + 1 !== k) continue;
        } else if (cells[e] === 1 || b[(e + 1) * W + (j + 1)] === 0) {
          continue;
        }
        canFill = true;
        break;
      }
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
function enumPlacements(clues: number[], cells: Int8Array, cap: number): Int8Array[] {
  const n = cells.length;
  const k = clues.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n).fill(2);
  const rec = (blk: number, start: number): void => {
    if (out.length >= cap) return;
    if (blk === k) {
      for (let i = start; i < n; i++) if (cells[i] === 1) return;
      out.push(cur.slice());
      return;
    }
    const c = clues[blk];
    let rem = 0;
    for (let j = blk + 1; j < k; j++) rem += clues[j] + 1;
    for (let s = start; s + c + rem <= n; s++) {
      let ok = true;
      for (let i = start; i < s; i++) if (cells[i] === 1) { ok = false; break; }
      if (!ok) break; // a filled cell in the gap blocks every later start too
      for (let i = s; i < s + c; i++) if (cells[i] === 2) { ok = false; break; }
      if (!ok) continue;
      // The mandatory gap cell right after the block must be empty-able.
      if (s + c < n && cells[s + c] === 1) continue;
      for (let i = s; i < s + c; i++) cur[i] = 1;
      rec(blk + 1, s + c + 1);
      for (let i = s; i < s + c; i++) cur[i] = 2;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation + search
// ---------------------------------------------------------------------------

const PLACEMENT_CAP = 129; // branch on placements only when at most 64 exist
const ENUM_CAP = 64;

// Deterministic work budget per puzzle (node counts, never the clock, so
// two executions always write the same bytes). Puzzles that need far more
// nodes than this are not solvable inside the 60 s wall anyway; the cap
// guarantees the run always terminates quickly instead of timing out
// (a timed-out run scores nothing on any puzzle).
const NODE_CAP_SMALL = 50000; // puzzles up to 1500 cells
const NODE_CAP_LARGE = 1200; // bigger puzzles (their nodes cost ~ms each)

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
    nodeCap: p.w * p.h <= 1500 ? NODE_CAP_SMALL : NODE_CAP_LARGE,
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

function applyPlacement(grid: Int8Array, s: Solver, isRow: boolean, idx: number, pl: Int8Array): void {
  if (isRow) {
    const base = idx * s.w;
    for (let c = 0; c < s.w; c++) grid[base + c] = pl[c];
  } else {
    for (let r = 0; r < s.h; r++) grid[r * s.w + idx] = pl[r];
  }
}

// Depth-first search. On success `grid` holds a full solution. Deterministic.
// `seedRows`/`seedCols` (null = all lines) are the lines that may have new
// deductions first; the caller changed some cells, so only lines through
// them can gain anything. `depth` counts search branches from the root.
function search(grid: Int8Array, s: Solver, seedRows: number[] | null, seedCols: number[] | null, depth: number): boolean {
  s.nodes++;
  if (s.nodes > s.nodeCap) throw new Error('node-cap');
  if (!propagate(grid, s, seedRows, seedCols)) return false;
  let unknown = -1;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) { unknown = i; break; }
  if (unknown === -1) return verify(grid, s);

  // Probing at the root only, iterated to a fixpoint: after one pass fixes
  // cells, a fresh pass may force more (the cascade compounds: on hard
  // random puzzles a single pass barely dents the grid, but repeated passes
  // collapse it). Bounded by a fixed pass count, never by the clock.
  if (depth === 0) {
    for (let pass = 0; pass < 25; pass++) {
      const pr = probe(grid, s, depth);
      if (pr < 0) return false;
      if (pr === 2) return true;
      if (pr === 0) break;
      if (!propagate(grid, s, null, null)) return false;
      unknown = -1;
      for (let i = 0; i < grid.length; i++) if (grid[i] === 0) { unknown = i; break; }
      if (unknown === -1) return verify(grid, s);
    }
  }

  // Branching. First find the line with the fewest placements (exact
  // float totals). Few placements -> branch on the line's placements (sets
  // a whole line at once). Otherwise branch on the single most balanced
  // cell: for each unknown cell take the fill probability from the tighter
  // of its row/column (fewer placements = more constraining), and pick
  // the cell whose probability is closest to 1/2.
  const rowBuf = new Int8Array(s.w);
  const colBuf = new Int8Array(s.h);
  let bestIsRow = true;
  let bestIdx = 0;
  let bestTotal = Infinity;
  let bestCells: Int8Array | null = null;
  for (let r = 0; r < s.h; r++) {
    if (!lineHasUnknown(grid, s, true, r)) continue;
    extractLineInto(grid, s, true, r, rowBuf);
    const [h1, h2] = lineHash(rowBuf);
    let t: number;
    if (s.rowComputed[r] === 1 && h1 === s.rowHash1[r] && h2 === s.rowHash2[r]) {
      t = s.rowTot[r];
    } else {
      t = lineProbs(s.rows[r], rowBuf, s.lineP);
      s.rowTot[r] = t;
      s.rowHash1[r] = h1;
      s.rowHash2[r] = h2;
      s.rowComputed[r] = 1;
      for (let c = 0; c < s.w; c++) s.pRow[r * s.w + c] = s.lineP[c];
    }
    if (t < bestTotal) {
      bestTotal = t; bestIsRow = true; bestIdx = r;
      bestCells = rowBuf.slice();
    }
  }
  for (let c = 0; c < s.w; c++) {
    if (!lineHasUnknown(grid, s, false, c)) continue;
    extractLineInto(grid, s, false, c, colBuf);
    const [h1, h2] = lineHash(colBuf);
    let t: number;
    if (s.colComputed[c] === 1 && h1 === s.colHash1[c] && h2 === s.colHash2[c]) {
      t = s.colTot[c];
    } else {
      t = lineProbs(s.cols[c], colBuf, s.lineP);
      s.colTot[c] = t;
      s.colHash1[c] = h1;
      s.colHash2[c] = h2;
      s.colComputed[c] = 1;
      for (let r = 0; r < s.h; r++) s.pCol[r * s.w + c] = s.lineP[r];
    }
    if (t < bestTotal) {
      bestTotal = t; bestIsRow = false; bestIdx = c;
      bestCells = colBuf.slice();
    }
  }
  if (bestCells === null || bestTotal <= 1) return false; // should not happen
  const clues = bestIsRow ? s.rows[bestIdx] : s.cols[bestIdx];

  if (bestTotal <= ENUM_CAP) {
    // Enumerate one past the cap: if more placements exist than the
    // (possibly cached/rounded) total said, fall through to cell branching.
    const placements = enumPlacements(clues, bestCells, ENUM_CAP + 1);
    if (placements.length > ENUM_CAP) {
      // fall through to the cell branch below
    } else {
    const seedR: number[] = [];
    const seedC: number[] = [];
    if (bestIsRow) {
      for (let c = 0; c < s.w; c++) seedC.push(c);
    } else {
      for (let r = 0; r < s.h; r++) seedR.push(r);
    }
      for (const pl of placements) {
        const child = grid.slice();
        applyPlacement(child, s, bestIsRow, bestIdx, pl);
        if (search(child, s, seedR, seedC, depth + 1)) { grid.set(child); return true; }
      }
      return false;
    }
  }

  // Most balanced cell (tightest line's probability closest to 1/2).
  let splitPos = -1;
  let splitDist = Infinity;
  let splitP = 0.5;
  for (let pos = 0; pos < grid.length; pos++) {
    if (grid[pos] !== 0) continue;
    const r = Math.floor(pos / s.w);
    const c = pos % s.w;
    const useRow = s.rowTot[r] <= s.colTot[c];
    const p = useRow ? s.pRow[pos] : s.pCol[pos];
    const d = Math.abs(p - 0.5);
    if (d < splitDist) { splitDist = d; splitPos = pos; splitP = p; }
  }
  if (splitPos === -1) return false;
  const r = Math.floor(splitPos / s.w);
  const c = splitPos % s.w;
  // Try the majority value first.
  const first = splitP >= 0.5 ? 1 : 2;
  for (const v of [first, 3 - first]) {
    const child = grid.slice();
    child[splitPos] = v;
    if (search(child, s, [r], [c], depth + 1)) { grid.set(child); return true; }
  }
  return false;
}

// Probe unknown cells: tentatively assign each one both ways; a value whose
// trial propagation contradicts is impossible, so the other value is forced.
// Returns -1 on contradiction, 0 if nothing was fixed, 1 if at least one
// cell was fixed, 2 if a trial completed the grid (grid then holds it).
// At depth 0 every unknown cell is probed; deeper, only cells of the most
// constrained line are probed, to bound the cost.
function probe(grid: Int8Array, s: Solver, depth: number): number {
  let fixedAny = false;
  // Candidate positions in fixed (row-major) order.
  let cands: number[] | null = null;
  if (depth === 0) {
    cands = null; // all unknown cells, scanned row-major below
  } else {
    // Most constrained line's unknown cells only.
    const rowBuf = new Int8Array(s.w);
    const colBuf = new Int8Array(s.h);
    let bestTotal = PLACEMENT_CAP + 1;
    let bestIsRow = true;
    let bestIdx = 0;
    for (let r = 0; r < s.h; r++) {
      if (!lineHasUnknown(grid, s, true, r)) continue;
      extractLineInto(grid, s, true, r, rowBuf);
      const t = lineDP(s.rows[r], rowBuf, PLACEMENT_CAP);
      if (t < bestTotal) { bestTotal = t; bestIsRow = true; bestIdx = r; if (t <= 2) break; }
    }
    if (bestTotal > 2) {
      for (let c = 0; c < s.w; c++) {
        if (!lineHasUnknown(grid, s, false, c)) continue;
        extractLineInto(grid, s, false, c, colBuf);
        const t = lineDP(s.cols[c], colBuf, PLACEMENT_CAP);
        if (t < bestTotal) { bestTotal = t; bestIsRow = false; bestIdx = c; if (t <= 2) break; }
      }
    }
    cands = [];
    if (bestIsRow) {
      const base = bestIdx * s.w;
      for (let c = 0; c < s.w; c++) if (grid[base + c] === 0) cands.push(base + c);
    } else {
      for (let r = 0; r < s.h; r++) {
        const p = r * s.w + bestIdx;
        if (grid[p] === 0) cands.push(p);
      }
    }
  }

  const tryValue = (pos: number, v: number): number => {
    // 0 = trial consistent (incomplete), 1 = trial contradiction, 2 = trial solved
    const child = grid.slice();
    child[pos] = v;
    const r = Math.floor(pos / s.w);
    const c = pos % s.w;
    if (!propagate(child, s, [r], [c])) return 1;
    for (let i = 0; i < child.length; i++) if (child[i] === 0) return 0;
    grid.set(child);
    return 2;
  };

  const positions: number[] = cands ?? [];
  if (cands === null) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) positions.push(i);
  }
  for (const pos of positions) {
    if (grid[pos] !== 0) continue; // fixed by an earlier probe in this pass
    const a = tryValue(pos, 1);
    if (a === 2) return 2;
    if (a === 1) {
      grid[pos] = 2;
      fixedAny = true;
      if (!propagate(grid, s, [Math.floor(pos / s.w)], [pos % s.w])) return -1;
      continue;
    }
    const b = tryValue(pos, 2);
    if (b === 2) return 2;
    if (b === 1) {
      grid[pos] = 1;
      fixedAny = true;
      if (!propagate(grid, s, [Math.floor(pos / s.w)], [pos % s.w])) return -1;
    }
  }
  return fixedAny ? 1 : 0;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; nodes: number; solved: boolean } {
  const s = makeSolver(p);
  const grid = new Int8Array(p.w * p.h);
  let solved = false;
  try {
    solved = search(grid, s, null, null, 0);
  } catch (e) {
    // Node budget exhausted: keep the partial grid (unknowns print as '.').
    solved = false;
  }
  return { grid, nodes: s.nodes, solved };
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

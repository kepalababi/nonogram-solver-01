// Nonogram solver — written fresh for nonogram-solver-01-run-20261202.
// Approach: exact line solving by forward/backward placement feasibility,
// propagated to a fixpoint over dirty rows and columns, full probing of
// every unknown cell at each search node, then depth-first search branching
// on one cell of the most-constrained line. Work is budgeted in line solves,
// never by the clock, so two runs agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;

// ---------------------------------------------------------------------------
// Line solving
// ---------------------------------------------------------------------------

// Reusable scratch for the line DP: flat (k+1) x stride tables. Single
// threaded and never re-entrant, so one shared pair is safe.
const SCR = { fwd: new Uint8Array(0), bwd: new Uint8Array(0), stride: 0 };
function ensureScratch(k, L) {
  // The stride must cover the longest line this call touches, and the
  // buffers must hold (k+1) rows of that stride. A later call with a
  // shorter line reuses the wider stride harmlessly.
  const stride = L + 1;
  const need = (k + 1) * stride;
  if (SCR.stride < stride || SCR.fwd.length < need) {
    const size = need * 2 + 64;
    SCR.fwd = new Uint8Array(size);
    SCR.bwd = new Uint8Array(size);
    SCR.stride = stride;
  }
}

// Forced cells of one line: writes into `out` the cells every placement of
// `clue` consistent with `cells` agrees on (FILLED, EMPTY or UNKNOWN).
// Returns false when no placement fits (a contradiction).
function lineForced(cells, clue, out) {
  const L = cells.length;
  const k = clue.length;
  ensureScratch(k, L);
  const S = SCR.stride;
  const fwd = SCR.fwd;
  const bwd = SCR.bwd;
  const fillPre = new Int32Array(L + 1);
  const empPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    fillPre[i + 1] = fillPre[i] + (cells[i] === F ? 1 : 0);
    empPre[i + 1] = empPre[i] + (cells[i] === E ? 1 : 0);
  }
  const noFill = (a, b) => fillPre[b] - fillPre[a] === 0;
  const noEmp = (a, b) => empPre[b] - empPre[a] === 0;

  // fwd[j*S+i]: blocks 0..j-1 fit inside cells [0..i).
  for (let i = 0; i <= L; i++) fwd[i] = noFill(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const prev = (j - 1) * S;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (cells[i - 1] !== F && fwd[base + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmp(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && cells[s - 1] !== F && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * S + L]) return false;

  // bwd[j*S+i]: blocks j..k-1 fit inside cells [i..L).
  const kb = k * S;
  for (let i = 0; i <= L; i++) bwd[kb + i] = noFill(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S;
    const next = (j + 1) * S;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== F && bwd[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmp(i, e)) {
          if (j === k - 1) ok = bwd[kb + e] ? 1 : 0;
          else if (e < L && cells[e] !== F && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  for (let c = 0; c < L; c++) {
    if (cells[c] === F) { out[c] = F; continue; }
    if (cells[c] === E) { out[c] = E; continue; }
    let canE = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] && bwd[j * S + c + 1]) { canE = 1; break; }
    }
    let canF = 0;
    for (let j = 0; j < k && !canF; j++) {
      const len = clue[j];
      const jb = j * S;
      const nb = (j + 1) * S;
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0 || s + len > L) continue;
        if (!noEmp(s, s + len)) continue;
        const before = j === 0 ? fwd[s] : (s >= 1 && cells[s - 1] !== F && fwd[jb + s - 1]);
        if (!before) continue;
        const e = s + len;
        const after = j === k - 1 ? bwd[kb + e] : (e < L && cells[e] !== F && bwd[nb + e + 1]);
        if (after) { canF = 1; break; }
      }
    }
    if (!canE && !canF) return false;
    out[c] = canF && !canE ? F : !canF && canE ? E : U;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    W: width,
    H: height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function cluesMatch(grid, W, H, rows, cols) {
  const runOf = (get, n) => {
    const out = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === F) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(runOf((x) => grid[y * W + x], W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!same(runOf((y) => grid[y * W + x], H), cols[x])) return false;
  }
  return true;
}

function gridText(puz, grid) {
  const lines = [];
  for (let y = 0; y < puz.H; y++) {
    let s = '';
    for (let x = 0; x < puz.W; x++) s += grid[y * puz.W + x] === F ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

// Propagate line solving to a fixed point on `grid` (changed in place).
// `st` is { work, budget }: work counts line solves. Returns 'solved',
// 'stuck' or 'contradiction'. A 'stuck' return also covers running out of
// budget mid-propagation.
// rDirty/cDirty start the dirty sets: pass null for "everything dirty"
// (fresh grid), or arrays with only the changed lines set (incremental:
// a trial that sets one cell only dirties that cell's row and column, so a
// trial costs a handful of line solves instead of a full W+H pass).
function propagate(puz, grid, st, rDirty, cDirty) {
  const { W, H, rows, cols } = puz;
  if (!rDirty) { rDirty = new Uint8Array(H).fill(1); cDirty = new Uint8Array(W).fill(1); }
  const rBuf = new Int8Array(W);
  const rOut = new Int8Array(W);
  const cBuf = new Int8Array(H);
  const cOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rDirty[y]) continue;
      rDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rBuf[x] = grid[y * W + x];
        if (rBuf[x] === U) unk++;
      }
      if (unk === 0) continue;
      if (++st.work > st.budget) return 'stuck';
      if (!lineForced(rBuf, rows[y], rOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rOut[x] !== rBuf[x]) {
          grid[y * W + x] = rOut[x];
          cDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cDirty[x]) continue;
      cDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        cBuf[y] = grid[y * W + x];
        if (cBuf[y] === U) unk++;
      }
      if (unk === 0) continue;
      if (++st.work > st.budget) return 'stuck';
      if (!lineForced(cBuf, cols[x], cOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (cOut[y] !== cBuf[y]) {
          grid[y * W + x] = cOut[y];
          rDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return cluesMatch(grid, W, H, rows, cols) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Branch choice
// ---------------------------------------------------------------------------

// Lines of the puzzle with unknown cells, most-constrained first.
// Each entry: { isRow, index, clue, unknowns, first }.
function undecidedLines(puz, grid) {
  const { W, H, rows, cols } = puz;
  const out = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0) out.push({ isRow: true, index: y, clue: rows[y], unknowns: n, first });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0) out.push({ isRow: false, index: x, clue: cols[x], unknowns: n, first });
  }
  out.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
  return out;
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

// Full probing: try every unknown cell both ways (filled and empty) and
// keep whatever both trials agree on. This is the workhorse for the big
// puzzles: line solving alone leaves thousands of unknowns, but probing
// collapses the grid fast. Returns 'solved' | 'contradiction' | 'stuck'.
// A trial that runs out of budget counts as 'stuck', never as a contradiction.
function probeAll(puz, grid, st) {
  const total = grid.length;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < total; cell++) {
      if (grid[cell] !== U) continue;
      if (st.work > st.budget) return 'stuck';
      const trials = [];
      let solvedGrid = null;
      let contra = 0;
      let badIdx = -1;
      for (let t = 0; t < 2; t++) {
        const v = t === 0 ? F : E;
        const g = grid.slice();
        g[cell] = v;
        // Incremental trial: only this cell's row and column start dirty.
        const dr = new Uint8Array(puz.H);
        const dc = new Uint8Array(puz.W);
        dr[(cell / puz.W) | 0] = 1;
        dc[cell % puz.W] = 1;
        const r = propagate(puz, g, st, dr, dc);
        if (r === 'solved') { solvedGrid = g; break; }
        if (r === 'contradiction') { contra++; badIdx = t; }
        trials.push(g);
        if (st.work > st.budget) break;
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (contra === 2) return 'contradiction';
      if (contra === 1) {
        grid.set(trials[1 - badIdx]);
        moved = true;
        continue;
      }
      if (trials.length < 2) {
        // Budget ran out mid-cell: stop probing, keep what we have.
        return 'stuck';
      }
      let changed = false;
      const dr = new Uint8Array(puz.H);
      const dc = new Uint8Array(puz.W);
      for (let i = 0; i < total; i++) {
        if (grid[i] === U && trials[0][i] !== U && trials[0][i] === trials[1][i]) {
          grid[i] = trials[0][i];
          dr[(i / puz.W) | 0] = 1;
          dc[i % puz.W] = 1;
          changed = true;
        }
      }
      if (changed) {
        const r = propagate(puz, grid, st, dr, dc);
        if (r === 'solved') return 'solved';
        if (r === 'contradiction') return 'contradiction';
        if (st.work > st.budget) return 'stuck';
        moved = true;
      }
    }
  }
  return 'stuck';
}

// cell: the cell the parent branch just set (-1 at the root, where the
// caller already propagated the grid to a fixpoint). A branched child only
// needs its own row and column re-solved, not a full pass.
function search(puz, grid, st, depth, cell) {
  let status = 'stuck';
  if (cell >= 0) {
    const dr = new Uint8Array(puz.H);
    const dc = new Uint8Array(puz.W);
    dr[(cell / puz.W) | 0] = 1;
    dc[cell % puz.W] = 1;
    status = propagate(puz, grid, st, dr, dc);
  }
  if (status === 'solved') return grid;
  if (status === 'contradiction' || st.work > st.budget) return null;
  // Full probing at every node: it collapses the grid so far that the
  // branching below is usually tiny. The budget check inside probeAll
  // keeps a single node from eating the whole puzzle budget.
  const pr = probeAll(puz, grid, st);
  if (pr === 'solved') return grid;
  if (pr === 'contradiction' || st.work > st.budget) return null;
  const lines = undecidedLines(puz, grid);
  if (lines.length === 0) return null;
  // Branch on ONE cell: the first unknown cell of the most-constrained line.
  // Two children only (filled, then empty). Full probing above does the
  // heavy lifting, so a cheap 2-way branch keeps the tree narrow; branching
  // on whole-line placements instead multiplies children and re-probes each
  // one, which costs far more work for the same pruning.
  const line = lines[0];
  for (const v of [F, E]) {
    if (st.work > st.budget) return null;
    const g = grid.slice();
    g[line.first] = v;
    const r = search(puz, g, st, depth + 1, line.first);
    if (r) return r;
  }
  return null;
}

// Solve one puzzle within `budget` line solves. Returns { grid, solved, work } —
// the grid is always a complete, formatted answer (unknowns written empty
// when the search gives up, which scores 0 for that instance but keeps the
// entry's format valid).
function solvePuzzle(puz, budget) {
  const st = { work: 0, budget };
  const grid = new Int8Array(puz.W * puz.H);
  const status = propagate(puz, grid, st);
  if (status === 'solved') return { grid, solved: true, work: st.work };
  if (status === 'contradiction') return { grid, solved: false, work: st.work };
  const found = search(puz, grid.slice(), st, 0, -1);
  if (found) return { grid: found, solved: true, work: st.work };
  return { grid, solved: false, work: st.work };
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
// Total work budget shared by the whole set, split EQUALLY by puzzles left
// (not by size): the medium puzzles are the solvable ones and a size split
// starves them while the biggest puzzles burn everything and still fail.
// Leftovers roll forward to later puzzles. 700k work runs in ~20 s on this
// VM, well inside the 60 s wall.
const TOTAL_BUDGET = 700000;
const puzzles = ids.map((id) => ({
  id,
  puz: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
let remaining = TOTAL_BUDGET;
let idsLeft = puzzles.length;
for (const { id, puz } of puzzles) {
  const share = Math.max(20000, Math.floor(remaining / idsLeft));
  const { grid, work } = solvePuzzle(puz, share);
  remaining = Math.max(0, remaining - work);
  idsLeft -= 1;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}

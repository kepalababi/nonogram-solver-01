// Nonogram solver v2 — written fresh for nonogram-solver-01-run-20261202.
// v1 exact solver (line DP + propagation + probing + DFS) PLUS belief
// propagation (sum-product on the row/column factor graph) with decimation
// and a BP-guided DFS fallback for the hard puzzles v1 could not crack.
// Work is budgeted in line solves / line marginals, never by the clock, so
// two runs agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;

// ---------------------------------------------------------------------------
// Line solving (exact)
// ---------------------------------------------------------------------------

const SCR = { fwd: new Uint8Array(0), bwd: new Uint8Array(0), stride: 0 };
function ensureScratch(k, L) {
  const stride = L + 1;
  const need = (k + 1) * stride;
  if (SCR.stride < stride || SCR.fwd.length < need) {
    const size = need * 2 + 64;
    SCR.fwd = new Uint8Array(size);
    SCR.bwd = new Uint8Array(size);
    SCR.stride = stride;
  }
}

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
// Weighted line DP (sum-product) for belief propagation
// ---------------------------------------------------------------------------
// Scratch reused across calls (single threaded, never re-entrant).
const BP = { lfwd: null, lbwd: null, laF: null, laE: null, preF: null, logPF: null, mF: null, mE: null, stride: 0, L: 0 };
function ensureBP(k, L) {
  const stride = L + 1;
  const need = (k + 1) * stride;
  if (BP.stride < stride || !BP.lfwd || BP.lfwd.length < need || BP.L < L) {
    BP.lfwd = new Float64Array(need * 2 + 64);
    BP.lbwd = new Float64Array(need * 2 + 64);
    BP.laF = new Float64Array(L + 16);
    BP.laE = new Float64Array(L + 16);
    BP.preF = new Float64Array(L + 16);
    BP.logPF = new Float64Array(L + 16);
    BP.mF = new Float64Array(L + 16);
    BP.mE = new Float64Array(L + 16);
    BP.stride = stride;
    BP.L = L;
  }
}

// Given per-cell weights wF[i], wE[i] (positive) and a clue, compute the
// marginal probability that each cell is F under the distribution over valid
// placements weighted by prod_i w(cell value). Log-space throughout.
// Writes into `outF`/`outE` (length L). Returns false if no placement fits.
function lineMarginals(wF, wE, clue, outF, outE) {
  const L = wF.length;
  const k = clue.length;
  ensureBP(k, L);
  const S = BP.stride;
  const lfwd = BP.lfwd;
  const lbwd = BP.lbwd;
  const laF = BP.laF;
  const laE = BP.laE;
  const preF = BP.preF;
  const logPF = BP.logPF;
  const NEG = -1e100;
  for (let i = 0; i < L; i++) {
    laF[i] = Math.log(Math.max(wF[i], 1e-300));
    laE[i] = Math.log(Math.max(wE[i], 1e-300));
  }
  preF[0] = 0;
  for (let i = 0; i < L; i++) preF[i + 1] = preF[i] + laF[i];
  const lse = (a, b) => {
    if (a === NEG) return b;
    if (b === NEG) return a;
    const m = a > b ? a : b;
    return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
  };
  // lfwd[j][i]: log weight of first j blocks in [0..i)
  for (let j = 0; j <= k; j++) for (let i = 0; i <= L; i++) lfwd[j * S + i] = NEG;
  lfwd[0] = 0;
  {
    let s = 0;
    for (let i = 1; i <= L; i++) { s += laE[i - 1]; lfwd[i] = s; }
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const prev = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let best = lfwd[base + i - 1] + laE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const before = s === 0 ? lfwd[prev] : lfwd[prev + s - 1] + laE[s - 1];
        const cand = before + (preF[i] - preF[s]);
        best = lse(best, cand);
      }
      lfwd[base + i] = best;
    }
  }
  const logZ = lfwd[k * S + L];
  if (logZ <= NEG / 2) return false;
  // lbwd[j][i]: log weight of blocks j..k-1 in [i..L)
  for (let j = 0; j <= k; j++) for (let i = 0; i <= L; i++) lbwd[j * S + i] = NEG;
  {
    let s = 0;
    lbwd[k * S + L] = 0;
    for (let i = L - 1; i >= 0; i--) { s += laE[i]; lbwd[k * S + i] = s; }
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S;
    const next = (j + 1) * S;
    for (let i = L - 1; i >= 0; i--) {
      let best = lbwd[base + i + 1] + laE[i];
      const e = i + len;
      if (e <= L) {
        const after = j === k - 1 ? lbwd[k * S + e] : (e < L ? lbwd[next + e + 1] + laE[e] : NEG);
        const cand = (preF[e] - preF[i]) + after;
        best = lse(best, cand);
      }
      lbwd[base + i] = best;
    }
  }
  // P(cell p = E) = sum_j exp(lfwd[j][p] + laE[p] + lbwd[j][p+1] - logZ)
  for (let p = 0; p < L; p++) {
    let le = NEG;
    for (let j = 0; j <= k; j++) le = lse(le, lfwd[j * S + p] + laE[p] + lbwd[j * S + p + 1]);
    outE[p] = Math.exp(le - logZ);
  }
  // P(cell p = F) via block placements containing p.
  for (let p = 0; p < L; p++) logPF[p] = NEG;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const jb = j * S;
    const nb = (j + 1) * S;
    for (let s = 0; s + len <= L; s++) {
      const before = s === 0 ? lfwd[jb] : lfwd[jb + s - 1] + laE[s - 1];
      const after = j === k - 1 ? lbwd[k * S + s + len] : (s + len < L ? lbwd[nb + s + len + 1] + laE[s + len] : NEG);
      const v = before + (preF[s + len] - preF[s]) + after;
      for (let p = s; p < s + len; p++) logPF[p] = lse(logPF[p], v);
    }
  }
  for (let p = 0; p < L; p++) {
    outF[p] = Math.exp(logPF[p] - logZ);
    const s = outF[p] + outE[p];
    if (s > 0) outF[p] /= s;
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
// Branch choice (v1)
// ---------------------------------------------------------------------------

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
// Probing (v1)
// ---------------------------------------------------------------------------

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
      if (trials.length < 2) return 'stuck';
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

// ---------------------------------------------------------------------------
// DFS (v1): propagate + probe, branch on one cell of the most-constrained line
// ---------------------------------------------------------------------------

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
  const pr = probeAll(puz, grid, st);
  if (pr === 'solved') return grid;
  if (pr === 'contradiction' || st.work > st.budget) return null;
  const lines = undecidedLines(puz, grid);
  if (lines.length === 0) return null;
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

// ---------------------------------------------------------------------------
// Belief propagation + decimation + BP-guided DFS (v2 fallback)
// ---------------------------------------------------------------------------

const sig = (lo) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, lo))));

// One BP sweep: update row messages then column messages. Returns iterations
// run. Each lineMarginals call counts as work (1 unit) against st.
function runBP(puz, grid, msgR, msgC, damping, maxIter, st) {
  const { W, H, rows, cols } = puz;
  const maxL = Math.max(W, H);
  const wF = new Float64Array(maxL);
  const wE = new Float64Array(maxL);
  const mF = new Float64Array(maxL);
  const mE = new Float64Array(maxL);
  let iters = 0;
  for (let it = 0; it < maxIter; it++) {
    iters = it + 1;
    if (st.work > st.budget) break;
    let maxCh = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p = sig(msgC[y * W + x]);
        wF[x] = Math.max(p, 1e-6);
        wE[x] = Math.max(1 - p, 1e-6);
        const g = grid[y * W + x];
        if (g === F) { wF[x] = 1; wE[x] = 1e-9; }
        else if (g === E) { wF[x] = 1e-9; wE[x] = 1; }
      }
      if (++st.work > st.budget) break;
      if (!lineMarginals(wF.subarray(0, W), wE.subarray(0, W), rows[y], mF, mE)) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== U) continue;
        const f = Math.max(mF[x] / wF[x], 1e-12);
        const e = Math.max(mE[x] / wE[x], 1e-12);
        const lo = Math.max(-30, Math.min(30, Math.log(f / e)));
        const old = msgR[y * W + x];
        const nw = (1 - damping) * old + damping * lo;
        msgR[y * W + x] = nw;
        maxCh = Math.max(maxCh, Math.abs(nw - old));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const p = sig(msgR[y * W + x]);
        wF[y] = Math.max(p, 1e-6);
        wE[y] = Math.max(1 - p, 1e-6);
        const g = grid[y * W + x];
        if (g === F) { wF[y] = 1; wE[y] = 1e-9; }
        else if (g === E) { wF[y] = 1e-9; wE[y] = 1; }
      }
      if (++st.work > st.budget) break;
      if (!lineMarginals(wF.subarray(0, H), wE.subarray(0, H), cols[x], mF, mE)) continue;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== U) continue;
        const f = Math.max(mF[y] / wF[y], 1e-12);
        const e = Math.max(mE[y] / wE[y], 1e-12);
        const lo = Math.max(-30, Math.min(30, Math.log(f / e)));
        const old = msgC[y * W + x];
        const nw = (1 - damping) * old + damping * lo;
        msgC[y * W + x] = nw;
        maxCh = Math.max(maxCh, Math.abs(nw - old));
      }
    }
    if (maxCh < 1e-3) break;
  }
  return iters;
}

// Solve one puzzle within `budget` work units. Returns { grid, solved, work }.
// The grid is always a complete, formatted answer (unknowns written empty
// when the search gives up, which scores 0 for that instance but keeps the
// entry's format valid).
function solvePuzzle(puz, budget) {
  const st = { work: 0, budget };
  const grid = new Int8Array(puz.W * puz.H);
  const status = propagate(puz, grid, st);
  if (status === 'solved') return { grid, solved: true, work: st.work };
  if (status === 'contradiction') return { grid, solved: false, work: st.work };
  // Phase 1 — v1 fast path: probe + DFS, capped so the hard puzzles keep
  // budget for the BP fallback. Solves the small/medium puzzles. The
  // biggest tier (60-70 a side) is probe-resistant, so skip phase 1 there
  // and go straight to BP instead of burning work on a search that fails.
  const isBig = puz.W * puz.H >= 3600;
  if (!isBig) {
    const phase1Cap = Math.min(budget, st.work + 80000);
    const savedBudget = st.budget;
    st.budget = phase1Cap;
    const found = search(puz, grid.slice(), st, 0, -1);
    st.budget = savedBudget;
    if (found) return { grid: found, solved: true, work: st.work };
  }
  if (st.work >= st.budget) return { grid, solved: false, work: st.work };
  // Phase 2 — BP + decimation + guided DFS (hard puzzles only). Capped so
  // one unsolvable puzzle cannot starve the puzzles after it.
  const phase2Cap = Math.min(st.budget, st.work + 100000);
  const savedBudget2 = st.budget;
  st.budget = phase2Cap;
  const { W, H } = puz;
  const msgR = new Float64Array(W * H);
  const msgC = new Float64Array(W * H);
  const TH = 0.95;
  const DAMP = 0.5;
  const BP_MAX_ITER = 60;
  const BP_MAX_ROUNDS = 6;
  const bpGrid = grid.slice();
  let solved = false;
  for (let round = 0; round < BP_MAX_ROUNDS && !solved; round++) {
    if (st.work >= st.budget) break;
    const roundBase = bpGrid.slice();
    runBP(puz, bpGrid, msgR, msgC, DAMP, BP_MAX_ITER, st);
    if (st.work >= st.budget) break;
    let fixed = 0;
    for (let i = 0; i < bpGrid.length; i++) {
      if (bpGrid[i] !== U) continue;
      const p = sig(msgR[i] + msgC[i]);
      if (p > TH) { bpGrid[i] = F; fixed++; }
      else if (p < 1 - TH) { bpGrid[i] = E; fixed++; }
    }
    const stp = { work: 0, budget: st.budget - st.work };
    const r = propagate(puz, bpGrid, stp);
    st.work += stp.work;
    if (r === 'solved') { solved = true; break; }
    if (r === 'contradiction') {
      // Decimation fixed a wrong cell: revert this round and stop
      // decimating; the DFS below runs on the safe pre-round grid.
      bpGrid.set(roundBase);
      break;
    }
    if (fixed === 0) break;
  }
  if (solved) { st.budget = savedBudget2; return { grid: bpGrid, solved: true, work: st.work }; }
  if (st.work >= st.budget) { st.budget = savedBudget2; return { grid, solved: false, work: st.work }; }
  // Final DFS on the decimated remainder: v1's probe + most-constrained-line
  // search (proven), run on the BP-decimated grid.
  const found2 = search(puz, bpGrid.slice(), st, 0, -1);
  st.budget = savedBudget2;
  if (found2) return { grid: found2, solved: true, work: st.work };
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

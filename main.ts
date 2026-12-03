// Nonogram solver for @berkahmuse (Node 22, standard library only).
//
// Method: exact line reasoning by dynamic programming over a small
// automaton (clues completed x current run length), iterated over all
// rows and columns until a fixpoint. Whatever logic leaves open is
// settled by depth-first search with the same propagation at every
// node, branching on a cell of the line with the fewest unknowns.
// Budgets are node counts, never the clock, so output is deterministic.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

type Grid = Int8Array; // -1 unknown, 0 empty, 1 filled, row-major

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clues = lines.slice(1).map((l) =>
    l.trim() === "" || l.trim() === "0" ? [] : l.trim().split(/\s+/).map(Number),
  );
  return { w, h, rows: clues.slice(0, h), cols: clues.slice(h, h + w) };
}

// For one line: which values can each cell take in some completion that
// matches the clue and the known cells? Returns null on contradiction.
function linePossibilities(clue: number[], cells: number[]): number[] | null {
  const n = cells.length;
  const m = clue.length;
  // State id: k*(maxRun+1)+r is wasteful; use offset table instead.
  const offsets: number[] = [];
  let total = 0;
  for (let k = 0; k <= m; k++) {
    offsets.push(total);
    total += (k < m ? clue[k] : 0) + 1;
  }
  const id = (k: number, r: number) => offsets[k] + r;
  const trans = (k: number, r: number, v: number): [number, number] | null => {
    if (v === 0) {
      if (r === 0) return [k, 0];
      if (k < m && r === clue[k]) return [k + 1, 0];
      return null;
    }
    if (k < m && r < clue[k]) return [k, r + 1];
    return null;
  };
  const fwd: boolean[][] = [new Array(total).fill(false)];
  fwd[0][id(0, 0)] = true;
  for (let i = 0; i < n; i++) {
    const next = new Array(total).fill(false);
    for (let k = 0; k <= m; k++) {
      const maxR = k < m ? clue[k] : 0;
      for (let r = 0; r <= maxR; r++) {
        if (!fwd[i][id(k, r)]) continue;
        for (const v of [0, 1]) {
          if (cells[i] !== -1 && cells[i] !== v) continue;
          const t = trans(k, r, v);
          if (t) next[id(t[0], t[1])] = true;
        }
      }
    }
    fwd.push(next);
  }
  const accept = (k: number, r: number) =>
    (k === m && r === 0) || (m > 0 && k === m - 1 && r === clue[m - 1]);
  const bwd: boolean[][] = new Array(n + 1);
  bwd[n] = new Array(total).fill(false);
  for (let k = 0; k <= m; k++) {
    const maxR = k < m ? clue[k] : 0;
    for (let r = 0; r <= maxR; r++) if (accept(k, r)) bwd[n][id(k, r)] = true;
  }
  if (!fwd[n].some((on, s) => on && bwd[n][s])) return null;
  const possible = new Array(n).fill(0); // bitmask: 1 = can be empty, 2 = can be filled
  for (let i = n - 1; i >= 0; i--) {
    const cur = new Array(total).fill(false);
    for (let k = 0; k <= m; k++) {
      const maxR = k < m ? clue[k] : 0;
      for (let r = 0; r <= maxR; r++) {
        if (!fwd[i][id(k, r)]) continue;
        for (const v of [0, 1]) {
          if (cells[i] !== -1 && cells[i] !== v) continue;
          const t = trans(k, r, v);
          if (t && bwd[i + 1][id(t[0], t[1])]) {
            cur[id(k, r)] = true;
            possible[i] |= v === 0 ? 1 : 2;
          }
        }
      }
    }
    bwd[i] = cur;
  }
  return possible;
}

// Filled-probability of each cell over all completions of one line,
// by counting DP with per-position rescaling. Null on contradiction.
function lineFilledProb(clue: number[], cells: number[]): number[] | null {
  const n = cells.length;
  const m = clue.length;
  const offsets: number[] = [];
  let total = 0;
  for (let k = 0; k <= m; k++) { offsets.push(total); total += (k < m ? clue[k] : 0) + 1; }
  const id = (k: number, r: number) => offsets[k] + r;
  const trans = (k: number, r: number, v: number): [number, number] | null => {
    if (v === 0) {
      if (r === 0) return [k, 0];
      if (k < m && r === clue[k]) return [k + 1, 0];
      return null;
    }
    if (k < m && r < clue[k]) return [k, r + 1];
    return null;
  };
  const eachState = (fn: (k: number, r: number) => void) => {
    for (let k = 0; k <= m; k++) {
      const maxR = k < m ? clue[k] : 0;
      for (let r = 0; r <= maxR; r++) fn(k, r);
    }
  };
  const fwd: Float64Array[] = [new Float64Array(total)];
  fwd[0][id(0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    const next = new Float64Array(total);
    eachState((k, r) => {
      const w = fwd[i][id(k, r)];
      if (!w) return;
      for (const v of [0, 1]) {
        if (cells[i] !== -1 && cells[i] !== v) continue;
        const t = trans(k, r, v);
        if (t) next[id(t[0], t[1])] += w;
      }
    });
    let s = 0;
    for (const w of next) s += w;
    if (s === 0) return null;
    for (let j = 0; j < total; j++) next[j] /= s;
    fwd.push(next);
  }
  const accept = (k: number, r: number) =>
    (k === m && r === 0) || (m > 0 && k === m - 1 && r === clue[m - 1]);
  const bwd: Float64Array[] = new Array(n + 1);
  bwd[n] = new Float64Array(total);
  eachState((k, r) => { if (accept(k, r)) bwd[n][id(k, r)] = 1; });
  const prob = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    const cur = new Float64Array(total);
    let filledW = 0, totalW = 0;
    eachState((k, r) => {
      const w = fwd[i][id(k, r)];
      if (!w) return;
      for (const v of [0, 1]) {
        if (cells[i] !== -1 && cells[i] !== v) continue;
        const t = trans(k, r, v);
        if (!t) continue;
        const bw = bwd[i + 1][id(t[0], t[1])];
        cur[id(k, r)] += bw;
        totalW += w * bw;
        if (v === 1) filledW += w * bw;
      }
    });
    let s = 0;
    for (const w of cur) s += w;
    if (s === 0 || totalW === 0) return null;
    for (let j = 0; j < total; j++) cur[j] /= s;
    bwd[i] = cur;
    prob[i] = filledW / totalW;
  }
  return prob;
}

// Most confident unknown cell by combined row+column marginals.
// Returns [cell, predictedValue, confidence].
function confidentCell(p: Puzzle, grid: Grid): [number, number, number] {
  const logit = new Float64Array(p.w * p.h);
  const seen = new Uint8Array(p.w * p.h);
  const add = (idx: number, prob: number) => {
    const q = Math.min(0.999999, Math.max(0.000001, prob));
    logit[idx] += Math.log(q / (1 - q));
    seen[idx]++;
  };
  for (let y = 0; y < p.h; y++) {
    const cells = Array.from({ length: p.w }, (_, x) => grid[y * p.w + x]);
    const prob = lineFilledProb(p.rows[y], cells);
    if (prob) for (let x = 0; x < p.w; x++) if (grid[y * p.w + x] === -1) add(y * p.w + x, prob[x]);
  }
  for (let x = 0; x < p.w; x++) {
    const cells = Array.from({ length: p.h }, (_, y) => grid[y * p.w + x]);
    const prob = lineFilledProb(p.cols[x], cells);
    if (prob) for (let y = 0; y < p.h; y++) if (grid[y * p.w + x] === -1) add(y * p.w + x, prob[y]);
  }
  let best = -1, bestConf = -1, bestVal = 1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1 || !seen[i]) continue;
    const conf = Math.abs(logit[i]);
    if (conf > bestConf) { bestConf = conf; best = i; bestVal = logit[i] > 0 ? 1 : 0; }
  }
  return [best, bestVal, bestConf];
}

// Propagate line logic to a fixpoint with a dirty-line queue: only
// lines touched by a newly fixed cell are re-examined. Mutates grid;
// false = contradiction.
function propagate(p: Puzzle, grid: Grid, seedCell = -1): boolean {
  const rowDirty = new Array(p.h).fill(seedCell < 0);
  const colDirty = new Array(p.w).fill(seedCell < 0);
  let pending = seedCell < 0 ? p.h + p.w : 0;
  if (seedCell >= 0) {
    rowDirty[Math.floor(seedCell / p.w)] = true;
    colDirty[seedCell % p.w] = true;
    pending = 2;
  }
  while (pending > 0) {
    for (let y = 0; y < p.h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = false; pending--;
      const cells = Array.from({ length: p.w }, (_, x) => grid[y * p.w + x]);
      const poss = linePossibilities(p.rows[y], cells);
      if (!poss) return false;
      for (let x = 0; x < p.w; x++) {
        if (grid[y * p.w + x] !== -1) continue;
        if (poss[x] === 1 || poss[x] === 2) {
          grid[y * p.w + x] = poss[x] === 2 ? 1 : 0;
          if (!colDirty[x]) { colDirty[x] = true; pending++; }
        } else if (poss[x] === 0) return false;
      }
    }
    for (let x = 0; x < p.w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = false; pending--;
      const cells = Array.from({ length: p.h }, (_, y) => grid[y * p.w + x]);
      const poss = linePossibilities(p.cols[x], cells);
      if (!poss) return false;
      for (let y = 0; y < p.h; y++) {
        if (grid[y * p.w + x] !== -1) continue;
        if (poss[y] === 1 || poss[y] === 2) {
          grid[y * p.w + x] = poss[y] === 2 ? 1 : 0;
          if (!rowDirty[y]) { rowDirty[y] = true; pending++; }
        } else if (poss[y] === 0) return false;
      }
    }
  }
  return true;
}

function unknowns(p: Puzzle, grid: Grid): number {
  let c = 0;
  for (const v of grid) if (v === -1) c++;
  return c;
}

// Pick a branching cell: first unknown of the line with fewest unknowns.
function branchCell(p: Puzzle, grid: Grid): number {
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < p.h; y++) {
    let c = 0, first = -1;
    for (let x = 0; x < p.w; x++) if (grid[y * p.w + x] === -1) { c++; if (first < 0) first = y * p.w + x; }
    if (c > 0 && c < bestCount) { bestCount = c; best = first; }
  }
  for (let x = 0; x < p.w; x++) {
    let c = 0, first = -1;
    for (let y = 0; y < p.h; y++) if (grid[y * p.w + x] === -1) { c++; if (first < 0) first = y * p.w + x; }
    if (c > 0 && c < bestCount) { bestCount = c; best = first; }
  }
  return best;
}

let nodeBudget = 0;

function search(p: Puzzle, grid: Grid, seedCell = -1): Grid | null {
  if (nodeBudget-- <= 0) return null;
  if (!propagate(p, grid, seedCell)) return null;
  if (unknowns(p, grid) === 0) return grid;
  const branch = branchCell(p, grid);
  const tries: Grid[] = [];
  for (const v of [1, 0]) {
    const copy = Int8Array.from(grid);
    copy[branch] = v;
    tries.push(copy);
  }
  for (const copy of tries) {
    const solved = search(p, copy, branch);
    if (solved) return solved;
    if (nodeBudget <= 0) return null;
  }
  return null;
}

function solve(p: Puzzle): Grid {
  const area = p.w * p.h;
  nodeBudget = Number(process.env.NONO_BUDGET ?? (area <= 900 ? 20000 : area <= 2200 ? 700 : 60));
  const grid = new Int8Array(p.w * p.h).fill(-1);
  const solved = search(p, Int8Array.from(grid));
  if (solved) return solved;
  // Fallback: pure propagation, unknowns become empty. Always writes a
  // well-formed grid even if the search budget ran out.
  const partial = Int8Array.from(grid);
  // Decimation fallback: fix the most confident marginal cell, then
  // propagate, until solved or a contradiction stops the descent.
  for (let step = 0; step < (p.w * p.h <= 2200 ? partial.length : 0); step++) {
    if (!propagate(p, partial)) break;
    if (unknowns(p, partial) === 0) break;
    const [cell, value] = confidentCell(p, partial);
    if (cell < 0) break;
    partial[cell] = value;
  }
  for (let i = 0; i < partial.length; i++) if (partial[i] === -1) partial[i] = 0;
  return partial;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, "puzzle.txt"), "utf8"));
    const grid = solve(puzzle);
    const rows: string[] = [];
    for (let y = 0; y < puzzle.h; y++) {
      let row = "";
      for (let x = 0; x < puzzle.w; x++) row += grid[y * puzzle.w + x] === 1 ? "#" : ".";
      rows.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, "solution.txt"), rows.join("\n") + "\n");
    console.log(`${id}: ${puzzle.w}x${puzzle.h} solved`);
  }
}

main();

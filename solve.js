// solve.js — diff entry for the make.fun "Diff two texts faster" bounty.
// One JSON string per case: the makefun-diff 1.0.0 patch for {old, new}.
// The fast path is a small WebAssembly core (diff.wasm) implementing an
// anchor + exact-Myers diff; a dependency-free JS fallback covers any case
// the WASM core declines (it returns -1 then). Deterministic, no caching
// across cases, no network, no I/O beyond reading diff.wasm once.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const wasmBytes = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'diff.wasm'));

let wasm = null;

/** Instantiate the WASM core (once). main.ts awaits this before any case. */
export async function ensureInit() {
  if (wasm) return wasm;
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: {
      abort() { throw new Error('diff.wasm: unreachable'); },
    },
  });
  wasm = instance.exports;
  return wasm;
}

/** A fresh view of the WASM memory (memory can grow between calls). */
function u8() {
  return new Uint8Array(wasm.memory.buffer);
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/**
 * String contract: run({old, new}) -> the patch as a string.
 * Accepts strings or Uint8Arrays for old/new. Falls back to the JS diff
 * when the WASM core declines the case.
 */
export function run(input) {
  if (!wasm) throw new Error('solve.js: ensureInit() not called');
  const oldStr = typeof input.old === 'string' ? input.old : textDecoder.decode(input.old);
  const newStr = typeof input.new === 'string' ? input.new : textDecoder.decode(input.new);
  const a = textEncoder.encode(oldStr);
  const b = textEncoder.encode(newStr);
  const total = a.length + b.length;
  const base = wasm.reserveScratch(total);
  const mem = u8();
  mem.set(a, base);
  mem.set(b, base + a.length);
  const len = wasm.diffCase(base, a.length, base + a.length, b.length, 1, 0);
  if (len < 0) return jsDiff(oldStr, newStr);
  return textDecoder.decode(u8().subarray(wasm.outPtr(), wasm.outPtr() + len));
}

/**
 * Escaped-span contract for main.ts's fast path: the old/new spans already
 * sit in WASM memory at (aPtr, aLen) / (bPtr, bLen) as raw JSON string
 * contents. Writes the JSON-escaped patch into the WASM output buffer and
 * returns its length, or -1 when the core declines the case.
 */
export function diffEscaped(aPtr, aLen, bPtr, bLen) {
  if (!wasm) throw new Error('solve.js: ensureInit() not called');
  return wasm.diffCase(aPtr, aLen, bPtr, bLen, 0, 1);
}

/** Copy the last patch the WASM core wrote (length len) out of its memory. */
export function outBytes(len) {
  const mem = u8();
  return mem.slice(wasm.outPtr(), wasm.outPtr() + len);
}

/** A fresh writable view of the WASM memory (memory never grows here: the
 * module is built with initialMemory == maximumMemory, so a view stays
 * valid; callers that copy into it re-fetch per case to be safe). */
export function memView() {
  if (!wasm) throw new Error('solve.js: ensureInit() not called');
  return u8();
}

/** Reserve room for n bytes in the WASM input buffer; returns its pointer. */
export function reserveInput(n) {
  if (!wasm) throw new Error('solve.js: ensureInit() not called');
  return wasm.reserveInput(n);
}

/** Reserve room for n bytes in the WASM scratch buffer; returns its pointer. */
export function reserveScratch(n) {
  if (!wasm) throw new Error('solve.js: ensureInit() not called');
  return wasm.reserveScratch(n);
}

// ------------------------------------------------------------------ JS fallback
// Exact makefun-diff 1.0.0 in plain JS (no anchors, no shortcuts): V-array
// Myers with the reference's tie-break and end guards, then the reference
// patch builder. Only used when the WASM core declines a case.

function splitLinesJS(s) {
  if (s === '') return [];
  const lines = [];
  let start = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\n') { lines.push(s.slice(start, i + 1)); start = i + 1; }
  }
  if (start < s.length) lines.push(s.slice(start));
  return lines;
}

function myersRuns(A, B) {
  const KEEP = 0, DEL = 1, INS = 2;
  const n = A.length, m = B.length;
  if (n === 0 && m === 0) return [];
  if (n === 0) return [{ kind: INS, count: m }];
  if (m === 0) return [{ kind: DEL, count: n }];
  const Vs = [], came = [];
  const snake = (x, y) => {
    while (x < n && y < m && A[x] === B[y]) { x++; y++; }
    return x;
  };
  const v0 = new Int32Array(1);
  v0[0] = snake(0, 0);
  Vs.push(v0);
  came.push(new Uint8Array(1));
  if (v0[0] === n && v0[0] === m) return [{ kind: KEEP, count: n }];
  const maxD = n + m;
  let foundD = -1, foundK = 0;
  for (let d = 1; d <= maxD; d++) {
    const prev = Vs[d - 1];
    const cur = new Int32Array(2 * d + 1);
    const cc = new Uint8Array(2 * d + 1);
    cur.fill(-1);
    let done = false;
    for (let k = -d; k <= d; k += 2) {
      const idx = k + d;
      // removePath = prev diagonal k-1; addPath = k+1; out-of-range absent.
      const remX = k - 1 >= -(d - 1) ? prev[k + d - 2] : -1;
      const addX = k + 1 <= d - 1 ? prev[k + d] : -1;
      // V stores counts consumed: deletion consumes old line remX (needs
      // remX < n, lands at remX+1); insertion consumes new line addX-k-1
      // (needs addX-k-1 < m, lands at the same x).
      const canRemove = remX >= 0 && remX < n;
      const canAdd = addX >= 0 && addX - k - 1 < m;
      if (!canRemove && !canAdd) continue;
      const byDel = canRemove ? remX + 1 : -2;
      const byIns = canAdd ? addX : -2;
      let x;
      if (byDel >= byIns) { x = byDel; cc[idx] = 1; }
      else { x = byIns; cc[idx] = 2; }
      const y = x - k;
      x = snake(x, y);
      cur[idx] = x;
      if (x === n && x - k === m) { foundD = d; foundK = k; done = true; break; }
    }
    Vs.push(cur);
    came.push(cc);
    if (done) break;
  }
  if (foundD < 0) throw new Error('myersRuns: no path');
  const segs = [];
  let d = foundD, k = foundK, x = Vs[d][k + d];
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = segs[segs.length - 1];
    if (last && last.kind === kind) last.count += count;
    else segs.push({ kind, count });
  };
  while (d > 0) {
    const prev = Vs[d - 1];
    const c = came[d][k + d];
    let xEdit, prevK;
    if (c === 1) { xEdit = prev[k + d - 2] + 1; prevK = k - 1; }
    else { xEdit = prev[k + d]; prevK = k + 1; }
    push(KEEP, x - xEdit);
    push(c === 1 ? DEL : INS, 1);
    x = c === 1 ? prev[k + d - 2] : prev[k + d];
    k = prevK;
    d -= 1;
  }
  push(KEEP, x);
  segs.reverse();
  return segs;
}

function buildPatch(A, B, runs) {
  const CONTEXT = 3;
  const changes = [];
  let o = 0, p = 0, deleted = 0, inserted = 0;
  for (const r of runs) {
    if (r.kind === 0) { o += r.count; p += r.count; continue; }
    const last = changes[changes.length - 1];
    if (!last || last.o + last.dels !== o || last.p + last.ins !== p) {
      changes.push({ o, p, dels: 0, ins: 0 });
    }
    const c = changes[changes.length - 1];
    if (r.kind === 1) { c.dels += r.count; o += r.count; deleted += r.count; }
    else { c.ins += r.count; p += r.count; inserted += r.count; }
  }
  const hunks = [];
  for (const c of changes) {
    const last = hunks[hunks.length - 1];
    if (last && c.o - (last[last.length - 1].o + last[last.length - 1].dels) <= 2 * CONTEXT) last.push(c);
    else hunks.push([c]);
  }
  let out = `makefun-diff/1 old=${A.length} new=${B.length} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`;
  const line = (op, arr, k) => {
    const s = arr[k];
    const bare = k === arr.length - 1 && !s.endsWith('\n');
    return op + s + (bare ? '\n%\n' : '');
  };
  for (const h of hunks) {
    const first = h[0], last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, A.length - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out += `@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`;
    let at = oldStart;
    for (const c of h) {
      while (at < c.o) { out += line('=', A, at); at += 1; }
      for (let t = 0; t < c.dels; t++) out += line('-', A, c.o + t);
      for (let t = 0; t < c.ins; t++) out += line('+', B, c.p + t);
      at = c.o + c.dels;
    }
    while (at < oldEnd) { out += line('=', A, at); at += 1; }
  }
  return out;
}

function jsDiff(oldStr, newStr) {
  const A = splitLinesJS(oldStr);
  const B = splitLinesJS(newStr);
  return buildPatch(A, B, myersRuns(A, B));
}

// ------------------------------------------------------------------ input copy
// main.ts's fast path no longer copies the whole cases.json: it copies each
// case's two spans into one fixed scratch window (reserveScratch, sized to
// the biggest case) whose pages fault once and stay warm. writeInput stays
// for any caller that wants the whole buffer in at once.
/** Copy a whole input buffer into WASM memory; returns its base pointer. */
export function writeInput(buf) {
  if (!wasm) throw new Error('solve.js: ensureInit() not called');
  const base = wasm.reserveInput(buf.length);
  u8().set(buf, base);
  return base;
}

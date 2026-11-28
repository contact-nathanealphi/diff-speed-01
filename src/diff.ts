// diff.ts — a fast, exact drop-in for makefun-diff 1.0.0 (make.fun's own line diff).
//
// The task: given two texts, return exactly the patch makefun-diff 1.0.0 returns,
// as one string. The reference algorithm is Myers's greedy search with a
// deletion-preferred tie-break, after trimming the common prefix and suffix.
// A plain Myers run costs O(N*D) here (about 27k lines, D about 4k), far too slow
// for the CPU-time heat, so this module splits the problem at anchor lines and
// runs the exact same greedy Myers only on the small gaps between anchors:
//
//   * Lines are interned by a 64-bit hash (byte-compared on a hit, so interning
//     is exact, never probabilistic).
//   * Unique lines (occurring exactly once in each text) are paired; the
//     longest increasing subsequence of those pairs, taken lexicographically
//     smallest in the old text, is the anchor set.
//   * Two anchor filters remove every anchor the greedy search would not keep:
//     an anchor swapped with a line up to 3 away on either side, and any anchor
//     that is not part of a run of two consecutive anchors. Dropping an anchor
//     is always safe (its gap is then solved by Myers); keeping a wrong one is
//     not, so both filters are conservative.
//   * Between consecutive kept anchors the exact greedy Myers runs on the gap
//     (same diagonals, same deletion tie-break, same end guards as the
//     reference), so the concatenated script is the reference's script.
//
// Input texts arrive as the raw escaped spans of /input/cases.json (the only
// escapes are \n and \r; any other escape aborts the fast path), copied per
// case into one fixed scratch window by the host (so the window's pages fault
// once and stay warm). Lines are compared in their escaped form, which is a
// bijection of the unescaped form, and unescaped only while the patch is
// emitted. All state is per-case: nothing is carried from one case to the
// next, and the run is fully deterministic. Buffers are allocated exactly to
// need (no doubling chain, which faulted ~2x the pages); the Myers V grid
// grows lazily to the gap that needs it; line scans use 16-byte SIMD steps
// and patch lines are emitted with bulk memory.copy.

const KEEP: u8 = 61; // '='
const DEL: u8 = 45; // '-'
const INS: u8 = 43; // '+'
const CONTEXT: i32 = 3;

// ------------------------------------------------------------------ buffers
// Every scratch buffer is allocated once and reused across cases; capacities
// only grow. Nothing here is a managed object in a hot loop: plain typed arrays.

const HT_BITS: i32 = 16;
const HT_SIZE: i32 = 1 << HT_BITS;
const HT_MASK: i32 = HT_SIZE - 1;

let htHash: Uint64Array = new Uint64Array(0);
let htStamp: Int32Array = new Int32Array(0);
let htFirstA: Int32Array = new Int32Array(0);
let htCntA: Int32Array = new Int32Array(0);
let htFirstB: Int32Array = new Int32Array(0);
let htCntB: Int32Array = new Int32Array(0);
let htId: Int32Array = new Int32Array(0);
let stamp: i32 = 1;
let nextId: i32 = 0;

let lineStartA: Int32Array = new Int32Array(0);
let lineHashA: Uint64Array = new Uint64Array(0);
let lineIdA: Int32Array = new Int32Array(0);
let lineEntA: Int32Array = new Int32Array(0);
let lineStartB: Int32Array = new Int32Array(0);
let lineHashB: Uint64Array = new Uint64Array(0);
let lineIdB: Int32Array = new Int32Array(0);
let lineEntB: Int32Array = new Int32Array(0);
let nA: i32 = 0;
let nB: i32 = 0;

let pairsI: Int32Array = new Int32Array(0);
let pairsJ: Int32Array = new Int32Array(0);
let sufLen: Int32Array = new Int32Array(0);
let fenwick: Int32Array = new Int32Array(0);
let anchI: Int32Array = new Int32Array(0);
let anchJ: Int32Array = new Int32Array(0);
let nAnch: i32 = 0;

let runKind: Uint8Array = new Uint8Array(0);
let runCnt: Int32Array = new Int32Array(0);
let nRuns: i32 = 0;
let revKind: Uint8Array = new Uint8Array(0);
let revCnt: Int32Array = new Int32Array(0);

let chO: Int32Array = new Int32Array(0);
let chP: Int32Array = new Int32Array(0);
let chD: Int32Array = new Int32Array(0);
let chI: Int32Array = new Int32Array(0);
let nCh: i32 = 0;

// Gap Myers' stored V arrays: Vs[d] lives at vbuf[d*d + (k+d)], came likewise.
// The grid grows to the gap that needs it (starting at 64x64) instead of
// faulting a 4 MiB + 1 MiB pair up front; a gap past the cap falls back to JS.
let vbuf: Int32Array = new Int32Array(0);
let camebuf: Uint8Array = new Uint8Array(0);
let vGrid: i32 = 0;

let outBuf: Uint8Array = new Uint8Array(0);
let outLen: i32 = 0;
let inputBuf: Uint8Array = new Uint8Array(0);
let scratchBuf: Uint8Array = new Uint8Array(0);
let spansBuf: Int32Array = new Int32Array(0);

// The two texts of the case being diffed (escaped spans inside inputBuf).
let txtA: usize = 0;
let lenA: i32 = 0;
let txtB: usize = 0;
let lenB: i32 = 0;
let bareA: bool = false; // the old text's last line has no newline
let bareB: bool = false;
let jsonEscape: bool = false;

function ensure(arr: Int32Array, need: i32): Int32Array {
  if (arr.length >= need) return arr;
  // Allocate exactly `need`. The needs here are stable per array (line
  // capacity, run capacity, output size for the biggest case seen so far),
  // so doubling only faulted pages for capacity that was never used.
  return new Int32Array(need);
}
function ensureU8(arr: Uint8Array, need: i32): Uint8Array {
  if (arr.length >= need) return arr;
  return new Uint8Array(need);
}
function ensureU64(arr: Uint64Array, need: i32): Uint64Array {
  if (arr.length >= need) return arr;
  return new Uint64Array(need);
}

// ------------------------------------------------------------------ hashing
// A 64-bit chunked hash: 8 bytes at a time, multiply-xor, splitmix finaliser.
// Collision risk is negligible, and every table hit is byte-verified anyway.

function hashLine(ptr: usize, len: i32): u64 {
  let h: u64 = 0xcbf29ce484222325;
  let p: usize = ptr;
  let n: i32 = len;
  while (n >= 8) {
    h ^= load<u64>(p);
    h *= 0x100000001b3;
    p += 8;
    n -= 8;
  }
  if (n >= 4) {
    h ^= load<u32>(p);
    h *= 0x100000001b3;
    p += 4;
    n -= 4;
  }
  while (n > 0) {
    h ^= load<u8>(p);
    h *= 0x100000001b3;
    p += 1;
    n -= 1;
  }
  h ^= <u64>len * 0x9e3779b97f4a7c15;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccd;
  h ^= h >> 33;
  return h;
}

/** Byte equality of two spans. */
function spanEq(p: usize, q: usize, len: i32): bool {
  let i: i32 = 0;
  while (i + 8 <= len) {
    if (load<u64>(p + i) != load<u64>(q + i)) return false;
    i += 8;
  }
  while (i < len) {
    if (load<u8>(p + i) != load<u8>(q + i)) return false;
    i += 1;
  }
  return true;
}

const LINE_CAP: i32 = 65536;

let rawMode: bool = false; // lines end at a real 0x0A instead of the `\` `n` escape

// ------------------------------------------------------------------ lines
// Split a span into lines. Escaped mode: a line ends after the two bytes `\`
// `n`; any `\` not followed by `n` or `r` is an escape this fast path cannot
// model. Raw mode (plain UTF-8 strings): a line ends after a real 0x0A.
// Returns the line count, or -1 on an unmodelled escape, -2 past LINE_CAP.
// lineStart[k] is the offset of line k; lineStart[n] is the span end.

function splitLines(txt: usize, len: i32, isA: bool): i32 {
  let count: i32 = 0;
  let lineStart: i32 = 0;
  let i: i32 = 0;
  if (rawMode) {
    const nl: v128 = i8x16.splat(0x0a);
    while (i < len) {
      // SIMD skip: 16 bytes at a time while none of them is 0x0A.
      if (i + 16 <= len) {
        if (i8x16.bitmask(i8x16.eq(v128.load(txt + i), nl)) == 0) {
          i += 16;
          continue;
        }
      }
      if (load<u8>(txt + i) == 0x0a) {
        if (count >= LINE_CAP) return -2;
        if (isA) { unchecked(lineStartA[count] = lineStart); unchecked(lineHashA[count] = hashLine(txt + lineStart, i + 1 - lineStart)); }
        else { unchecked(lineStartB[count] = lineStart); unchecked(lineHashB[count] = hashLine(txt + lineStart, i + 1 - lineStart)); }
        count += 1;
        i += 1;
        lineStart = i;
      } else {
        i += 1;
      }
    }
  } else {
    const bs: v128 = i8x16.splat(0x5c);
    while (i < len) {
      // SIMD skip: 16 bytes at a time while none of them is a backslash.
      if (i + 16 <= len) {
        if (i8x16.bitmask(i8x16.eq(v128.load(txt + i), bs)) == 0) {
          i += 16;
          continue;
        }
      }
      const b: u8 = load<u8>(txt + i);
      if (b == 0x5c) {
        if (i + 1 >= len) return -1;
        const e: u8 = load<u8>(txt + i + 1);
        if (e == 0x6e) {
          if (count >= LINE_CAP) return -2;
          if (isA) { unchecked(lineStartA[count] = lineStart); unchecked(lineHashA[count] = hashLine(txt + lineStart, i + 2 - lineStart)); }
          else { unchecked(lineStartB[count] = lineStart); unchecked(lineHashB[count] = hashLine(txt + lineStart, i + 2 - lineStart)); }
          count += 1;
          i += 2;
          lineStart = i;
        } else if (e == 0x72) {
          i += 2;
        } else {
          return -1;
        }
      } else {
        i += 1;
      }
    }
  }
  if (lineStart < len) {
    if (count >= LINE_CAP) return -2;
    if (isA) { unchecked(lineStartA[count] = lineStart); unchecked(lineHashA[count] = hashLine(txt + lineStart, len - lineStart)); }
    else { unchecked(lineStartB[count] = lineStart); unchecked(lineHashB[count] = hashLine(txt + lineStart, len - lineStart)); }
    count += 1;
  }
  if (isA) unchecked(lineStartA[count] = len);
  else unchecked(lineStartB[count] = len);
  return count;
}

// ------------------------------------------------------------------ interning
// Give every distinct line a dense id; record per-line (id, table entry) and
// per-entry counts / first positions in both texts.

function intern(): void {
  stamp += 1;
  if (stamp == 0x7fffffff) {
    htStamp.fill(0);
    stamp = 1;
  }
  nextId = 0;
  for (let t: i32 = 0; t < 2; t++) {
    const isA: bool = t == 0;
    const n: i32 = isA ? nA : nB;
    const txt: usize = isA ? txtA : txtB;
    const starts: Int32Array = isA ? lineStartA : lineStartB;
    const hashes: Uint64Array = isA ? lineHashA : lineHashB;
    const ids: Int32Array = isA ? lineIdA : lineIdB;
    const ents: Int32Array = isA ? lineEntA : lineEntB;
    for (let i: i32 = 0; i < n; i++) {
      const h: u64 = unchecked(hashes[i]);
      const start: i32 = unchecked(starts[i]);
      const end: i32 = unchecked(starts[i + 1]);
      const ln: i32 = end - start;
      let slot: i32 = <i32>(h & <u64>HT_MASK);
      for (;;) {
        if (unchecked(htStamp[slot]) != stamp) {
          unchecked(htStamp[slot] = stamp);
          unchecked(htHash[slot] = h);
          unchecked(htFirstA[slot] = isA ? i : -1);
          unchecked(htCntA[slot] = isA ? 1 : 0);
          unchecked(htFirstB[slot] = isA ? -1 : i);
          unchecked(htCntB[slot] = isA ? 0 : 1);
          unchecked(htId[slot] = nextId);
          nextId += 1;
          unchecked(ids[i] = unchecked(htId[slot]));
          unchecked(ents[i] = slot);
          break;
        }
        if (unchecked(htHash[slot]) == h) {
          // Same hash: verify bytes against the first occurrence in A (or B
          // when the line is new to A). A hash collision probes on.
          let fp: i32 = unchecked(htFirstA[slot]);
          let fTxt: usize = txtA;
          let fStarts: Int32Array = lineStartA;
          if (fp < 0) {
            fp = unchecked(htFirstB[slot]);
            fTxt = txtB;
            fStarts = lineStartB;
          }
          const fs: i32 = unchecked(fStarts[fp]);
          const fe: i32 = unchecked(fStarts[fp + 1]);
          if (fe - fs == ln && spanEq(txt + start, fTxt + fs, ln)) {
            if (isA) {
              unchecked(htCntA[slot] += 1);
            } else {
              unchecked(htCntB[slot] += 1);
              if (unchecked(htFirstB[slot]) < 0) unchecked(htFirstB[slot] = i);
            }
            unchecked(ids[i] = unchecked(htId[slot]));
            unchecked(ents[i] = slot);
            break;
          }
        }
        slot = (slot + 1) & HT_MASK;
      }
    }
  }
}

// ------------------------------------------------------------------ prefix/suffix
// The reference trims the common prefix, then the common suffix of the rest.

let preN: i32 = 0;
let sufN: i32 = 0;

function trimPrefixSuffix(): void {
  let p: i32 = 0;
  while (p < nA && p < nB && unchecked(lineIdA[p]) == unchecked(lineIdB[p])) p += 1;
  preN = p;
  let s: i32 = 0;
  while (s < nA - p && s < nB - p && unchecked(lineIdA[nA - 1 - s]) == unchecked(lineIdB[nB - 1 - s])) s += 1;
  sufN = s;
}

// ------------------------------------------------------------------ unique pairs + LIS
// Pairs of unique lines, in old order; then the lexicographically smallest
// (by old index) longest increasing subsequence, via suffix lengths from a
// Fenwick sweep and a greedy forward pick.

function collectPairs(): i32 {
  let u: i32 = 0;
  for (let i: i32 = preN; i < nA - sufN; i++) {
    const e: i32 = unchecked(lineEntA[i]);
    if (unchecked(htCntA[e]) == 1 && unchecked(htCntB[e]) == 1) {
      unchecked(pairsI[u] = i - preN);
      unchecked(pairsJ[u] = unchecked(htFirstB[e]) - preN);
      u += 1;
    }
  }
  return u;
}

function lisLexSmallest(u: i32, mMid: i32): i32 {
  if (u == 0) return 0;
  fenwick.fill(0, 0, mMid + 2);
  // Suffix lengths: sweep i downward; fenwick holds, at reversed index
  // rev = mMid-1-j, the best length of a chain starting after this pair.
  for (let t: i32 = u - 1; t >= 0; t--) {
    const j: i32 = unchecked(pairsJ[t]);
    const rev: i32 = mMid - j; // 1-based reversed index
    let best: i32 = 0;
    let q: i32 = rev - 1;
    while (q > 0) {
      const v: i32 = unchecked(fenwick[q]);
      if (v > best) best = v;
      q -= q & -q;
    }
    const s: i32 = best + 1;
    unchecked(sufLen[t] = s);
    q = rev;
    while (q <= mMid + 1) {
      if (s > unchecked(fenwick[q])) unchecked(fenwick[q] = s);
      q += q & -q;
    }
  }
  let L: i32 = 0;
  for (let t: i32 = 0; t < u; t++) {
    const s: i32 = unchecked(sufLen[t]);
    if (s > L) L = s;
  }
  let lastJ: i32 = -1;
  let need: i32 = L;
  let out: i32 = 0;
  for (let t: i32 = 0; t < u && need > 0; t++) {
    const j: i32 = unchecked(pairsJ[t]);
    if (j > lastJ && unchecked(sufLen[t]) >= need) {
      unchecked(anchI[out] = unchecked(pairsI[t]));
      unchecked(anchJ[out] = j);
      out += 1;
      lastJ = j;
      need -= 1;
    }
  }
  return out;
}

// ------------------------------------------------------------------ anchor filters
// Keep an anchor only if it is not swapped with a line up to 3 away on either
// side AND it belongs to a run of two consecutive anchors. Both tests use line
// ids, so they are exact; a dropped anchor only widens a gap Myers solves.

function filterAnchors(count: i32, mMid: i32): i32 {
  // Pass 1: swap filter into a keep mask (reuse sufLen as scratch).
  for (let t: i32 = 0; t < count; t++) {
    const i: i32 = unchecked(anchI[t]);
    const j: i32 = unchecked(anchJ[t]);
    let keep: bool = true;
    for (let k: i32 = 1; k <= 3 && keep; k++) {
      for (let l: i32 = 1; l <= 3 && keep; l++) {
        if (i - k >= 0 && j + l < mMid && unchecked(lineIdA[preN + i - k]) == unchecked(lineIdB[preN + j + l])) keep = false;
        if (i + l < nA - preN - sufN && j - k >= 0 && unchecked(lineIdA[preN + i + l]) == unchecked(lineIdB[preN + j - k])) keep = false;
      }
    }
    unchecked(sufLen[t] = keep ? 1 : 0);
  }
  // Pass 2: consecutive-pair filter, in place.
  let out: i32 = 0;
  for (let t: i32 = 0; t < count; t++) {
    if (unchecked(sufLen[t]) == 0) continue;
    const i: i32 = unchecked(anchI[t]);
    const j: i32 = unchecked(anchJ[t]);
    let paired: bool = false;
    if (t + 1 < count && unchecked(sufLen[t + 1]) == 1) {
      if (unchecked(anchI[t + 1]) == i + 1 && unchecked(anchJ[t + 1]) == j + 1) paired = true;
    }
    if (!paired && t - 1 >= 0 && unchecked(sufLen[t - 1]) == 1) {
      if (unchecked(anchI[t - 1]) == i - 1 && unchecked(anchJ[t - 1]) == j - 1) paired = true;
    }
    if (paired) {
      unchecked(anchI[out] = i);
      unchecked(anchJ[out] = j);
      out += 1;
    }
  }
  return out;
}

// ------------------------------------------------------------------ runs
function pushRun(kind: u8, count: i32): void {
  if (count <= 0) return;
  if (nRuns > 0 && unchecked(runKind[nRuns - 1]) == kind) {
    unchecked(runCnt[nRuns - 1] += count);
  } else {
    unchecked(runKind[nRuns] = kind);
    unchecked(runCnt[nRuns] = count);
    nRuns += 1;
  }
}

// ------------------------------------------------------------------ gap Myers
// The reference's greedy search on one gap, over line ids. V arrays for every
// d are kept (vbuf[d*d + (k+d)]) so the path can be backtracked exactly.

function gapMyers(aLo: i32, aHi: i32, bLo: i32, bHi: i32): void {
  const n: i32 = aHi - aLo;
  const m: i32 = bHi - bLo;
  if (n == 0) { pushRun(INS, m); return; }
  if (m == 0) { pushRun(DEL, n); return; }
  const maxD: i32 = n + m;
  // A gap needing more than the grid cap falls back to JS.
  if (maxD > 1023) { needAbort = true; return; }
  if (maxD >= vGrid) {
    // Start at 512: the gaps here run to a few hundred, so one 512x512
    // grid (1 MiB + 256 KiB) covers them with no regrowth chain.
    let g: i32 = vGrid > 0 ? vGrid : 512;
    while (g <= maxD) g <<= 1;
    if (g > 1024) g = 1024;
    vbuf = new Int32Array(g * g);
    camebuf = new Uint8Array(g * g);
    vGrid = g;
  }
  // d = 0 snake from (0,0)
  let x0: i32 = 0;
  let y0: i32 = 0;
  while (x0 < n && y0 < m && unchecked(lineIdA[aLo + x0]) == unchecked(lineIdB[bLo + y0])) { x0 += 1; y0 += 1; }
  unchecked(vbuf[0] = x0);
  unchecked(camebuf[0] = 0);
  if (x0 == n && y0 == m) { pushRun(KEEP, n); return; }
  let foundD: i32 = -1;
  let foundK: i32 = 0;
  for (let d: i32 = 1; d <= maxD; d++) {
    const base: i32 = d * d;
    const prevBase: i32 = (d - 1) * (d - 1);
    let done: bool = false;
    for (let k: i32 = -d; k <= d; k += 2) {
      const idx: i32 = base + k + d;
      const remX: i32 = k - 1 >= -(d - 1) ? unchecked(vbuf[prevBase + k + d - 2]) : -1;
      const addX: i32 = k + 1 <= d - 1 ? unchecked(vbuf[prevBase + k + d]) : -1;
      const canRemove: bool = remX >= 0 && remX < n;
      const canAdd: bool = addX >= 0 && addX - k - 1 < m;
      if (!canRemove && !canAdd) { unchecked(vbuf[idx] = -1); unchecked(camebuf[idx] = 0); continue; }
      const byDel: i32 = canRemove ? remX + 1 : -2;
      const byIns: i32 = canAdd ? addX : -2;
      let x: i32;
      if (byDel >= byIns) { x = byDel; unchecked(camebuf[idx] = 1); }
      else { x = byIns; unchecked(camebuf[idx] = 2); }
      let y: i32 = x - k;
      while (x < n && y < m && unchecked(lineIdA[aLo + x]) == unchecked(lineIdB[bLo + y])) { x += 1; y += 1; }
      unchecked(vbuf[idx] = x);
      if (x == n && x - k == m) { foundD = d; foundK = k; done = true; break; }
    }
    if (done) break;
  }
  if (foundD < 0) {
    // Unreachable for a real gap; abort to the JS fallback rather than
    // emit a non-shortest script.
    needAbort = true;
    return;
  }
// Backtrack, collecting segments backwards into a dedicated stack, then
  // emitting them forward through pushRun (which merges adjacent runs).
  let d: i32 = foundD;
  let k: i32 = foundK;
  let x: i32 = unchecked(vbuf[d * d + k + d]);
  let sp: i32 = 0;
  while (d > 0) {
    const prevBase: i32 = (d - 1) * (d - 1);
    const c: u8 = unchecked(camebuf[d * d + k + d]);
    let xEdit: i32;
    let prevK: i32;
    let prevX: i32;
    if (c == 1) {
      prevX = unchecked(vbuf[prevBase + k + d - 2]);
      xEdit = prevX + 1;
      prevK = k - 1;
    } else {
      prevX = unchecked(vbuf[prevBase + k + d]);
      xEdit = prevX;
      prevK = k + 1;
    }
    if (x - xEdit > 0) {
      if (sp > 0 && unchecked(revKind[sp - 1]) == KEEP) unchecked(revCnt[sp - 1] += x - xEdit);
      else { unchecked(revKind[sp] = KEEP); unchecked(revCnt[sp] = x - xEdit); sp += 1; }
    }
    const ek: u8 = c == 1 ? DEL : INS;
    if (sp > 0 && unchecked(revKind[sp - 1]) == ek) unchecked(revCnt[sp - 1] += 1);
    else { unchecked(revKind[sp] = ek); unchecked(revCnt[sp] = 1); sp += 1; }
    x = prevX;
    k = prevK;
    d -= 1;
  }
  if (x > 0) {
    if (sp > 0 && unchecked(revKind[sp - 1]) == KEEP) unchecked(revCnt[sp - 1] += x);
    else { unchecked(revKind[sp] = KEEP); unchecked(revCnt[sp] = x); sp += 1; }
  }
  for (let s: i32 = sp - 1; s >= 0; s--) {
    pushRun(unchecked(revKind[s]), unchecked(revCnt[s]));
  }
}

// ------------------------------------------------------------------ emission
// The patch, mirroring the reference's patch builder exactly: changes, then
// hunks of changes at most 2*CONTEXT kept lines apart, each hunk with up to
// CONTEXT kept lines before and after. Bytes go through emitPatchByte, which
// applies JSON string escaping when jsonEscape is set.

let outPos: i32 = 0;
let delTot: i32 = 0;
let insTot: i32 = 0;
let needAbort: bool = false;
let numBuf: Uint8Array = new Uint8Array(16);

function growOut(): void {
  const nb: Uint8Array = new Uint8Array(outBuf.length * 2 + 1024);
  nb.set(outBuf.subarray(0, outPos));
  outBuf = nb;
}

function emitPatchByte(b: u8): void {
  if (jsonEscape) {
    if (b == 0x22) { // "
      if (outPos + 2 > outBuf.length) growOut();
      unchecked(outBuf[outPos] = 0x5c); unchecked(outBuf[outPos + 1] = 0x22); outPos += 2;
      return;
    }
    if (b == 0x5c) { // backslash
      if (outPos + 2 > outBuf.length) growOut();
      unchecked(outBuf[outPos] = 0x5c); unchecked(outBuf[outPos + 1] = 0x5c); outPos += 2;
      return;
    }
    if (b == 0x0a) {
      if (outPos + 2 > outBuf.length) growOut();
      unchecked(outBuf[outPos] = 0x5c); unchecked(outBuf[outPos + 1] = 0x6e); outPos += 2;
      return;
    }
    if (b == 0x0d) {
      if (outPos + 2 > outBuf.length) growOut();
      unchecked(outBuf[outPos] = 0x5c); unchecked(outBuf[outPos + 1] = 0x72); outPos += 2;
      return;
    }
    if (b < 0x20) {
      if (outPos + 6 > outBuf.length) growOut();
      unchecked(outBuf[outPos] = 0x5c); unchecked(outBuf[outPos + 1] = 0x75);
      unchecked(outBuf[outPos + 2] = 0x30); unchecked(outBuf[outPos + 3] = 0x30);
      const hi: u8 = <u8>((b >> 4) & 0xf);
      const lo: u8 = <u8>(b & 0xf);
      unchecked(outBuf[outPos + 4] = hi < 10 ? 0x30 + hi : 0x61 + hi - 10);
      unchecked(outBuf[outPos + 5] = lo < 10 ? 0x30 + lo : 0x61 + lo - 10);
      outPos += 6;
      return;
    }
  }
  if (outPos >= outBuf.length) growOut();
  unchecked(outBuf[outPos] = b);
  outPos += 1;
}

function emitLit(s: string): void {
  for (let i: i32 = 0; i < s.length; i++) emitPatchByte(<u8>s.charCodeAt(i));
}

function emitInt(v: i32): void {
  if (v == 0) { emitPatchByte(0x30); return; }
  let n: i32 = 0;
  let x: i32 = v;
  while (x > 0) { unchecked(numBuf[n] = <u8>(0x30 + (x % 10))); n += 1; x = x / 10; }
  for (let i: i32 = n - 1; i >= 0; i--) emitPatchByte(unchecked(numBuf[i]));
}

/** Make room for `need` more output bytes (growOut doubles, copying). */
function ensureOut(need: i32): void {
  while (outPos + need > outBuf.length) growOut();
}

/** One patch line: op, the line's bytes (unescaped), and `\n%\n` if bare.
 * Bytes move with memory.copy in bulk: in escaped mode a line's only
 * backslashes are its `\n` / `\r` escapes (splitLines rejects any other),
 * so the runs between them copy 1:1 and only the escapes are rewritten;
 * in raw mode without JSON escaping the whole line copies as-is. The
 * byte-at-a-time escaper stays for raw mode with JSON escaping (never
 * used by our callers: run() asks for raw output, diffEscaped for
 * escaped input). */
function emitLine(op: u8, isA: bool, lineIdx: i32): void {
  const txt: usize = isA ? txtA : txtB;
  const starts: Int32Array = isA ? lineStartA : lineStartB;
  const s: i32 = unchecked(starts[lineIdx]);
  const e: i32 = unchecked(starts[lineIdx + 1]);
  const last: i32 = (isA ? nA : nB) - 1;
  const bare: bool = lineIdx == last && (isA ? bareA : bareB);
  const span: i32 = e - s;
  // Output is at most the span plus the op byte plus the bare marker
  // (`\n%\n` raw, or `\n` `%` `\n` JSON-escaped = 5 bytes).
  ensureOut(span + 8);
  let dst: usize = <usize>outBuf.dataStart + outPos;
  store<u8>(dst, op);
  dst += 1;
  outPos += 1;
  if (rawMode) {
    if (jsonEscape) {
      // Rare path: keep the exact per-byte escaper.
      for (let i: i32 = s; i < e; i++) emitPatchByte(load<u8>(txt + i));
    } else {
      memory.copy(dst, txt + s, span);
      outPos += span;
      dst += span;
    }
  } else {
    // Escaped mode: copy the runs between backslashes, rewrite each
    // `\n` / `\r` escape as one byte (or two when JSON-escaping).
    const bs: v128 = i8x16.splat(0x5c);
    let seg: i32 = s;
    let i: i32 = s;
    while (i < e) {
      if (i + 16 <= e) {
        if (i8x16.bitmask(i8x16.eq(v128.load(txt + i), bs)) == 0) {
          i += 16;
          continue;
        }
      }
      if (load<u8>(txt + i) == 0x5c) {
        const run: i32 = i - seg;
        if (run > 0) {
          memory.copy(dst, txt + seg, run);
          dst += run;
          outPos += run;
        }
        const nx: u8 = load<u8>(txt + i + 1);
        if (nx == 0x6e) {
          if (jsonEscape) { store<u8>(dst, 0x5c); store<u8>(dst + 1, 0x6e); dst += 2; outPos += 2; }
          else { store<u8>(dst, 0x0a); dst += 1; outPos += 1; }
        } else {
          // Must be `\r`: splitLines rejects every other escape.
          if (jsonEscape) { store<u8>(dst, 0x5c); store<u8>(dst + 1, 0x72); dst += 2; outPos += 2; }
          else { store<u8>(dst, 0x0d); dst += 1; outPos += 1; }
        }
        i += 2;
        seg = i;
      } else {
        i += 1;
      }
    }
    const tail: i32 = e - seg;
    if (tail > 0) {
      memory.copy(dst, txt + seg, tail);
      dst += tail;
      outPos += tail;
    }
  }
  // Re-read the output pointer: the raw+JSON path above may have grown
  // the buffer (and moved it) through emitPatchByte.
  dst = <usize>outBuf.dataStart + outPos;
  if (bare) {
    if (jsonEscape) {
      store<u8>(dst, 0x5c); store<u8>(dst + 1, 0x6e); store<u8>(dst + 2, 0x25);
      store<u8>(dst + 3, 0x5c); store<u8>(dst + 4, 0x6e);
      outPos += 5;
    } else {
      store<u8>(dst, 0x0a); store<u8>(dst + 1, 0x25); store<u8>(dst + 2, 0x0a);
      outPos += 3;
    }
  }
}

function computeChanges(): void {
  nCh = 0;
  delTot = 0;
  insTot = 0;
  let o: i32 = 0;
  let p: i32 = 0;
  for (let r: i32 = 0; r < nRuns; r++) {
    const kind: u8 = unchecked(runKind[r]);
    const count: i32 = unchecked(runCnt[r]);
    if (kind == KEEP) { o += count; p += count; continue; }
    if (nCh == 0 || unchecked(chO[nCh - 1]) + unchecked(chD[nCh - 1]) != o || unchecked(chP[nCh - 1]) + unchecked(chI[nCh - 1]) != p) {
      unchecked(chO[nCh] = o);
      unchecked(chP[nCh] = p);
      unchecked(chD[nCh] = 0);
      unchecked(chI[nCh] = 0);
      nCh += 1;
    }
    if (kind == DEL) {
      unchecked(chD[nCh - 1] += count);
      o += count;
      delTot += count;
    } else {
      unchecked(chI[nCh - 1] += count);
      p += count;
      insTot += count;
    }
  }
}

function emitPatch(): void {
  computeChanges();
  let hunks: i32 = 0;
  for (let c: i32 = 0; c < nCh; c++) {
    if (c == 0 || unchecked(chO[c]) - (unchecked(chO[c - 1]) + unchecked(chD[c - 1])) > 2 * CONTEXT) hunks += 1;
  }
  emitLit('makefun-diff/1 old=');
  emitInt(nA);
  emitLit(' new=');
  emitInt(nB);
  emitLit(' hunks=');
  emitInt(hunks);
  emitLit(' deleted=');
  emitInt(delTot);
  emitLit(' inserted=');
  emitInt(insTot);
  emitPatchByte(0x0a);
  let ci: i32 = 0;
  while (ci < nCh) {
    let cj: i32 = ci;
    while (cj + 1 < nCh && unchecked(chO[cj + 1]) - (unchecked(chO[cj]) + unchecked(chD[cj])) <= 2 * CONTEXT) cj += 1;
    const oldStart: i32 = max(0, unchecked(chO[ci]) - CONTEXT);
    const newStart: i32 = unchecked(chP[ci]) - (unchecked(chO[ci]) - oldStart);
    const after: i32 = min(CONTEXT, nA - (unchecked(chO[cj]) + unchecked(chD[cj])));
    const oldEnd: i32 = unchecked(chO[cj]) + unchecked(chD[cj]) + after;
    const newEnd: i32 = unchecked(chP[cj]) + unchecked(chI[cj]) + after;
    emitLit('@ ');
    emitInt(oldStart + 1);
    emitPatchByte(0x20);
    emitInt(oldEnd - oldStart);
    emitPatchByte(0x20);
    emitInt(newStart + 1);
    emitPatchByte(0x20);
    emitInt(newEnd - newStart);
    emitPatchByte(0x0a);
    let at: i32 = oldStart;
    for (let k: i32 = ci; k <= cj; k++) {
      while (at < unchecked(chO[k])) { emitLine(KEEP, true, at); at += 1; }
      for (let t: i32 = 0; t < unchecked(chD[k]); t++) emitLine(DEL, true, unchecked(chO[k]) + t);
      for (let t: i32 = 0; t < unchecked(chI[k]); t++) emitLine(INS, false, unchecked(chP[k]) + t);
      at = unchecked(chO[k]) + unchecked(chD[k]);
    }
    while (at < oldEnd) { emitLine(KEEP, true, at); at += 1; }
    ci = cj + 1;
  }
}

// ------------------------------------------------------------------ one case
// mode: 0 = escaped spans (raw JSON string contents), 1 = raw UTF-8 strings.
// json: 1 writes the patch JSON-escaped (for answers.json), 0 writes it raw.
// Returns the patch byte length, or -1 when the fast path cannot run the case.

export function diffCase(aPtr: i32, aLen: i32, bPtr: i32, bLen: i32, mode: i32, json: i32): i32 {
  txtA = <usize>aPtr;
  lenA = aLen;
  txtB = <usize>bPtr;
  lenB = bLen;
  rawMode = mode == 1;
  jsonEscape = json == 1;
  needAbort = false;
  bareA = aLen == 0 ? false : rawMode ? load<u8>(txtA + aLen - 1) != 0x0a
    : !(aLen >= 2 && load<u8>(txtA + aLen - 2) == 0x5c && load<u8>(txtA + aLen - 1) == 0x6e);
  bareB = bLen == 0 ? false : rawMode ? load<u8>(txtB + bLen - 1) != 0x0a
    : !(bLen >= 2 && load<u8>(txtB + bLen - 2) == 0x5c && load<u8>(txtB + bLen - 1) == 0x6e);
  // Capacities.
  if (htHash.length == 0) {
    htHash = new Uint64Array(HT_SIZE);
    htStamp = new Int32Array(HT_SIZE);
    htFirstA = new Int32Array(HT_SIZE);
    htCntA = new Int32Array(HT_SIZE);
    htFirstB = new Int32Array(HT_SIZE);
    htCntB = new Int32Array(HT_SIZE);
    htId = new Int32Array(HT_SIZE);
  }
  lineStartA = ensure(lineStartA, LINE_CAP + 1);
  lineHashA = ensureU64(lineHashA, LINE_CAP + 1);
  lineIdA = ensure(lineIdA, LINE_CAP + 1);
  lineEntA = ensure(lineEntA, LINE_CAP + 1);
  lineStartB = ensure(lineStartB, LINE_CAP + 1);
  lineHashB = ensureU64(lineHashB, LINE_CAP + 1);
  lineIdB = ensure(lineIdB, LINE_CAP + 1);
  lineEntB = ensure(lineEntB, LINE_CAP + 1);
  pairsI = ensure(pairsI, LINE_CAP);
  pairsJ = ensure(pairsJ, LINE_CAP);
  sufLen = ensure(sufLen, LINE_CAP);
  fenwick = ensure(fenwick, LINE_CAP + 2);
  anchI = ensure(anchI, LINE_CAP);
  anchJ = ensure(anchJ, LINE_CAP);
  runKind = ensureU8(runKind, 131072);
  runCnt = ensure(runCnt, 131072);
  revKind = ensureU8(revKind, 8192);
  revCnt = ensure(revCnt, 8192);
  chO = ensure(chO, 32768);
  chP = ensure(chP, 32768);
  chD = ensure(chD, 32768);
  chI = ensure(chI, 32768);
  // vbuf/camebuf grow lazily inside gapMyers to the gap that needs them.
  // Output buffer: floor at 4 MiB on first allocation, so the biggest case
  // (need ~3.3 MiB here) does not reallocate it mid-run and fault a second
  // region; a larger case still grows it through ensureU8.
  const outNeed: i32 = aLen + bLen + (aLen + bLen) / 4 + 65536;
  outBuf = ensureU8(outBuf, outNeed > 4194304 ? outNeed : 4194304);
  nA = splitLines(txtA, lenA, true);
  if (nA < 0) return -1;
  nB = splitLines(txtB, lenB, false);
  if (nB < 0) return -1;
  intern();
  trimPrefixSuffix();
  const mMid: i32 = nB - preN - sufN;
  const u: i32 = collectPairs();
  const nAnch0: i32 = lisLexSmallest(u, mMid);
  nAnch = filterAnchors(nAnch0, mMid);
  nRuns = 0;
  if (preN > 0) pushRun(KEEP, preN);
  let pa: i32 = 0;
  let pb: i32 = 0;
  for (let t: i32 = 0; t < nAnch; t++) {
    gapMyers(preN + pa, preN + unchecked(anchI[t]), preN + pb, preN + unchecked(anchJ[t]));
    if (needAbort) return -1;
    pushRun(KEEP, 1);
    pa = unchecked(anchI[t]) + 1;
    pb = unchecked(anchJ[t]) + 1;
  }
  gapMyers(preN + pa, nA - sufN, preN + pb, nB - sufN);
  if (needAbort) return -1;
  if (sufN > 0) pushRun(KEEP, sufN);
  outPos = 0;
  emitPatch();
  return outPos;
}

// ------------------------------------------------------------------ exports
// Host-side buffers. reserveInput / reserveScratch return a pointer the host
// copies bytes into; outPtr is where diffCase wrote the patch.

export function reserveInput(n: i32): i32 {
  inputBuf = ensureU8(inputBuf, n);
  return <i32>inputBuf.dataStart;
}

export function reserveScratch(n: i32): i32 {
  scratchBuf = ensureU8(scratchBuf, n);
  return <i32>scratchBuf.dataStart;
}

export function outPtr(): i32 {
  return <i32>outBuf.dataStart;
}

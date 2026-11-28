// main.ts — entrypoint for the diff-speed entry. The harness runs
// `node /bot/main.ts` (Node 22). It reads /input/cases.json (a JSON array of
// {id, input}), answers each case alone, and writes /output/answers.json:
// a JSON array of the answers, one per case, in the cases' order.
// Outside a container MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR stand in
// for /input and /output.
//
// Speed path: cases.json is read as one buffer. Each case's old/new spans
// are found with Buffer.indexOf (a raw `"` never occurs inside a JSON
// string's contents, so the markers are unambiguous), copied per case into
// one fixed WASM scratch window, and answered there with the patch already
// JSON-escaped, so answers.json is assembled by concatenation — no
// JSON.parse of the 4 MB file and no per-case string round-trip. Any
// surprise in the layout, or any case the core declines, falls back to
// parsing the file and answering through solve.js's run().

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

// V8's incremental marking off, set before solve.js is imported so all of
// its work runs under it (the house baseline runs with the same flag, and
// an entry may tune V8's flags too).
setFlagsFromString('--no-incremental-marking');

const { run, diffEscaped, outBytes, reserveScratch, memView, ensureInit } = (await import(
  new URL('./solve.js', import.meta.url).href
)) as {
  run: (input: unknown) => string;
  diffEscaped: (aPtr: number, aLen: number, bPtr: number, bLen: number) => number;
  outBytes: (len: number) => Uint8Array;
  reserveScratch: (n: number) => number;
  memView: () => Uint8Array;
  ensureInit: () => Promise<unknown>;
};

await ensureInit();

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const casesBuf = readFileSync(join(INPUT_DIR, 'cases.json'));

// Markers for one case's spans inside the compact cases.json. A raw `"`
// never appears inside a JSON string's contents (quotes are `\"` there),
// so each marker can only occur at the field boundary it names.
const OLD_MARK = Buffer.from('"old":"');
const NEW_MARK = Buffer.from('","new":"');
const END_MARK = Buffer.from('"}}');

interface Span {
  oldStart: number;
  oldEnd: number;
  newStart: number;
  newEnd: number;
}

/** Locate every case's old/new spans, or return null if the layout differs. */
function findSpans(buf: Buffer): Span[] | null {
  const spans: Span[] = [];
  let pos = 0;
  for (;;) {
    const o = buf.indexOf(OLD_MARK, pos);
    if (o < 0) break;
    const n = buf.indexOf(NEW_MARK, o + OLD_MARK.length);
    if (n < 0) return null;
    const e = buf.indexOf(END_MARK, n + NEW_MARK.length);
    if (e < 0) return null;
    spans.push({
      oldStart: o + OLD_MARK.length,
      oldEnd: n,
      newStart: n + NEW_MARK.length,
      newEnd: e,
    });
    pos = e + END_MARK.length;
  }
  return spans;
}

/** Assemble answers.json from the already JSON-escaped patches. */
function assemble(escaped: Buffer[]): Buffer {
  const parts: Buffer[] = [Buffer.from('[')];
  for (let i = 0; i < escaped.length; i++) {
    if (i > 0) parts.push(Buffer.from(','));
    parts.push(Buffer.from('"'));
    parts.push(escaped[i]);
    parts.push(Buffer.from('"'));
  }
  parts.push(Buffer.from(']'));
  return Buffer.concat(parts);
}

// ------------------------------------------------------------------ main flow
// Try the fast path first; fall back to the parsed path on any surprise.

let wrote = false;
const spans = findSpans(casesBuf);
if (spans !== null && spans.length > 0) {
  // Sliding window: one scratch region sized to the biggest case's two
  // spans; each case's spans are copied into it (its pages fault once and
  // stay warm) instead of copying the whole 8.5 MB file into WASM memory.
  let winSize = 0;
  for (const s of spans) {
    const need = (s.oldEnd - s.oldStart) + (s.newEnd - s.newStart);
    if (need > winSize) winSize = need;
  }
  const win = reserveScratch(winSize);
  wrote = tryFastPath(spans, win);
}

if (!wrote) {
  // Parsed path: JSON.parse the file, answer each case with run(), stringify.
  const cases = JSON.parse(casesBuf.toString('utf8')) as { id: string; input: unknown }[];
  const answers: string[] = [];
  for (const c of cases) answers.push(run(c.input));
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, 'answers.json'), JSON.stringify(answers));
}

/** Fast path: answer every case from its spans, copied per case into the
 * scratch window (whose pages fault once, on the first case, and stay warm);
 * false if any case declines. */
function tryFastPath(spans: Span[], win: number): boolean {
  const escaped: Buffer[] = [];
  for (const s of spans) {
    const oldLen = s.oldEnd - s.oldStart;
    const newLen = s.newEnd - s.newStart;
    const mem = memView();
    mem.set(casesBuf.subarray(s.oldStart, s.oldEnd), win);
    mem.set(casesBuf.subarray(s.newStart, s.newEnd), win + oldLen);
    const len = diffEscaped(win, oldLen, win + oldLen, newLen);
    if (len < 0) return false;
    escaped.push(Buffer.from(outBytes(len)));
  }
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, 'answers.json'), assemble(escaped));
  return true;
}

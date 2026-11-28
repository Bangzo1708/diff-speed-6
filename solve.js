// diff-speed-01 r6: a fast drop-in for makefun-diff 1.0.0.
//
// The same patch, bit for bit, computed a different way: the reference walks
// Myers's search with a heap object per (d, k) and a linked list of run
// components; this one keeps the furthest-reached old position per diagonal in
// one flat Int32Array (one snapshot per d, for the walk back), so the hot loop
// is integer compares on a typed array and allocates nothing while it runs.
//
// Lines are compared without ever building "line + '\n'" strings: a text is
// split once on '\n' and a line is its part plus whether it carries a newline
// (only the last line of a text can lack one), so two lines are equal exactly
// when their parts are equal and their newline-ness matches.
//
// The search itself follows the reference's rule line by line: common prefix
// kept, then common suffix of what is left; between them Myers's greedy
// search from the first lines, keeping on each diagonal the path reaching
// furthest into the old text, taking the deletion when a deletion and an
// insertion reach the same point, never moving past either text's end, pruning
// no edge diagonal, and following every run of equal lines as far as it goes.
// The first path to reach both ends is the script.
//
// Positions below are "last consumed line index" (-1 = none), as the
// reference counts them: x in the old text, y = x - k in the new text on
// diagonal k. A snapshot of d holds V[k] for k = -d..d at flat[d*d + 2 + k + d]
// (the +2 leaves room so the k-1 read never indexes below zero). Each value
// is stored as W = V + 2, so a diagonal no path reached reads 0: a fresh
// typed array is already all zeros, and no slot ever needs filling. The
// slots a search reads are either written by its own previous step or never
// written by any step, so 0 stays the mark of "no path" across cases too.

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/** Edit distances here run near 4,000; room for 6,000 costs nothing but address space. */
const PRE_D = 6000;

/** One flat buffer for every snapshot, reused across cases, grown only past PRE_D. */
let flat = new Int32Array((PRE_D + 1) * (PRE_D + 1) + 4);

/** Grow the snapshot buffer so it holds dMax snapshots, keeping old contents. */
function ensureFlat(dMax) {
  const need = (dMax + 1) * (dMax + 1) + 4;
  if (need <= flat.length) return;
  let size = flat.length;
  while (size < need) size *= 2;
  const next = new Int32Array(size);
  next.set(flat);
  flat = next;
}

/**
 * The edit script of the middle slices, as runs [{ kind, count }] in order.
 * kind: 0 = keep, 1 = delete (an old line), 2 = insert (a new line).
 * ia/ib are the texts' lines interned to integer ids (equal lines share an
 * id), la/lb the index of a last line with no newline (-1 when the text ends
 * with one, or is empty), and the slices are [alo, ahi) and [blo, bhi) of
 * those ids. Integer ids make the snake test — run once per (d, k) — a single
 * int compare instead of a string compare.
 */
function myersRuns(ia, la, alo, ahi, ib, lb, blo, bhi) {
  const N = ahi - alo;
  const M = bhi - blo;
  if (N === 0 && M === 0) return [];

  // d = 0: the snake from (-1, -1). The line test is inlined (a call per
  // (d, k) would cost more than the loop body itself).
  let d = 0;
  let x = -1;
  let y = -1;
  while (x + 1 < N && y + 1 < M) {
    const ii = alo + x + 1;
    const jj = blo + y + 1;
    if (ia[ii] !== ib[jj] || (ii === la) !== (jj === lb)) break;
    x++;
    y++;
  }
  flat[2] = x + 2; // W_0[0] at flat[0*0 + 2 + 0]
  if (x + 1 >= N && y + 1 >= M) {
    return N > 0 ? [{ kind: 0, count: N }] : [];
  }

  const maxEdit = N + M;
  let D = -1;
  outer: for (d = 1; d <= maxEdit; d++) {
    // The snapshot of d lives at flat[d*d + 2 .. d*d + 2 + 2d]; grow before writing it.
    if ((d + 1) * (d + 1) + 4 > flat.length) ensureFlat(d);
    const F = flat;
    const off = d * d + 2;
    const offPrev = (d - 1) * (d - 1) + 2;
    // The two reads overlap: V_{d-1}[k+1] at this step is V_{d-1}[k-1] at the
    // next, so carry it forward and read once per step. rm/ad hold W values
    // (V + 2); 0 means no path. Deletion reaches V = rm - 1, insertion V = ad - 2.
    let ad = F[offPrev]; // W_{d-1}[-d+1], the k+1 source for k = -d
    let rm = 0; // W_{d-1}[-d-1] is past the edge: no path
    for (let k = -d, j = 0; k <= d; k += 2, j += 2) {
      const canR = rm !== 0 && rm - 1 < N;
      const canA = ad !== 0 && ad - k - 2 < M;
      if (!canR && !canA) {
        F[off + j] = 0;
      } else {
        // Deletion when it reaches at least as far into the old text.
        let nx;
        let ny;
        if (canR && (!canA || rm + 1 >= ad)) {
          nx = rm - 1;
          ny = nx - k;
        } else {
          nx = ad - 2;
          ny = nx - k;
        }
        while (nx + 1 < N && ny + 1 < M) {
          const ii = alo + nx + 1;
          const jj = blo + ny + 1;
          if (ia[ii] !== ib[jj] || (ii === la) !== (jj === lb)) break;
          nx++;
          ny++;
        }
        F[off + j] = nx + 2;
        if (nx + 1 >= N && ny + 1 >= M) {
          D = d;
          break outer;
        }
      }
      rm = ad;
      ad = F[offPrev + j + 2];
    }
  }
  if (D < 0) throw new Error('diff: the search ended without reaching both ends');

  // Walk back from (N-1, M-1), replaying the same choice at each d.
  const segs = []; // [kind, count], last first
  x = N - 1;
  y = M - 1;
  for (d = D; d >= 1; d--) {
    const k = x - y;
    const offPrev = (d - 1) * (d - 1) + 2;
    const rm = flat[offPrev + k + d - 2]; // W_{d-1}[k-1]
    const ad = flat[offPrev + k + d]; // W_{d-1}[k+1]
    const canR = rm !== 0 && rm - 1 < N;
    const canA = ad !== 0 && ad - k - 2 < M;
    let xEdit;
    let del;
    if (canR && (!canA || rm + 1 >= ad)) {
      del = true;
      xEdit = rm - 1;
    } else {
      del = false;
      xEdit = ad - 2;
    }
    const keep = x - xEdit;
    if (keep > 0) segs.push([0, keep]);
    if (del) {
      segs.push([1, 1]);
      x = rm - 2;
      y = rm - 2 - (k - 1);
    } else {
      segs.push([2, 1]);
      x = ad - 2;
      y = ad - 2 - (k + 1);
    }
  }
  // The d = 0 snake: from (-1, -1) to (x, y).
  if (x + 1 > 0) segs.push([0, x + 1]);

  // Reverse into forward order, merging runs of one kind.
  const runs = [];
  for (let i = segs.length - 1; i >= 0; i--) {
    const s = segs[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === s[0]) last.count += s[1];
    else runs.push({ kind: s[0], count: s[1] });
  }
  return runs;
}

/** A line as the patch writes it: op, the line, a newline, and "%" when it had none. */
function written(op, part, noNL) {
  return noNL ? `${op}${part}\n%\n` : `${op}${part}\n`;
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const pa = input.old.split('\n');
  const pb = input.new.split('\n');
  // Line counts: a trailing '' part is no line; a last part without '\n' is one.
  const na = input.old === '' ? 0 : pa.length - (input.old.endsWith('\n') ? 1 : 0);
  const nb = input.new === '' ? 0 : pb.length - (input.new.endsWith('\n') ? 1 : 0);
  // Index of a last line with no newline, or -1.
  const la = input.old !== '' && !input.old.endsWith('\n') ? na - 1 : -1;
  const lb = input.new !== '' && !input.new.endsWith('\n') ? nb - 1 : -1;

  // Intern each line's part to an integer id (one Map per case, so no case
  // shares anything with the next). Equal parts share an id; the newline-ness
  // is kept apart and checked with it, so id equality plus equal newline-ness
  // is exactly line equality.
  const ids = new Map();
  const ia = new Int32Array(na);
  for (let i = 0; i < na; i++) {
    const s = pa[i];
    let id = ids.get(s);
    if (id === undefined) {
      id = ids.size;
      ids.set(s, id);
    }
    ia[i] = id;
  }
  const ib = new Int32Array(nb);
  for (let i = 0; i < nb; i++) {
    const s = pb[i];
    let id = ids.get(s);
    if (id === undefined) {
      id = ids.size;
      ids.set(s, id);
    }
    ib[i] = id;
  }
  const eqLine = (i, j) => ia[i] === ib[j] && (i === la) === (j === lb);

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < na && prefix < nb && eqLine(prefix, prefix)) prefix++;
  let suffix = 0;
  while (suffix < na - prefix && suffix < nb - prefix && eqLine(na - 1 - suffix, nb - 1 - suffix)) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: 0, count: prefix });
  runs.push(...myersRuns(ia, la, prefix, na - suffix, ib, lb, prefix, nb - suffix));
  if (suffix > 0) runs.push({ kind: 0, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === 0) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === 1) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${na} new=${nb} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, na - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', pa[at], at === la));
      for (let i = 0; i < c.dels; i++) out.push(written('-', pa[c.o + i], c.o + i === la));
      for (let i = 0; i < c.ins; i++) out.push(written('+', pb[c.p + i], c.p + i === lb));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', pa[at], at === la));
  }
  return out.join('');
}

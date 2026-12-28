// The events of one run, and what they say about any cycle of it.
export const NONE = 0xffffffff;
const EXEC = ['issue', 'cycle', 'queue', 'text', 'line'];
const STREAM = ['cycle', 'row', 'stream', 'gap', 'value'];
const MEMORY = ['time', 'slice', 'addr', 'value'];
const DISPATCH = ['cycle', 'queue', 'line'];
const WAIT = ['from', 'to', 'queue', 'reason'];

/** Rows of little-endian u32 as one array per column, ordered by the column `by`. */
export function columns(bytes, names, by) {
  const n = names.length;
  const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
  const count = words.length / n;
  const key = names.indexOf(by);
  let order = null;
  for (let i = 1; i < count && !order; i++) {
    if (words[i * n + key] < words[(i - 1) * n + key]) {
      order = Uint32Array.from({ length: count }, (_, k) => k);
      order.sort((a, b) => words[a * n + key] - words[b * n + key] || a - b);
    }
  }
  const table = { count };
  names.forEach((name, c) => {
    const col = new Uint32Array(count);
    for (let i = 0; i < count; i++) col[i] = words[(order ? order[i] : i) * n + c];
    table[name] = col;
  });
  return table;
}

/** The first index of the ascending `list` whose element is at least `x`. `at` maps an element to its key. */
export function lowerBound(list, x, at = v => v) {
  let lo = 0;
  let hi = list.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (at(list[mid]) < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * The values in the stream registers at the start of cycle `t`. A value written at gap g in cycle c is at gap g + (t - c)
 * from the next cycle on, until it leaves the last register or a later write takes its place on the way.
 */
export function flowing(stream, registers, t) {
  const at = new Map();
  for (let i = lowerBound(stream.cycle, Math.max(0, t - registers + 1)); i < stream.count && stream.cycle[i] < t; i++) {
    const gap = stream.gap[i] + (t - stream.cycle[i]);
    if (gap < registers) at.set((stream.row[i] * 32 + stream.stream[i]) * 1024 + gap, i);
  }
  return [...at].map(([key, i]) => ({
    row: stream.row[i],
    stream: stream.stream[i],
    gap: key % 1024,
    born: stream.cycle[i],
    from: stream.gap[i],
    value: stream.value[i],
  }));
}

export class Recording {
  constructor(summary, tables) {
    this.summary = summary;
    this.machine = summary.machine;
    this.vlanes = summary.machine.vlanes;
    this.texts = summary.recording.texts;
    this.reasons = summary.recording.reasons;
    this.exec = columns(tables[0], EXEC, 'cycle');
    this.stream = columns(tables[1], STREAM, 'cycle');
    this.memory = columns(tables[2], MEMORY, 'time');
    this.values = tables[3];
    this.dispatch = columns(tables[4], DISPATCH, 'cycle');
    this.waits = columns(tables[5], WAIT, 'from');

    this.queueName = new Map(this.machine.queues.map(q => [q.id, q.name]));
    this.queueName.set(0xffff, 'CU');
    /** Per queue the indices of its instructions, by cycle, and of its waits. */
    this.queueExec = new Map();
    this.queueWaits = new Map();
    const group = (map, column) => {
      column.forEach((q, i) => (map.get(q) ?? map.set(q, []).get(q)).push(i));
    };
    group(this.queueExec, this.exec.queue);
    group(this.queueWaits, this.waits.queue);
    this.queues = [...new Set([...this.queueExec.keys(), ...this.queueWaits.keys()])].sort((a, b) => a - b);
    this.lineCycle = new Map();
    for (let i = 0; i < this.exec.count; i++) {
      const l = this.exec.line[i];
      if (l !== NONE && !this.lineCycle.has(l)) this.lineCycle.set(l, this.exec.cycle[i]);
    }

    const end = (list, n) => (n ? list[n - 1] : 0);
    const flow = this.stream.count ? end(this.stream.cycle, this.stream.count) + 1 : 0;
    this.last = Math.max(
      summary.last_cycle ?? 0,
      end(this.exec.cycle, this.exec.count),
      flow,
      end(this.memory.time, this.memory.count),
    );
    // A linked launch ends at the ISS horizon. The restart takes effect
    // immediately after that event, even if it was a memory or stream write.
    if (summary.launch !== undefined) this.last = summary.last_cycle;
    // the cycle in which the room ran out is not whole, those before it are
    const cut = summary.recording.truncated_at;
    if (cut !== null) this.last = Math.max(0, Math.min(this.last, cut - 1));
  }

  /** The indices of the instructions executed in cycle `t`. */
  executing(t) {
    const from = lowerBound(this.exec.cycle, t);
    const to = lowerBound(this.exec.cycle, t + 1);
    return Array.from({ length: to - from }, (_, k) => from + k);
  }

  /** The indices of the instructions of the last cycle before `t` in which a line of the program executed. */
  before(t) {
    const { cycle, line } = this.exec;
    let k = lowerBound(cycle, t) - 1;
    while (k >= 0 && line[k] === NONE) k--;
    return k < 0 ? [] : this.executing(cycle[k]);
  }

  /** The waits that go on in cycle `t`, as queue -> reason. */
  waiting(t) {
    const out = new Map();
    for (const [q, list] of this.queueWaits) {
      for (let k = lowerBound(list, t + 1, i => this.waits.from[i]) - 1; k >= 0; k--) {
        if (this.waits.to[list[k]] >= t) out.set(q, this.reasons[this.waits.reason[list[k]]]);
        break;
      }
    }
    return out;
  }

  /** The values on the streams at the start of cycle `t`. */
  flowing(t) {
    return flowing(this.stream, this.machine.registers, t);
  }

  /** The values written onto the streams in cycle `t`. */
  written(t) {
    const s = this.stream;
    const out = [];
    for (let i = lowerBound(s.cycle, t); i < s.count && s.cycle[i] === t; i++) {
      out.push({ row: s.row[i], stream: s.stream[i], gap: s.gap[i], born: t, from: s.gap[i], value: s.value[i] });
    }
    return out;
  }

  /** The bytes of value `i`, one per lane. */
  bytes(i) {
    return this.values.subarray(i * this.vlanes, (i + 1) * this.vlanes);
  }
}

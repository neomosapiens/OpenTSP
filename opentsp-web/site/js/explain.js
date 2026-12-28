// What a problem means, in plain words: why it happened and how to repair it. Every code has a general explanation. For the
// problems that beginners meet, the recording of the run tells more: which value was missing, when it passed, and which line
// sent it. An explanation is a list of texts, {line} and {cycle}.
import { plural } from './util.js';

/** Code -> [what happened, how to repair it]. */
const PLAIN = {
  'OTS-E-ASM-001': ['The assembler cannot read this line.', 'An instruction stands in a bundle, as `MEM[4]: read 0x10, E:0, 0x0`. Bundles come in the order of their cycles, and words are separated by spaces, not tabs.'],
  'OTS-E-ASM-002': ['A name of a memory word does not fit.', 'Every name is declared once, in an `.extern` line, and is used on the slice given there.'],
  'OTS-E-ASM-003': ['The program does not fit the chip it names.', 'Check the lines `.arch opentsp-tsa` and `.profile`. The playground has the profiles `mini` and `ref`.'],
  'OTS-E-ASM-004': ['The weight package does not fit the `.extern` lines of the program.', 'Every tensor needs the name and the number of words of its `.extern` line.'],
  'OTS-E-ASM-005': ['The chip has no queue of this name.', 'Names are written as `MEM[4]` or `VXM[0]`, in capital letters. The panel Chip shows the units that there are.'],
  'OTS-E-DEC-003': ['The chip has no such instruction, or not for this type.', 'Check the spelling, the type after the dot, and the operands.'],
  'OTS-E-QUE-001': ['A queue got more instructions for one cycle than it can start.', 'Give one of them a later cycle, or another queue. Only a memory slice can start two together: one that reads and one that writes.'],
  'OTS-E-QUE-002': ['This unit cannot do this instruction.', 'Move it to a queue of a unit that can.'],
  'OTS-E-TIM-001': ['The instruction read a stream, but no value was passing its unit in that cycle.', 'Start it earlier or later, or check that something sends a value on this stream.'],
  'OTS-E-DIR-001': ['The value on this stream cannot reach the unit.', 'E streams run east and W streams run west. Use a stream that runs from the sender to the reader.'],
  'OTS-E-SRF-002': ['Two instructions put a value in the same place of one stream in the same cycle.', 'Give one of them another stream, or start it a cycle later.'],
  'OTS-E-MEM-001': ['A memory slice was to read and write in the same half of its memory in one cycle.', 'Start one of the two a cycle later, or use an address in the other half.'],
  'OTS-E-OPR-001': ['A number is outside the range that the chip allows.', 'Streams go from 0 to 31. An address has to lie inside the slice.'],
  'OTS-E-OPR-002': ['A value of several bytes has to start at another stream.', '16-bit values take two neighbouring streams and start at an even number. 32-bit values take four and start at a multiple of 4.'],
  'OTS-E-RES-001': ['The unit was not ready for this instruction.', 'It needs the result of an earlier step in the same unit. Start it later, or check that the earlier step is there and worked.'],
  'OTS-E-RES-002': ['More weights were sent to a matrix unit than it can hold.', 'Install them with `iw` before the next ones arrive, or send fewer.'],
  'OTS-E-RES-003': ['Two instructions changed the same part of a unit in one cycle, so neither change was made.', 'Start one of them a cycle later.'],
  'OTS-E-SXM-001': ['The map of this `permute` takes one lane twice, but a permute can only change the order of lanes.', 'Give every lane another source in the map. To copy a lane, use `distribute`.'],
  'OTS-E-LNK-001': ['The link to the other chip was still busy with the vector before.', 'Leave more cycles between two sends on one link.'],
  'OTS-E-LNK-002': ['A vector from another chip was lost, because the receiver had no room left.', 'Take the vectors with `receive` sooner.'],
  'OTS-E-LNK-003': ['The link was busy with a control packet.', 'Send the vector later.'],
  'OTS-E-LNK-004': ['A vector from another chip arrived damaged. Parts of it cannot be trusted.', 'No program causes this: the data sheet asked for a fault.'],
  'OTS-E-IQ-002': ['The program loaded more instructions into this queue than it can hold. The rest were lost.', 'Load them in smaller parts, after the queue has started some.'],
  'OTS-E-IQ-003': ['The queue was asked to load instructions while too many loads were still on their way. This one was skipped.', 'Leave more cycles between the loads.'],
  'OTS-E-IQ-004': ['The run ended with an incomplete instruction in this queue.', 'Check the words that were loaded as instructions: the last one is cut off.'],
  'OTS-E-HIO-001': ['The connection to the host was still busy with the vector before.', 'Leave more cycles between two `pci_send`.'],
  'OTS-E-ECC-001': ['A value was damaged so badly that the chip could not repair it. Parts of the result cannot be trusted.', 'No program causes this: the data sheet asked for a fault.'],
  'OTS-E-ECC-002': ['This instruction was damaged in its queue, so the chip skipped it.', 'No program causes this: the data sheet asked for a fault.'],
  'OTS-E-ECC-003': ['The matrix unit found a wrong sum that it could not repair, so it gave no result.', 'No program causes this: the data sheet asked for a fault.'],
  'OTS-W-IQ-001': ['The queue had no instruction ready when the next one was due, so the program lost time.', 'Load the instructions earlier.'],
  'OTS-W-IQ-002': ['The chip’s list of faults was full, so an old entry was dropped.', 'The results are not affected.'],
};

/** What an instruction needs before it can start: OTS-E-RES-001. `t`: the timing of the profile. */
const NEEDS = {
  repeat: () => ['There is no instruction before it on this queue that it could repeat.', 'Put the instruction to repeat first, on the same queue.'],
  permute: t => ['The map of this permute was not loaded yet.', `Load it with \`loadmap\` first, and start the permute ${plural(t.sxm_map_ready, 'cycle')} later or more.`],
  iw: t => ['There were no weights to install yet.', `Load them with \`lw\` in the same plane, and start \`iw\` ${plural(t.mxm_lw.d_func, 'cycle')} later or more. Both need the same type.`],
  abc: t => ['The matrix unit had no weights for this multiplication yet.', `Install them with \`iw\` in the same plane, and start \`abc\` ${plural(t.mxm_iw.d_func, 'cycle')} later or more. Whole numbers need whole-number weights, and f16 needs f16.`],
  acc: t => ['The matrix unit had no product to add up yet.', `Start \`acc\` ${plural(t.mxm_abc.d_func, 'cycle')} after the \`abc\` of the same plane, or later.`],
};

/** The step in the same unit that comes before. */
const STEPS = { iw: 'lw', abc: 'iw', acc: 'abc', permute: 'loadmap' };

/** An instruction takes an operand of this many neighbouring streams, by the words of the catalogue. */
const WIDTHS = {
  1: () => 1,
  2: () => 2,
  4: () => 4,
  16: () => 16,
  'width(type)': f => bytesOf(f.type),
  'width(dtype)': f => bytesOf(f.dtype),
  'sg4 ? 4 : width(type)': f => (f.sg4 ? 4 : bytesOf(f.type)),
  'mxm_width(type)': f => (['f16', 'bf16', 'bfp8'].includes(f.type) ? 2 : 1),
  'n * n': f => Number(f.n) ** 2,
};
const bytesOf = type => (/32$/.test(type) ? 4 : /16$/.test(type) ? 2 : 1);

const number = x => x.toLocaleString('en');
const hex = x => `0x${x.toString(16)}`;
const nameOf = (row, stream) => `${'EW'[row]}:${stream}`;
/** The parts of an explanation, one after the other. */
const list = items => items.flatMap((x, k) => [...(k ? [k === items.length - 1 ? ' and ' : ', '] : []), ...[x].flat()]);

/** The catalogue's text forms: they read an instruction back into its fields. */
export class Forms {
  #forms;
  #read = new Map();

  constructor(instructions) {
    this.#forms = instructions.map(i => {
      const fields = [];
      const pattern = i.assembly.replace(/\{(\w+)\}|[^\w ]/g, (all, field) => {
        if (!field) return `\\${all}`;
        fields.push(field);
        if (i.streams[field]) return '([EW]:\\d+)';
        return field === 'sg4' ? '(\\.sg4)?' : field.endsWith('_chain') ? '(\\.chain)?' : '([\\w.-]+?)';
      });
      return { ...i, fields, pattern: new RegExp(`^${pattern}$`) };
    });
  }

  /** The instruction as {form, fields, reads, writes}, or null. An operand is {row, stream, width, chain}. */
  read(text) {
    let found = this.#read.get(text);
    if (found === undefined) this.#read.set(text, (found = this.#parse(text)));
    return found;
  }

  #parse(text) {
    for (const form of this.#forms) {
      const m = form.pattern.exec(text);
      if (!m) continue;
      const fields = Object.fromEntries(form.fields.map((f, k) => [f, m[k + 1]]));
      const operands = Object.entries(form.streams).map(([field, width]) => {
        const [row, stream] = fields[field].split(':');
        return { field, row: 'EW'.indexOf(row), stream: Number(stream), width: WIDTHS[width](fields), chain: Boolean(fields[`${field}_chain`]) };
      });
      // in the order in which the instruction names them
      operands.sort((a, b) => form.fields.indexOf(a.field) - form.fields.indexOf(b.field));
      const writes = o => o.field === 'dst' || (o.field === 'stream' && /receive|recv/.test(form.mnemonic));
      return { form, fields, reads: operands.filter(o => !writes(o)), writes: operands.filter(writes) };
    }
    return null;
  }

  /** The forms with the mnemonic that `word` is, or that it was probably meant to be. */
  like(word) {
    const same = this.#forms.filter(f => f.mnemonic === word);
    if (same.length) return same;
    const near = this.#forms.map(f => [distance(word, f.mnemonic), f]).sort((a, b) => a[0] - b[0]);
    const best = near[0]?.[0] ?? Infinity;
    return best <= Math.max(1, Math.floor(word.length / 3)) ? near.filter(x => x[0] === best && x[1].mnemonic === near[0][1].mnemonic).map(x => x[1]) : [];
  }
}

/** The letters to insert, remove, replace or swap to make `b` of `a`. */
function distance(a, b) {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] !== b[j - 1]));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
    }
  }
  return d[a.length][b.length];
}

/** What the recording of a run says about its problems. */
export class Causes {
  #r;
  #forms;
  #timing;
  #bank;
  #queues;
  #writes = null;
  #failed = null;
  #slowest;
  /** The queues with a loop that moves its address or its stream: the text of an instruction tells only where it began. */
  #moving = { step: new Set(), streamstep: new Set() };

  constructor(recording, forms, source) {
    this.#r = recording;
    this.#forms = forms;
    const config = JSON.parse(recording.machine.config);
    this.#timing = config.timing;
    this.#bank = 2 ** config.sram.bank_bit;
    this.#slowest = Math.max(...Object.values(config.timing).flat().map(t => (t.d_func ?? 0) + (t.d_skew ?? 0)));
    this.#queues = new Map(recording.machine.queues.map(q => [q.id, q]));
    for (const [, name, index, how] of source.matchAll(/^\s*(\w+)\[0*(\d+)\]:\s*(step|streamstep)\b/gm)) this.#moving[how].add(`${name}[${index}]`);
  }

  // ---- the instructions and the values on the streams

  /** The instruction `i` of the recording, read back, with its queue and its cycles; null when its streams move. */
  instruction(i) {
    const { exec, texts } = this.#r;
    const read = this.#forms.read(texts[exec.text[i]]);
    if (this.#moving.streamstep.has(this.#queues.get(exec.queue[i])?.name)) return null;
    return read && { ...read, i, queue: this.#queues.get(exec.queue[i]), start: exec.issue[i], cycle: exec.cycle[i], line: exec.line[i] };
  }

  /** The cycles from the start of an instruction until its result is on the streams. */
  #delay({ form, fields }) {
    const own = entry => this.#timing.overrides.find(o => o.entry === entry);
    return (own(`${form.name}.${fields.type}`) ?? own(form.name) ?? this.#timing[form.timing.toLowerCase()]).d_func;
  }

  /** The values written onto a stream, as indices of the recording's table. */
  #written(row, stream) {
    if (!this.#writes) {
      this.#writes = Array.from({ length: 64 }, () => []);
      const s = this.#r.stream;
      for (let i = 0; i < s.count; i++) this.#writes[s.row[i] * 32 + s.stream[i]].push(i);
    }
    return this.#writes[row * 32 + stream];
  }

  /** The values that pass `gap` on a stream, as [the cycle, index]. A chained operand takes the value written there a cycle before. */
  passing(row, stream, gap, chain = false) {
    const s = this.#r.stream;
    return this.#written(row, stream)
      .filter(i => (chain ? s.gap[i] === gap : s.gap[i] < gap))
      .map(i => [s.cycle[i] + (chain ? 1 : gap - s.gap[i]), i]);
  }

  /** The streams that `x` reads in cycle `t` and that carry no value at its unit then. */
  missing(x, t) {
    const out = [];
    for (const o of x.reads) {
      const gap = x.queue.read[o.row];
      for (let stream = o.stream; stream < Math.min(32, o.stream + o.width); stream++) {
        const passing = gap === null ? [] : this.passing(o.row, stream, gap, o.chain);
        if (!passing.some(p => p[0] === t)) out.push({ ...o, stream, gap, passing });
      }
    }
    return out;
  }

  /** The instruction that wrote onto a stream at `gap` in cycle `c`. */
  writer(row, stream, gap, c) {
    const { exec } = this.#r;
    for (let t = c; t >= Math.max(0, c - this.#slowest); t--) {
      for (const i of this.#r.executing(t)) {
        if (this.#queues.get(exec.queue[i])?.write[row] !== gap) continue;
        const x = this.instruction(i);
        if (x && !this.#failures.has(i) && x.start + this.#delay(x) === c && this.#sends(x, row, stream)) return x;
      }
    }
    return null;
  }

  #sends = (x, row, stream) => x.writes.some(o => o.row === row && stream >= o.stream && stream < o.stream + o.width);

  /** The instructions with a problem that kept them from giving a result. */
  get #failures() {
    if (!this.#failed) {
      this.#failed = new Set();
      for (const d of this.#r.summary.recording.diagnostics) {
        if (/SRF|ECC-001|LNK|IQ/.test(d.code)) continue;
        const at = this.#at(d);
        for (const i of at) {
          // of two that started together perhaps only one has the problem
          const x = at.length > 1 && /TIM|DIR/.test(d.code) ? this.instruction(i) : null;
          if (!x || this.#lost(x, d.cycle)) this.#failed.add(i);
        }
      }
    }
    return this.#failed;
  }

  /** The instructions that a problem can be about. */
  #at(d) {
    const { exec } = this.#r;
    return this.#r.executing(d.cycle).filter(i => exec.queue[i] === d.queue && (d.line === null || exec.line[i] === d.line));
  }

  /** An operand of `x` has no value in cycle `t`, or no place at its unit. */
  #lost = (x, t) => this.missing(x, t).length > 0 || x.writes.some(o => x.queue.write[o.row] === null);

  // ---- the explanations

  /** Why the problem `d` of the run happened: {what, fix, line}, or null when the general explanation has to do. */
  of(d) {
    const cut = this.#r.summary.recording.truncated_at;
    if (cut !== null && d.cycle >= cut - this.#slowest) return null;
    switch (d.code) {
      case 'OTS-E-TIM-001':
      case 'OTS-E-DIR-001':
        return this.#noValue(d);
      case 'OTS-E-SRF-002':
        return this.#collision(d);
      case 'OTS-E-MEM-001':
        return this.#bankConflict(d);
      case 'OTS-E-OPR-001':
        return this.#range(d);
      case 'OTS-E-OPR-002':
        return this.#alignment(d);
      case 'OTS-E-RES-001':
        return this.#notReady(d);
      case 'OTS-E-RES-003':
        return this.#clash(d);
      default:
        return null;
    }
  }

  #one(d) {
    const at = this.#at(d);
    return at.length === 1 ? this.instruction(at[0]) : null;
  }

  /** "MEM[4] in line 8" */
  #who = x => [x.queue.name, ...(x.line < 0xffffffff ? [' in ', { line: x.line }] : [])];

  /** "Start it 2 cycles later: in cycle 9, not 7", or null when its queue or its own values are not there then. */
  #move(x, by, who = 'it') {
    const { exec } = this.#r;
    const once = exec.line.reduce((k, l) => k + (l === x.line), 0) === 1;
    const to = x.start + by;
    const taken = i => exec.issue[i] === to && exec.line[i] !== x.line;
    if (once && (to < 0 || this.#r.queueExec.get(x.queue.id).some(taken))) return null;
    if (this.missing(x, x.cycle + by).length) return null;
    return ['Start ', ...[who].flat(), ` ${plural(Math.abs(by), 'cycle')} ${by > 0 ? 'later' : 'earlier'}`, ...(once ? [`: in cycle ${number(to)}, not ${number(x.start)}`] : []), '.'];
  }

  #noValue(d) {
    const t = d.cycle;
    for (const i of this.#at(d)) {
      const x = this.instruction(i);
      if (!x) continue;
      for (const o of [...x.reads, ...x.writes]) {
        const way = x.reads.includes(o) ? 'read' : 'write';
        if (x.queue[way][o.row] === null) return this.#noWay(x, o, way);
      }
      const missing = this.missing(x, t);
      if (missing.length) return this.#missed(x, t, missing);
    }
    return null;
  }

  #notReady(d) {
    const x = this.#one(d);
    const needs = x && NEEDS[x.form.mnemonic];
    if (!needs) return null;
    const [what, fix] = needs(this.#timing);
    // perhaps the step before is there, and failed
    const unit = y => y.queue.name.replace(/\.[^.]*$/, '');
    const before = [...this.#failures]
      .map(i => this.instruction(i))
      .filter(y => y && y.form.mnemonic === STEPS[x.form.mnemonic] && unit(y) === unit(x) && y.cycle < x.cycle)
      .pop();
    return before ? { what: [what, ' ', ...this.#who(before), ' should have done that, and has a problem itself.'], fix: this.#first(before) } : both([what, fix]);
  }

  #first = x => ['Repair ', ...(x.line < 0xffffffff ? [{ line: x.line }] : [x.queue.name]), ' first, and run again.'];

  /** The unit has no place on this row of streams. */
  #noWay(x, o, way) {
    const other = 1 - o.row;
    return {
      what: [`${x.queue.name} cannot ${way} streams that run ${['east', 'west'][o.row]}, such as ${nameOf(o.row, o.stream)}.`],
      fix: x.queue[way][other] === null ? null : [`Use a stream that runs ${['east', 'west'][other]}, for example ${nameOf(other, o.stream)}.`],
    };
  }

  #missed(x, t, missing) {
    const first = missing[0];
    const stream = nameOf(first.row, first.stream);
    const reads = [`${x.queue.name} read ${stream} in `, { cycle: t }];
    const near = missing.map(m => nearest(m.passing, t));
    const failed = this.#failedWriter(first, t);
    if (failed && (!near[0] || Math.abs(failed.at - t) <= Math.abs(near[0][0] - t))) {
      return {
        what: [...reads, ', but nothing was there. ', ...this.#who(failed.x), ' should have sent the value, and has a problem itself.'],
        fix: this.#first(failed.x),
      };
    }
    if (!near[0]) {
      if (!first.chain) return this.#never(x, t, first, reads);
      return {
        what: [...reads, ' with `.chain`, but no VXM instruction puts a value on this stream.'],
        fix: ['A `.chain` operand takes the result that a VXM instruction put on the same stream one cycle earlier. For a value from another unit, leave `.chain` out.'],
      };
    }

    const delta = near.map(p => p && p[0] - t);
    const [at] = near[0];
    const by = Math.abs(delta[0]);
    // farther away than a value lives, it is hardly the one that was meant
    if (by > this.#r.machine.registers) {
      return { what: [...reads, ', but no value was passing then. The nearest one passes in ', { cycle: at }, '.'], fix: ['Check that the instruction which sends the value is there, and its cycle.'] };
    }
    const what = [...reads, delta[0] < 0 ? `, but the value had passed ${plural(by, 'cycle')} earlier, in ` : `, but the value comes ${plural(by, 'cycle')} later, in `, { cycle: at }, '.'];
    const streams = x.reads.reduce((k, o) => k + o.width, 0);
    const together = delta.every(k => k === delta[0]);
    if (missing.length === streams && together) return { what, fix: this.#move(x, delta[0]) ?? ['Its queue is not free then, so move the instruction that sends the value instead.'] };
    // what is there would be missed if this instruction moved: the sender has to
    const s = this.#r.stream;
    const from = near.map(p => p && this.writer(s.row[p[1]], s.stream[p[1]], s.gap[p[1]], s.cycle[p[1]]));
    const alone = missing.length < streams && together && from.every(y => y && y.i === from[0]?.i);
    const parts = missing.slice(0, 4).map((m, k) => (near[k] ? [`${nameOf(m.row, m.stream)} passes in `, { cycle: near[k][0] }] : [`${nameOf(m.row, m.stream)} never passes`]));
    const all = together || missing.length < 2 ? [] : [' ', ...(missing.length > 4 ? ['Among others, '] : []), ...list(parts), '.'];
    const other = alone && this.#taker(from[0], x);
    if (other) return { what, fix: [...this.#who(other), ' takes that value. For ', x.queue.name, ', send it a second time, so that it passes in ', { cycle: t }, '.'] };
    if (alone && from[0].start < delta[0]) {
      const early = this.#senders(x, t);
      if (early) return { what, fix: [...this.#who(from[0]), ` cannot start ${plural(by, 'cycle')} earlier. So start `, ...list([...early, x].map(this.#who)), ` ${plural(by, 'cycle')} later.`] };
    }
    return {
      what: [...what, ...all],
      fix: ['All values that an instruction takes have to pass it in the same cycle. ', ...((alone && this.#move(from[0], -delta[0], this.#who(from[0]))) || ['Move the instructions that send them, or this one, until they do.'])],
    };
  }

  /** The instructions that sent the values which `x` finds in cycle `t`; null when they are not known, or too many to name. */
  #senders(x, t) {
    const s = this.#r.stream;
    const found = new Map();
    for (const o of x.reads) {
      for (let stream = o.stream; stream < o.stream + o.width; stream++) {
        const here = this.passing(o.row, stream, x.queue.read[o.row], o.chain).find(p => p[0] === t);
        if (!here) continue;
        const y = this.writer(o.row, stream, s.gap[here[1]], s.cycle[here[1]]);
        if (!y) return null;
        found.set(y.i, y);
      }
    }
    return found.size <= 3 ? [...found.values()] : null;
  }

  /** An instruction other than `x` that takes a value `from` sends. */
  #taker(from, x) {
    const sent = from.start + this.#delay(from);
    for (let t = sent; t <= sent + this.#r.machine.registers; t++) {
      for (const i of this.#r.executing(t)) {
        const y = i === x.i ? null : this.instruction(i);
        const takes = o => {
          const gap = y.queue.read[o.row];
          const start = from.queue.write[o.row];
          return gap !== null && start !== null && (o.chain ? start === gap && t === sent + 1 : start < gap && t === sent + gap - start) && from.writes.some(w => w.row === o.row && w.stream < o.stream + o.width && o.stream < w.stream + w.width);
        };
        if (y?.reads.some(takes)) return y;
      }
    }
    return null;
  }

  /** An instruction that had a problem and would have sent the value: with the cycle in which it would have passed. */
  #failedWriter({ row, stream, gap, chain }, t) {
    let best = null;
    for (const i of this.#failures) {
      const x = this.instruction(i);
      const from = x?.queue.write[row];
      if (!x || from === null || (chain ? from !== gap : from >= gap) || !this.#sends(x, row, stream)) continue;
      const at = x.start + this.#delay(x) + (chain ? 1 : gap - from);
      if (!best || Math.abs(at - t) < Math.abs(best.at - t)) best = { x, at };
    }
    return best;
  }

  /** No value of this stream ever comes past the unit. */
  #never(x, t, { row, stream, gap }, reads) {
    const s = this.#r.stream;
    const name = nameOf(row, stream);
    const sent = this.#written(row, stream);
    if (sent.length) {
      // it was sent, but from the wrong side
      const i = nearest(sent.map(k => [s.cycle[k], k]), t)[1];
      const from = this.writer(row, stream, s.gap[i], s.cycle[i]);
      const toward = ['east', 'west'];
      const what = [...reads, `, but no value can reach it there. ${name} runs ${toward[row]}, and `, ...(from ? this.#who(from) : ['its sender'])];
      if (s.gap[i] === gap) return { what: [...what, ' sends from the same stop: the value moves on before it can be read there.'], fix: ['Send or read the value at another stop.'] };
      const other = 1 - row;
      const back = from && from.queue.write[other] !== null && x.queue.read[other] !== null && from.queue.write[other] < x.queue.read[other];
      return {
        what: [...what, ` lies further ${toward[row]}: the value moves away from ${x.queue.name}.`],
        fix: [`Use a stream that runs ${toward[other]}${back ? `, such as ${nameOf(other, stream)}, in both instructions` : ''}. Check the cycles too.`],
      };
    }
    // what passes the unit in this cycle: perhaps the number is wrong
    const here = [];
    for (let k = 0; k < 64 && here.length < 4; k++) {
      const at = x.queue.read[k >> 5];
      if (at !== null && this.passing(k >> 5, k & 31, at).some(p => p[0] === t)) here.push(nameOf(k >> 5, k & 31));
    }
    return {
      what: [...reads, ', but the program never puts a value on this stream.'],
      fix: here.length ? [`In this cycle ${here.length > 3 ? 'other streams, such as ' : ''}${list(here.slice(0, 3)).join('')} ${here.length === 1 ? 'carries a value' : 'carry values'} past ${x.queue.name}. Check the number of the stream.`] : ['Check the number of the stream, or add the instruction that sends the value.'],
    };
  }

  /** The instructions of a queue whose results come onto the streams in cycle `c`. */
  #sending(queue, c) {
    const out = [];
    for (let t = c; t >= Math.max(0, c - this.#slowest); t--) {
      for (const i of this.#r.executing(t)) {
        if (this.#r.exec.queue[i] !== queue || this.#failures.has(i)) continue;
        const x = this.instruction(i);
        if (x && x.writes.length && x.start + this.#delay(x) === c) out.push(x);
      }
    }
    return out;
  }

  #collision(d) {
    const same = this.#r.summary.recording.diagnostics.filter(e => e.code === d.code && e.cycle === d.cycle);
    const senders = [...new Set(same.map(e => e.queue))].flatMap(q => this.#sending(q, d.cycle));
    for (const x of senders.filter(y => y.queue.id === d.queue)) {
      for (const o of x.writes) {
        for (let stream = o.stream; stream < o.stream + o.width; stream++) {
          const all = senders.filter(y => y.queue.write[o.row] === x.queue.write[o.row] && this.#sends(y, o.row, stream));
          if (all.length < 2) continue;
          const kept = all.reduce((a, b) => (b.queue.id < a.queue.id ? b : a));
          return {
            line: x.line,
            what: [...list(all.map(y => this.#who(y))), ` put a value in the same place of ${nameOf(o.row, stream)} in `, { cycle: d.cycle }, all.every(y => y === kept || y.queue !== kept.queue) ? `. Only the one from ${kept.queue.name} was kept.` : '.'],
            fix: ['Give one of them another stream, or start it a cycle later. What reads its value has to follow.'],
          };
        }
      }
    }
    return null;
  }

  #bankConflict(d) {
    const all = this.#at({ ...d, line: null }).map(i => this.instruction(i)).filter(x => x?.fields.addr !== undefined);
    if (all.length !== 2 || this.#moving.step.has(all[0].queue.name) || all.some(x => !/^0x/.test(x.fields.addr))) return null;
    const [a, b] = all.map(x => Number(x.fields.addr));
    if (Math.floor(a / this.#bank) % 2 !== Math.floor(b / this.#bank) % 2) return null; // the addresses have moved on in a loop
    const verb = x => (x.form.mnemonic === 'write' ? 'write' : 'read');
    return {
      what: [`${all[0].queue.name} was to ${verb(all[0])} ${hex(a)} and to ${verb(all[1])} ${hex(b)} in one cycle. Both words are in the same bank, and a bank can do only one of the two. Neither was done.`],
      fix: [`Start one of the two a cycle later, or move one word ${hex(this.#bank)} addresses up or down, into the other bank.`],
    };
  }

  #range(d) {
    const x = this.#one(d);
    const { words_per_slice: words, profile } = this.#r.machine;
    const addr = x?.fields.addr;
    if (!/^0x/.test(addr ?? '') || Number(addr) < words) return null;
    return { what: [`${x.queue.name} has no word ${addr}.`], fix: [`On the chip \`${profile}\` a slice has ${number(words)} words, so addresses go from 0x0 to ${hex(words - 1)}.`] };
  }

  #alignment(d) {
    const x = this.#one(d);
    if (!x) return null;
    for (const o of [...x.reads, ...x.writes]) {
      const { width, row, stream } = o;
      if (x.form.mnemonic === 'rotate') {
        if (stream + width <= 32) continue;
        return { what: [`\`rotate\` writes ${width} neighbouring streams here, and from ${nameOf(row, stream)} there are only ${32 - stream}.`], fix: [`Start at ${nameOf(row, 32 - width)} or lower.`] };
      }
      if (stream % width === 0) continue;
      const below = stream - (stream % width);
      const near = [below, below + width].filter(s => s + width <= 32).map(s => nameOf(row, s));
      return {
        what: [`${nameOf(row, stream)} cannot be used here. The value takes ${width} neighbouring streams, and the first has to be a multiple of ${width}.`],
        fix: [`Use ${near.join(' or ')}.`],
      };
    }
    return null;
  }

  #clash(d) {
    const same = this.#r.summary.recording.diagnostics.filter(e => e.code === d.code && e.cycle === d.cycle);
    const all = same.flatMap(e => this.#at(e)).map(i => this.instruction(i));
    // more than two may be two pairs
    if (all.length !== 2 || all.includes(null)) return null;
    return { what: [...list(all.map(x => this.#who(x))), ' changed the same part of a unit in ', { cycle: d.cycle }, ', so neither change was made.'], fix: ['Start one of them a cycle later.'] };
  }
}

const both = ([what, fix]) => ({ what: [what], fix: fix ? [fix] : null });

/** The entry of `list` whose cycle, its first element, is nearest to `t`. */
const nearest = (list, t) => list.reduce((a, b) => (a && Math.abs(a[0] - t) <= Math.abs(b[0] - t) ? a : b), null);

/** An explanation as text alone. */
export const spoken = parts => parts.map(p => (typeof p === 'string' ? p.replaceAll('`', '') : 'line' in p ? `line ${p.line}` : `cycle ${number(p.cycle)}`)).join('');

/** The general explanation of a code, or null. */
export const general = code => (PLAIN[code] ? both(PLAIN[code]) : null);

/** The explanation of a mistake that the assembler refused: `text` is its line. */
export function mistake(problem, text, forms) {
  const found = general(problem.code);
  // the first word of the instruction, without its type
  const word = /^\s*(?:[\w[\]]+:)?\s*([a-z]\w*)/.exec(text ?? '')?.[1];
  if (!found || !word) return found;
  const like = forms.like(word);
  if (problem.code === 'OTS-E-QUE-002' && like[0]?.mnemonic === word) {
    const units = [...new Set(like.flatMap(f => f.units).map(u => u.split('_')[0]))];
    return { ...found, fix: [`\`${word}\` runs on ${units.length > 1 ? 'the units' : 'the unit'} ${units.join(', ')}.`] };
  }
  if (problem.code !== 'OTS-E-DEC-003' || !like.length) return found;
  const written = like.map(f => `\`${f.assembly.replace(/\{sg4\}|\{\w+_chain\}/g, '').replace(/\{(\w+)\}/g, '$1')}\``).join(' or ');
  if (like[0].mnemonic === word) return { what: [`\`${word}\` is an instruction, but not with this type or these operands.`], fix: [`It is written as ${written}.`] };
  return { what: [`The chip has no instruction \`${word}\`.`], fix: [`Did you mean \`${like[0].mnemonic}\`? It is written as ${written}.`] };
}

// What the memory slices hold after any cycle of a run, and who wrote it: a map of all slices, and the words of one.
import { NONE, lowerBound } from './recording.js';
import { $, el, palette, plural, surface } from './util.js';
import { TYPES, elements, width } from './values.js';

const ROWS = 64; // of the map
const PAGE = 24; // words in the list
const LANES = { hex: 16, i8: 16, u8: 16, i16: 12, u16: 12, i32: 8, u32: 8, f16: 6, f32: 6 }; // of a word in the list
const FLOOR = 18; // under the map, for the numbers of the slices
const SPLIT = 14; // between the west and the east slices

const number = x => x.toLocaleString('en');
const hex = x => `0x${x.toString(16)}`;

/** The words of a run. A write counts from the cycle it is made in; what was loaded before the run is there from the start. */
export class Memory {
  #recording;
  /** Slice -> address -> its writes, as indices of the recording's table in the order of time. */
  #slices = new Map();
  #names = new Map();

  constructor(recording) {
    this.#recording = recording;
    const { count, slice, addr, time } = recording.memory;
    /** Of each write: whether it fills an empty word, and whether it is the first the run makes there. */
    this.fills = new Uint8Array(count);
    this.fresh = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      if (!this.#slices.has(slice[i])) this.#slices.set(slice[i], new Map());
      const words = this.#slices.get(slice[i]);
      if (!words.has(addr[i])) words.set(addr[i], []);
      const writes = words.get(addr[i]);
      this.fills[i] = Number(writes.length === 0);
      this.fresh[i] = Number(time[i] > 0 && (writes.length === 0 || time[writes.at(-1)] === 0));
      writes.push(i);
    }
    this.slices = recording.machine.queues.filter(q => /^MEM/.test(q.unit)).map(q => q.id);
    for (const x of recording.machine.externs) {
      if (!this.#names.has(x.slice)) this.#names.set(x.slice, []);
      this.#names.get(x.slice).push(x);
    }
  }

  /** All writes to a word, first to last. */
  writes(slice, addr) {
    return this.#slices.get(slice)?.get(addr) ?? [];
  }

  /** The write whose value a word holds after cycle `t`, or null while it is empty. */
  holds(slice, addr, t) {
    const { time } = this.#recording.memory;
    const list = this.writes(slice, addr);
    return list[lowerBound(list, t + 2, i => time[i]) - 1] ?? null;
  }

  /** The addresses of the words in any of the `slices` that hold something after cycle `t`, ascending. */
  filled(slices, t) {
    const out = new Set();
    for (const s of slices) for (const a of this.#slices.get(s)?.keys() ?? []) if (this.holds(s, a, t) !== null) out.add(a);
    return [...out].sort((a, b) => a - b);
  }

  /** The cycle of a write; null for a word that was loaded before the run. */
  cycle(i) {
    const t = this.#recording.memory.time[i];
    return t ? t - 1 : null;
  }

  /** The instruction that made a write, as an index of the recording; null when there is none. */
  writer(i) {
    const c = this.cycle(i);
    if (c === null) return null;
    const { exec, texts, memory } = this.#recording;
    return this.#recording.executing(c).find(k => exec.queue[k] === memory.slice[i] && /^(write|scatter)/.test(texts[exec.text[k]])) ?? null;
  }

  /** The cycle of the next write into any of the `slices` after cycle `t`; null when none comes. */
  next(slices, t) {
    const { time, slice, count } = this.#recording.memory;
    for (let i = lowerBound(time, t + 2); i < count; i++) if (slices.includes(slice[i])) return time[i] - 1;
    return null;
  }

  /** The program's name for a word, as `x` or `x+0x3`; empty when it has none. */
  name(slice, addr) {
    const x = this.#names.get(slice)?.find(e => addr >= e.addr && addr < e.addr + e.size);
    return x ? `${x.name}${addr > x.addr ? `+${hex(addr - x.addr)}` : ''}` : '';
  }

  /** The elements of `type` at an address after cycle `t`. The bytes of a wide one lie side by side in neighbouring slices. */
  elements(type, slices, addr, t) {
    const { vlanes, memory } = this.#recording;
    // what nobody wrote is zero
    return elements(type, slices.map(s => ((i => (i === null ? new Uint8Array(vlanes) : this.#recording.bytes(memory.value[i])))(this.holds(s, addr, t)))));
  }
}

/** The slices that hold a value of `type` together with `slice`. */
export const beside = (slice, type) => Array.from({ length: width(type) }, (_, k) => slice - (slice % width(type)) + k);

/** The panel. The page gives it `jump(cycle)`, `line(number)`, which shows a line of the program, and `tip(text, event)`. */
export class MemoryPanel {
  #page;
  #recording = null;
  #memory = null;
  #cycle = 0;
  #slice = null;
  #from = 0;
  #open = null;
  #type = 'i8';
  #listed = '';
  #colours = null;

  constructor(page) {
    this.#page = page;
    const canvas = $('memory-map');
    $('memory-type').append(...TYPES.map(t => el('option', { selected: t === this.#type }, t)));
    $('memory-type').onchange = e => {
      this.#type = e.target.value;
      this.draw();
    };
    $('memory-slice').onchange = e => this.#go(Number(e.target.value), 0);
    $('memory-back').onclick = () => this.#turn(-PAGE);
    $('memory-on').onclick = () => this.#turn(PAGE);
    $('memory-next').onclick = () => {
      const t = this.#memory.next(this.#slices, this.#cycle);
      this.#page.jump(t);
      // to the word that is written
      const { time, slice, addr } = this.#recording.memory;
      for (let i = lowerBound(time, t + 1); time[i] === t + 1; i++) if (this.#slices.includes(slice[i])) return this.#go(this.#slice, addr[i]);
    };
    canvas.onclick = e => {
      const at = this.#at(e);
      if (at) this.#go(at.slice, at.from);
    };
    canvas.onpointermove = e => {
      const at = this.#at(e);
      const inside = at && this.#memory.filled([at.slice], this.#cycle).filter(a => a >= at.from && a <= at.to).length;
      this.#page.tip(at && `MEM[${at.slice}], ${hex(at.from)} to ${hex(at.to)}\n${inside ? `${plural(inside, 'word')} in use` : 'empty'}`, e);
    };
    canvas.onpointerleave = e => this.#page.tip(null, e);
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
      this.#colours = null;
      this.draw();
    });
  }

  /** Another run, or null. */
  show(recording) {
    this.#recording = recording;
    this.#memory = null;
    this.#open = null;
    $('no-memory').hidden = recording !== null;
    $('has-memory').hidden = recording === null;
    this.draw();
  }

  /** The page has moved to cycle `t`. */
  goto(t) {
    this.#cycle = t;
    this.draw();
  }

  get #slices() {
    return beside(this.#slice, this.#type);
  }

  /** The list from the word at `addr`, or from the first after it that holds something. */
  #go(slice, addr) {
    this.#slice = slice;
    this.#from = addr;
    this.#open = null;
    this.draw();
  }

  #turn(by) {
    const all = this.#memory.filled(this.#slices, this.#cycle);
    const k = Math.max(0, Math.min(this.#first(all) + by, all.length - 1));
    this.#go(this.#slice, all[k]);
  }

  /** Where in the words `all` the list begins. */
  #first = all => Math.max(0, Math.min(lowerBound(all, this.#from), all.length - 1));

  draw() {
    if (!this.#recording || $('pane-memory').hidden) return;
    if (!this.#memory) this.#begin();
    this.#map();
    this.#list();
  }

  #begin() {
    this.#memory = new Memory(this.#recording);
    this.#listed = '';
    const { slices } = this.#memory;
    $('memory-slice').replaceChildren(...slices.map(s => el('option', { value: s }, `MEM[${s}]`)));
    // the slice that is in view stays; at first it is the one with the most words
    const used = s => this.#memory.filled([s], this.#cycle).length;
    if (!slices.includes(this.#slice) || !used(this.#slice)) {
      const words = slices.map(used);
      this.#slice = slices[words.indexOf(Math.max(...words))];
      this.#from = 0;
    }
  }

  // ---- the map

  get #cells() {
    const { slices } = this.#memory;
    const words = this.#recording.machine.words_per_slice;
    const { clientWidth: w, clientHeight: h } = $('memory-map');
    const half = slices.length / 2;
    const step = (w - SPLIT) / slices.length;
    const tall = (h - FLOOR) / ROWS;
    return { slices, words, step, tall, half, x: k => k * step + (k >= half ? SPLIT : 0) };
  }

  /** The slice under the pointer, and the addresses of its cell. */
  #at(e) {
    if (!this.#memory) return null;
    const { slices, words, step, tall, half } = this.#cells;
    const east = e.offsetX >= half * step + SPLIT;
    if (!east && e.offsetX >= half * step) return null;
    const slice = slices[Math.floor((e.offsetX - (east ? SPLIT : 0)) / step)];
    const row = Math.floor(e.offsetY / tall);
    return slice === undefined || row < 0 || row >= ROWS ? null : { slice, from: Math.floor((row * words) / ROWS), to: Math.ceil(((row + 1) * words) / ROWS) - 1 };
  }

  #map() {
    const { g, w, h } = surface($('memory-map'));
    this.#colours ??= palette($('memory-map').parentElement);
    const c = this.#colours;
    const { slices, words, step, tall, half, x } = this.#cells;
    const place = new Map(slices.map((s, k) => [s, k]));
    const { time, slice, addr, count } = this.#recording.memory;
    const [filled, written] = [new Uint32Array(slices.length * ROWS), new Uint32Array(slices.length * ROWS)];
    const now = new Set();
    let [all, own, i] = [0, 0, 0];
    for (; i < count && time[i] <= this.#cycle + 1; i++) {
      const k = place.get(slice[i]) * ROWS + Math.floor((addr[i] * ROWS) / words);
      filled[k] += this.#memory.fills[i];
      written[k] += this.#memory.fresh[i];
      all += this.#memory.fills[i];
      own += this.#memory.fresh[i];
      if (time[i] === this.#cycle + 1) now.add(k);
    }
    g.fillStyle = c.panel;
    g.fillRect(0, 0, x(half - 1) + step, ROWS * tall);
    g.fillRect(x(half), 0, half * step, ROWS * tall);
    const air = step > 5 ? 1 : 0;
    const cell = (k, colour, share) => {
      g.globalAlpha = share;
      g.fillStyle = colour;
      g.fillRect(x(Math.floor(k / ROWS)), (k % ROWS) * tall, step - air, tall);
    };
    // a cell with one word in use is seen, and a full one is darker
    const strength = n => 0.55 + 0.45 * Math.min(1, (n * ROWS) / words);
    for (let k = 0; k < filled.length; k++) {
      if (filled[k] > written[k]) cell(k, c.soft, strength(filled[k] - written[k]));
      if (written[k]) cell(k, c.east, strength(written[k]));
    }
    for (const k of now) cell(k, c.signal, 1);
    g.globalAlpha = 1;
    // the slices of the list
    g.strokeStyle = c.ink;
    g.lineWidth = 1.5;
    const first = place.get(this.#slices[0]);
    g.strokeRect(x(first) - 1, 1, this.#slices.length * step + 1, ROWS * tall - 2);
    g.fillStyle = c.soft;
    g.font = '11px Geist, system-ui, sans-serif';
    g.textBaseline = 'bottom';
    for (const [k, align] of [[0, 'left'], [half - 1, 'right'], [half, 'left'], [slices.length - 1, 'right']]) {
      g.textAlign = align;
      g.fillText(`MEM[${slices[k]}]`, align === 'left' ? x(k) : Math.min(w, x(k) + step), h);
    }
    $('memory-sum').textContent = `After cycle ${number(this.#cycle)}: ${plural(all, 'word')} in use, ${number(own)} of them written by the program`;
  }

  // ---- the words of a slice

  #list() {
    const m = this.#memory;
    const slices = this.#slices;
    const t = this.#cycle;
    const all = m.filled(slices, t);
    const first = this.#first(all);
    const page = all.slice(first, first + PAGE);
    const next = m.next(slices, t);
    $('memory-slice').value = this.#slice;
    $('memory-next').disabled = next === null;
    $('memory-back').disabled = first === 0;
    $('memory-on').disabled = first + PAGE >= all.length;
    // while a run plays, most cycles change nothing here
    const held = page.map(a => slices.map(s => m.holds(s, a, t)));
    const now = held.map(h => h.some(i => i !== null && m.cycle(i) === t));
    const shown = JSON.stringify([slices, this.#type, this.#open, first, all.length, page, held, now]);
    if (shown === this.#listed) return;
    this.#listed = shown;
    const where = slices.length > 1 ? `MEM[${slices[0]}] to MEM[${slices.at(-1)}]` : `MEM[${slices[0]}]`;
    $('memory-range').textContent = all.length ? `${where}: words ${number(first + 1)} to ${number(first + page.length)} of ${number(all.length)} in use` : `${where} is empty`;
    $('words').replaceChildren(...page.flatMap((a, k) => this.#word(a, held[k], now[k])));
    $('words').closest('table').hidden = !all.length;
  }

  /** The row of a word, and all of it when it is open. */
  #word(addr, held, now) {
    const m = this.#memory;
    const open = this.#open === addr;
    const values = m.elements(this.#type, this.#slices, addr, this.#cycle);
    const last = held.reduce((a, i) => (i !== null && (a === null || (m.cycle(i) ?? -1) > (m.cycle(a) ?? -1)) ? i : a), null);
    const toggle = () => {
      this.#open = open ? null : addr;
      this.draw();
      $('words').querySelector(`[data-addr="${addr}"]`).focus();
    };
    const row = el(
      'tr',
      { class: now ? 'now' : null },
      el('th', { scope: 'row' }, el('button', { class: 'fold', 'aria-expanded': String(open), 'data-addr': addr, onclick: toggle }, hex(addr))),
      el('td', {}, m.name(this.#slices[0], addr)),
      el('td', { class: 'contents' }, values.slice(0, LANES[this.#type]).join(' ') + (values.length > LANES[this.#type] ? ' …' : '')),
      el('td', {}, ...this.#origin(last)),
    );
    if (!open) return [row];
    const history = m.writes(this.#slices[0], addr);
    const lanes = el('div', { class: 'lanes' }, ...values.map((v, k) => el('span', { title: `lane ${k}` }, v)));
    const story = el(
      'p',
      {},
      `${history.length > 1 ? 'All writes' : 'The only write'} to MEM[${this.#slices[0]}] ${hex(addr)}: `,
      ...history.slice(0, 40).flatMap((i, k) => [k ? ', ' : '', ...this.#origin(i)]),
      history.length > 40 ? ` and ${number(history.length - 40)} more.` : '.',
    );
    return [row, el('tr', { class: 'whole' }, el('td', { colspan: 4 }, lanes, history.length ? story : null))];
  }

  /** Where the value of a write comes from. */
  #origin(i) {
    const { exec } = this.#recording;
    const c = this.#memory.cycle(i);
    if (c === null) return ['before the run'];
    const by = this.#memory.writer(i);
    const line = by === null ? NONE : exec.line[by];
    const link = (words, act) => el('button', { class: 'link', onclick: act }, words);
    return [link(`cycle ${number(c)}`, () => this.#page.jump(c)), ...(line === NONE ? [] : [', ', link(`line ${line}`, () => this.#page.line(line))])];
  }
}

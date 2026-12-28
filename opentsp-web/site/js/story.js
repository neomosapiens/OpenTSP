// The host of the whole-model example. One run of the program reads one token and scores the next one; between two runs the
// host does what stays outside the chip: it takes the likeliest token, looks up its vector and files the keys and values the
// run wrote into the cache. All of it goes into the data sheet, so every step of the story can be read, changed and saved.
// An opening of the reader's own is read by the same program, one token a run, before the model goes on from it.
import { Tokenizer, tidy } from './tokens.js';

/** The slots of the cache that an opening leaves to the story. */
const ROOM = 16;

const place = ([slice, addr]) => `${slice}:0x${addr.toString(16)}`;
const unhex = s => Uint8Array.from({ length: s.length / 2 }, (_, k) => parseInt(s.slice(2 * k, 2 * k + 2), 16));
const hex = bytes => Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');

/** Little-endian f16 values, bound in this tab or read from a base64 string. */
function halves(data) {
  const b = typeof data === 'string' ? Uint8Array.from(atob(data), c => c.charCodeAt(0)) : data;
  const v = new Float32Array(b.length / 2);
  for (let k = 0; k < v.length; k++) {
    const x = b[2 * k] | (b[2 * k + 1] << 8);
    const e = (x >> 10) & 31;
    const m = x & 1023;
    v[k] = (x >> 15 ? -1 : 1) * (e ? (e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15)) : m * 2 ** -24);
  }
  return v;
}

/** The f32 values of four byte planes. */
function floats(planes) {
  const v = new DataView(new ArrayBuffer(4));
  return Array.from({ length: planes[0].length }, (_, k) => {
    planes.forEach((p, j) => v.setUint8(j, p[k]));
    return v.getFloat32(0, true);
  });
}

/** The lines that put f32 `values` into the four words `at`. */
function vector(at, values) {
  const bytes = new Uint8Array(Float32Array.from(values).buffer);
  return at.map((p, j) => `${place(p)} = hex ${hex(Array.from({ length: values.length }, (_, k) => bytes[4 * k + j]))}\n`).join('');
}

export class Story {
  #host;
  #embedding;
  #positions;
  /** The cache's lines of the earlier positions, one string per position. */
  #cache;
  #views;
  /** The first place that was read, and the place whose run chooses the first token. */
  #from;
  #start;
  #tokenizer = null;
  /** The numbers of the tokens the model has here, by their numbers in the vocabulary. */
  #known;

  /** `host`: the JSON file of `tinystories.py`; `sheet`: the data sheet of the first run. */
  constructor(host, sheet) {
    this.#host = host;
    this.#embedding = halves(host.embedding);
    this.#positions = halves(host.positions);
    this.sheet = sheet;
    /** The place of the token the next run reads. */
    this.position = this.#from = this.#start = host.position;
    /** The reader's own opening, as numbers of `host.tokens`, or null. */
    this.opening = null;
    /** The tokens the model chose, as numbers of `host.tokens`. */
    this.chosen = [];
    /** The likeliest tokens of the last run, or null before it. */
    this.choices = null;
    /** The run for `position` is done: the story can go on. */
    this.done = false;
    this.source = host.source;
    this.candidates = host.tokens.length;
    this.vocabulary = host.vocabulary;
    this.layers = host.layers;
    // the first sheet holds the cache of the prompt, between the vector and the checks: its lines go on being needed
    const inputs = new Set([...host.x, ...host.mask].map(place));
    this.#cache = [sheet.split('\n').filter(l => / = hex /.test(l) && !inputs.has(l.split(' ')[0])).join('\n') + '\n'];
    const show = (at, type) => `show ${at.map(place).join(' ')} as ${type}\n`;
    this.#views =
      '; the output of each layer, and after the final normalization\n' + host.outputs.map(at => show(at, 'f32')).join('') +
      "; the token's value and key in each layer, for the cache\n" + host.values.map((at, l) => show(at, 'f32') + show(host.keys[l], 'f16')).join('') +
      `; the score of each token, ${host.rows} at a time\n` + host.scores.map(at => show(at, 'f32')).join('');
  }

  #words(tokens) {
    // a token can end inside a character, so the bytes are joined before they are read
    return new TextDecoder().decode(Uint8Array.from(tokens.map(t => this.#host.tokens[t]).join(''), c => c.charCodeAt(0)));
  }

  /** Whether readers can write openings: the made-up weights of the tests come without a vocabulary. */
  get writable() {
    return this.#host.words.length > 0;
  }

  /** How many tokens an opening can have. */
  get longest() {
    return this.#host.slots - ROOM;
  }

  /** What an opening consists of: its tokens as numbers of `host.tokens`, and the words the model does not have. */
  split(text) {
    this.#tokenizer ??= new Tokenizer(this.#host.words);
    this.#known ??= new Map(this.#host.ids.map((id, k) => [id, k]));
    const pieces = this.#tokenizer.split(tidy(text));
    const unknown = pieces.filter(p => !p.ids.every(id => this.#known.has(id))).map(p => p.text.trim());
    return { tokens: pieces.flatMap(p => p.ids.map(id => this.#known.get(id))), unknown: [...new Set(unknown)] };
  }

  /** Start over with an opening: the data sheet of its first token. */
  begin(tokens) {
    this.opening = tokens;
    this.#from = 0;
    this.#start = tokens.length - 1;
    this.#cache = [''];
    this.chosen = [];
    this.choices = null;
    return this.#write(0);
  }

  /** The tokens of an opening are still being read. */
  get reading() {
    return this.opening !== null && !this.chosen.length;
  }

  /** The text up to the token chosen last, or read, then that token, and what is still to be read. */
  get text() {
    if (this.reading) return this.#words(this.opening.slice(0, this.position));
    return (this.opening ? this.#words(this.opening) : this.#host.prompt) + this.#words(this.chosen.slice(0, -1));
  }
  get last() {
    if (this.reading) return this.#words([this.opening[this.position]]);
    return this.chosen.length ? this.#words(this.chosen.slice(-1)) : '';
  }
  get rest() {
    return this.reading ? this.#words(this.opening.slice(this.position + 1)) : '';
  }

  get ended() {
    return this.chosen.length > 0 && this.#host.tokens[this.chosen.at(-1)] === this.#host.end;
  }
  get full() {
    return this.position === this.#host.slots - 1;
  }

  /** Take the results of a run of `sheet`. False when it does not show what the story needs. */
  read(results) {
    const words = new Map(results.flatMap(r => r.words.map(([s, a], k) => [`${s}:${a}`, r.hex[k]])));
    const planes = at => at.map(p => words.get(p.join(':')));
    const all = [...this.#host.scores, ...this.#host.keys, ...this.#host.values];
    if (!all.every(at => planes(at).every(Boolean))) return false;
    const scores = this.#host.scores.flatMap(at => floats(planes(at).map(unhex)).slice(0, this.#host.rows));
    let best = 0;
    for (let k = 1; k < scores.length; k++) if (scores[k] > scores[best]) best = k;
    const total = scores.reduce((sum, x) => sum + Math.exp(x - scores[best]), 0);
    this.choices = [...scores.keys()]
      .sort((a, b) => scores[b] - scores[a] || a - b)
      .slice(0, 5)
      .map(k => ({ text: this.#words([k]), share: Math.exp(scores[k] - scores[best]) / total }));
    if (this.position >= this.#start) this.chosen[this.position - this.#start] = best;
    // the program leaves the key and the value of its token in the last slot of the cache
    const { slots, hidden, keys, values } = this.#host;
    const last = slots - 1;
    const p = this.position;
    const line = ([slice, addr], from) => `${place([slice, addr])} = hex ${words.get(from.join(':')).slice(0, 2 * hidden)}\n`;
    let lines = '';
    for (let l = 0; l < keys.length; l++) {
      // eight slots of keys lie side by side in pairs of slices, the values one slot per address
      for (const at of keys[l]) lines += line([at[0] - 2 * ((last % 8) - (p % 8)), at[1] - (last >> 3) + (p >> 3)], at);
      for (const at of values[l]) lines += line([at[0], at[1] - last + p], at);
    }
    this.#cache[p - this.#from + 1] = lines;
    this.done = true;
    return true;
  }

  /** Go on to the next token of the opening, or to the one chosen last: the data sheet of its run. */
  next() {
    return this.#write(this.position + 1);
  }

  #write(p) {
    const { hidden, slots, x, mask } = this.#host;
    const token = p <= this.#start ? this.opening[p] : this.chosen.at(-1);
    this.position = p;
    this.done = false;
    this.sheet =
      `; Position ${p}: the token ${JSON.stringify(this.#words([token]))}, after ${JSON.stringify(this.text)}\n` +
      '; The attached weight package fills the rest of the memory. Lanes not given are zero.\n' +
      `; its embedding plus that of the position\n` +
      vector(x, Array.from({ length: hidden }, (_, k) => this.#embedding[token * hidden + k] + this.#positions[p * hidden + k])) +
      `; which slots of the cache count: the ${p} earlier tokens and, in the last slot, this one\n` +
      vector(mask, Array.from({ length: slots }, (_, k) => (k < p || k === slots - 1 ? 0 : -Infinity))) +
      '; the cache: the keys and values the earlier runs wrote\n' +
      this.#cache.slice(0, p - this.#from + 1).join('') +
      this.#views;
    return this.sheet;
  }
}

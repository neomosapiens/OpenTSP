// A code editor on a plain textarea: the browser keeps the text, the caret, undo and accessibility; a layer behind it
// draws the coloured lines that are in view, so a program of many thousand lines scrolls as fast as a short one.
import { el, escape } from './util.js';

const LINE = 20;

const OTS = [
  [/^;.*/, 'comment'],
  [/^\.[a-z]+/, 'word'],
  [/^bundle\b/, 'word'],
  [/^@cycle=\d+/, 'cycle'],
  [/^[A-Z][A-Z0-9]*(\.[A-Z]+)*(\[\d+\])?(\.[A-Z]+(\[\d+\])?)*(?=\s*:\s)/, 'queue'],
  [/^E:\d+(\.chain)?/, 'east'],
  [/^W:\d+(\.chain)?/, 'west'],
  [/^0x[0-9a-fA-F]+|^\d+/, 'number'],
  [/^[A-Za-z_][\w.]*/, ''],
];

const DATA = [
  [/^;.*/, 'comment'],
  [/^(show|expect|as|ramp|random|H|P|F)\b/, 'word'],
  [/^(hex|[iu](8|16|32)|f(16|32))\b/, 'queue'],
  [/^\d+:(0x[0-9a-fA-F]+|\d+)/, 'cycle'],
  [/^-?(0x[0-9a-fA-F]+|\d+(\.\d+)?(e-?\d+)?)\b/, 'number'],
  [/^[A-Za-z_]\w*/, ''],
];

export const LANGUAGES = { ots: OTS, data: DATA };

/** `line` as HTML with a class per token. */
export function highlight(line, rules) {
  let out = '';
  let rest = line;
  while (rest) {
    let m = null;
    let cls = '';
    for (const [re, c] of rules) {
      m = re.exec(rest);
      if (m && m[0]) {
        cls = c;
        break;
      }
      m = null;
    }
    const text = m ? m[0] : rest[0];
    out += cls ? `<span class="t-${cls}">${escape(text)}</span>` : escape(text);
    rest = rest.slice(text.length);
  }
  return out;
}

export class Editor {
  #rules;
  #lines = [''];
  #marks = new Map();
  /** The lines that execute, as line -> colour, and whether they do so in the cycle shown or did just before it. */
  #now = new Map();
  #past = false;
  #goal = null;
  #char = 8;

  constructor(host, { language, label, id }) {
    this.#rules = LANGUAGES[language];
    this.area = el('textarea', {
      id,
      'aria-label': label,
      spellcheck: 'false',
      autocapitalize: 'off',
      autocomplete: 'off',
      wrap: 'off',
    });
    this.gutter = el('div', { class: 'gutter', 'aria-hidden': 'true' });
    this.layer = el('div', { class: 'layer', 'aria-hidden': 'true' });
    this.probe = el('span', { class: 'probe', 'aria-hidden': 'true' }, 'x'.repeat(100));
    this.root = el('div', { class: 'editor' }, this.gutter, el('div', { class: 'code' }, this.layer, this.area, this.probe));
    host.append(this.root);
    this.onchange = () => {};
    this.online = () => {};
    this.area.addEventListener('input', () => {
      this.#read();
      this.onchange();
    });
    this.area.addEventListener('scroll', () => this.draw());
    this.onscroll = () => {};
    for (const kind of ['wheel', 'touchmove', 'pointerdown', 'keydown']) {
      this.root.addEventListener(kind, e => {
        if (e.ctrlKey || e.metaKey) return;
        this.rest();
        this.onscroll();
      }, { passive: true });
    }
    this.gutter.addEventListener('click', e => {
      const n = Number(e.target.closest('[data-line]')?.dataset.line);
      if (n) this.online(n);
    });
    this.gutter.addEventListener('wheel', e => (this.area.scrollTop += e.deltaY), { passive: true });
    this.resized = new ResizeObserver(() => {
      this.#char = this.probe.getBoundingClientRect().width / 100 || 8;
      this.draw();
    });
    this.resized.observe(this.root);
  }

  #read() {
    this.#lines = this.area.value.split('\n');
    this.draw();
  }

  get value() {
    return this.area.value;
  }

  set value(text) {
    if (text === this.area.value) return;
    this.area.value = text;
    this.area.scrollTop = this.area.scrollLeft = 0;
    this.area.setSelectionRange(0, 0);
    this.#read();
  }

  /** `marks`: [{line, kind: 'error' | 'warning', text}]. */
  mark(marks) {
    this.#marks = new Map();
    for (const m of marks) {
      const old = this.#marks.get(m.line);
      if (!m.line) continue;
      if (!old) this.#marks.set(m.line, { ...m });
      else {
        if (!old.text.includes(m.text)) old.text += `\n${m.text}`;
        if (m.kind === 'error') old.kind = 'error';
      }
    }
    this.draw();
  }

  /** The lines that execute in the cycle shown, as line -> colour; with `past` they are the last ones that did. */
  executing(lines, past = false) {
    if (past === this.#past && lines.size === this.#now.size && [...lines].every(([l]) => this.#now.has(l))) return;
    this.#now = lines;
    this.#past = past;
    this.draw();
  }

  /** Scroll until the lines that execute are in view: all of them, or the first ones of many. */
  follow(glide = true) {
    const h = this.area.clientHeight;
    if (!this.#now.size || !h) return;
    const lines = [...this.#now.keys()];
    const top = (Math.min(...lines) - 1) * LINE;
    const end = Math.min(Math.max(...lines) * LINE, top + h - 4 * LINE);
    const at = this.#goal ?? this.area.scrollTop;
    if (top >= at + LINE && end <= at + h - LINE) return;
    const goal = Math.max(0, Math.min(this.area.scrollHeight - h, Math.round((top + end - h) / 2)));
    const far = Math.abs(goal - this.area.scrollTop) > 3 * h;
    if (!glide || far || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      this.#goal = null;
      this.area.scrollTop = goal;
      return this.draw();
    }
    const moving = this.#goal !== null;
    this.#goal = goal;
    if (moving) return;
    let then = performance.now();
    const step = time => {
      if (this.#goal === null) return;
      // as quick on a slow screen as on a fast one
      const share = 1 - Math.exp(-Math.max(8, time - then) / 45);
      then = time;
      const left = this.#goal - this.area.scrollTop;
      if (Math.abs(left) < 2) {
        this.area.scrollTop = this.#goal;
        this.#goal = null;
      } else {
        this.area.scrollTop += Math.sign(left) * Math.max(1, Math.abs(left) * share);
        requestAnimationFrame(step);
      }
      this.draw();
    };
    requestAnimationFrame(step);
  }

  /** The reader scrolls: do not work against it. */
  rest() {
    this.#goal = null;
  }

  /** Bring a line into view and, with `focus`, put the caret on it. */
  reveal(n, focus = false) {
    const top = (n - 1) * LINE;
    const h = this.area.clientHeight;
    if (top < this.area.scrollTop + LINE || top > this.area.scrollTop + h - 3 * LINE) {
      this.area.scrollTop = Math.max(0, top - h / 2);
    }
    if (focus) {
      let at = 0;
      for (let k = 0; k < n - 1 && k < this.#lines.length; k++) at += this.#lines[k].length + 1;
      this.area.setSelectionRange(at, at);
      this.area.focus({ preventScroll: true });
    }
    this.draw();
  }

  draw() {
    const { scrollTop, scrollLeft, clientHeight, clientWidth } = this.area;
    if (!clientHeight) return;
    const first = Math.floor(scrollTop / LINE);
    const last = Math.min(this.#lines.length, first + Math.ceil(clientHeight / LINE) + 1);
    const from = Math.floor(scrollLeft / this.#char);
    const to = from + Math.ceil(clientWidth / this.#char) + 1;
    let code = '';
    let gutter = '';
    for (let k = first; k < last; k++) {
      const m = this.#marks.get(k + 1);
      const tint = this.#now.get(k + 1);
      const cls = `${m ? ` ${m.kind}` : ''}${tint ? (this.#past ? ' past' : ' now') : ''}`;
      const style = tint ? ` style="--unit:${tint}"` : '';
      // a weight tensor can be one line of a megabyte: of a long line only the part in view is drawn, without colours
      const line = this.#lines[k];
      const html = line.length > 4000 ? ' '.repeat(from) + escape(line.slice(from, to)) : highlight(line, this.#rules);
      code += `<div class="line${cls}"${style}>${html || ' '}</div>`;
      gutter += `<div class="line${cls}"${style} data-line="${k + 1}"${m ? ` title="${escape(m.text)}"` : ''}>${k + 1}</div>`;
    }
    this.layer.innerHTML = code;
    this.gutter.innerHTML = gutter;
    const y = first * LINE - scrollTop;
    this.layer.style.transform = `translate(${-scrollLeft}px, ${y}px)`;
    this.gutter.firstChild && (this.gutter.style.setProperty('--shift', `${y}px`));
    this.gutter.style.width = `${Math.max(3, String(this.#lines.length).length) + 2}ch`;
  }
}

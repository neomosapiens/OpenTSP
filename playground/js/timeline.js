// Queue by cycle: when each queue executes an instruction, and when and why it waits.
import { lowerBound } from './recording.js';
import { cross, palette, surface } from './util.js';

const ROW = 18;
/** The ruler, and under it the band of the stages when the program names some. */
const RULER = 24;
const BAND = 20;
const LABEL = 92;
/** The tallest view; more queues scroll. */
const TALL = 300;

/** A round tick distance of at least `min` cycles. */
export function tick(min) {
  const p = 10 ** Math.floor(Math.log10(Math.max(1, min)));
  return [1, 2, 5, 10].map(k => k * p).find(t => t >= min) ?? 10 * p;
}

export class Timeline {
  #from = 0;
  #scale = 1; // pixels per cycle
  #fitted = true;
  #head = RULER;

  /** `rows` holds the canvas and is as tall as all queues; `box` scrolls it, and the canvas stays in view. */
  constructor(box, canvas, rows) {
    this.box = box;
    this.canvas = canvas;
    this.rows = rows;
    this.recording = null;
    this.cycle = 0;
    this.oncycle = () => {};
    this.onhover = () => {};
    this.resized = new ResizeObserver(() => {
      if (this.#fitted) this.fit();
      this.draw();
    });
    this.resized.observe(box);
    box.addEventListener('scroll', () => this.draw());
    canvas.addEventListener(
      'wheel',
      e => {
        if (e.ctrlKey || e.metaKey) {
          e.preventDefault();
          this.zoom(Math.exp(-e.deltaY / 200), this.#at(e));
        } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
          e.preventDefault();
          this.#move(this.#from + (e.deltaX || e.deltaY) / this.#scale);
        }
      },
      { passive: false },
    );
    let drag = false;
    const set = e => this.oncycle(Math.round(Math.max(0, Math.min(this.recording?.last ?? 0, this.#at(e) - 0.5))));
    canvas.addEventListener('pointerdown', e => {
      if (!this.recording || e.button || e.offsetX < LABEL) return;
      const h = this.#hit(e);
      if (h?.kind === 'stage') return this.focus(h.stage);
      drag = true;
      canvas.setPointerCapture(e.pointerId);
      set(e);
    });
    canvas.addEventListener('pointermove', e => {
      if (drag) set(e);
      this.onhover(this.#hit(e), e);
    });
    canvas.addEventListener('pointerleave', e => this.onhover(null, e));
    for (const k of ['pointerup', 'pointercancel']) canvas.addEventListener(k, () => (drag = false));
  }

  #at(e) {
    return this.#from + (e.clientX - this.canvas.getBoundingClientRect().left - LABEL) / this.#scale;
  }

  #hit(e) {
    const rec = this.recording;
    if (!rec) return null;
    if (e.clientX - this.canvas.getBoundingClientRect().left < LABEL) return null;
    const y = e.clientY - this.canvas.getBoundingClientRect().top - this.#head;
    if (y < 0) {
      const stage = y >= -BAND ? rec.stages?.at(Math.floor(this.#at(e))) : null;
      return stage ? { kind: 'stage', stage: this.#shown(stage.parent) ? stage : { ...stage.parent, group: stage.parent.name } } : null;
    }
    const queue = rec.queues[Math.floor((y + this.box.scrollTop) / ROW)];
    if (queue === undefined) return null;
    const t = this.#at(e);
    const slack = 3 / this.#scale;
    const list = rec.queueExec.get(queue) ?? [];
    const k = list[lowerBound(list, Math.floor(t - slack), i => rec.exec.cycle[i])];
    if (k !== undefined && rec.exec.cycle[k] <= t + slack) return { kind: 'exec', index: k };
    const waits = rec.queueWaits.get(queue) ?? [];
    const w = waits[lowerBound(waits, Math.floor(t) + 1, i => rec.waits.from[i]) - 1];
    if (w !== undefined && rec.waits.to[w] >= Math.floor(t)) return { kind: 'wait', index: w };
    return null;
  }

  get #room() {
    return Math.max(40, this.canvas.clientWidth - LABEL - 8);
  }

  #move(from) {
    const cycles = (this.recording?.last ?? 0) + 1;
    this.#from = Math.max(0, Math.min(from, cycles - this.#room / this.#scale));
    this.draw();
  }

  /** The whole run in view. */
  fit() {
    this.#scale = Math.min(24, this.#room / ((this.recording?.last ?? 0) + 1));
    this.#from = 0;
    this.#fitted = true;
    this.draw();
  }

  /** The view has just come into sight: until then it had no width to fit the run into. */
  appear() {
    if (this.#fitted) this.fit();
    else this.draw();
  }

  /** Whether the stages of a group are wide enough to be drawn one by one. */
  #shown(group) {
    return ((group.to - group.from + 1) * this.#scale) / group.stages.length > 36;
  }

  /** Fill the view with a stage or a group, and go to its first instruction. */
  focus({ from, to, start }) {
    const whole = this.#room / ((this.recording?.last ?? 0) + 1);
    this.#scale = Math.max(Math.min(whole, 24), Math.min(40, this.#room / (to - from + 1)));
    this.#fitted = this.#scale <= whole;
    this.#move(from);
    this.oncycle(start);
  }

  zoom(factor, about = this.cycle) {
    const whole = this.#room / ((this.recording?.last ?? 0) + 1);
    const scale = Math.max(Math.min(whole, 24), Math.min(40, this.#scale * factor));
    const from = about - (about - this.#from) * (this.#scale / scale);
    this.#scale = scale;
    this.#fitted = scale <= whole;
    this.#move(from);
  }

  show(recording) {
    this.recording = recording;
    this.#head = RULER + (recording.stages?.list.length ? BAND : 0);
    const all = this.#head + recording.queues.length * ROW + 4;
    this.rows.style.height = `${all}px`;
    this.box.style.height = this.canvas.style.height = `${Math.min(all, TALL)}px`;
    this.box.scrollTop = 0;
    this.fit();
  }

  /** Show cycle `t`, moving the view when it is outside. */
  goto(t) {
    this.cycle = t;
    const span = this.#room / this.#scale;
    if (t < this.#from || t + 1 > this.#from + span) this.#move(t - span / 3);
    else this.draw();
  }

  /** The names of the stages in view, or of their groups where the stages are too narrow. */
  #band(g, c, font, x, end) {
    g.font = `12px ${font}`;
    const parts = this.recording.stages.groups.flatMap(p => (this.#shown(p) ? p.stages.map(s => ({ ...s, words: s.name })) : [{ ...p, words: p.name }]));
    const now = this.cycle;
    for (const s of parts) {
      if (s.to < this.#from || s.from > end) continue;
      const on = s.from <= now && now <= s.to;
      const left = x(s.from);
      const wide = Math.max(1, x(s.to + 1) - left - 2);
      g.fillStyle = on ? c.ink : c.line;
      g.fillRect(left, RULER, wide, BAND - 4);
      // the name stays in view while its stage is
      const at = Math.max(left, LABEL) + 5;
      const room = left + wide - at - 3;
      if (room < 28) continue;
      g.save();
      g.beginPath();
      g.rect(at, RULER, room, BAND);
      g.clip();
      g.fillStyle = on ? c.paper : c.ink;
      g.fillText(s.words, at, RULER + 12);
      g.restore();
    }
  }

  draw() {
    const { g, w, h } = surface(this.canvas);
    const rec = this.recording;
    if (!rec || !w) return;
    const c = palette(this.box);
    const font = getComputedStyle(this.canvas).fontFamily;
    const x = t => LABEL + (t - this.#from) * this.#scale;
    const end = this.#from + (w - LABEL) / this.#scale;
    const first = Math.floor(this.box.scrollTop / ROW);
    const bar = Math.max(1, this.#scale - (this.#scale > 6 ? 1.5 : 0));
    const wrong = new Map();
    for (const d of rec.summary.recording.diagnostics) {
      (wrong.get(d.queue) ?? wrong.set(d.queue, []).get(d.queue)).push(d.cycle);
    }

    g.save();
    g.beginPath();
    g.rect(LABEL, 0, w - LABEL, h);
    g.clip();
    const every = tick(64 / this.#scale);
    g.font = `11px ${font}`;
    g.textAlign = 'left';
    for (let t = Math.ceil(this.#from / every) * every; t <= end; t += every) {
      g.fillStyle = c.line;
      g.fillRect(Math.round(x(t)), RULER - 5, 1, h);
      g.fillStyle = c.soft;
      g.fillText(t.toLocaleString('en'), x(t) + 3, 13);
    }
    if (rec.stages) this.#band(g, c, font, x, end);
    g.restore();

    for (let k = first; k < rec.queues.length; k++) {
      const y = this.#head + k * ROW - this.box.scrollTop;
      if (y > h) break;
      if (y < this.#head - ROW + 1) continue;
      const q = rec.queues[k];
      g.fillStyle = c.line;
      g.fillRect(0, y + ROW - 1, w, 1);
      g.save();
      g.beginPath();
      g.rect(LABEL, this.#head, w - LABEL, h);
      g.clip();
      g.fillStyle = c.wait;
      const waits = rec.queueWaits.get(q) ?? [];
      for (let i = Math.max(0, lowerBound(waits, this.#from, j => rec.waits.from[j]) - 1); i < waits.length; i++) {
        const j = waits[i];
        if (rec.waits.from[j] > end) break;
        const from = x(rec.waits.from[j]);
        g.fillRect(from, y + ROW - 6, Math.max(1, x(rec.waits.to[j] + 1) - from), 3);
      }
      const list = rec.queueExec.get(q) ?? [];
      let drawn = -1;
      for (let i = lowerBound(list, this.#from - 1, j => rec.exec.cycle[j]); i < list.length; i++) {
        const j = list[i];
        const t = rec.exec.cycle[j];
        if (t > end) break;
        const at = x(t);
        if (at - drawn < 1) continue; // several cycles in one pixel
        drawn = at;
        // from its dispatch to its operands
        if (rec.exec.issue[j] < t && this.#scale > 3) {
          g.fillStyle = c.faint;
          g.fillRect(x(rec.exec.issue[j]), y + 7, at - x(rec.exec.issue[j]), 3);
        }
        g.fillStyle = c.ink;
        g.fillRect(at, y + 3, bar, ROW - 7);
      }
      for (const t of wrong.get(q) ?? []) {
        if (t < this.#from - 1 || t > end) continue;
        const middle = x(t) + bar / 2;
        g.fillStyle = c.paper;
        const cover = Math.max(12, bar + 1);
        g.fillRect(middle - cover / 2, y + 2, cover, ROW - 4);
        cross(g, middle, y + ROW / 2 - 0.5, 4, c.signal);
      }
      g.restore();
      g.fillStyle = c.ink;
      g.font = `12px ${font}`;
      g.textAlign = 'left';
      if (y >= this.#head - 6) g.fillText(rec.queueName.get(q) ?? String(q), 6, y + 13, LABEL - 10);
    }

    const at = x(this.cycle);
    if (at >= LABEL - 1 && at <= w) {
      const middle = at + Math.min(this.#scale, bar) / 2;
      const words = this.cycle.toLocaleString('en');
      g.font = `700 11px ${font}`;
      g.textAlign = 'center';
      const wide = g.measureText(words).width + 8;
      const flag = Math.min(middle, w - wide / 2);
      g.fillStyle = c.ink;
      g.fillRect(middle - 0.75, 16, 1.5, h);
      g.fillRect(flag - wide / 2, 1, wide, 16);
      g.fillStyle = c.paper;
      g.fillText(words, flag, 13);
    }
  }
}

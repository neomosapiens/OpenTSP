// The board clock spans many ISS restarts. At each launch the ingress FIFO
// primes first. Those ticks are visible locally and do not advance the board total.
import { lowerBound } from '../js/recording.js';
import { $, el, surface } from '../js/util.js';
import { boundaries, labels } from './inspect.js';

export const fmt = n => n.toLocaleString('en-US');
export const group = k => k < 0 ? -1 : lowerBound(boundaries, k + 1) - 1;
export const title = k => labels[group(k)] ?? 'Boot';
export const overall = (page, cycle) => page.base + Math.max(0, Math.min(page.cycles, cycle - page.prime));

export function locate(pages, at) {
  const index = Math.min(pages.length - 1, lowerBound(pages, at + 1, p => p.base + p.cycles));
  const p = pages[index];
  return [index, p.prime + Math.min(p.cycles, Math.max(0, at - p.base))];
}

// Dispatches and DMA are events in their own right. In particular a repeated
// instruction need not have a new parcel, and an ingress stall transfers nothing.
export function busAt(rec, dma, t) {
  const q = rec.dispatch;
  const dispatched = [];
  for (let i = lowerBound(q.cycle, t); i < q.count && q.cycle[i] === t; i++) {
    dispatched.push(rec.queueName.get(q.queue[i]));
  }
  const io = [];
  for (let i = lowerBound(dma, t, v => v >>> 2); i < dma.length && dma[i] >>> 2 === t; i++) {
    io.push(['DDR → FIFO', 'FIFO full', 'PciSend → out'][dma[i] & 3]);
  }
  const m = rec.memory;
  const stores = [];
  for (let i = lowerBound(m.time, t + 1); i < m.count && m.time[i] === t + 1; i++) {
    stores.push('MEM[' + m.slice[i] + '] @' + m.addr[i]);
  }
  return { dispatched, io, stores };
}

// One band for each position, proportional to the actual launch durations.
export function overview(steps, total) {
  const { g, w, h } = surface($('t8-overview'));
  if (!total || !w) return;
  for (const step of steps) {
    const x = w * step.base / total;
    const right = w * (step.base + step.cycles) / total;
    g.fillStyle = step.predict ? '#7878c4' : '#4e90ce';
    g.fillRect(x, 0, right - x, h);
    if (step.head != null) {
      const left = w * step.head / total;
      g.fillStyle = '#c88a59';
      g.fillRect(left, 0, right - left, h);
    }
    g.fillStyle = '#161828';
    g.fillRect(x, 0, 1, h);
  }
}

// A single projection can execute over 200,000 instructions. Only create
// DOM nodes for the visible rows, while retaining every execution in the ISS table.
const HEIGHT = 24;
export class Instructions {
  constructor(jump) {
    this.box = $('t8-window');
    this.list = $('t8-list');
    this.jump = jump;
    this.box.onscroll = () => this.draw();
    this.list.onclick = e => {
      const row = e.target.closest('button');
      if (row) this.jump(+row.dataset.cycle);
    };
  }

  show(rec, colors) {
    this.rec = rec;
    this.colors = colors;
    this.list.style.height = rec.exec.count * HEIGHT + 'px';
    this.first = this.time = null;
  }

  recenter() {
    const previous = this.time;
    this.time = null;
    this.goto(previous ?? 0);
  }

  goto(t) {
    if (!this.rec || !this.box.clientHeight) return;
    const { cycle } = this.rec.exec;
    const i = lowerBound(cycle, t);
    const half = Math.floor(this.box.clientHeight / (2 * HEIGHT));
    if (this.time !== t) this.box.scrollTop = Math.max(0, i - half) * HEIGHT;
    this.time = t;
    this.draw();
  }

  draw() {
    if (!this.rec || !this.box.clientHeight) return;
    const { exec, texts, queueName } = this.rec;
    const first = Math.max(0, Math.floor(this.box.scrollTop / HEIGHT) - 2);
    const end = Math.min(exec.count, first + Math.ceil(this.box.clientHeight / HEIGHT) + 5);
    if (first !== this.first || this.end !== end) {
      const rows = [];
      for (let i = first; i < end; i++) {
        const q = exec.queue[i], name = queueName.get(q), text = texts[exec.text[i]];
        rows.push(el('button', {
          class: 't8-row', 'data-cycle': exec.cycle[i], title: name + ' · ' + text,
          style: 'top:' + i * HEIGHT + 'px;--unit:' + (this.colors.get(q) ?? 'inherit'),
        }, el('span', {}, exec.issue[i]), el('span', {}, exec.cycle[i]), el('b', {}, name), el('span', {}, text)));
      }
      this.first = first;
      this.end = end;
      this.list.replaceChildren(...rows);
    }
    for (const b of this.list.children) b.classList.toggle('on', +b.dataset.cycle === this.time);
  }
}

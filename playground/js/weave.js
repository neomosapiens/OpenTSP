// The whole run as a cloth: a thread for every queue the program uses, in the order of the units on the chip, and a stitch in
// every cycle in which the queue executes, in the colour of its unit. The slider lies over it, and what has run so far is lit.
import { blocks } from './chip.js';
import { surface } from './util.js';

/** The colour of each unit in the program, on the chip and in the slider: from west to east, as the light on the chip runs. */
export const TINTS = { 'MXM W': '#5cabff', 'SXM W': '#7d9cff', 'MEM W': '#8f9bff', VXM: '#cf97ff', 'MEM E': '#f08be0', 'SXM E': '#ff86a6', 'MXM E': '#ff9a6b' };

/** The colour of every queue of the machine, as id -> colour. */
export const tints = machine => new Map(blocks(machine).flatMap(b => b.queues.map(q => [q.id, TINTS[b.name] ?? '#ffffff'])));

/** The queues of a run by block, west to east: [{name, queues}], without the blocks that do nothing. */
export function threads(recording) {
  const used = new Set(recording.queues);
  return blocks(recording.machine)
    .map(b => ({ name: b.name, queues: b.queues.map(q => q.id).filter(id => used.has(id)) }))
    .filter(b => b.queues.length);
}

/** The blocks with `to`, the share of the height at which each ends: many threads get more room, a few still enough to be seen. */
export function shares(list) {
  const all = list.reduce((sum, b) => sum + Math.sqrt(b.queues.length), 0);
  let to = 0;
  return list.map(b => ({ ...b, to: (to += Math.sqrt(b.queues.length) / all) }));
}

/** For every queue the share of the cycles behind each of `columns` columns in which it executes, 0 to 1. */
export function stitches(recording, order, columns) {
  const row = new Map(order.map((q, k) => [q, k]));
  const out = new Float32Array(order.length * columns);
  const { cycle, queue } = recording.exec;
  const each = columns / (recording.last + 1);
  for (let i = 0; i < cycle.length; i++) {
    const r = row.get(queue[i]);
    if (r === undefined) continue;
    const from = Math.min(columns - 1, Math.floor(cycle[i] * each));
    const to = Math.max(from + 1, Math.min(columns, Math.round((cycle[i] + 1) * each)));
    // a stitch wider than a column fills all of its columns, narrower ones add up
    for (let x = from; x < to; x++) out[r * columns + x] = Math.min(1, out[r * columns + x] + Math.min(1, each));
  }
  return out;
}

const rgb = hex => [1, 3, 5].map(k => parseInt(hex.slice(k, k + 2), 16));

export class Weave {
  #cloth = null;

  constructor(canvas) {
    this.canvas = canvas;
    this.recording = null;
    this.blocks = [];
    this.cycle = 0;
    new ResizeObserver(() => {
      this.#cloth = null;
      this.draw();
    }).observe(canvas);
  }

  /** Show a run, or before one the bare threads of the machine. */
  show(recording, machine) {
    this.recording = recording;
    this.blocks = shares(recording ? threads(recording) : blocks(machine).map(b => ({ name: b.name, queues: b.queues.map(q => q.id) })));
    this.#cloth = null;
    this.cycle = 0;
    this.draw();
  }

  goto(cycle) {
    this.cycle = cycle;
    this.draw();
  }

  /** The block whose threads run at the height `y`, 0 to 1. */
  at(y) {
    return this.blocks.find(b => y < b.to)?.name;
  }

  #weave(W, H) {
    const cloth = document.createElement('canvas');
    [cloth.width, cloth.height] = [W, H];
    if (!this.blocks.length) return cloth;
    const g = cloth.getContext('2d');
    const image = g.createImageData(W, H);
    const out = image.data;
    let y = 0;
    for (const b of this.blocks) {
      const work = this.recording && stitches(this.recording, b.queues, W);
      const colour = rgb(TINTS[b.name]);
      const count = b.queues.length;
      const [top, high] = [y, Math.round(b.to * H) - y];
      for (; y < top + high; y++) {
        // the queues behind one row of pixels add up
        const first = Math.floor(((y - top) * count) / high);
        const end = Math.max(first + 1, Math.floor(((y - top + 1) * count) / high));
        // a thread is round: lit along the middle, dark at its edges
        const thread = high / count;
        const across = thread < 3 ? 1 : 0.4 + 0.7 * Math.sin((Math.PI * ((y - top + 0.5) % thread)) / thread);
        const edge = y - top < 1 && top ? 0.3 : 1;
        for (let x = 0; x < W; x++) {
          let much = 0;
          for (let k = first; work && k < end; k++) much += work[k * W + x];
          // the root lets a little work be seen
          const lit = Math.min(1, much) ** 0.42;
          const o = 4 * (y * W + x);
          for (let k = 0; k < 3; k++) out[o + k] = 22 + (colour[k] - 22) * (0.08 + 0.92 * Math.min(1, 1.4 * lit));
          out[o + 3] = 255;
        }
      }
    }
    g.putImageData(image, 0, 0);
    return cloth;
  }

  draw() {
    if (!this.canvas.clientWidth) return;
    const { g, w, h } = surface(this.canvas);
    if (!this.blocks.length) return;
    const { width: W, height: H } = this.canvas;
    this.#cloth ??= this.#weave(W, H);
    const last = this.recording?.last;
    // the slider's own place for the cycle
    const x = last ? (this.cycle / last) * w : 0;
    g.globalAlpha = 0.4;
    g.drawImage(this.#cloth, 0, 0, w, h);
    g.globalAlpha = 1;
    const cut = Math.round((x / w) * W);
    if (cut) g.drawImage(this.#cloth, 0, 0, cut, H, 0, 0, (cut / W) * w, h);
  }
}

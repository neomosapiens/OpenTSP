// The scene behind the page: a render of the empty chip (opentsp-web/scene.py), and the cycle in view drawn into it through the
// render's own camera. What executes lights up in the colour of its unit, and every value on a stream is a block of light.
import { blocks, position } from './chip.js';
import { surface } from './util.js';
import { TINTS, tints } from './weave.js';

/** The camera of the render, as scene.py prints it: from a place on the chip to the picture. */
const CAMERA = [
  [2.214032, -0.897136, 0, 0.209055],
  [0.692969, 1.710171, 3.347311, -1.626901],
  [0.328949, 0.811811, -0.482861, 15.602226],
  [0.328884, 0.811649, -0.482765, 15.799088],
];
/** The width and the depth of the chip in the render, and the rim around it. */
const [WIDE, DEEP, RIM] = [10, 5.6, 0.12];
const RATIO = 1.6;
const STREAMS = 32;
/** The heights of the units' light, of a value's foot and of its top. */
const [LOW, FOOT, TOP] = [0.12, 0.11, 0.196];
/** Per row of streams: a value's top and its light. */
const VALUES = [['#dff0ff', '96, 168, 255'], ['#ffe9d2', '255, 140, 52']];
const HEADINGS = [['East →', '#7dbbff'], ['← West', '#ffab6b']];
const NIGHT = '#010207';

/** Where a place on the chip is in the picture, in parts of its width and height, or null behind the camera. */
export function see(x, y, z) {
  const [u, v, , d] = CAMERA.map(([a, b, c, e]) => a * x + b * y + c * z + e);
  return d < 0.05 ? null : [(u / d + 1) / 2, (1 - v / d) / 2];
}

const CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => see(a * (WIDE / 2 + RIM), b * (DEEP / 2 + RIM), 0.1));
const [WEST, EAST] = [Math.min(...CORNERS.map(c => c[0])), Math.max(...CORNERS.map(c => c[0]))];
const [NORTH, SOUTH] = [Math.min(...CORNERS.map(c => c[1])), Math.max(...CORNERS.map(c => c[1]))];

/** The part of the chip that instruction queue `k` of the block works: a slice of the memory, or a share of another unit. */
function place(block, k, edge) {
  const n = block.queues.length;
  const [west, east] = [edge(block.from), edge(block.to)];
  let [column, columns, row, rows] = [0, 1, k, n];
  // the slices count from the vector unit outwards
  if (block.name.startsWith('MEM')) [column, columns, row, rows] = [block.name.endsWith('W') ? n - 1 - k : k, n, 0, 1];
  if (block.name === 'VXM') [column, columns, row, rows] = [k % 4, 4, Math.floor(k / 4), Math.ceil(n / 4)];
  const x = west + ((east - west) * column) / columns;
  const y = DEEP / 2 - (DEEP * row) / rows;
  return [x, x + (east - west) / columns, y - DEEP / rows, y];
}

const layer = () => {
  const canvas = document.createElement('canvas');
  return { canvas, g: canvas.getContext('2d') };
};

export class Theater {
  #picture = new Image();
  #key = null;
  /** The picture at the size of the screen, and a brighter one for where light falls on it. */
  #ground = layer();
  #bright = layer();
  /** The light: small pictures that blur when they are drawn large. */
  #near = layer();
  #far = layer();
  #lit = layer();
  #exposure = null;
  #at = -9;

  /** Draw the cycle that `chip` shows onto `canvas`, in the room that `book`, the program, leaves. */
  constructor(canvas, chip, book) {
    this.canvas = canvas;
    this.chip = chip;
    this.book = book;
    this.#picture.src = 'images/stage.webp';
    this.#picture.decode().then(() => {
      this.#key = null;
      this.draw();
    }, () => {}); // without it the values are drawn all the same
    const resized = new ResizeObserver(() => this.draw());
    resized.observe(canvas);
    resized.observe(book);
  }

  /** Where the whole picture goes, so that the chip fits beside the program, or above it on a narrow screen. */
  #frame(w, h) {
    const book = this.book.getBoundingClientRect();
    const beside = book.width < 0.7 * w;
    const [west, east, south] = beside ? [book.right + 66, w - 26, h - 212] : [14, w - 14, book.top - 56];
    const room = beside ? 0.53 * south : Math.max(60, south - 150);
    const wide = Math.min((east - west) / (EAST - WEST), (room / (SOUTH - NORTH)) * RATIO);
    const high = wide / RATIO;
    // on a narrow screen a lesson takes the room of the chip
    return { x: (west + east) / 2 - ((WEST + EAST) / 2) * wide, y: south - SOUTH * high, wide, high, roomy: w > 1000, hidden: !beside && south < 200 };
  }

  #prepare(w, h, scale, f) {
    const key = [w, h, scale, f.x, f.y, f.wide].join();
    if (key === this.#key) return;
    this.#key = key;
    const [ground, bright] = [this.#ground, this.#bright];
    [ground.canvas.width, ground.canvas.height] = [Math.round(w * scale), Math.round(h * scale)];
    ground.g.scale(scale, scale);
    ground.g.imageSmoothingQuality = 'high';
    ground.g.fillStyle = NIGHT;
    ground.g.fillRect(0, 0, w, h);
    if (this.#picture.naturalWidth) ground.g.drawImage(this.#picture, f.x, f.y, f.wide, f.high);
    for (const x of [bright, this.#lit]) [x.canvas.width, x.canvas.height] = [Math.ceil(w / 2), Math.ceil(h / 2)];
    bright.g.drawImage(ground.canvas, 0, 0, bright.canvas.width, bright.canvas.height);
    bright.g.globalCompositeOperation = 'color-dodge';
    bright.g.fillStyle = '#9a9a9a';
    bright.g.fillRect(0, 0, bright.canvas.width, bright.canvas.height);
  }

  draw() {
    if (!this.canvas.clientWidth) return;
    const { g, w, h } = surface(this.canvas);
    const f = this.#frame(w, h);
    g.fillStyle = NIGHT;
    g.fillRect(0, 0, w, h);
    if (f.hidden) return;
    this.#prepare(w, h, this.canvas.width / w, f);
    g.drawImage(this.#ground.canvas, 0, 0, w, h);
    const { machine, recording } = this.chip;
    if (!machine) return;

    const spot = (x, y, z) => {
      const at = see(x, y, z);
      return at && [f.x + at[0] * f.wide, f.y + at[1] * f.high];
    };
    /** Lay the path of a shape on the chip, given by its corners; false when a part of it is behind the camera. */
    const shape = (to, corners) => {
      const points = corners.map(c => spot(...c));
      if (points.includes(null)) return false;
      to.beginPath();
      points.forEach(p => to.lineTo(...p));
      to.closePath();
      return true;
    };
    const flat = (to, [x0, x1, y0, y1], z) => shape(to, [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]);

    const n = machine.registers;
    const step = WIDE / n;
    const lane = (DEEP / 2 - 0.12) / STREAMS;
    const edge = p => (p + 0.5) * step - WIDE / 2;
    const parts = blocks(machine);
    const works = recording ? this.#works(parts, edge) : [];
    this.#name(g, spot, parts, works, edge, f.roomy);
    if (!recording) return;

    const { cycle, part } = this.chip;
    const values = [...recording.flowing(cycle), ...recording.written(cycle)].map(v => {
      const east = v.row === 0;
      const way = (east ? 1 : -1) * Math.min(4, cycle - v.born + part) * step;
      const x = edge(position(v.row, v.gap, n) + (east ? part : -part));
      const y = (east ? DEEP / 2 - 0.08 : -0.04) - (v.stream + 0.5) * lane;
      return { row: v.row, x, y, way };
    });
    const open = this.#expose(values.length);

    // the light of all of it
    const { near, far } = this.#glow(w, h);
    for (const { color, box: [x0, x1, y0, y1] } of works) {
      for (const [to, much] of [[near, 0.34], [far, 0.5]]) {
        to.globalAlpha = much;
        to.fillStyle = color;
        if (flat(to, [x0 - 0.02, x1 + 0.02, y0, y1], LOW)) to.fill();
        to.globalAlpha = 1;
      }
    }
    for (const { row, x, y, way } of values) {
      for (const [to, much] of [[near, 0.8], [far, 0.62]]) {
        to.fillStyle = `rgba(${VALUES[row][1]}, ${much * open})`;
        if (flat(to, [x - step * 0.43, x + step * 0.43, y - lane * 0.5, y + lane * 0.5], 0.17)) to.fill();
      }
      far.fillStyle = `rgba(${VALUES[row][1]}, ${0.22 * open})`;
      if (way && flat(far, [x - way, x, y - lane * 0.4, y + lane * 0.4], 0.17)) far.fill();
    }
    this.#shine(g, w, h);

    for (const { color, box } of works) {
      if (!flat(g, box, LOW)) continue;
      g.globalAlpha = 0.62;
      g.fillStyle = color;
      g.fill();
      g.globalAlpha = 1;
      g.strokeStyle = color;
      g.lineWidth = 1.4;
      g.stroke();
    }
    // the way each value came, then the values, the far ones first
    for (const { row, x, y, way } of values) {
      const [from, to] = [spot(x - way, y, 0.16), spot(x, y, 0.16)];
      if (!way || !from || !to) continue;
      const fade = g.createLinearGradient(...to, ...from);
      fade.addColorStop(0, `rgba(${VALUES[row][1]}, ${0.35 + 0.6 * open})`);
      fade.addColorStop(1, `rgba(${VALUES[row][1]}, 0)`);
      g.fillStyle = fade;
      if (flat(g, [x - way, x, y - lane * 0.2, y + lane * 0.2], 0.16)) g.fill();
    }
    g.globalCompositeOperation = 'source-over';
    values.sort((a, b) => b.y - a.y || b.x - a.x);
    for (const { row, x, y } of values) {
      const [x0, x1, y0, y1] = [x - step * 0.425, x + step * 0.425, y - lane * 0.47, y + lane * 0.47];
      const [top, light] = VALUES[row];
      g.fillStyle = `rgb(${light})`;
      // the two sides that face the camera
      for (const [a, b] of [[[x0, y0], [x1, y0]], [[x0, y0], [x0, y1]]]) {
        if (shape(g, [[...a, FOOT], [...b, FOOT], [...b, TOP], [...a, TOP]])) g.fill();
      }
      g.fillStyle = `color-mix(in srgb, ${top} ${Math.round(48 + 52 * open)}%, rgb(${light}))`;
      if (flat(g, [x0, x1, y0, y1], TOP)) g.fill();
    }
    g.globalCompositeOperation = 'lighter';
    g.globalAlpha = 0.5;
    g.drawImage(this.#near.canvas, 0, 0, w, h);
    g.globalAlpha = 1;
    g.globalCompositeOperation = 'source-over';
  }

  /** What executes in the cycle: {block, color, text, box}. */
  #works(parts, edge) {
    const { machine, recording, cycle } = this.chip;
    const { exec, texts, queueName } = recording;
    const colors = tints(machine);
    return recording.executing(cycle).flatMap(i => {
      const id = exec.queue[i];
      const block = parts.find(b => b.queues.some(q => q.id === id));
      if (!block) return [];
      const text = `${queueName.get(id)} ${texts[exec.text[i]].split(' ')[0]}`;
      return [{ block, color: colors.get(id), text, box: place(block, block.queues.findIndex(q => q.id === id), edge) }];
    });
  }

  /** The name of every unit at the near edge of the chip, and under it what the unit does. */
  #name(g, spot, parts, works, edge, roomy) {
    const { fontFamily } = getComputedStyle(this.book);
    const taken = [];
    // words that would run into others stand lower
    const put = (words, x, y, high) => {
      const half = g.measureText(words).width / 2 + 6;
      while (taken.some(t => x - half < t.east && x + half > t.west && y < t.low && y + high > t.y)) y += 5;
      taken.push({ west: x - half, east: x + half, y, low: y + high });
      g.fillText(words, x, y);
    };
    g.textAlign = 'center';
    g.textBaseline = 'top';
    const under = parts.map(b => spot((edge(b.from) + edge(b.to)) / 2, -DEEP / 2 - 0.2, 0));
    parts.forEach((b, k) => {
      g.font = `600 ${roomy ? 13 : 10}px ${fontFamily}`;
      g.fillStyle = works.some(x => x.block === b) ? TINTS[b.name] : '#ffffff8c';
      put(roomy ? b.name : b.name.slice(0, 3), under[k][0], under[k][1] + 8, roomy ? 15 : 9);
    });
    if (!roomy) return;
    g.font = `500 12px ${getComputedStyle(this.canvas).fontFamily}`;
    parts.forEach((b, k) => {
      const mine = works.filter(x => x.block === b);
      if (!mine.length) return;
      g.fillStyle = TINTS[b.name];
      put(mine[0].text + (mine.length > 1 ? ` +${mine.length - 1}` : ''), under[k][0], under[k][1] + 27, 14);
    });
    // the streams that run east cross the far half of the chip, those that run west the near one
    g.font = `500 12px ${fontFamily}`;
    g.textAlign = 'right';
    g.textBaseline = 'middle';
    HEADINGS.forEach(([words, color], row) => {
      g.fillStyle = color;
      g.fillText(words, ...spot(-WIDE / 2 - 0.3, row ? -DEEP / 4 : DEEP / 4, 0.1));
    });
  }

  /** How much light each value gets: less among many. It changes slowly from one cycle to the next. */
  #expose(count) {
    const wanted = 1 / (1 + (count / 55) ** 1.25);
    const { cycle, part } = this.chip;
    const follows = part || Math.abs(cycle - this.#at) <= 1 || this.chip.heat;
    this.#at = cycle;
    this.#exposure = this.#exposure === null || !follows ? wanted : this.#exposure + (wanted - this.#exposure) * (wanted < this.#exposure ? 0.5 : 0.08);
    return this.#exposure;
  }

  /** The empty pictures that the light is drawn into, at the scale of the screen. */
  #glow(w, h) {
    for (const [{ canvas, g }, by] of [[this.#near, 5], [this.#far, 26]]) {
      [canvas.width, canvas.height] = [Math.ceil(w / by), Math.ceil(h / by)];
      g.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
      g.globalCompositeOperation = 'lighter';
    }
    return { near: this.#near.g, far: this.#far.g };
  }

  /** Lay the light over the scene: on the chip it brightens the picture itself. */
  #shine(g, w, h) {
    const { canvas, g: on } = this.#lit;
    on.globalCompositeOperation = 'source-over';
    on.fillStyle = '#000';
    on.fillRect(0, 0, canvas.width, canvas.height);
    on.imageSmoothingQuality = 'high';
    on.globalCompositeOperation = 'lighter';
    for (let i = 0; i < 5; i++) on.drawImage(this.#far.canvas, 0, 0, canvas.width, canvas.height);
    on.globalCompositeOperation = 'multiply';
    on.drawImage(this.#bright.canvas, 0, 0);
    g.imageSmoothingQuality = 'high';
    g.globalCompositeOperation = 'lighter';
    g.drawImage(canvas, 0, 0, w, h);
    g.globalAlpha = 0.7;
    g.drawImage(this.#far.canvas, 0, 0, w, h);
    g.globalAlpha = 1;
    g.drawImage(this.#near.canvas, 0, 0, w, h);
  }
}

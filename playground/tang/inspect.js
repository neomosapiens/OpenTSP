// Inspect the queue text in the *linked* image. These display objects never feed the simulator.
import { $, el, surface } from '../js/util.js';

const fmt = n => n == null ? '—' : n.toLocaleString('en-US');
const groups = [
  ['MXM W', 104, 6], ['SXM W', 116, 14], ['MEM W', 0, 12], ['VXM', 88, 16],
  ['MEM E', 44, 12], ['SXM E', 130, 14], ['MXM E', 110, 6],
];
export const boundaries = [0, 19, 35, 51, 67, 83, 99, 115, 130, 158];
export const labels = ['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4', 'Layer 5', 'Layer 6', 'Layer 7', 'Layer 8', 'LM head + ID'];
export const role = { matvec: 'Matrix projection', update: 'Cache update', dotrows: 'Attention scores', dotcols: 'Weighted values',
  vector: 'Vector operations', rank: 'Running maximum', contract: 'Vocabulary projection', index: 'Return token ID' };

export function directory(spec, code, boot = false) {
  const base = spec.bytes - code.length;
  const data = new DataView(code.buffer, code.byteOffset, code.length);
  const word = at => data.getUint32(at - base, true);
  const list = 32 * word(spec.bytes - 32 + (boot ? 0 : 8));
  const stages = [];
  for (let at = list; word(at); at += 4) {
    const address = word(at) & 0x1ffffff;
    const queues = new Map();
    let p = 32 * word(address * 32);
    while (p < address * 32 && word(p)) {
      const q = word(p) >>> 24, length = word(p) & 0xffffff;
      if (!spec.queues[q] || !length || length > 128) throw new Error('Invalid queue image.');
      p += 4;
      queues.set(q, Array.from({ length }, (_, k) => word(p + 4 * k)));
      p += 4 * length;
    }
    stages.push({ address, queues, name: boot ? 'Boot' : spec.roles[stages.length] + stages.length });
  }
  if (stages.length !== (boot ? 1 : spec.roles.length)) throw new Error('Unexpected launch count.');
  return stages;
}

export class Inspector {
  selected = 131;
  viewed = null;
  steps = [];
  constructor(spec, stages) {
    this.spec = spec;
    this.stages = stages;
    this.queueIds = groups.flatMap(([, a, n]) => Array.from({ length: n }, (_, i) => a + i));
    $('labels').style.gridTemplateRows = groups.map(([, , n]) => n + 'fr').join(' ');
    $('labels').replaceChildren(...groups.map(([label]) => el('div', {}, label)));
    $('stage').replaceChildren(...stages.map(({ name }, i) => new Option(i + ' · ' + name, i)));
    $('stage').onchange = () => this.select(+$('stage').value);
    $('prev').onclick = () => this.select(this.index - 1);
    $('next').onclick = () => this.select(this.index + 1);
    $('queue').onchange = () => this.words();
    $('measure').onchange = () => this.draw();
    $('step').onchange = () => this.show(+$('step').value);
    for (const b of document.querySelectorAll('[data-idx]')) b.onclick = () => this.select(+b.dataset.idx);
    const point = e => {
      const box = $('heat').getBoundingClientRect();
      const col = Math.min(this.size - 1, Math.floor(this.size * (e.clientX - box.left) / box.width));
      const q = this.queueIds[Math.floor(this.queueIds.length * (e.clientY - box.top) / box.height)];
      return [col, q];
    };
    $('heat').onclick = e => this.select(...point(e));
    $('heat').onpointermove = e => {
      const [i, q] = point(e);
      if (!stages[i] || !spec.queues[q]) return;
      const words = stages[i].queues.get(q)?.length ?? 0;
      const count = this.viewed && (new Map(this.viewed.rows[i].dispatch).get(q) ?? 0);
      $('heat').title = stages[i].name + ' · ' + spec.queues[q] + ' · ' + words + ' initial words'
        + (count == null ? '' : ' · ' + fmt(count) + ' dispatches');
    };
    this.reset();
    new ResizeObserver(() => this.draw()).observe($('heat'));
  }

  reset() {
    this.steps = [];
    $('step').replaceChildren(new Option('Linked program', -1));
    this.show(-1);
    this.live();
  }

  live(index) {
    $('live').hidden = index == null || index >= this.size;
    if (!$('live').hidden) this.mark('live', index);
  }

  add(step) {
    const label = step.next == null ? 'Prefill' : 'Decode';
    $('step').add(new Option(label + ' · position ' + step.position, this.steps.length));
    this.steps.push(step);
    this.show(this.steps.length - 1);
  }

  show(pos) {
    const step = this.viewed = this.steps[pos] ?? null;
    $('step').value = String(pos);
    this.size = step?.rows.length ?? this.stages.length;
    const m = $('measure');
    m.options[1].disabled = !step;
    m.value = step ? 'dispatch' : 'words';
    for (const option of $('stage').options) option.disabled = +option.value >= this.size;
    for (const b of document.querySelectorAll('[data-idx]')) b.disabled = +b.dataset.idx >= this.size;
    for (const b of $('tokens').children) b.setAttribute('aria-pressed', +b.dataset.pos === pos);
    $('cost').hidden = !step;
    if (step) {
      const head = step.rows.reduce((sum, r, i) => sum + (['contract', 'rank'].includes(this.spec.roles[i]) ? r.cycles : 0), 0);
      const percent = 100 * head / step.cycles;
      $('split').textContent = (step.next == null ? 'Prefill' : 'Decode') + ' · ' + fmt(step.cycles) + ' cycles';
      $('head').textContent = step.next == null ? 'No LM head in prefill' : 'LM head · ' + fmt(head) + ' cycles · ' + percent.toFixed(1) + '%';
      $('ratio').style.width = percent + '%';
    }
    this.draw();
    this.select(Math.min(this.size - 1, this.selected), null, false);
  }

  draw() {
    const { g, w, h } = surface($('heat'));
    if (!w || !h) return;
    const dx = w / this.size, dy = h / this.queueIds.length;
    const dispatch = $('measure').value === 'dispatch' && this.viewed;
    const colors = ['#499dff', '#be97ff', '#ff88a3'];
    g.fillStyle = '#101520';
    g.fillRect(0, 0, w, h);
    const rows = new Map(this.queueIds.map((q, k) => [q, k]));
    for (let i = 0; i < this.size; i++) {
      const values = dispatch ? this.viewed.rows[i].dispatch : this.stages[i].queues;
      for (const [q, v] of values) {
        const k = rows.get(q);
        const n = dispatch ? v : v.length;
        g.globalAlpha = .27 + .73 * Math.min(1, Math.log2(n + 1) / (dispatch ? 10 : 7));
        g.fillStyle = colors[k < 32 ? 0 : k < 48 ? 1 : 2];
        g.fillRect(i * dx, k * dy, dx * .89, dy * .86);
      }
    }
    g.globalAlpha = 1;
    g.fillStyle = '#020409';
    let y = 0;
    for (const [, , n] of groups) {
      y += n;
      g.fillRect(0, y * dy - 1, w, 1.5);
    }
    $('axis').replaceChildren();
    for (let i = 0; i < labels.length && boundaries[i] < this.size; i++) {
      const len = Math.min(this.size, boundaries[i + 1]) - boundaries[i];
      const short = i === 8 ? 'Head' : 'L' + (i + 1);
      const label = dx * len > (i === 8 ? 100 : 68) ? labels[i] : short;
      if (boundaries[i]) g.fillRect(boundaries[i] * dx - 1, 0, 1, h);
      $('axis').append(el('span', { style: 'width:' + len * 100 / this.size + '%' }, dx * len > 16 ? label : ''));
    }
    $('caption').textContent = this.queueIds.length + ' queues × ' + this.size + ' launches · brighter means more ' +
      (dispatch ? 'dispatches' : 'words');
  }

  mark(id, i) {
    $(id).style.left = (i * 100 / this.size) + '%';
    $(id).style.width = (100 / this.size) + '%';
  }

  select(i, q, remember = true) {
    if (i < 0 || i >= this.size) return;
    if (remember) this.selected = i;
    this.index = i;
    this.mark('cursor', i);
    $('stage').value = String(i);
    $('prev').disabled = i === 0;
    $('next').disabled = i === this.size - 1;
    for (const b of document.querySelectorAll('[data-idx]')) b.setAttribute('aria-pressed', +b.dataset.idx === i);
    const s = this.stages[i], row = this.viewed?.rows[i];
    const title = i === 0 ? 'Embedding and position' : role[this.spec.roles[i]];
    $('name').textContent = title + ' · ' + s.name;
    $('detail').textContent = 'Descriptor @' + s.address + ' · ' + s.queues.size + ' initial queues' +
      (row ? ' · ' + fmt(row.dispatch.reduce((sum, [, n]) => sum + n, 0)) + ' dispatches' : '');
    $('cycles').textContent = fmt(row?.cycles);
    $('reads').textContent = fmt(row?.read);
    $('writes').textContent = fmt(row?.written);
    const previous = q ?? +$('queue').value;
    const ids = new Set([...s.queues.keys(), ...(row?.dispatch ?? []).map(([id]) => id)]);
    $('queue').replaceChildren(...Array.from(ids, k => new Option(this.spec.queues[k], k)));
    if (ids.has(previous)) $('queue').value = String(previous);
    this.words();
  }

  words() {
    const q = +$('queue').value;
    const words = this.stages[this.index].queues.get(q) ?? [];
    const row = this.viewed?.rows[this.index];
    $('iq').textContent = words.length + ' / 128 words' + (row ? ' · ' + fmt(new Map(row.dispatch).get(q) ?? 0) + ' dispatches' : '');
    const lines = [];
    const hex = n => n.toString(16).padStart(8, '0');
    for (let i = 0; i < words.length; i += 8) lines.push(hex(i * 4) + '   ' + words.slice(i, i + 8).map(hex).join(' '));
    $('hex').textContent = lines.join('\n') || 'No initial text in this queue.';
  }
}

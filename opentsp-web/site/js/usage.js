// How much of a run the units work. A queue works in a cycle in which it executes an instruction, however many: a memory slice
// can read and write together. Every queue can start instructions in every cycle, so all cycles are the most there is.
import { blocks } from './chip.js';
import { lowerBound } from './recording.js';
import { $, el, plural } from './util.js';

/** The cycles of a part of the run: {title, cycles, units, instructions}. */
class Part {
  constructor(title, groups) {
    this.title = title;
    this.cycles = 0;
    this.units = groups.map(({ name, queues }) => ({ name, instructions: 0, any: 0, last: -1, queues: queues.map(q => ({ id: q.id, name: q.name, instructions: 0, worked: 0, first: null, last: -1 })) }));
  }

  get instructions() {
    return this.units.reduce((k, u) => k + u.instructions, 0);
  }

  /** The instructions of the recording in the cycles `from` to `to`, which come after those added before. */
  add({ cycle, queue }, from, to, place) {
    this.cycles += to - from + 1;
    for (let i = lowerBound(cycle, from); i < cycle.length && cycle[i] <= to; i++) {
      const at = place.get(queue[i]);
      if (!at) continue; // the control channel belongs to no unit
      const unit = this.units[at[0]];
      const q = unit.queues[at[1]];
      unit.instructions++;
      q.instructions++;
      q.first ??= cycle[i];
      if (unit.last !== cycle[i]) [unit.last, unit.any] = [cycle[i], unit.any + 1];
      if (q.last !== cycle[i]) [q.last, q.worked] = [cycle[i], q.worked + 1];
    }
  }
}

/** The use of the units in a run: `whole`, by stage name in `stages`, and by group in `groups`. */
export class Usage {
  constructor(recording) {
    const parts = blocks(recording.machine);
    const place = new Map(parts.flatMap((b, k) => b.queues.map((q, i) => [q.id, [k, i]])));
    const make = (title, spans) => {
      const part = new Part(title, parts);
      for (const s of spans) part.add(recording.exec, s.from, s.to, place);
      return part;
    };
    this.whole = make(recording.summary?.launch === undefined ? 'Whole run' : 'This launch', [{ from: 0, to: recording.last }]);
    const { list = [], groups = [] } = recording.stages ?? {};
    this.stages = [...Map.groupBy(list, s => s.name)].map(([name, spans]) => make(name, spans));
    // a group of one stage says nothing that its stage does not
    this.groups = groups.filter(g => g.stages.length > 1).map(g => make(g.name, [g]));
  }
}

/** The queue that works most; null when none does. */
export const busiest = unit => unit.queues.reduce((a, q) => (q.worked > (a?.worked ?? 0) ? q : a), null);

/** The share of the cycles that its queues work, one with the other. */
export const average = (unit, cycles) => unit.queues.reduce((k, q) => k + q.worked, 0) / unit.queues.length / cycles;

/** A share as a percentage. A little work is never shown as none, nor nearly all as all. */
export function percent(x) {
  if (x > 0 && x < 0.001) return '<0.1%';
  if (x < 1 && x >= 0.9995) return '>99.9%';
  return `${(100 * x).toFixed(1)}%`;
}

/** The panel. `jump` goes to a cycle. */
export class UsagePanel {
  #recording = null;
  #usage = null;
  #shown = 'whole';
  #open = new Set();
  #jump;

  constructor(jump) {
    this.#jump = jump;
    $('part').onchange = e => this.#choose(e.target.value);
  }

  /** Another run, or null. The numbers are worked out when the panel is in view. */
  show(recording) {
    this.#recording = recording;
    this.#usage = null;
    $('no-usage').hidden = recording !== null;
    $('has-usage').hidden = recording === null;
    this.draw();
  }

  draw() {
    if (!this.#recording || $('pane-usage').hidden) return;
    if (!this.#usage) {
      this.#usage = new Usage(this.#recording);
      this.#menu();
    }
    const part = this.#parts.get(this.#shown);
    const { cycles, instructions, units } = part;
    const queues = units.flatMap(u => u.queues);
    $('usage-sum').textContent = [
      ...(this.#recording.summary.launch === undefined ? [plural(cycles, 'cycle')] :
        [plural(cycles, 'ISS tick') + ' including ' + this.#recording.summary.prime + ' to prime the FIFO', plural(instructions, 'instruction')]),
      `${(instructions / cycles).toFixed(1)} instructions per cycle on average`,
      `${queues.filter(q => q.worked).length} of ${plural(queues.length, 'queue')} used`,
      ...(this.#recording.summary.recording.truncated_at === null ? [] : [`counted up to cycle ${this.#recording.last.toLocaleString('en')}, where the recording ends`]),
    ].join(' · ');
    $('units').replaceChildren(...units.flatMap(u => this.#unit(u, cycles)));
    this.#heat();
  }

  #choose(key) {
    this.#shown = $('part').value = key;
    this.draw();
  }

  get #parts() {
    const { whole, stages, groups } = this.#usage;
    return new Map([['whole', whole], ...stages.map(s => [`stage ${s.title}`, s]), ...groups.map((g, k) => [`group ${k} ${g.title}`, g])]);
  }

  #menu() {
    const parts = this.#parts;
    if (!parts.has(this.#shown)) this.#shown = 'whole';
    const options = kind => [...parts].filter(([key]) => key.startsWith(kind)).map(([key, p]) => el('option', { value: key }, p.title));
    const { stages, groups } = this.#usage;
    $('part').replaceChildren(
      ...options('whole'),
      stages.length ? el('optgroup', { label: 'Stages of one name together' }, ...options('stage ')) : '',
      groups.length ? el('optgroup', { label: 'Groups of stages' }, ...options('group ')) : '',
    );
    $('part').value = this.#shown;
    $('part').closest('label').hidden = parts.size === 1;
  }

  /** The row of a unit, and its queues under it when it is open. */
  #unit(u, cycles) {
    const open = this.#open.has(u.name);
    const top = busiest(u);
    const queue = q => el('button', { class: 'link', title: `cycle ${q.first.toLocaleString('en')}`, onclick: () => this.#jump(q.first) }, q.name);
    const toggle = () => {
      open ? this.#open.delete(u.name) : this.#open.add(u.name);
      this.draw();
      $('units').querySelector(`[data-unit="${u.name}"]`).focus();
    };
    const row = el(
      'tr',
      { class: u.any ? null : 'idle' },
      el('th', { scope: 'row' }, el('button', { class: 'fold', 'aria-expanded': String(open), 'data-unit': u.name, onclick: toggle }, u.name)),
      el('td', { class: 'number' }, percent(u.any / cycles)),
      el('td', { class: 'wide' }, u.any ? el('i', { style: `width: ${(100 * u.any) / cycles}%` }) : null),
      el('td', { class: 'number' }, percent(average(u, cycles))),
      el('td', {}, ...(top ? [queue(top), ` ${percent(top.worked / cycles)}`] : ['none'])),
      el('td', { class: 'number' }, `${u.queues.filter(q => q.worked).length} of ${u.queues.length}`),
      el('td', { class: 'number' }, u.instructions.toLocaleString('en')),
    );
    if (!open) return [row];
    const cells = u.queues.map(q =>
      el('li', { class: q.worked ? null : 'idle' }, q.worked ? queue(q) : el('span', {}, q.name), el('span', { class: 'meter' }, el('i', { style: `width: ${(100 * q.worked) / cycles}%` })), el('span', { class: 'number' }, percent(q.worked / cycles))),
    );
    return [row, el('tr', { class: 'queues' }, el('td', { colspan: 7 }, el('ul', {}, ...cells)))];
  }

  /** Stages by units: where in the run each unit works. */
  #heat() {
    const { stages, whole } = this.#usage;
    $('heat').hidden = stages.length < 2;
    if (stages.length < 2) return;
    const most = Math.max(...stages.flatMap(s => s.units.map(u => u.any / s.cycles)));
    $('by-stage').replaceChildren(
      el('tr', {}, el('th', { scope: 'col' }, 'Stage'), ...whole.units.map(u => el('th', { scope: 'col', class: 'number' }, u.name))),
      ...stages.map(s => {
        const key = `stage ${s.title}`;
        return el(
          'tr',
          { class: key === this.#shown ? 'now' : null },
          el('th', { scope: 'row' }, el('button', { class: 'link', onclick: () => this.#choose(key) }, s.title)),
          ...s.units.map(u => {
            const x = u.any / s.cycles;
            return el('td', { class: 'number', style: `--much: ${((34 * x) / most).toFixed(1)}%` }, u.any ? percent(x) : '–');
          }),
        );
      }),
    );
  }
}

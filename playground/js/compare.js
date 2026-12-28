// Two runs side by side: the one in view, and the last run of another program or one that the reader kept.
import { $, el, plural } from './util.js';
import { Usage, percent } from './usage.js';

const SHOWN = 6; // words that differ, by name

const number = x => x.toLocaleString('en');
/** A difference with its sign, and with `digits` behind the point. */
function signed(x, digits = 0) {
  const size = Math.abs(x).toLocaleString('en', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return Number(size.replaceAll(',', '')) === 0 ? '0' : `${x > 0 ? '+' : '−'}${size}`;
}

/** What a comparison needs of a run, without its recording. `program` has at least {title, source, data, weights}. */
export function digest(recording, program) {
  const s = recording.summary;
  const cycles = (s.last_cycle ?? -1) + 1;
  // a value can still move in the cycle after the last one that counts
  const end = Math.min(recording.last, cycles - 1);
  const stages = (recording.stages?.list ?? []).filter(x => x.from <= end).map(({ group, name, from, to }) => ({ group, name, from, to: Math.min(to, end) }));
  const { whole } = new Usage(recording);
  return {
    ...program,
    profile: s.machine.profile,
    config: s.machine.config,
    cycles,
    instructions: s.recording.counts.executed,
    problems: s.diagnostic_count,
    early: Boolean(s.error),
    met: s.expectations_met,
    /** How many cycles the stages and the units speak of. */
    seen: end + 1,
    stages,
    units: whole.units.map(u => ({ name: u.name, share: u.any / whole.cycles })),
    queues: whole.units.flatMap(u => u.queues).filter(q => q.worked).length,
    words: new Map(s.results.flatMap(r => r.words.map(([slice, addr], k) => [`${slice}:0x${addr.toString(16)}`, r.hex[k]]))),
    sent: s.egress.map(e => e.hex),
  };
}

/** The cycles by stage name; those before the first stage have the name null. */
function byName(run) {
  const out = new Map();
  if (run.stages.length && run.stages[0].from > 0) out.set(null, run.stages[0].from);
  for (const s of run.stages) out.set(s.name, (out.get(s.name) ?? 0) + s.to - s.from + 1);
  return out;
}

/** The run `now` against the run `before`: {fewer, words, sent, stages, units}. */
export function compare(before, now) {
  const both = [...now.words.keys()].filter(w => before.words.has(w));
  const [a, b] = [byName(before), byName(now)];
  // a stage that only one run has, has no cycles in the other
  const names = before.stages.length && now.stages.length ? [...new Set([...a.keys(), ...b.keys()])] : [];
  return {
    fewer: before.cycles - now.cycles,
    words: { both: both.length, differ: both.filter(w => before.words.get(w) !== now.words.get(w)) },
    sent: before.sent.length + now.sent.length ? before.sent.length === now.sent.length && before.sent.every((x, k) => x === now.sent[k]) : null,
    stages: names.map(name => ({ name, before: a.get(name) ?? null, now: b.get(name) ?? null })),
    units: now.units.map((u, k) => ({ name: u.name, before: before.units[k].share, now: u.share })),
  };
}

/** The difference in words. */
export function verdict(before, now) {
  const fewer = before.cycles - now.cycles;
  if (!fewer) return 'Both runs take the same number of cycles.';
  if (!before.cycles || !now.cycles) return `The run now takes ${plural(now.cycles, 'cycle')}, the one before ${number(before.cycles)}.`;
  const share = percent(Math.abs(fewer) / before.cycles);
  const times = Math.max(before.cycles, now.cycles) / Math.min(before.cycles, now.cycles);
  const factor = times < 1.01 ? '' : `, ${times.toFixed(times < 10 ? 2 : 1)} times as ${fewer > 0 ? 'fast' : 'slow'}`;
  return `${plural(Math.abs(fewer), 'cycle')} ${fewer > 0 ? 'fewer' : 'more'} than before (${share}${factor}).`;
}

/** What to know before trusting the difference, as [{text, bad}]. */
export function remarks(before, now, { words, sent }) {
  const out = [];
  const say = (text, bad = false) => out.push({ text, bad });
  for (const [run, name] of [[before, 'before'], [now, 'now']]) {
    if (run.early) say(`The run ${name} ended early, so its cycles are not those of the whole program.`, true);
    else if (run.problems) say(`The run ${name} has ${plural(run.problems, 'problem')}, so its results may be wrong.`, true);
    if (run.met === false) say(`In the run ${name} a result is not the expected one.`, true);
    if (run.seen < run.cycles) say(`The run ${name} was too long to record in full: its stages and units are counted up to cycle ${number(run.seen - 1)}.`);
  }
  if (before.config !== now.config) say(before.profile === now.profile ? 'The two runs are on different chips.' : `The two runs are on different chips, ${before.profile} before and ${now.profile} now.`);
  const other = before.data !== now.data || before.weights !== now.weights;
  if (words.differ.length) {
    const names = words.differ.slice(0, SHOWN).join(', ') + (words.differ.length > SHOWN ? ' and others' : '');
    const some = words.both === 1 ? 'the one word' : `${number(words.differ.length)} of the ${number(words.both)} words`;
    say(`The results differ in ${some} that both runs show: ${names}.${other ? ' The data differ as well, which can be the reason.' : ''}`, !other);
  } else if (words.both) say(`The results are the same: ${words.both === 1 ? 'the one word' : `all ${number(words.both)} words`} that both runs show.${other ? ' The data differ, though.' : ''}`);
  else if (sent === null) say('The data sheets show no word in both runs, so the results cannot be compared.');
  if (sent !== null) say(sent ? 'Both runs sent the same vectors to the host.' : 'The runs sent different vectors to the host.', !sent && !other);
  return out;
}

/** The panel. `open(run)` puts the program of a run into the editors. */
export class ComparePanel {
  #open;
  #recording = null;
  #program = null;
  #digest = null;
  /** The last run that was in view, when none is. */
  #left = null;
  #before = null;
  #kept = null;
  #drawn = false;

  constructor(open) {
    this.#open = open;
    $('keep').onclick = () => {
      this.#kept = this.#now;
      this.#redraw();
    };
    $('unkeep').onclick = () => {
      this.#kept = null;
      this.#redraw();
    };
    $('reopen').onclick = () => this.#open(this.#base);
  }

  get #now() {
    this.#digest ??= this.#recording && digest(this.#recording, this.#program);
    return this.#digest;
  }

  /** The run to compare with, or null. */
  get #base() {
    return this.#kept && this.#kept !== this.#digest ? this.#kept : this.#kept ? null : this.#before;
  }

  /** Another run and its program, or null. */
  show(recording, program = null) {
    // the words of a story are runs of one program: only one of another is worth comparing with
    if (this.#recording && this.#program.source !== program?.source) this.#left = this.#now;
    if (this.#left && program && this.#left.source !== program.source) this.#before = this.#left;
    if (program) this.#left = null;
    this.#recording = recording;
    this.#program = program;
    // the run that was kept stays the one it was
    this.#digest = null;
    this.#redraw();
  }

  #redraw() {
    this.#drawn = false;
    this.draw();
  }

  draw() {
    if (this.#drawn || $('pane-compare').hidden) return;
    this.#drawn = true;
    const now = this.#now;
    const before = this.#base;
    const own = now !== null && this.#kept === now;
    $('keep').hidden = !now || own;
    $('unkeep').hidden = !this.#kept;
    $('reopen').hidden = !before;
    $('has-compare').hidden = !now || !before;
    const name = run => el('b', {}, run.title);
    $('compared').replaceChildren(
      ...(own
        ? ['The run in view is kept. Change the program or open another one, and run it to see the difference.']
        : !now
          ? [before ? 'Run the program to compare it with ' : 'Run the program first.', ...(before ? [name(before), `, ${plural(before.cycles, 'cycle')}.`] : [])]
          : !before
            ? ['Change the program or open another version, and run it. The two runs are then set side by side here.']
            : [this.#kept ? 'Before is the run you kept: ' : 'Before is the last run of another program: ', name(before), '. Now is the run in view: ', name(now), '.']),
    );
    if (now && before) this.#sides(before, now);
  }

  #sides(before, now) {
    const c = compare(before, now);
    $('verdict').textContent = verdict(before, now);
    $('remarks').replaceChildren(...remarks(before, now, c).map(r => el('li', { class: r.bad ? 'bad' : null }, r.text)));
    // both on one scale, so that the shorter bar is the faster run
    const most = Math.max(before.cycles, now.cycles, 1);
    $('lengths').replaceChildren(...[['Before', before], ['Now', now]].flatMap(([name, run]) => [el('b', {}, name), this.#bar(run, most), el('span', { class: 'number' }, plural(run.cycles, 'cycle'))]));
    const rate = run => (run.cycles ? run.instructions / run.cycles : 0);
    const row = (name, a, b, difference) => el('tr', {}, el('th', { scope: 'row' }, name), ...[a, b, difference].map(x => el('td', { class: 'number' }, x)));
    const count = (name, a, b) => row(name, number(a), number(b), signed(b - a));
    $('figures').replaceChildren(
      count('Cycles', before.cycles, now.cycles),
      count('Instructions', before.instructions, now.instructions),
      row('Instructions per cycle', rate(before).toFixed(2), rate(now).toFixed(2), signed(rate(now) - rate(before), 2)),
      count('Queues used', before.queues, now.queues),
      count('Problems', before.problems, now.problems),
    );
    this.#stages(c.stages, before, now);
    $('unit-changes').replaceChildren(...c.units.map(u => row(u.name, percent(u.before), percent(u.now), signed(100 * (u.now - u.before), 1))));
  }

  /** A run as a bar of its groups of stages. */
  #bar(run, most) {
    const parts = [];
    let at = 0;
    const add = (to, name) => {
      const cycles = to - at + 1;
      const title = `${name}, ${plural(cycles, 'cycle')}`;
      if (cycles > 0) parts.push(el('div', { style: `flex: ${cycles} 1 0`, title }, el('span', {}, name)));
      at = to + 1;
    };
    run.stages.forEach((s, k) => {
      if (!k) add(s.from - 1, 'Before the first stage');
      const next = run.stages[k + 1];
      if (next?.group !== s.group || s.group === s.name) add(s.to, s.group);
    });
    add(run.cycles - 1, run.stages.length ? 'Not recorded' : 'The whole run');
    return el('div', { class: 'length' }, el('div', { class: 'strip', style: `width: ${(100 * run.cycles) / most}%` }, ...parts));
  }

  #stages(rows, before, now) {
    $('stage-changes').closest('table').hidden = !rows.length;
    $('no-stage-changes').hidden = rows.length > 0;
    $('no-stage-changes').textContent = before.stages.length || now.stages.length
      ? 'Only one of the two programs names its stages. When both do, this page compares them one by one.'
      : 'When both programs name their stages in comments such as “; stage @cycle=7: Add”, this page compares them one by one.';
    const most = Math.max(...rows.flatMap(r => [r.before ?? 0, r.now ?? 0]), 1);
    const pair = r => el('td', { class: 'wide pair', 'aria-hidden': 'true' }, ...[r.before, r.now].map((x, k) => el('i', { class: k ? null : 'k-before', style: x ? `width: ${(100 * x) / most}%` : 'visibility: hidden' })));
    $('stage-changes').replaceChildren(
      ...rows.map(r =>
        el(
          'tr',
          {},
          el('th', { scope: 'row' }, r.name ?? 'Before the first stage'),
          ...[r.before, r.now].map(x => el('td', { class: 'number' }, x === null ? '–' : number(x))),
          el('td', { class: 'number' }, signed((r.now ?? 0) - (r.before ?? 0))),
          pair(r),
        ),
      ),
    );
  }
}

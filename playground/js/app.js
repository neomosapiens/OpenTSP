// The page: it holds a program and its data sheet, asks the simulator to check and run them, shows any cycle of the run on
// the chip, and lists results, problems and the schedule.
import { Chip } from './chip.js';
import { bindCheckpoint } from './checkpoint.js';
import { ComparePanel } from './compare.js';
import { Editor } from './editor.js';
import { Causes, Forms, general, mistake, spoken } from './explain.js';
import { NONE, Recording, lowerBound } from './recording.js';
import { pack, unpack } from './share.js';
import { Simulator, Stopped } from './sim.js';
import { Lessons } from './lessons.js';
import { MemoryPanel } from './memory.js';
import { Panels } from './panels.js';
import { Stages, parseStages, stageTitle } from './stages.js';
import { Story } from './story.js';
import { Theater } from './theater.js';
import { Timeline } from './timeline.js';
import { UsagePanel } from './usage.js';
import { TYPES, elements, width } from './values.js';
import { Weave, tints } from './weave.js';
import { $, download, el, gunzip, plural, prose } from './util.js';

const LANES_SHOWN = 64;
const PROBLEMS_SHOWN = 200;
/** The longest link: programs that pass links on cut longer ones. */
const LINK_LONGEST = 60_000;
/** The most bytes of files to open, and of text in the editors. */
const FILES_LARGEST = 64 << 20;
const TEXT_LARGEST = 8 << 20;
/** A weight package up to this size opens as lines of the data sheet; a larger one stays a file beside it. */
const WEIGHTS_AS_TEXT = 256 << 10;

/** Where the page's files come from; the one-file build brings its own. */
const files = globalThis.OPENTSP_FILES ?? {
  worker: () => new URL('./worker.js', import.meta.url),
  bytes: async path => {
    const r = await fetch(new URL(`../${path}`, import.meta.url));
    if (!r.ok) throw new Error(`${path}: ${r.status} ${r.statusText}`);
    return new Uint8Array(await r.arrayBuffer());
  },
};
const text = async path => new TextDecoder().decode(await files.bytes(path));

const editors = {
  program: new Editor($('pane-ots'), { language: 'ots', label: 'Program', id: 'source' }),
  data: new Editor($('pane-data'), { language: 'data', label: 'Data sheet', id: 'sheet' }),
};
const TABS = { program: 'tab-ots', data: 'tab-data' };
const NAMES = { program: 'program', data: 'data sheet' };

const chip = new Chip($('chip'));
const theater = new Theater($('theater'), chip, $('book'));
chip.ondraw = () => theater.draw();
const weave = new Weave($('weave'));
const timeline = new Timeline($('timeline'), $('schedule'), $('rows'));
const panels = new Panels();
/** The program is under the chip and not beside it: a panel hides it. The style sheet has the same width. */
const narrow = matchMedia('(max-width: 1000px)');

let sim = null;
/** The run shown, or null. It is fresh until the text it belongs to is edited. */
let recording = null;
let fresh = false;
let cycle = 0;
/** The value on a stream whose lanes are shown. */
let picked = null;
let playing = 0;
/** What is on its way into the editors, as a promise, or null. */
let loading = null;
let reference = { diagnostics: {}, lints: {} };
let forms = new Forms([]);
let catalogue = [];
/** The text that can be had again, because it was loaded, saved or put into a link. Other text is lost with the page. */
let kept = { source: '', data: '', weights: null };
/** The weight package beside the data sheet as {name, bytes}, or null. */
let weights = null;
/** The story of the whole-model example, or null, and whether it goes on by itself. */
let story = null;
let tang = null; // linked TSPC program, sharing this chip and its cycle controls
// Reuse the verified package across restarts, never the reader's KV cache.
let checkpoint = null;
let telling = false;
/** Counts the times the story was set going, so that an earlier one knows that it is over. */
let tellings = 0;
/** How long the last word of the story took, in milliseconds: the chip shows its run in that time. */
let pace = 1000;
/** What the simulator did in this tab. */
const done = { cycles: 0, runs: 0, fastest: 0 };
/** The guided lessons, once their list is here. */
let lessons = null;
/** The example shown, as {id, source, data, weights}, or null. */
let example = null;
/** The name of files to save. */
let title = 'program';
/** Counts what is on its way into the editors: only the last one chosen arrives. */
let arrival = 0;
let running = false;
/** Counts edits and runs: an answer to an older text is dropped. */
let edition = 0;
let typing = 0;

function status(line, detail = '', kind = '') {
  $('status').replaceChildren(line, ...(detail ? [el('small', {}, detail)] : []));
  $('status').className = kind;
}

const READY = ['Ready to run', 'Press Run, or Ctrl+Enter. The simulator works in this tab; nothing is sent to a server.'];

function busy(on) {
  running = on;
  $('run').textContent = on || telling ? 'Stop' : 'Run';
  for (const b of document.querySelectorAll('[data-save]')) b.disabled = on;
}

// ---- tabs

function select(tab) {
  for (const t of tab.closest('[role=tablist]').querySelectorAll('[role=tab]')) {
    const on = t === tab;
    t.setAttribute('aria-selected', on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute('aria-controls')).hidden = !on;
  }
  if (tab.id === 'tab-ots') showRunning();
  if (tab.id === 'tab-usage') usage.draw();
  if (tab.id === 'tab-memory') memory.draw();
  if (tab.id === 'tab-compare') comparison.draw();
  if (tab.id === 'tab-schedule') {
    timeline.appear();
    $('pane-schedule').scrollIntoView({ block: 'nearest' });
  }
}

function showLine(place, line) {
  if (narrow.matches) panels.open(null);
  follow(false);
  select($(TABS[place]));
  editors[place].reveal(line, true);
}

/** A cycle by its number; it leads there when the recording reaches so far. */
const cycleLink = c => {
  const words = `cycle ${c.toLocaleString('en')}`;
  return c <= (recording?.last ?? -1) ? el('button', { class: 'link', onclick: () => jump(c) }, words) : words;
};

const lineLink = (place, line) => el('button', { class: 'link', onclick: () => showLine(place, line) }, `${place === 'data' ? 'data, ' : ''}line ${line}`);

// ---- problems

/**
 * The problems of a reply as {kind, place, line, code, what, fix, note, cycle, where}. `what` and `fix` are explanations
 * (explain.js), `note` is what the assembler or the specification says.
 */
function problemsOf(summary) {
  const official = code => reference.diagnostics[code] ?? reference.lints[code];
  const refusal = kind => p => {
    const text = editors[p.place]?.value.split('\n')[p.line - 1];
    const found = p.place === 'program' ? mistake(p, text, forms) : null;
    return { kind, place: p.place, line: p.line, code: p.code, what: found?.what ?? [p.message], fix: found?.fix, note: found && `The assembler says: ${p.message}.` };
  };
  const queues = new Map(summary.machine?.queues.map(q => [q.id, q.name]));
  const { diagnostics = [], lints = [] } = summary.recording ?? {};
  const causes = diagnostics.length ? new Causes(recording, forms, editors.program.value) : null;
  const event = kind => (d, k) => {
    const found = general(d.code);
    const cause = kind === 'error' && k < PROBLEMS_SHOWN ? causes.of(d) : null;
    return {
      kind,
      place: 'program',
      line: d.line ?? cause?.line,
      code: d.code,
      what: cause?.what ?? found.what,
      fix: cause ? cause.fix : found.fix,
      note: `In the specification: ${official(d.code)}.`,
      cycle: d.cycle,
      where: queues.get(d.queue) ?? 'CU',
    };
  };
  return [...(summary.ok ? [] : [refusal('error')(summary.error)]), ...diagnostics.map(event('error')), ...summary.warnings.map(refusal('warning')), ...lints.map(event('warning'))];
}

/** An explanation with its lines and cycles as links. */
const linked = parts => parts.map(p => (typeof p === 'string' ? prose(p) : 'line' in p ? lineLink('program', p.line) : cycleLink(p.cycle)));

/** How to repair a problem. In a lesson that is the exercise, so it waits until it is asked for. */
function repair(fix) {
  if (!fix) return null;
  if (!lessons?.current) return el('p', { class: 'fix' }, el('b', {}, 'To repair it: '), ...linked(fix));
  return el('details', { class: 'fix' }, el('summary', {}, 'Show how to repair it'), el('p', {}, ...linked(fix)));
}

function showProblems(problems) {
  for (const [place, editor] of Object.entries(editors)) {
    editor.mark(
      problems.filter(p => p.place === place && p.line).map(p => ({ line: p.line, kind: p.kind, text: [p.code, spoken(p.what)].filter(Boolean).join(': ') })),
    );
  }
  $('tab-problems').replaceChildren('Problems', ...(problems.length ? [' ', el('b', {}, problems.length.toLocaleString('en'))] : []));
  if (problems.length) select($('tab-problems'));
  else if (!$('pane-problems').hidden) select($('tab-results'));
  $('problem-list').replaceChildren(
    ...problems.slice(0, PROBLEMS_SHOWN).map(p =>
      el(
        'li',
        { class: p.kind },
        el('p', { class: 'where' }, p.line ? lineLink(p.place, p.line) : null, p.where && el('span', {}, cycleLink(p.cycle), `, ${p.where}`), p.code && el('code', {}, p.code)),
        el('p', { class: 'what' }, ...linked(p.what)),
        repair(p.fix),
        p.note && el('p', { class: 'quiet' }, p.note),
      ),
    ),
    ...(problems.length ? [] : [el('li', { class: 'quiet' }, 'No problems.')]),
    ...(problems.length > PROBLEMS_SHOWN ? [el('li', { class: 'quiet' }, `The first ${PROBLEMS_SHOWN} of ${problems.length.toLocaleString('en')}.`)] : []),
  );
}

// ---- results

/** The values of a word, lane 0 first; lanes that differ from `other` are marked. */
function lanes(label, values, other = null) {
  const box = el('div', { class: 'lanes' });
  const fill = n =>
    box.replaceChildren(
      ...(label ? [el('b', {}, label)] : []),
      ...values.slice(0, n).map((v, k) => el('span', { title: `lane ${k}`, class: other && other[k] !== v ? 'wrong' : null }, v)),
      ...(n < values.length ? [el('button', { class: 'link', onclick: () => fill(values.length) }, `all ${values.length} lanes`)] : []),
    );
  fill(LANES_SHOWN);
  return box;
}

function showResults(s) {
  const wrong = r => r.ok === false;
  const words = [...s.results.filter(wrong), ...s.results.filter(r => !wrong(r))].map(r =>
    el(
      'div',
      { class: 'result' },
      el(
        'h3',
        {},
        el('button', { class: 'link', title: `data sheet, line ${r.line}`, onclick: () => showLine('data', r.line) }, el('code', {}, r.target)),
        el('small', {}, r.type),
        r.ok === undefined ? null : r.ok ? el('span', { class: 'ok' }, '✓ as expected') : el('span', { class: 'no' }, `✗ differs, first in lane ${r.first_wrong}`),
      ),
      ...(wrong(r) ? [lanes('got', r.values, r.expected), lanes('expected', r.expected)] : [lanes('', r.values)]),
    ),
  );
  const sent = s.egress.map(e =>
    el('div', { class: 'result' }, el('h3', {}, 'Vector sent to the host', el('small', {}, `hex, cycle ${e.cycle.toLocaleString('en')}`)), lanes('', e.hex.match(/../g) ?? [])),
  );
  const none = el('p', { class: 'quiet' }, 'The data sheet asks for no words. Add a line such as ', el('code', {}, 'show 44:0x9 as i8'), ' on the Data tab to see one here.');
  $('pane-results').replaceChildren(...(words.length + sent.length ? [...words, ...sent] : [none]));
}

// ---- checking and running

const request = () => ({ source: editors.program.value, data: editors.data.value, weights });

function refused(summary) {
  const p = summary.error;
  status(`The ${NAMES[p.place] ?? p.place} has a mistake${p.line ? ` in line ${p.line}` : ''}`, `${p.message}. Nothing was run.`, 'bad');
  showProblems(problemsOf(summary));
}

/** Cycles a second, in two digits. The browser's clock is too coarse for less than a millisecond. */
function speed(cycles, ms) {
  if (!(ms >= 1)) return 'too short to time';
  const v = (cycles / ms) * 1000;
  const unit = 10 ** Math.max(0, Math.floor(Math.log10(v)) - 1);
  return `${n(Math.round(v / unit) * unit)} cycles/s`;
}

function finished({ summary: s, tables, ms }, named) {
  showResults(s);
  showRun(s, tables, named);
  showProblems(problemsOf(s));
  const ran = `Ran ${plural(s.last_cycle === null ? 0 : s.last_cycle + 1, 'cycle')}`;
  const wrong = s.diagnostic_count;
  const met = s.expectations_met;
  let head;
  if (s.error) head = `The run ended early: ${s.error.message}`;
  else if (wrong) head = `${ran} with ${plural(wrong, 'problem')}${met === null ? '' : met ? '; the results are as expected' : '; a result is not the expected one'}`;
  else head = `${ran}${met === null ? '' : met ? '. Every result is as expected' : '. A result is not the expected one'}`;
  const detail = [
    plural(s.recording.counts.executed, 'instruction'),
    `simulated in ${ms < 1 ? 'less than 1 ms' : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`}`,
    `simulation speed: ${speed((s.last_cycle ?? -1) + 1, ms)}`,
    ...(s.recording.truncated_at === null ? [] : [`too long to show in full: the chip and the schedule end at cycle ${recording.last.toLocaleString('en')}`]),
  ];
  status(head, detail.join(' · '), s.error || wrong || met === false ? 'bad' : met ? 'good' : '');
}

/** Call the simulator for the text as it is now. Returns null when an edit or a stop made the answer useless. */
async function ask(op, progress, more = {}) {
  sim.stop();
  const mine = ++edition;
  try {
    const { source, data } = request();
    const files = weights ? [weights.bytes] : [];
    const reply = await sim.call(op, { source, data, ...more }, files, (c, ms) => mine === edition && progress?.(c, ms));
    return mine === edition ? reply : null;
  } catch (e) {
    if (mine !== edition || e instanceof Stopped) return null;
    showProblems([]);
    status('The simulator failed', e.message, 'bad');
    return null;
  } finally {
    if (mine === edition) busy(false);
  }
}

/** After a run that went wrong: the problems, or the results, beside the program. A lesson has its own words for it. */
function showTrouble() {
  if (!panels.current && !lessons.current) panels.open('results');
}

async function run() {
  if (!sim) return;
  const writing = telling ? story : null;
  // what was chosen just before is meant, so wait until it is here
  while (loading) {
    try {
      await loading;
    } catch {
      return; // the choice has reported it
    }
  }
  // The previous story may have queued its next word during a switch.
  // Its request belongs to that story, never to a new binary or editor.
  if (writing && writing !== story) return;
  if (tang) return tang.start();
  clearTimeout(typing);
  // while the story goes on, the last run stays in view until the next one is there
  if (!telling) {
    follow(true);
    pause();
    outdated();
  }
  $('notice').hidden = true;
  // between two words of the story the line about the last run stays
  const quiet = telling && recording;
  const slow = quiet ? 0 : setTimeout(() => status('Running…'), 250);
  busy(true);
  showStory();
  const named = parseStages(editors.program.value);
  const reply = await ask('run', (c, ms) => quiet || status('Running…', `cycle ${n(c)} · simulation speed: ${speed(c, ms)}`));
  clearTimeout(slow);
  if (!reply) return;
  if (!reply.summary.ok) {
    refused(reply.summary);
    return showTrouble();
  }
  const told = story?.sheet === editors.data.value && !reply.summary.error && story.read(reply.summary.results);
  if (!told && story) story.done = false;
  count(reply);
  finished(reply, named);
  showStory();
  if ($('status').className === 'bad') showTrouble();
  if (lessons.current) return assess(reply.summary);
}

/** Add a run to what this tab has simulated. */
function count({ summary, ms }, runs = 1) {
  const cycles = (summary.last_cycle ?? -1) + 1;
  done.cycles += cycles;
  done.runs += runs;
  // a run of less than a millisecond is too short to time
  if (ms >= 1) done.fastest = Math.max(done.fastest, cycles / ms);
  $('total').textContent = plural(done.cycles, 'cycle');
  $('runs').textContent = n(done.runs);
  if (done.fastest) $('fastest').textContent = speed(done.fastest * 1000, 1000);
  $('odometer').textContent = `${plural(done.cycles, 'cycle')} so far`;
}

/** Run the program of a lesson on the numbers that decide. */
async function assess(shown) {
  const reply = await ask('run', null, { data: lessons.current.check });
  if (reply) lessons.judge(reply.summary, shown.expectations_met === true);
}

function stop() {
  telling = false;
  edition++;
  sim.stop();
  busy(false);
  status('Stopped', 'Press Run to start again.');
  showStory();
}

/** After an edit: look for mistakes, and say that the results are those of the earlier text. */
async function check() {
  const reply = await ask('check');
  if (!reply) return;
  const s = reply.summary;
  if (!s.ok) return refused(s);
  showProblems(problemsOf(s));
  if (recording) return status('Edited since the last run', 'Press Run to see what the program does now.');
  showMachine(s.machine);
  status(...READY);
}

function changed() {
  telling = false;
  if (story) story.done = false; // the last run belongs to the older text
  edition++; // an answer on its way is about the older text
  if (running) {
    sim.stop();
    busy(false);
    status('Stopped', 'The program was edited during the run.');
  }
  pause();
  outdated();
  showStory();
  lessons?.reset();
  clearAddress();
  clearTimeout(typing);
  typing = setTimeout(() => sim && check(), 350);
}

// ---- the run on the chip

const n = x => x.toLocaleString('en');

/** The parts that show the last run are dimmed while they do not belong to the text. */
function outdated() {
  fresh = false;
  for (const id of ['theater', 'doing', 'panel-chip', 'pane-results', 'pane-stages', 'pane-usage', 'pane-memory', 'pane-compare', 'pane-schedule']) $(id).classList.toggle('stale', recording !== null);
  editors.program.executing(new Map());
}

/** What the program runs on. */
function showProfile(machine) {
  const c = JSON.parse(machine.config);
  const { vlanes, superlanes, registers, queues } = machine;
  const { words_per_slice: words } = c.sram;
  // Slice IDs are sparse on a reduced profile. Count the implemented MEM queues.
  const slices = queues.filter(q => q.unit.startsWith('MEM')).length;
  const bytes = slices * words * vlanes;
  const memory = bytes < 1 << 20 ? `${n(bytes >> 10)} KiB` : `${n(Math.round(bytes / (1 << 20)))} MiB`;
  const planes = 2 * c.mxm.planes_per_hemisphere;
  const alus = queues.filter(q => q.unit === 'VXM').length;
  const cycles = key => plural(c.timing[key].d_func, 'cycle');
  $('profile').querySelector('summary').replaceChildren(
    el('b', {}, `Chip profile ${machine.profile}: `),
    ...[plural(vlanes, 'lane'), `${memory} of SRAM`, `${planes} matrix planes of ${c.mxm.rows} × ${vlanes}`, `${alus} vector ALUs`].map(x => el('span', {}, x)),
  );
  const rows = {
    Lanes: `${vlanes}: ${plural(superlanes, 'superlane')} of ${vlanes / superlanes}`,
    Streams: `${c.geometry.streams_per_row} eastward and ${c.geometry.streams_per_row} westward, each with ${registers} registers`,
    Memory: `${slices} slices of ${n(words)} words, ${vlanes} bytes a word`,
    'Matrix unit': `${planes} planes of ${c.mxm.rows} rows of i8, or ${c.mxm.f16_rows} rows of f16 on a pair of planes`,
    'Vector unit': `${alus} ALUs, each on all lanes`,
    'Instruction queues': `${queues.length}, each ${n(c.icu.iq_depth)} deep`,
    'Chip-to-chip links': machine.profile === 'tang138k' ? 'Disconnected on this prototype' : `${c.c2c.links}, looped back here`,
    Latency: `memory ${cycles('mem')}, vector ALU ${cycles('vxm')}, matrix product ${cycles('mxm_abc')}, switch ${cycles('sxm')}`,
  };
  $('profile').querySelector('table').replaceChildren(...Object.entries(rows).map(([k, v]) => el('tr', {}, el('td', {}, k), el('td', {}, v))));
}

/** The chip before a run. */
function showMachine(machine) {
  showProfile(machine);
  weave.show(null, machine);
  $('view').hidden = $('output').hidden = false;
  chip.show(machine, null);
  chip.draw();
}

/** No run is shown. */
function forget() {
  pause();
  recording = picked = chip.picked = null;
  outdated();
  if (chip.machine) showMachine(chip.machine);
  for (const id of CONTROLS) $(id).disabled = true;
  $('scrub').value = $('scrub').max = $('cycle').value = 0;
  $('of').textContent = '';
  $('now').replaceChildren(el('li', { class: 'quiet' }, 'Run the program to see what each unit does.'));
  $('vector').replaceChildren();
  $('values').replaceChildren();
  $('no-schedule').hidden = false;
  $('has-schedule').hidden = true;
  showStages();
  usage.show(null);
  memory.show(null);
  comparison.show(null);
}
const CONTROLS = ['back', 'play', 'next', 'cycle', 'scrub', 'speed', 'values'];

function showRun(summary, tables, named, at) {
  recording = new Recording(summary, tables);
  recording.stages = named.length ? new Stages(named, recording.last, recording.exec.cycle) : null;
  picked = chip.picked = null;
  outdated();
  fresh = true;
  for (const id of ['theater', 'doing', 'panel-chip', 'pane-results', 'pane-stages', 'pane-usage', 'pane-memory', 'pane-compare', 'pane-schedule']) $(id).classList.remove('stale');
  for (const id of CONTROLS) $(id).disabled = false;
  $('view').hidden = $('output').hidden = false;
  $('no-schedule').hidden = true;
  $('has-schedule').hidden = false;
  showProfile(recording.machine);
  colors = tints(recording.machine);
  chip.show(recording.machine, recording);
  weave.show(recording);
  timeline.show(recording);
  showStages();
  usage.show(recording);
  memory.show(recording);
  if (!tang) comparison.show(recording, { title: called(), file: title, example, ...request() });
  $('scrub').max = $('cycle').max = recording.last;
  $('of').textContent = `of ${n(recording.last)}`;
  if (tang) return goto(tang.attach(recording, colors, at));
  // a problem is shown where it happens; a run without one plays
  const [first] = summary.recording.diagnostics;
  goto(first ? first.cycle : 0);
  if (!first && !matchMedia('(prefers-reduced-motion: reduce)').matches) play();
}

function goto(t) {
  if (!recording) return;
  cycle = Math.max(0, Math.min(t, recording.last));
  chip.cycle = cycle;
  chip.part = 0;
  chip.draw();
  weave.goto(cycle);
  timeline.goto(cycle);
  memory.goto(cycle);
  showStage();
  $('scrub').value = cycle;
  if (document.activeElement !== $('cycle')) $('cycle').value = cycle;
  showNow();
  showValues();
}

// ---- the stages the program names

/** The stage and the group shown in the map. */
let mapped;

const span = s => `cycles ${n(s.from)} to ${n(s.to)}`;
const part = s => {
  const share = (s.to - s.from + 1) / (recording.last + 1);
  return share < 0.001 ? 'less than 0.1%' : `${(100 * share).toFixed(1)}%`;
};

/** A row of the map: parts as wide as they are long, from cycle `from` to cycle `to`. */
function strip(box, parts, from, to, name) {
  const block = (s, on) => {
    const e = el('div', { class: on ? null : 'gap', style: `flex: ${s.to - s.from + 1} 1 0` }, on ? el('span', {}, name(s)) : null);
    if (on) e.stage = s;
    return e;
  };
  const before = parts[0].from > from ? [block({ from, to: parts[0].from - 1 }, false)] : [];
  box.replaceChildren(...before, ...parts.map(s => block(s, true)));
}

function mark(box, now) {
  for (const e of box.children) if (e.stage) e.classList.toggle('now', e.stage === now);
}

/** The map and the table of a new run. */
function showStages() {
  const stages = recording?.stages?.list.length ? recording.stages : null;
  $('map').hidden = $('tab-stages').hidden = !stages;
  mapped = undefined;
  if (!stages) {
    if ($('tab-stages').getAttribute('aria-selected') === 'true') select($('tab-results'));
    return $('pane-stages').replaceChildren();
  }
  strip($('groups'), stages.groups, 0, recording.last, g => g.name);
  const option = s => el('option', { value: s.index }, stageTitle(s));
  $('stage').replaceChildren(
    el('option', { value: '', disabled: true, hidden: true }, 'Before the first stage'),
    ...stages.groups.map(g => (g.stages.length > 1 ? el('optgroup', { label: g.name }, ...g.stages.map(option)) : option(g.stages[0]))),
  );
  const rows = stages.totals();
  const most = Math.max(...rows.map(r => r.cycles));
  const all = recording.last + 1;
  $('pane-stages').replaceChildren(
    el(
      'table',
      { class: 'totals' },
      el('tr', {}, ...['Stage', 'Times', 'Instructions', 'Cycles', 'Share'].map((h, k) => el('th', { class: k ? 'number' : null }, h)), el('th', { class: 'wide' })),
      ...rows.map(r =>
        el(
          'tr',
          {},
          el('td', {}, el('button', { class: 'link', title: `cycle ${n(r.first.start)}`, onclick: () => jump(r.first.start) }, r.name)),
          ...[r.count, r.instructions, r.cycles].map(x => el('td', { class: 'number' }, n(x))),
          el('td', { class: 'number' }, `${((100 * r.cycles) / all).toFixed(1)}%`),
          el('td', { class: 'wide' }, el('i', { style: `width: ${(100 * r.cycles) / most}%` })),
        ),
      ),
    ),
  );
}

/** Where the cycle shown lies in the map. */
function showStage() {
  const stages = recording.stages;
  if (!stages?.list.length) return;
  const stage = stages.at(cycle);
  if (stage !== mapped) {
    mapped = stage;
    mark($('groups'), stage?.parent);
    $('stage').value = stage?.index ?? '';
    $('stage-about').textContent = stage ? `${span(stage)}, ${part(stage)} of the run` : '';
  }
  $('stage-back').disabled = cycle <= stages.list[0].start;
  $('stage-next').disabled = cycle >= stages.list.at(-1).start;
}

/** To the cycle a reader asks for. A story that is being written stops, its word in progress too: it would take the run away. */
const jump = t => {
  if (tang) tang.hold();
  if (telling || (story && running)) stop();
  pause();
  follow(true);
  goto(t);
};
const usage = new UsagePanel(jump);
// what is in a panel is drawn at its size
panels.onopen = name => name === 'results' && select(document.querySelector('#output [aria-selected=true]'));
/** What to call the program in the editors. */
function called() {
  const name = catalogue.find(x => x.id === example?.id)?.title ?? title;
  return story || same(example ?? kept, request()) ? name : `${name}, edited`;
}
const comparison = new ComparePanel(run => {
  load(run, run.file);
  ({ example } = run);
  $('example').value = '';
  clearAddress();
});
const memory = new MemoryPanel({ jump, line: l => showLine('program', l), tip });

function pause() {
  const was = playing;
  cancelAnimationFrame(playing);
  playing = 0;
  $('play').textContent = 'Play';
  if (was) {
    showNow();
    showValues();
  }
  if (chip.part || chip.heat) {
    chip.part = 0;
    chip.heat = null;
    chip.draw();
  }
}

function play() {
  if (!recording) return;
  // the run before this one may still play
  cancelAnimationFrame(playing);
  if (cycle >= recording.last) {
    if (tang?.hasNext) return tang.move(1, 0, true);
    goto(0);
  }
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let at = cycle;
  let then = performance.now();
  $('play').textContent = 'Pause';
  const step = time => {
    const speed = telling ? (1000 * recording.last) / pace : Number($('speed').value) || Math.max(1, recording.last / 8);
    // a tab that was in the background does not leap
    at += Math.min(0.25, Math.max(0, time - then) / 1000) * speed;
    then = time;
    if (at >= recording.last) {
      pause();
      goto(recording.last);
      if (tang?.hasNext) tang.move(1, 0, true);
      return;
    }
    playing = requestAnimationFrame(step);
    const whole = Math.floor(at);
    if (whole !== cycle) {
      if (speed > 60) chip.warm(cycle + 1, whole);
      goto(whole);
    }
    if (still || speed > 60) return;
    chip.part = at - whole;
    chip.draw();
  };
  playing = requestAnimationFrame(step);
}

/** Whether the program scrolls with the run: it does until its reader scrolls, and again with the next step in time. */
let following = true;
/** When the program last showed its running lines, in milliseconds. */
let lit = 0;
/** The colour of every queue of the machine. */
let colors = new Map();

function follow(on) {
  following = on;
  $('follow').hidden = on || !fresh || !recording;
}

/** Whether the cycles go by too fast to be read. */
const quick = () => playing && (telling || (Number($('speed').value) || recording.last / 8) > 60);

/** Light up the lines of the program that execute, and keep them in view. */
function showRunning() {
  if (!fresh || !recording || tang) return;
  const { exec } = recording;
  const linesOf = list => new Map(list.filter(i => exec.line[i] !== NONE).map(i => [exec.line[i], colors.get(exec.queue[i])]));
  const now = linesOf(recording.executing(cycle));
  editors.program.executing(now.size ? now : linesOf(recording.before(cycle)), !now.size);
  if (following) editors.program.follow(!quick());
}

/** The instructions and the waits of the cycle, in words. */
function showNow() {
  // a fast run is shown as samples that can be read, not as a blur, and rather in a cycle in which something executes
  const since = performance.now() - lit;
  if (!tang && quick() && (since < 320 || (since < 900 && !recording.executing(cycle).length))) return;
  lit = performance.now();
  const activity = tang?.frame(cycle) ?? [];
  const { exec, texts, queueName } = recording;
  const list = recording.executing(cycle);
  const busy = new Set(list.map(i => exec.queue[i]));
  showRunning();
  const waits = [...recording.waiting(cycle)].filter(([q]) => !busy.has(q));
  $('now').replaceChildren(
    ...list.map(i => {
      const line = exec.line[i];
      const words = [el('b', {}, queueName.get(exec.queue[i])), texts[exec.text[i]]];
      const linked = fresh && line !== NONE;
      return el(
        'li',
        { style: `--unit: ${colors.get(exec.queue[i]) ?? 'inherit'}` },
        linked ? el('button', { class: 'link', title: `line ${line}`, onclick: () => showLine('program', line) }, ...words) : words,
        !tang && line === NONE && colors.has(exec.queue[i]) ? el('small', { title: 'A queue fetched this instruction from memory during the run. The text of the program does not have it.' }, ' fetched from memory') : null,
      );
    }),
    ...waits.map(([q, why]) => el('li', { class: 'quiet' }, el('b', {}, queueName.get(q)), `waits (${why})`)),
    ...activity.map(text => el('li', { class: 'quiet' }, text)),
    ...(list.length + waits.length + activity.length ? [] : [el('li', { class: 'quiet' }, 'No instruction executes.')]),
  );
}

const nameOf = v => `${'EW'[v.row]}:${v.stream}`;

/** The list of the values on the streams, and the lanes of the one picked. */
function showValues() {
  const here = [...recording.flowing(cycle), ...recording.written(cycle)];
  // while the run plays the list would change under the pointer, and nobody can read it
  if (playing || tang?.live) $('values').replaceChildren(el('option', { value: '' }, 'pause to choose'));
  else {
    here.sort((a, b) => a.row - b.row || a.stream - b.stream || b.gap - a.gap);
    $('values').replaceChildren(
      el('option', { value: '' }, here.length ? `choose one of ${n(here.length)}` : 'none in this cycle'),
      ...here.map(v => el('option', { value: v.value, selected: v.value === picked?.value }, `${nameOf(v)}, written in cycle ${n(v.born)}`)),
    );
  }
  showVector(here.some(v => v.value === picked?.value));
}

let vectorType = 'i8';
/** The lanes of the value picked. Wider types take the byte planes that were written beside it. */
function showVector(here) {
  const box = $('vector');
  if (!picked) return box.replaceChildren();
  const v = picked;
  const s = recording.stream;
  const w = width(vectorType);
  const base = v.stream - (v.stream % w);
  const planes = Array.from({ length: w }, (_, k) => {
    if (base + k === v.stream) return recording.bytes(v.value);
    for (let i = lowerBound(s.cycle, v.born); i < s.count && s.cycle[i] === v.born; i++) {
      if (s.row[i] === v.row && s.stream[i] === base + k && s.gap[i] === v.from) return recording.bytes(s.value[i]);
    }
    return null;
  });
  const values = elements(vectorType, planes);
  const on = cycle - v.born;
  let where = `written in cycle ${n(v.born)}`;
  if (on < 0) where += ', later than this one';
  else if (!here) where += ', no longer on its stream';
  else if (on > 0) where += `, now ${plural(on, 'register')} on`;
  const type = el('select', { 'aria-label': 'Type', id: 'vector-type', onchange: e => ((vectorType = e.target.value), showVector(here), $('vector-type').focus()) });
  type.append(...TYPES.map(t => el('option', { selected: t === vectorType }, t)));
  box.replaceChildren(
    el('p', {}, el('b', {}, w > 1 ? `${'EW'[v.row]}:${base} to ${base + w - 1}` : nameOf(v)), ' as ', type, ' ', el('span', { class: 'quiet' }, where)),
    values ? lanes('', values) : el('p', { class: 'quiet' }, `The streams beside it carry no ${vectorType} byte planes written with it.`),
  );
}

function pick(v) {
  picked = chip.picked = v;
  chip.draw();
  showValues();
}

const stageTip = s => `${s.group ? stageTitle(s) : s.name}\n${span(s)}, ${part(s)} of the run`;

function tip(content, e) {
  const t = $('tip');
  t.hidden = !content;
  if (!content) return;
  t.textContent = content;
  t.style.left = `${Math.max(4, Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8))}px`;
  t.style.top = `${e.clientY + 18 + t.offsetHeight > innerHeight ? e.clientY - t.offsetHeight - 10 : e.clientY + 18}px`;
}

// ---- what is in the editors

const same = (a, b) => a !== null && a.source === b.source && a.data === b.data && a.weights === b.weights;

function notify(...words) {
  $('notice').hidden = false;
  $('notice').replaceChildren(...words);
  $('notice').scrollIntoView({ block: 'nearest' });
}

/** The address names a program only while the editors hold it. */
function clearAddress() {
  if (location.hash) history.replaceState(null, '', location.href.split('#')[0]);
}

/** Say which weight package lies beside the data sheet. */
function showWeights() {
  $('attached').hidden = !weights;
  document.querySelector('[data-save=safetensors]').hidden = !weights;
  if (!weights) return;
  const remove = el('button', { class: 'link', onclick: () => ((weights = null), showWeights(), changed()) }, 'Remove');
  $('attached').replaceChildren(el('b', {}, weights.name), `, ${(weights.bytes.length / 1e6).toFixed(1)} MB of weights, fills the memory first. A line below wins over it. `, remove);
}

/** Text as an editor holds it: a file of another system can end its lines otherwise. */
const unix = s => s.replace(/\r\n?/g, '\n');

/** Put a program and its data into the editors. Edits it replaces can be brought back. */
function load(project, name) {
  project = { ...project, source: unix(project.source), data: unix(project.data) };
  if (project.source.length + project.data.length > TEXT_LARGEST) throw new Error('This is too large for the editors.');
  const before = { ...request(), example, title, story, lesson: lessons.current };
  if (tang) {
    tang.dispose();
    tang = null;
  }
  // a lesson keeps the program that was made of it
  const lost = !same(kept, lessons.current ? { ...before, source: kept.source } : before);
  clearTimeout(typing);
  edition++;
  sim.stop();
  busy(false);
  telling = false;
  weights = project.weights ?? null;
  story = project.story ?? null;
  kept = { source: project.source, data: project.data, weights };
  title = name;
  lessons.show(project.lesson ?? null);
  editors.program.value = project.source;
  editors.data.value = project.data;
  lessons.draw();
  showWeights();
  select($('tab-ots'));
  forget();
  showStory();
  showProblems([]);
  $('pane-results').replaceChildren(el('p', { class: 'quiet' }, 'Run the program to see its results.'));
  status(...READY);
  if (project.tang) {
    tang = project.tang;
    tang.open();
  } else check();
  $('notice').hidden = true;
  if (!lost) return;
  const back = () => {
    clearAddress();
    load(before, before.title);
    ({ example } = before);
    kept = { source: null, data: null, weights: null };
    $('example').value = '';
    $('notice').hidden = true;
  };
  notify('Your edited program was replaced. ', el('button', { onclick: back }, 'Bring it back'));
}

/** Remember that something is on its way until it is here or has failed. */
function arrive(promise) {
  loading = promise;
  const done = () => loading === promise && (loading = null);
  promise.then(done, done);
  return promise;
}

async function open(kind, ...parts) {
  sim.stop();
  const { summary } = await sim.call('open', { kind }, parts);
  if (!summary.ok) throw new Error(summary.error.message);
  return summary;
}

function modelNotice(message, retry = false) {
  const open = local => act(() => arrive(loadExample('tinystories', false, local)))();
  const input = el('input', { type: 'file', multiple: true, accept: '.safetensors,.json', hidden: true });
  input.onchange = () => input.files.length && open(input.files);
  const card = el('a', { href: 'https://huggingface.co/calum/tinystories-gpt2-3M', target: '_blank', rel: 'noreferrer' }, 'research use only');
  notify(message + ' ', card, '. ',
    ...(retry ? [el('button', { class: 'link', onclick: () => open() }, 'Retry'), ' · '] : []),
    el('button', { class: 'link', onclick: () => input.click() }, 'Use local model.safetensors and vocab.json'), input);
}

async function loadExample(id, still = false, local = null) {
  const mine = ++arrival;
  if (id === 'tinystories-8m' && !globalThis.OPENTSP_FILES) {
    const { TangPlayground } = await import('../tang/playground.js');
    if (mine !== arrival) return;
    const board = await TangPlayground.load({
      files, sim, status, pause, play, goto, jump,
      clear(machine) {
        forget();
        showMachine(machine);
        select($('tab-results'));
      },
      present: (s, tables, at) => showRun(s, tables, [], at),
      count: (cycles, launches) => count({ summary: { last_cycle: cycles - 1 } }, launches),
    });
    if (mine !== arrival) return;
    panels.open(null);
    load({ source: '', data: '', tang: board }, id);
    example = { id, ...kept };
    $('example').value = id;
    history.replaceState(null, '', '#example=' + id);
    return;
  }
  const x = catalogue.find(e => e.id === id);
  if (!x) throw new Error('There is no such example.');
  const [source, other] = await Promise.all([text(`examples/${x.source}`), files.bytes(`examples/${x.data ?? x.case}`)]);
  const project = x.case ? await open('case', other, new TextEncoder().encode(source)) : { source, data: new TextDecoder().decode(other) };
  if (x.weights) {
    const [bytes, host] = await Promise.all([x.weights, x.story].map(async f => gunzip(await files.bytes(`examples/${f}`))));
    project.weights = { name: x.weights.replace(/\.gz$/, ''), bytes };
    project.story = new Story(JSON.parse(new TextDecoder().decode(host)), project.data);
  } else if (x.story) {
    if (mine !== arrival) return;
    if (!checkpoint) {
      $('example').value = id;
      modelNotice(local ? 'Checking local TinyStories files ·' : 'Loading TinyStories from Hugging Face (15.5 MB) ·');
      try {
        const loaded = await bindCheckpoint(await gunzip(await files.bytes('examples/' + x.story)), local);
        if (mine !== arrival) return;
        checkpoint = loaded;
      } catch (e) {
        if (mine !== arrival) return;
        $('example').value = example?.id ?? '';
        modelNotice('TinyStories could not load. ' + e.message + ' ·', true);
        throw new Stopped('model not loaded');
      }
    }
    project.weights = { name: 'tinystories.safetensors', bytes: checkpoint.bytes };
    project.story = new Story(checkpoint.host, project.data);
  }
  if (x.lesson) {
    const [solved, check] = await Promise.all([x.solution, x.check].map(f => text(`examples/${f}`)));
    project.lesson = Object.assign(x.lesson, { start: source, solved, check });
  }
  if (mine !== arrival) return;
  load(project, id);
  example = { id, ...kept };
  const draft = x.lesson && lessons.drafts.get(id);
  if (draft && draft !== source) rewrite(draft);
  $('example').value = id;
  // the model writes as soon as it is here
  if (project.story) {
    opening();
    if (!still) queueMicrotask(act(tell));
  }
}

/** Put another version of the program into the editor, as if it were typed. */
function rewrite(source) {
  editors.program.value = source;
  select($('tab-ots'));
  changed();
}

/** Open files by the ends of their names: a program or an object, data sheets and weights. */
async function openFiles(list) {
  const mine = ++arrival;
  const all = [...list];
  if (all.reduce((sum, f) => sum + f.size, 0) > FILES_LARGEST) throw new Error('These files are too large for the page.');
  const read = end => Promise.all(all.filter(f => f.name.toLowerCase().endsWith(end)).map(async f => new Uint8Array(await f.arrayBuffer())));
  const [programs, objects, sheets, packages] = await Promise.all(['.ots', '.elf', '.txt', '.safetensors'].map(read));
  if (programs.length + objects.length + sheets.length + packages.length < all.length) {
    throw new Error('The page opens programs (.ots), data sheets (.txt), objects (.elf) and weights (.safetensors).');
  }
  if (programs.length + objects.length > 1) throw new Error('Open one program or one object at a time.');
  const decode = bytes => new TextDecoder().decode(bytes);
  // a sheet or weights alone belong to the program that is here, a program alone starts with an empty sheet
  let { source, data } = request();
  let attached = programs.length || objects.length ? null : weights;
  const small = packages.filter(p => p.length <= WEIGHTS_AS_TEXT);
  if (packages.length > small.length + 1) throw new Error('Open one large weight package at a time.');
  if (packages.length > small.length) {
    const large = all.find(f => f.size > WEIGHTS_AS_TEXT && /\.safetensors$/i.test(f.name));
    attached = { name: large.name, bytes: packages.find(p => !small.includes(p)) };
  }
  if (programs.length) [source, data] = [decode(programs[0]), ''];
  if (objects.length) ({ source, data } = await open('object', objects[0], ...small));
  if (sheets.length) data = sheets.map(decode).join('\n');
  if (!objects.length) {
    for (const w of small) {
      const { data: lines } = await open('weights', w);
      const names = new Set(lines.split('\n').map(l => l.split(' ')[0]));
      const others = data.split('\n').filter(l => !names.has(/^\s*([^\s=]+)\s*=/.exec(l)?.[1]));
      data = lines + others.join('\n');
    }
  }
  if (mine !== arrival) return;
  const main = all.find(f => /\.(ots|elf)$/i.test(f.name));
  load({ source, data, weights: attached }, main ? main.name.replace(/\.\w+$/, '') : title);
  example = null;
  $('example').value = '';
  clearAddress();
}

/** Save the text, the object, or the input or the output of the simulator. */
async function save(kind) {
  $('save').open = false;
  const name = `${title}.${kind}`;
  if (kind === 'ots' || kind === 'txt') {
    const place = kind === 'ots' ? 'program' : 'data';
    kept = { ...kept, [place === 'program' ? 'source' : 'data']: editors[place].value };
    return download(name, editors[place].value, 'text/plain');
  }
  if (kind === 'safetensors') return download(name, weights.bytes);
  clearTimeout(typing);
  const before = [$('status').className, ...$('status').childNodes];
  busy(true);
  status('Saving…');
  const reply = await ask(kind === 'elf' ? 'object' : 'run', c => status('Saving…', `cycle ${n(c)}`), { trace: true });
  if (!reply) return;
  if (!reply.summary.ok) return refused(reply.summary);
  download(name, kind === 'input.txt' ? reply.input : reply.output, kind === 'elf' ? undefined : 'text/plain');
  if (!fresh) return check();
  const [kindBefore, ...words] = before;
  $('status').className = kindBefore;
  $('status').replaceChildren(...words);
}

/** Put the program and its data into the address and copy it. */
async function share() {
  const now = request();
  const plain = same(example, now);
  if (weights && !plain) throw new Error('The weights are too large for a link. Save the program, the data sheet and the weights as files instead.');
  const hash = plain ? `#example=${example.id}` : `#p=${await pack(now)}`;
  const link = location.href.split('#')[0] + hash;
  if (link.length > LINK_LONGEST) throw new Error('This program and its data are too long for a link. Save them as files instead.');
  history.replaceState(null, '', hash);
  kept = now;
  const where = location.protocol === 'file:' ? 'This page is a file on your computer, so the link works only here. ' : '';
  try {
    await navigator.clipboard.writeText(link);
    notify(`The link is copied. It holds ${plain ? 'the name of the example' : `the program and its data in ${n(link.length)} characters`}. ${where}`);
  } catch {
    const box = el('input', { value: link, readonly: true, 'aria-label': 'Link' });
    notify(`${where}Copy this link:`, box);
    box.select();
  }
}

/** Load what the address names. */
async function openAddress() {
  const [, kind, value] = /^#(p|example)=(.+)$/.exec(location.hash) ?? [];
  if (!kind) return false;
  if (kind === 'example') await loadExample(value);
  else {
    const mine = ++arrival;
    let project;
    try {
      project = await unpack(value);
    } catch {
      throw new Error('The link is damaged or was cut short.');
    }
    if (mine !== arrival) return true;
    load(project, 'program');
    example = null;
    $('example').value = '';
  }
  return true;
}

// ---- the story

/** The text so far, and the likeliest tokens the last word was chosen from. */
function showStory() {
  $('try-story').hidden = !!story || !catalogue.some(x => x.story);
  $('story').hidden = $('open-story').hidden = $('tell').hidden = !story;
  document.body.classList.toggle('told', story !== null);
  if (!story && panels.current === 'story') panels.open(null);
  if (!story) return;
  const { choices, last, rest, ended, full } = story;
  const own = editors.data.value === story.sheet;
  // the last run was the story's, and nothing was edited since
  const told = own && story.done && (fresh || running);
  $('tale').replaceChildren(story.text, ...(last ? [el('b', {}, last)] : []), ...(rest ? [el('span', { class: 'rest' }, rest)] : []));
  $('opening').hidden = !story.writable;
  const percent = x => (x < 0.005 ? '<1%' : `${Math.round(100 * x)}%`);
  $('choices').replaceChildren(
    ...(choices ?? []).map(c => el('li', {}, el('span', {}, JSON.stringify(c.text.trimStart() || c.text).slice(1, -1)), el('span', {}, percent(c.share)))),
  );
  const over = ended || full;
  $('word').disabled = running || telling || !told || over;
  $('run').textContent = running || telling ? 'Stop' : 'Run';
  $('tell').disabled = !telling && (running || !own);
  $('tell').textContent = telling ? 'Stop writing' : over && told ? 'Write it again' : story.reading ? 'Read on' : 'Write on';
  const each = `Each run reads one token and scores ${n(story.candidates)} of the ${n(story.vocabulary)} tokens for the next. Then the page does the work of a host: it takes the likeliest one and files its keys and values into the cache, as lines of the data sheet.`;
  $('credit').textContent = story.source ? `The weights are those of ${story.source}, for research use only.` : 'The weights are synthetic: they have the right shapes and no meaning.';
  $('host').textContent =
    !own
      ? 'The data sheet was edited, so the story does not go on from it. Choose the example again to start over.'
      : ended && told
        ? 'The model has ended its story.'
        : full && told
          ? 'The cache of this program is full: it holds 64 tokens.'
          : story.reading && (told || telling || running)
            ? `The model reads your opening first: token ${n(story.position + 1)} of ${n(story.opening.length)}, one in every run.${choices ? ` The words under the story show what it would have written ${story.done ? 'next' : 'in its place'}.` : ''}`
          : told || telling || running
            ? each
            : `Press Run and the model writes on by itself: for every token, all ${story.layers} layers read the last one and score the next.`;
}

/** Put a data sheet of the story into the editor. The page can make it again, so it does not count as an edit. */
function put(data) {
  if (same(kept, request())) kept = { ...kept, data };
  editors.data.value = data;
  clearAddress();
}

/** Run the model for the token chosen last, or for the next one of the opening. */
function nextWord() {
  put(story.next());
  return run();
}

/** Check the opening as it is typed: {tokens} when the model can read it. */
function opening() {
  const typed = $('begin').value;
  const { tokens, unknown } = story.split(typed);
  const long = tokens.length > story.longest;
  const wrong = unknown.length > 0 || long;
  $('opening-note').className = wrong ? 'no' : 'quiet';
  $('opening-note').textContent = !tokens.length
    ? `The model knows the words of simple stories in English. It has room for 64 tokens, about 50 words, and your opening counts.`
    : unknown.length
      ? `This small model does not know: ${unknown.join(', ')}. Please use other words.`
      : long
        ? `That is ${plural(tokens.length, 'token')}, and an opening can have ${story.longest}. Please make it shorter.`
        : `${plural(tokens.length, 'token')} of 64, so the story can have ${64 - tokens.length + 1} more.`;
  $('begin').setAttribute('aria-invalid', wrong);
  $('opening-go').disabled = wrong || !tokens.length;
  return { tokens: wrong ? [] : tokens };
}

/** Let the model go on from the reader's opening. */
async function beginStory() {
  const { tokens } = opening();
  if (!tokens.length) return;
  $('begin').blur(); // the keyboard of a phone makes way for the story
  panels.open(null);
  telling = false;
  edition++;
  sim.stop();
  busy(false);
  // edits of the program or the sheet can be had back, as after a choice in the menu
  if (!same(kept, request())) await arrive(loadExample(catalogue.find(x => x.story).id, true));
  put(story.begin(tokens));
  return tell();
}

/** Write word after word until the story ends, or stop doing so. */
async function tell() {
  if (telling) {
    telling = false;
    return showStory();
  }
  // at the end of the story, from its beginning
  if (story.done && (story.ended || story.full)) {
    if (!story.opening) return arrive(loadExample(catalogue.find(x => x.story).id));
    put(story.begin(story.opening));
  }
  const mine = story;
  const me = ++tellings;
  const on = () => telling && me === tellings && story === mine;
  telling = true;
  if (!story.done) await run();
  // a stop, an edit, another program or a run that failed ends it
  while (on() && story.done && !story.ended && !story.full) {
    const from = performance.now();
    await nextWord();
    pace = Math.max(600, performance.now() - from);
  }
  if (story !== mine || me !== tellings) return;
  telling = false;
  showStory();
}

// ---- wiring

const act = f => async (...a) => {
  try {
    await f(...a);
  } catch (e) {
    if (!(e instanceof Stopped)) status('That did not work', e.message, 'bad');
  }
};

for (const editor of Object.values(editors)) editor.onchange = changed;
// a line number of the program leads to the cycle its instruction executes in
editors.program.online = line => {
  const t = fresh ? recording.lineCycle.get(line) : undefined;
  if (t === undefined) editors.program.reveal(line, true);
  else jump(t);
};
editors.data.online = line => editors.data.reveal(line, true);

for (const list of document.querySelectorAll('[role=tablist]')) {
  const tabs = [...list.querySelectorAll('[role=tab]')];
  tabs.forEach(t => {
    t.addEventListener('click', () => select(t));
    t.addEventListener('keydown', e => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      const visible = tabs.filter(tab => !tab.hidden);
      const other = visible[(visible.indexOf(t) + step + visible.length) % visible.length];
      other.focus();
      select(other);
    });
  });
}

$('word').onclick = act(nextWord);
$('begin').oninput = opening;
$('opening').onsubmit = act(e => {
  e.preventDefault();
  return beginStory();
});
$('tell').onclick = act(tell);
$('play').onclick = () => {
  if (playing || tang?.live) return jump(cycle);
  follow(true);
  play();
};
$('follow').onclick = () => {
  follow(true);
  showRunning();
};
editors.program.onscroll = () => follow(false);
function stepCycle(delta) {
  if (tang && cycle + delta < 0) return tang.move(-1, 'end');
  if (tang && cycle + delta > recording.last) return tang.move(1, 0);
  jump(cycle + delta);
}
$('back').onclick = () => stepCycle(-1);
$('next').onclick = () => stepCycle(1);
$('scrub').oninput = e => jump(Number(e.target.value));
$('scrub').onpointermove = e => {
  if (!recording) return;
  const box = e.target.getBoundingClientRect();
  const at = Math.max(0, Math.min(recording.last, Math.round(((e.clientX - box.left) / box.width) * recording.last)));
  const stage = recording.stages?.at(at);
  tip([`cycle ${n(at)}`, ...(stage ? [stageTitle(stage)] : []), `${weave.at((e.clientY - box.top) / box.height) ?? ''}`].join('\n'), e);
};
$('scrub').onpointerleave = () => tip(null);
$('cycle').onchange = e => jump(Math.round(Number(e.target.value)) || 0);
$('cycle').onblur = () => ($('cycle').value = cycle);
$('values').onfocus = () => (playing || tang?.live) && jump(cycle);
$('values').onchange = e => {
  const id = Number(e.target.value);
  pick(e.target.value === '' ? null : [...recording.flowing(cycle), ...recording.written(cycle)].find(v => v.value === id));
};
$('stage').onchange = e => jump(recording.stages.list[e.target.value].start);
$('stage-next').onclick = () => jump(recording.stages.list.find(s => s.start > cycle).start);
$('stage-back').onclick = () => jump(recording.stages.list.findLast(s => s.start < cycle).start);
const hit = e => e.target.closest('.strip > div')?.stage;
$('groups').onclick = e => hit(e) && jump(hit(e).start);
$('groups').onpointermove = e => tip(hit(e) ? stageTip(hit(e)) : null, e);
$('groups').onpointerleave = () => tip(null);
$('zoom-in').onclick = () => timeline.zoom(1.6);
$('zoom-out').onclick = () => timeline.zoom(1 / 1.6);
$('zoom-fit').onclick = () => timeline.fit();
$('timeline').addEventListener('keydown', e => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  e.preventDefault();
  stepCycle(step);
});
timeline.oncycle = jump;
timeline.onhover = (h, e) => {
  if (!h) return tip(null);
  const { exec, waits, texts, reasons, queueName } = recording;
  if (h.kind === 'stage') tip(`${stageTip(h.stage)}\nSelect to zoom in`, e);
  else if (h.kind === 'exec') tip(`${texts[exec.text[h.index]]}\n${queueName.get(exec.queue[h.index])}, cycle ${n(exec.cycle[h.index])}`, e);
  else tip(`waits (${reasons[waits.reason[h.index]]})\n${queueName.get(waits.queue[h.index])}, cycles ${n(waits.from[h.index])} to ${n(waits.to[h.index])}`, e);
};
chip.onhover = (h, e) => {
  $('chip').style.cursor = h && h.kind !== 'unit' && recording ? 'pointer' : '';
  if (!h) return tip(null);
  if (h.kind === 'value') {
    const v = elements('i8', [recording.bytes(h.value)]);
    return tip(`${v.slice(0, 8).join(' ')}${v.length > 8 ? ' …' : ''}\n${nameOf(h)} as i8, written in cycle ${n(h.born)}`, e);
  }
  if (h.kind === 'unit') return tip(`${h.name}\n${h.about}`, e);
  const now = recording?.executing(cycle).filter(i => recording.exec.queue[i] === h.queue.id) ?? [];
  tip([h.queue.name, ...now.map(i => recording.texts[recording.exec.text[i]])].join('\n'), e);
};
chip.onpick = h => {
  if (!recording || h.kind === 'unit') return;
  jump(cycle);
  if (h.kind === 'value') return pick(h);
  // a queue: on to its next instruction, or round to its first
  const { cycle: when } = recording.exec;
  const list = recording.queueExec.get(h.queue.id) ?? [];
  const next = list[lowerBound(list, cycle + 1, i => when[i])] ?? list[0];
  if (next !== undefined) goto(when[next]);
};

/** What the Run button does: the story writes on by itself, any other program runs once. */
function start() {
  if (tang) return loading ? run() : tang.start();
  if (running || telling) return stop();
  const writes = story && editors.data.value === story.sheet && !story.ended && !story.full;
  return writes ? tell() : run();
}
$('run').onclick = start;
$('example').onchange = act(e => {
  clearAddress();
  return arrive(loadExample(e.target.value));
});
$('learn').onclick = act(() => {
  clearAddress();
  return arrive(loadExample(lessons.next.id));
});
$('open').onclick = () => $('files').click();
$('files').onchange = act(e => {
  const opened = arrive(openFiles(e.target.files));
  e.target.value = ''; // the same file can be opened again
  return opened;
});
for (const b of document.querySelectorAll('[data-save]')) b.onclick = act(() => save(b.dataset.save));
$('share').onclick = act(share);
addEventListener('hashchange', act(() => arrive(openAddress())));
addEventListener('beforeunload', e => (!same(kept, request()) || lessons?.edited) && e.preventDefault());

document.addEventListener('pointerdown', e => $('save').contains(e.target) || ($('save').open = false));
$('save').addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  $('save').open = false;
  $('save').querySelector('summary').focus();
});

const carriesFiles = e => sim && e.dataTransfer?.types.includes('Files');
document.addEventListener('dragover', e => {
  if (!carriesFiles(e)) return;
  e.preventDefault();
  $('drop').hidden = false;
});
document.addEventListener('dragleave', e => e.relatedTarget === null && ($('drop').hidden = true));
document.addEventListener(
  'drop',
  act(e => {
    $('drop').hidden = true;
    if (!carriesFiles(e)) return;
    e.preventDefault();
    if (tang && [...e.dataTransfer.files].some(f => /^(image.bin|tokenizer.json|pytorch_model.bin)$/.test(f.name))) {
      return tang.choose(e.dataTransfer.files);
    }
    return arrive(openFiles(e.dataTransfer.files));
  }),
);
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    if (!telling) running ? run() : start();
  }
});

try {
  const [wasm, list, known] = await Promise.all([files.bytes('tsp_iss_web.wasm'), text('examples/index.json'), text('reference.json')]);
  const ready = await Simulator.load(wasm, files.worker());
  reference = JSON.parse(known);
  forms = new Forms(reference.instructions);
  catalogue = JSON.parse(list);
  $('example').append(
    el('option', { value: '', disabled: true, hidden: true }, 'Your program'),
    ...[...new Set(catalogue.map(x => x.group))].map(name =>
      el('optgroup', { label: name }, ...catalogue.filter(x => x.group === name).map(x => el('option', { value: x.id }, x.title))),
    ),
  );
  const go = act(id => (clearAddress(), arrive(loadExample(id))));
  $('try-story').onclick = () => go('tinystories');
  if (!globalThis.OPENTSP_FILES) {
    $('try-tang').hidden = false;
    $('try-tang').onclick = () => go('tinystories-8m');
    $('example').append(el('optgroup', { label: 'FPGA binary' },
      el('option', { value: 'tinystories-8m' }, 'TinyStories-8M · TSPC on Tang')));
  }
  const taught = catalogue.filter(x => x.lesson).map(x => Object.assign(x.lesson, { id: x.id }));
  lessons = new Lessons(taught, { go, read: () => editors.program.value, write: rewrite });
  $('learn').hidden = !taught.length;
  $('module').textContent = `a ${(wasm.byteLength / 1e6).toFixed(1)} MB simulator`;
  sim = ready;
  try {
    if (location.hash === '#example=tinystories' && catalogue.some(x => x.story && !x.weights)) {
      // Keep the editor and other examples usable while the optional download is in flight.
      await loadExample(catalogue[0].id);
      act(() => arrive(openAddress()))();
    } else if (!(await openAddress())) await loadExample(catalogue[0].id);
  } catch (e) {
    await loadExample(catalogue[0].id);
    notify(`${e.message} The first example is shown instead.`);
  }
  for (const id of ['example', 'learn', 'run', 'open', 'share']) $(id).disabled = false;
} catch (e) {
  status('The simulator could not be loaded', e.message, 'bad');
}

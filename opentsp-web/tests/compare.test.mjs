// The comparison of two runs: a pair worked out by hand, and for every program case that its parts add up to the whole.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { compare, digest, remarks, verdict } from '../site/js/compare.js';
import { Recording } from '../site/js/recording.js';
import { Stages, parseStages } from '../site/js/stages.js';
import { Module, browser, cases, site } from './harness.mjs';

const m = new Module();
const read = name => String(readFileSync(join(site, 'examples', name)));
const add = { source: read('add.ots'), data: read('add.txt') };

function taken(summary, program) {
  const r = new Recording(summary, Array.from({ length: 6 }, (_, k) => m.result(k)));
  const named = parseStages(program.source);
  r.stages = named.length ? new Stages(named, r.last, r.exec.cycle) : null;
  return digest(r, program);
}

function run(program) {
  const { summary } = m.call('run', { ...program, trace: true });
  assert.equal(summary.ok, true, summary.error?.message);
  return taken(summary, program);
}

/** The example with its bundles `late` cycles later, and with stages. */
const shifted = (late, names) => ({ ...add, source: names.map(([c, s]) => `; stage @cycle=${c}: ${s}\n`).join('') + add.source.replace(/@cycle=(\d+) \{/g, (_, c) => `@cycle=${Number(c) + late} {`) });

test('five cycles saved by an earlier start are found in the stage that they are saved in', () => {
  const before = run(shifted(5, [[5, 'Read'], [12, 'Add'], [20, 'Store']]));
  const now = run(shifted(0, [[0, 'Read'], [7, 'Add'], [15, 'Store']]));
  const c = compare(before, now);
  assert.deepEqual([before.cycles, now.cycles, c.fewer], [22, 17, 5]);
  assert.equal(verdict(before, now), '5 cycles fewer than before (22.7%, 1.29 times as fast).');
  assert.equal(verdict(now, before), '5 cycles more than before (29.4%, 1.29 times as slow).');
  assert.equal(verdict(now, now), 'Both runs take the same number of cycles.');
  assert.deepEqual(c.stages, [
    { name: null, before: 5, now: null },
    { name: 'Read', before: 7, now: 7 },
    { name: 'Add', before: 8, now: 8 },
    { name: 'Store', before: 2, now: 2 },
  ]);
  assert.deepEqual(c.words, { both: 1, differ: [] });
  assert.deepEqual(remarks(before, now, c), [{ text: 'The results are the same: the one word that both runs show.', bad: false }]);
  // the same work in fewer cycles
  const vxm = c.units.find(u => u.name === 'VXM');
  assert.deepEqual([vxm.before, vxm.now], [1 / 22, 1 / 17]);
  // without names in both there is nothing to set side by side
  assert.deepEqual(compare(run(add), now).stages, []);
});

test('a comparison says why a faster run may not be a better one', () => {
  const good = run(add);
  const say = (a, b) => remarks(a, b, compare(a, b)).map(r => (r.bad ? '! ' : '') + r.text);
  const other = run({ ...add, source: add.source.replace('add.i8', 'sub.i8') });
  assert.deepEqual(say(good, other), ['! In the run now a result is not the expected one.', '! The results differ in the one word that both runs show: 44:0x9.']);
  const data = run({ ...add, data: add.data.replace('y = i8 100', 'y = i8 90').replace('ramp 100', 'ramp 90') });
  assert.deepEqual(say(good, data), ['The results differ in the one word that both runs show: 44:0x9. The data differ as well, which can be the reason.']);
  const silent = run({ ...add, data: add.data.replace(/^expect.*$/m, '') });
  assert.deepEqual(say(good, silent), ['The data sheets show no word in both runs, so the results cannot be compared.']);
  const [early] = say(run({ ...add, max_cycles: 9 }), good);
  assert.equal(early, '! The run before ended early, so its cycles are not those of the whole program.');
  const late = run({ source: read('late.ots'), data: read('late.txt') });
  assert.match(say(good, late)[0], /^! The run now has \d+ problems?, so its results may be wrong\.$/);
});

test('the stages and the results of every case add up, and a run is like itself', t => {
  let [runs, words, sent] = [0, 0, 0];
  for (const c of cases()) {
    const { request, summary } = browser(m, c);
    if (!summary.ok) continue;
    const name = c.path.split('/').pop();
    const third = Math.floor((summary.last_cycle ?? 0) / 3);
    const source = `; stage @cycle=${third}: A / x\n; stage @cycle=${third + 1}: A / y\n; stage @cycle=${2 * third + 2}: B / x\n`;
    const d = taken(summary, { source, data: request.data });
    const self = compare(d, d);
    assert.equal(d.cycles, (summary.last_cycle ?? -1) + 1, name);
    // all cycles belong to a stage or lie before the first
    if (d.cycles > 0) assert.equal(self.stages.reduce((k, s) => k + s.now, 0), d.cycles, name);
    assert(self.fewer === 0 && self.words.differ.length === 0 && self.sent !== false, name);
    assert(self.stages.every(s => s.before === s.now) && self.units.every(u => u.before === u.now), name);
    assert.equal(self.words.both, new Set(summary.results.flatMap(r => r.words.map(String))).size, name);
    // one word and one vector that differ are noticed
    if (d.words.size) {
      const [key, value] = [...d.words][d.words.size >> 1];
      assert.deepEqual(compare(d, { ...d, words: new Map(d.words).set(key, `${value.slice(0, -1)}${value.at(-1) === '0' ? '1' : '0'}`) }).words.differ, [key], name);
      words += d.words.size;
    }
    if (d.sent.length) {
      assert.equal(compare(d, { ...d, sent: d.sent.slice(1) }).sent, false, name);
      sent++;
    }
    runs++;
  }
  assert(runs > 190 && sent > 0, `${runs} runs, ${sent} that send`);
  t.diagnostic(`${runs} runs, ${words} words, ${sent} that send vectors`);
});

// The use of the units, counted by the page in one pass, against a count cycle by cycle, for the program cases.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { Recording } from '../site/js/recording.js';
import { Stages, parseStages } from '../site/js/stages.js';
import { Usage, average, busiest, percent } from '../site/js/usage.js';
import { Module, browser, cases, site } from './harness.mjs';

const m = new Module();
const recorded = summary => new Recording(summary, Array.from({ length: 6 }, (_, k) => m.result(k)));
const unit = (part, name) => part.units.find(u => u.name === name);

test('the first example works each of its units once in 17 cycles', () => {
  const read = name => String(readFileSync(join(site, 'examples', name)));
  const { summary } = m.call('run', { source: read('add.ots'), data: read('add.txt'), trace: true });
  const { whole, stages, groups } = new Usage(recorded(summary));
  assert.deepEqual([whole.cycles, whole.instructions, stages, groups], [17, 4, [], []]);
  // two slices read together: the unit is at work in one cycle, and so is each of the two
  const west = unit(whole, 'MEM W');
  assert.deepEqual([west.any, west.instructions, west.queues.filter(q => q.worked).map(q => q.name)], [1, 2, ['MEM[4]', 'MEM[5]']]);
  assert.equal(average(west, whole.cycles), 2 / 44 / 17);
  assert.equal(busiest(unit(whole, 'VXM')).name, 'VXM[0]');
  assert.equal(busiest(unit(whole, 'SXM W')), null);
});

test('a share says none and all only when it is none and all', () => {
  assert.deepEqual([0, 0.00001, 0.001, 0.1234, 0.9994, 0.99999, 1].map(percent), ['0.0%', '<0.1%', '0.1%', '12.3%', '99.9%', '>99.9%', '100.0%']);
});

/** What `Usage` counts, the slow way: the queues that execute something, cycle by cycle. */
function slowly(r, inside) {
  const units = new Map();
  const queues = new Map();
  const more = (map, key) => map.set(key, (map.get(key) ?? 0) + 1);
  // the units as their queues are named: MXM planes 0 and 1 are west, 2 and 3 east, and so are the 44 slices of memory
  const side = name => {
    const [, kind, index] = /^(\w+?)(?:\[(\d+)\]|\.(?:W|E)\b.*)/.exec(name);
    if (kind === 'VXM') return 'VXM';
    if (kind === 'MEM') return `MEM ${index < 44 ? 'W' : 'E'}`;
    if (kind === 'MXM') return `MXM ${index < 2 ? 'W' : 'E'}`;
    return `SXM ${name.split('.')[1]}`;
  };
  for (let t = 0; t <= r.last; t++) {
    if (!inside(t)) continue;
    const names = new Set(r.executing(t).map(i => r.queueName.get(r.exec.queue[i])).filter(q => q !== 'CU'));
    for (const q of names) more(queues, q);
    for (const u of new Set([...names].map(side))) more(units, u);
  }
  return { units, queues };
}

test('the page counts what a count cycle by cycle gives, for the run and for each stage', t => {
  let [runs, parts, refused] = [0, 0, 0];
  for (const c of cases().filter(x => x.source.length < 200_000)) {
    const { request, summary } = browser(m, c);
    if (!summary.ok) {
      refused++; // a program that the assembler turns down
      continue;
    }
    assert.equal(summary.recording.truncated_at, null);
    const r = recorded(summary);
    const third = Math.floor(r.last / 3);
    // stages for programs without: the outer two have one name
    const named = parseStages(request.source).length ? parseStages(request.source) : parseStages(`; stage @cycle=0: A / x\n; stage @cycle=${third + 1}: A / y\n; stage @cycle=${2 * third + 2}: B / x`);
    r.stages = new Stages(named, r.last, r.exec.cycle);
    const { whole, stages, groups } = new Usage(r);
    const check = (part, inside) => {
      const want = slowly(r, inside);
      const name = `${c.path.split('/').pop()}: ${part.title}`;
      assert.deepEqual(new Map(part.units.filter(u => u.any).map(u => [u.name, u.any]).sort()), new Map([...want.units].sort()), name);
      assert.deepEqual(new Map(part.units.flatMap(u => u.queues).filter(q => q.worked).map(q => [q.name, q.worked]).sort()), new Map([...want.queues].sort()), name);
      parts++;
    };
    check(whole, () => true);
    for (const s of stages) check(s, cycle => r.stages.at(cycle)?.name === s.title);
    // the stages of a run that begin in cycle 0 cover it
    if (named[0].from === 0) {
      assert.equal(stages.reduce((k, s) => k + s.cycles, 0), whole.cycles);
      assert.equal(stages.reduce((k, s) => k + s.instructions, 0), whole.instructions);
    }
    assert(groups.every(g => g.cycles <= whole.cycles));
    runs++;
  }
  assert(runs > 60, String(runs));
  t.diagnostic(`${runs} runs, ${parts} parts, ${refused} programs refused`);
});

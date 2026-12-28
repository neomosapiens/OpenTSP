// What the page says the memory holds, against what the simulator reads from it: at the end of the program cases, and
// after a run that was stopped on the way.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { Memory, beside } from '../site/js/memory.js';
import { Recording } from '../site/js/recording.js';
import { Module, browser, cases, site } from './harness.mjs';

const m = new Module();
const recorded = summary => new Recording(summary, Array.from({ length: 6 }, (_, k) => m.result(k)));
const hex = bytes => Buffer.from(bytes).toString('hex');

/** Every word a run touches, and one beside each that may be empty. */
function places(r) {
  const { count, slice, addr } = r.memory;
  const out = new Set();
  for (let i = 0; i < count; i++) for (const a of [addr[i], addr[i] + 1]) if (a < r.machine.words_per_slice) out.add(`${slice[i]}:${a}`);
  return [...out].map(p => p.split(':').map(Number));
}

/** The words as the simulator has them when it stops. */
function asked(request, words) {
  const data = `${request.data}\n${words.map(([s, a]) => `show ${s}:${a} as hex`).join('\n')}\n`;
  const { summary } = m.call('run', { ...request, data, trace: false });
  assert.equal(summary.ok, true, summary.error?.message);
  const got = new Map(summary.results.flatMap(x => x.words.map(([s, a], k) => [`${s}:${a}`, x.hex[k]])));
  return words.map(([s, a]) => got.get(`${s}:${a}`));
}

test('the first example loads two words and writes one', () => {
  const read = name => String(readFileSync(join(site, 'examples', name)));
  const { summary } = m.call('run', { source: read('add.ots'), data: read('add.txt'), trace: true });
  const r = recorded(summary);
  const memory = new Memory(r);
  const [i] = [...r.memory.time.keys()].filter(k => r.memory.time[k]);
  const [s, a, t] = [r.memory.slice[i], r.memory.addr[i], memory.cycle(i)];
  assert.equal(memory.holds(s, a, t - 1), null);
  assert.equal(memory.holds(s, a, t), i);
  assert.equal(memory.next([s], 0), t);
  assert.equal(memory.next([s], t), null);
  assert.match(r.texts[r.exec.text[memory.writer(i)]], /^write/);
  assert.deepEqual(memory.filled(memory.slices, 0), [16, 32]);
  assert.deepEqual(memory.fills, new Uint8Array(3).fill(1));
});

test('a wide value takes the slices beside its own', () => {
  assert.deepEqual([beside(46, 'i8'), beside(47, 'f16'), beside(46, 'f32')], [[46], [46, 47], [44, 45, 46, 47]]);
});

test('the memory halfway and at the end of each case is that of the simulator, and every write has its instruction', t => {
  let [runs, words, writes, again] = [0, 0, 0, 0];
  for (const c of cases()) {
    const { request, summary } = browser(m, c);
    if (!summary.ok) continue;
    const r = recorded(summary);
    const memory = new Memory(r);
    const where = places(r);
    const name = c.path.split('/').pop();
    const zero = '00'.repeat(r.vlanes);
    const mine = at => where.map(([s, a]) => ((i => (i === null ? zero : hex(r.bytes(r.memory.value[i]))))(memory.holds(s, a, at))));
    assert.deepEqual(mine(r.last), asked(request, where), name);
    // the simulator stops after the cycle of the last budget
    const half = Math.floor(r.last / 2);
    assert.deepEqual(mine(half), asked({ ...request, max_cycles: half }, where), `${name} after cycle ${half}`);
    for (let i = 0; i < r.memory.count; i++) {
      again += Number(memory.fills[i] === 0);
      if (!r.memory.time[i]) continue;
      assert.notEqual(memory.writer(i), null, `${name}: write ${i}`);
      writes++;
    }
    runs++;
    words += where.length;
  }
  assert(runs > 190 && again > 0, `${runs} runs, ${again} overwritten`);
  t.diagnostic(`${runs} runs, ${words} words, ${writes} writes, ${again} of a word already in use`);
});

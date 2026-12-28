// The guided lessons on the built module: each begins with a program that does not do its task, and its solution does it, for the
// numbers of the data sheet and for those the page keeps to itself. No browser needed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { goals } from '../site/js/lessons.js';
import { Module, site } from './harness.mjs';

const read = name => readFileSync(join(site, 'examples', name), 'utf8');
const taught = JSON.parse(read('index.json')).filter(x => x.lesson);
const m = new Module();
const run = (source, data) => m.call('run', { source, data }).summary;
const passes = (lesson, summary) => goals(lesson, summary).every(g => g.met);

test('every lesson can be solved, and is not solved at its start', () => {
  assert(taught.length >= 5);
  for (const { id, lesson, source, data, solution, check } of taught) {
    for (const sheet of [data, check]) {
      const first = run(read(source), read(sheet));
      assert(first.ok, `${id}: ${first.error?.message}`);
      assert(!passes(lesson, first), `${id} is solved at its start by ${sheet}`);
      assert(passes(lesson, run(read(solution), read(sheet))), `the solution of ${id} fails on ${sheet}`);
    }
    // the two sheets fill and check the same words with other numbers
    const places = s => read(s).split('\n').filter(l => l && !l.startsWith(';')).map(l => l.split(' = ')[0]);
    assert.deepEqual(places(check), places(data), id);
    assert.notEqual(read(check).replace(/^;.*\n/gm, ''), read(data).replace(/^;.*\n/gm, ''));
    // the last hint gives the whole change: every cycle it adds is named in the text of the lesson
    const cycles = s => [...read(s).matchAll(/@cycle=(\d+)/g)].map(c => c[1]);
    const said = lesson.hints.join(' ');
    for (const c of cycles(solution)) if (!cycles(source).includes(c)) assert.match(said, new RegExp(`\\b${c}\\b`), `${id}: cycle ${c}`);
  }
});

test('what is not run, ends early or goes wrong meets no goal it should not', () => {
  const lesson = { result: 'r', within: 10 };
  const met = s => goals(lesson, s).map(g => g.met);
  assert.deepEqual(met(null), [null, null, null]);
  assert.deepEqual(met({ ok: false, error: {} }), [false, false, false]);
  const good = { ok: true, diagnostic_count: 0, expectations_met: true, last_cycle: 9 };
  assert.deepEqual(met(good), [true, true, true]);
  assert.deepEqual(met({ ...good, error: { message: 'budget' } }), [false, false, false]);
  assert.deepEqual(met({ ...good, diagnostic_count: 1, last_cycle: 10 }), [false, true, false]);
  assert.deepEqual(met({ ...good, expectations_met: null }), [true, false, true]);
});

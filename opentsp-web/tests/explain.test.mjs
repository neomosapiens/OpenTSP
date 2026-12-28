// What the page says about problems: every code is explained, what it works out from the recording agrees with the simulator
// for every instruction of the program cases and of broken copies of them, and the repairs it suggests work.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { Causes, Forms, general, mistake, spoken } from '../site/js/explain.js';
import { Recording } from '../site/js/recording.js';
import { Module, browser, cases, site } from './harness.mjs';

const reference = JSON.parse(readFileSync(join(site, 'reference.json')));
const forms = new Forms(reference.instructions);
const m = new Module();

function run(source, more = {}) {
  const { summary } = m.call('run', { data: '', trace: true, ...more, source });
  if (!summary.ok || summary.recording.truncated_at !== null) return { summary };
  const recording = new Recording(summary, Array.from({ length: 6 }, (_, k) => m.result(k)));
  return { summary, recording, diagnostics: summary.recording.diagnostics, causes: new Causes(recording, forms, source) };
}

const bundle = (cycle, ...lines) => `bundle @cycle=${cycle} {\n${lines.map(l => `  ${l}`).join('\n')}\n}\n`;
/** A program for `mini`; its first bundle begins in line 4. */
const program = (...bundles) => `.arch opentsp-tsa\n.profile mini\n.section text\n${bundles.join('')}`;
/** The problems of a program as [code, line, what happened, how to repair it]. */
const told = source => {
  const { diagnostics, causes } = run(source);
  return diagnostics.map(d => {
    const e = causes.of(d) ?? general(d.code);
    return [d.code, d.line ?? e.line, spoken(e.what), e.fix && spoken(e.fix)];
  });
};
const refused = source => {
  const { error } = run(source).summary;
  const e = mistake(error, source.split('\n')[error.line - 1], forms);
  return `${spoken(e.what)} ${spoken(e.fix)}`;
};

test('every code has an explanation in plain words', () => {
  const codes = [...Object.keys(reference.diagnostics), ...Object.keys(reference.lints), ...[1, 2, 3, 4, 5].map(k => `OTS-E-ASM-00${k}`)];
  for (const code of codes) {
    const e = general(code);
    assert(e?.what.length && e.fix, code);
    assert.doesNotMatch(spoken([...e.what, ...e.fix]), /OTS-|sec\.|IQ|FIFO|\bgap\b|commit|parcel|dispatch|OPR/, code);
  }
  assert.equal(general('OTS-E-XXX-001'), null);
});

test('a missing value is explained with its time, its sender and its line', () => {
  const read = 'MEM[4]: read 0x1, E:4, 0x0';
  const not = 'VXM[0]: not.b8 E:8, E:4';
  assert.deepEqual(told(program(bundle(0, read), bundle(8, not), bundle(16, 'MEM[44]: write 0x9, E:8, 0x0'))), [
    ['OTS-E-TIM-001', 8, 'VXM[0] read E:4 in cycle 10, but the value had passed 1 cycle earlier, in cycle 9.', 'Start it 1 cycle earlier: in cycle 7, not 8.'],
    ['OTS-E-TIM-001', 11, 'MEM[44] read E:8 in cycle 16, but nothing was there. VXM[0] in line 8 should have sent the value, and has a problem itself.', 'Repair line 8 first, and run again.'],
  ]);
  const one = (...bundles) => told(program(...bundles))[0].slice(2).join(' ');
  assert.equal(one(bundle(0, read), bundle(5, not)), 'VXM[0] read E:4 in cycle 7, but the value comes 2 cycles later, in cycle 9. Start it 2 cycles later: in cycle 7, not 5.');
  assert.match(one(bundle(0, read), bundle(7, 'VXM[0]: not.b8 E:8, E:5')), /never puts a value on this stream\. In this cycle E:4 carries a value past VXM\[0\]\. Check the number/);
  assert.match(one(bundle(7, not)), /never puts a value on this stream\. Check the number of the stream, or add the instruction/);
  assert.match(one(bundle(0, 'MEM[44]: read 0x1, E:4, 0x0'), bundle(8, not)), /MEM\[44\] in line 5 lies further east: the value moves away from VXM\[0\]\. Use a stream that runs west, such as W:4, in both/);
  assert.match(one(bundle(0, read), bundle(5, 'MEM[5]: write 0x1, E:4, 0x0')), /MEM\[4\] in line 5 sends from the same stop/);
  // one of two values: this instruction is right where it is for the other
  assert.equal(
    one(bundle(1, read), bundle(2, 'MEM[5]: read 0x1, E:0, 0x0'), bundle(8, 'VXM[0]: add.i8 E:8, E:0, E:4')),
    'VXM[0] read E:0 in cycle 10, but the value comes 1 cycle later, in cycle 11. All values that an instruction takes have to pass it in the same cycle. Start MEM[5] in line 8 1 cycle earlier: in cycle 1, not 2.',
  );
  assert.match(
    one(bundle(0, read, 'MEM[8]: read 0x1, E:0, 0x0'), bundle(7, 'VXM[0]: add.i8 E:8, E:0, E:4')),
    /in cycle 10\. MEM\[8\] in line 6 cannot start 1 cycle earlier\. So start MEM\[4\] in line 5 and VXM\[0\] in line 9 1 cycle later\.$/,
  );
  assert.match(one(bundle(0, read), bundle(200, not)), /no value was passing then\. The nearest one passes in cycle 9\. Check that the instruction/);
  // the late one also serves another instruction, which would miss it if it moved
  assert.match(
    one(bundle(1, read), bundle(2, 'MEM[5]: read 0x1, E:0, 0x0'), bundle(8, 'VXM[0]: add.i8 E:8, E:0, E:4'), bundle(9, 'VXM[1]: neg.i8 E:12, E:0')),
    / VXM\[1\] in line 14 takes that value\. For VXM\[0\], send it a second time, so that it passes in cycle 10\.$/,
  );
  assert.match(one(bundle(0, read), bundle(7, not), bundle(12, 'VXM[1]: neg.i8 E:12, E:8.chain')), /passed 1 cycle earlier, in cycle 13\. Start it 1 cycle earlier: in cycle 11, not 12/);
  assert.match(one(bundle(0, read), bundle(7, 'VXM[1]: neg.i8 E:12, E:4.chain')), /no VXM instruction puts a value on this stream.*leave \.chain out/);
});

test('other problems name what is wrong and what is allowed', () => {
  const two = program(bundle(0, 'MEM[4]: read 0x1, E:4, 0x0', 'MEM[5]: read 0x1, E:4, 0x0'));
  // the simulator reports a collision without a line
  const same = 'MEM[4] in line 5 and MEM[5] in line 6 put a value in the same place of E:4 in cycle 5. Only the one from MEM[4] was kept.';
  assert.deepEqual(told(two).map(p => p.slice(1, 3)), [[5, same], [6, same]]);
  const [first] = told(program(bundle(0, 'MEM[4]: read 0x1ff, E:4, 0x0')));
  assert.deepEqual(first.slice(2), ['MEM[4] has no word 0x1ff.', 'On the chip mini a slice has 256 words, so addresses go from 0x0 to 0xff.']);
  assert.match(told(program(bundle(0, 'VXM[0]: add.i32 E:8, E:1, E:4')))[0].join(' '), /E:1 cannot be used here\. The value takes 4 neighbouring streams.* Use E:0 or E:4\./);
  assert.match(told(program(bundle(0, 'MXM[0].ACC: acc.i32 E:8, replace, 0')))[0].join(' '), /no product to add up yet\. Start acc 20 cycles after the abc/);
});

test('a mistake in the text says how it is written', () => {
  const line = text => refused(program(bundle(0, text)));
  assert.match(line('MEM[4]: raed 0x10, E:0, 0x0'), /^The chip has no instruction raed\. Did you mean read\? It is written as read addr, dst, thread\.$/);
  assert.match(line('VXM[0]: add.i8 E:0, E:4'), /^add is an instruction, but not with this type or these operands\. It is written as add\.type dst, lhs, rhs\.$/);
  assert.match(line('VXM[0]: read 0x10, E:0, 0x0'), /cannot do this instruction\. read runs on the unit MEM\.$/);
  assert.match(line('MEM[4]: frobnicate 0x10'), /^The chip has no such instruction, or not for this type\. Check the spelling/);
  assert.match(line('\tMEM[4]: read 0x10, E:0, 0x0'), /spaces, not tabs/);
});

// ---- against the simulator

const small = cases().filter(c => c.source.length < 40_000);
const text = parts => (parts ? spoken(parts) : '');

/** Numbers that are the same in every run of the test. */
function dice(seed) {
  let s = seed;
  return k => {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    return (s >> 8) % k;
  };
}

/** A copy of a program with one thing changed: a cycle, a stream, a direction, a slice, or a line left out. */
function broken(source, roll) {
  const lines = source.split('\n');
  const places = lines.keys().filter(k => /^bundle|^\s+[\w.]+\[/.test(lines[k])).toArray();
  const k = places[roll(places.length)];
  const l = lines[k];
  if (l.startsWith('bundle')) lines[k] = l.replace(/=(\d+)/, (_, c) => `=${Math.max(0, Number(c) + roll(5) - 2)}`);
  else {
    lines[k] = [
      () => l.replace(/([EW]):(\d+)/, (_, row, s) => `${row}:${(Number(s) + 1 + roll(4)) % 32}`),
      () => l.replace(/([EW]):/, (_, row) => (row === 'E' ? 'W:' : 'E:')),
      () => '',
      () => l.replace(/MEM\[\d+\]/, () => `MEM[${roll(88)}]`),
    ][roll(4)]();
  }
  return lines.join('\n');
}

/** Every instruction that ran: the page finds a value missing where the simulator does, and nowhere else. */
function agree({ recording: r, diagnostics, causes }, name) {
  const at = Map.groupBy(diagnostics, d => `${d.cycle} ${d.queue}`);
  let [compared, missed] = [0, 0];
  for (let i = 0; i < r.exec.count; i++) {
    const x = causes.instruction(i);
    if (!x?.reads.length) continue;
    const here = at.get(`${x.cycle} ${x.queue.id}`) ?? [];
    // two that started together on one queue have reports without a line
    if (here.some(d => d.line !== x.line)) continue;
    const missing = causes.missing(x, x.cycle).length > 0;
    // of several things wrong, the simulator reports the first it meets
    if (missing && here.some(d => !/TIM|DIR/.test(d.code))) continue;
    assert.equal(missing, here.length > 0 && here.some(d => /TIM|DIR/.test(d.code)), `${name}: ${x.queue.name} ${r.texts[r.exec.text[i]]} in cycle ${x.cycle}`);
    compared++;
    if (missing) missed++;
  }
  return [compared, missed];
}

test('what the page finds missing is what the simulator does, in every program case and in broken copies', t => {
  const roll = dice(1);
  let [compared, missed, traced] = [0, 0, 0];
  for (const c of small) {
    const { request } = browser(m, c);
    for (const source of [request.source, broken(request.source, roll), broken(request.source, roll)]) {
      const done = run(source, request);
      if (!done.causes) continue;
      const name = c.path.split('/').pop();
      const [a, b] = agree(done, name);
      compared += a;
      missed += b;
      for (const d of done.diagnostics.slice(0, 40)) done.causes.of(d); // and none of them fails
      // every value on a stream leads back to its instruction, unless a loop moved it
      if (source.includes('streamstep')) continue;
      const s = done.recording.stream;
      for (let i = 0; i < s.count; i += 7, traced++) assert(done.causes.writer(s.row[i], s.stream[i], s.gap[i], s.cycle[i]), `${name}: ${'EW'[s.row[i]]}:${s.stream[i]} in cycle ${s.cycle[i]}`);
    }
  }
  assert(compared > 10_000 && missed > 200 && traced > 5_000, `${compared} ${missed} ${traced}`);
  t.diagnostic(`${compared} instructions compared, ${missed} of them without a value; ${traced} values led back`);
});

/** The program with the instruction of `line` in cycle `to`. */
function moved(source, line, to) {
  const lines = source.split('\n');
  const [taken] = lines.splice(line - 1, 1);
  const head = lines.slice(0, lines.findIndex(l => l.startsWith('bundle')));
  const bundles = new Map([[to, []]]);
  let into = null;
  for (const l of lines.slice(head.length)) {
    const cycle = /^bundle @cycle=(\d+)/.exec(l)?.[1];
    if (cycle) bundles.set(Number(cycle), (into = bundles.get(Number(cycle)) ?? []));
    else if (into && /^\s/.test(l)) into.push(l.trim());
  }
  bundles.get(to).push(taken.trim());
  return `${head.join('\n')}\n${[...bundles].filter(b => b[1].length).sort((a, b) => a[0] - b[0]).map(b => bundle(b[0], ...b[1])).join('')}`;
}

test('an instruction moved as the page says finds its value', t => {
  const roll = dice(2);
  let tried = 0;
  // the cycles of these are not where the text says, or lines share an instruction
  const plain = small.filter(c => c.json.profile === 'mini' && !/iterations|repeat|sync/.test(c.source));
  for (let round = 0; round < 25; round++) {
    for (const c of plain) {
      const { request } = browser(m, c);
      const source = broken(request.source, roll);
      const before = run(source, { ...request, max_cycles: 100_000 });
      for (const d of before.diagnostics?.slice(0, 4) ?? []) {
        const e = before.causes.of(d);
        const [, to, from] = /in cycle ([\d,]+), not ([\d,]+)/.exec(text(e?.fix)) ?? [];
        if (!to) continue;
        const own = e.fix.every(p => typeof p === 'string');
        const line = own ? d.line : e.fix.find(p => p.line).line;
        const after = run(moved(source, line, Number(to)), { ...request, max_cycles: 100_000 });
        const said = `${c.path.split('/').pop()}: ${text(e.what)} ${text(e.fix)}`;
        assert(after.causes, `${said} ${after.summary.error?.message}`);
        const reader = (done, cycle) => done.recording.executing(cycle).find(i => done.recording.exec.queue[i] === d.queue && done.causes.instruction(i).reads.length);
        const cycle = d.cycle + (own ? Number(to) - Number(from) : 0);
        const lost = done => cycleOf => done.causes.missing(done.causes.instruction(reader(done, cycleOf)), cycleOf).length;
        assert(own ? lost(after)(cycle) === 0 : lost(after)(cycle) < lost(before)(d.cycle), said);
        tried++;
      }
    }
  }
  assert(tried > 100, String(tried));
  t.diagnostic(`${tried} repairs tried`);
});

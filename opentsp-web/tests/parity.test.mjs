// The WebAssembly simulator against the native tools, on every program case: the native assembler, weight packer and simulator make
// the reference from the files of the case alone, and the module must give the same standard output byte for byte.
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import test from 'node:test';
import { Module, browser, budget, cases, config, execute, root } from './harness.mjs';

const tool = name => {
  const path = join(process.env.CARGO_TARGET_DIR ?? join(root, 'target'), 'release', name);
  assert(existsSync(path), `${path} is not built: cargo build --release -p ots-asm -p tsp-iss`);
  return path;
};
const assembler = tool('ots-asm');
const simulator = tool('tsp-iss');

async function native(program, args, input = '') {
  const r = await execute(program, args, input);
  if (r.code !== 0) throw new Error(`${basename(program)} ${args[0]} exits ${r.code}: ${r.err}`);
  return r.out;
}

const simulate = (c, input) => native(simulator, [config(c.json.profile), '--trace', '--lint', '--max-cycles', String(budget(c))], input);

/** A `slice:address` of a case, in the hexadecimal of the harness. */
const place = text => text.split(':').map(x => Number(x).toString(16)).join(' ');
const bytes = hex => [...Buffer.from(hex, 'hex')].map(b => b.toString(16)).join(' ');

/** The harness input of a case, made by the native tools in the directory `work` as `tests/programs/run.py` makes it. */
async function nativeInput(c, work) {
  const { json } = c;
  const use = ['--config', config(json.profile)];
  const object = join(work, 'native.elf');
  await native(assembler, ['asm', ...use, '-o', object, join(dirname(c.path), json.program)]);
  const weights = Object.entries(json.weights).map(([name, w]) => {
    const file = join(work, `${name}.bin`);
    writeFileSync(file, Buffer.from(w.hex, 'hex'));
    return `${name}=${w.dtype}:${file}`;
  });
  const pack = [];
  if (weights.length) {
    pack.push('--weights', join(work, 'in.safetensors'));
    await native(assembler, ['wpack', '--profile', basename(json.profile), ...use, '-o', pack[1], ...weights]);
  }
  const bound = String(await native(assembler, ['objinput', ...use, ...pack, object])).trimEnd().split('\n');
  const lines = [
    ...bound,
    ...Object.entries(json.preload).map(([at, hex]) => `S ${place(at)} ${bytes(hex)}`),
    ...json.dump.map(at => `D ${place(at)}`),
    ...(json.host?.dma ?? []).map(([cycle, hex]) => `H dma ${cycle.toString(16)} ${hex.match(/../g).join(' ')}`),
  ];
  return { text: bound.filter(l => l.startsWith('Q')).join('\n') + '\n', input: lines.join('\n') + '\n' };
}

/** The lines of a harness input in one order: the machine is the same for any order of the preloads. */
const sorted = input => String(input).trimEnd().split('\n').sort().join('\n');

/** What is wrong with the case, and the number of bytes compared. */
async function compare(c, r, object, work) {
  const { expect } = c.json;
  if (expect.asm_error) {
    const n = await execute(assembler, ['asm', '--config', config(c.json.profile), join(dirname(c.path), c.json.program)], '');
    const { code, line, message } = r.summary.error ?? {};
    assert.equal(code, expect.asm_error);
    assert.notEqual(n.code, 0, 'the native assembler accepts the program');
    for (const part of [code, message, `:${line}:`]) assert(n.err.includes(part), `the native refusal has no ${part}: ${n.err}`);
    return 0;
  }
  assert(r.summary.ok && !r.summary.error, JSON.stringify(r.summary.error));
  const reference = await nativeInput(c, work);
  assert(sorted(r.input) === sorted(reference.input), 'the harness input differs');
  // the object the module writes, compressed by another implementation than the native one, read by the native toolchain
  const file = join(work, 'browser.elf');
  writeFileSync(file, object);
  const read = String(await native(assembler, ['objinput', '--config', config(c.json.profile), file]));
  assert(read === reference.text, 'the native toolchain reads other text from the object');
  const output = await simulate(c, reference.input);
  assert(output.length > 0 && output.equals(r.output), `${output.length} bytes native, ${r.output.length} in WebAssembly, or other ones`);
  // against the golden results of the case, which neither simulator made here
  const got = r.summary.recording.diagnostics.map(({ cycle, queue, code }) => ({ cycle, queue, code }));
  assert.deepEqual(got, expect.diagnostics);
  if (Object.keys(expect.words).length) assert.equal(r.summary.expectations_met, true, 'a golden word differs');
  if (expect.egress) assert.deepEqual(r.summary.egress.map(e => e.hex), expect.egress);
  return output.length;
}

test('every program case gives the native output', async t => {
  const all = cases();
  const wrong = [];
  const count = { compared: 0, refused: 0, bytes: 0 };
  const work = mkdtempSync(join(tmpdir(), 'opentsp-web-'));
  // one module computes; the native tools overlap
  const m = new Module();
  const running = new Set();
  try {
    for (const c of all) {
      const name = c.path.slice(root.length + 1);
      const r = browser(m, c);
      const object = m.call('object', r.request).output;
      const one = compare(c, r, object, mkdtempSync(join(work, 'case-')))
        .then(n => {
          count[c.json.expect.asm_error ? 'refused' : 'compared']++;
          count.bytes += n;
        })
        .catch(e => wrong.push(`${name}: ${e.message.slice(0, 600)}`))
        .finally(() => running.delete(one));
      running.add(one);
      if (running.size >= availableParallelism()) await Promise.race(running);
    }
    await Promise.all(running);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
  assert.deepEqual(wrong, []);
  assert.equal(count.compared + count.refused, all.length);
  assert(count.compared >= 200, `only ${count.compared} cases compared`);
  t.diagnostic(`${count.compared} runs, ${count.bytes} bytes equal; ${count.refused} programs refused alike`);
});

test('the comparison notices one changed input byte', async () => {
  const c = cases().find(x => x.path.endsWith('basic/vec_add.mini.case.json'));
  const r = browser(new Module(), c);
  const changed = String(r.input).replace(/^(S 4 10 )([0-9a-f]+)/m, (_, a, b) => a + (parseInt(b, 16) ^ 1).toString(16));
  assert.notEqual(changed, String(r.input));
  assert((await simulate(c, r.input)).equals(r.output));
  assert(!(await simulate(c, changed)).equals(r.output));
});

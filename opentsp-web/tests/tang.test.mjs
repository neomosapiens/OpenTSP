// The TSPC image runs as-is. The test knows the recorded continuation, the linked program does not.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { gunzipSync } from 'node:zlib';
import { Module, root, site } from './harness.mjs';
import { directory } from '../site/tang/inspect.js';
import { loadFiles, matchesBoard } from '../site/tang/image.js';
import { Sequence } from '../site/tang/sequence.js';
import { busAt, locate, overall } from '../site/tang/cycles.js';
import { Recording } from '../site/js/recording.js';

const record = JSON.parse(readFileSync(join(root, 'docs/tang138k-run.json')));
const { compiler, example, measurements, stage_profile: trace } = record;
const dir = process.env.OPENTSP_TANG8M ?? join(root, 'target/tang8m');
const manifest = JSON.parse(readFileSync(join(site, 'tang/manifest.json')));
const code = readFileSync(join(site, 'tang/tspc.code.gz'));
const stages = directory(manifest, gunzipSync(code));
const signal = new AbortController().signal;
const digest = data => createHash('sha256').update(data).digest('hex');
const files = names => names.map(name => new File([readFileSync(join(dir, name))], name));
const load = local => loadFiles(manifest, local, signal, () => {}, () => code);

test('the public suffix has no learned tensors and the initial text comes from the linked code', () => {
  assert.equal(digest(gunzipSync(code)), '9edae91b768ee0e6f9f1907f4a42725d1b0bbf992e91e0e8f23c21878e95cb2f');
  assert.equal(manifest.image, compiler.image_sha256);
  assert.equal(manifest.ir4, compiler.ir4_sha256);
  assert.equal(manifest.profile, compiler.profile_sha256);
  assert.equal(Object.keys(manifest.queues).length, 80);
  assert.equal(stages.length, compiler.generation_stages);
  const [boot] = directory(manifest, gunzipSync(code), true);
  assert.equal(boot.name, 'Boot');
  assert.ok(boot.queues.size > 0);
  assert.equal(manifest.slots.length, 108);
  assert.equal(manifest.constants.length, 6);
  assert.equal(manifest.default.output_ids, undefined);
  assert.equal(manifest.default.pieces, undefined);
  assert.equal(stages[131].name, 'contract131');
  assert.equal(stages[157].name, 'index157');
  const end = manifest.bytes - gunzipSync(code).length;
  for (const [, dst, n, cols] of manifest.slots) {
    const bytes = cols ? 2 * Math.ceil(n / cols / 32) * 32 * cols : n * 4;
    assert.ok(dst + bytes <= end);
  }
});

test('the reference request matches all IDs, all launch counters, LM head and full KV', async () => {
  const { image, tokenizer } = await load(files(Object.keys(manifest.files)));
  assert.equal(image.length, compiler.image_bytes);
  assert.equal(digest(image), compiler.image_sha256);
  // With just the local board image, no checkpoint, tokenizer or weight binding is needed.
  const direct = await loadFiles(manifest, [new File([image], 'image.bin')], signal,
    () => assert.fail('unexpected download'), () => assert.fail('unexpected image binding'));
  assert.equal(direct.tokenizer, null);
  assert.equal(digest(direct.image), compiler.image_sha256);
  assert.deepEqual(tokenizer.encode(example.prompt), example.input_ids);
  for (const text of ['A dragon\'s tail', 'Once  upon\na time', '李明!🌙', '<|endoftext|>']) {
    assert.equal(tokenizer.decode(tokenizer.encode(text)), text);
  }
  const m = new Module();
  const boot = m.call('tangImage', { kv: manifest.kv }, [direct.image]).summary;
  assert.equal(boot.ok, true, boot.error?.message);
  assert.equal(boot.cycles, example.boot_cycles);
  assert.equal(boot.prefix, compiler.prefix_stages);
  assert.equal(boot.launches.length, stages.length);
  assert.equal(boot.stop, 50256);
  assert.equal(boot.positions, 256);
  for (const [i, launch] of boot.launches.entries()) {
    assert.equal(launch.address, '@' + stages[i].address);
    assert.deepEqual(launch.queues, Array.from(stages[i].queues, ([q, w]) => [q, manifest.queues[q], w.length, w[0]]));
  }
  const input = tokenizer.encode(example.prompt);
  const ids = [];
  let total = boot.cycles, stats = '';
  for (let i = 0; i < input.length - 1 + example.output_ids.length; i++) {
    const predict = i >= input.length - 1;
    const step = m.call('tangToken', { id: input[i], predict }).summary;
    assert.equal(step.ok, true, step.error?.message);
    assert.equal(step.input, input[i] ?? ids.at(-1));
    assert.equal(step.cycles, predict ? measurements.decode_cycles : measurements.prefill_cycles);
    assert.equal(step.rows.length, predict ? compiler.generation_stages : compiler.prefix_stages);
    total += step.cycles;
    assert.equal(step.total, total);
    let head = 0;
    for (const [j, r] of step.rows.entries()) {
      const name = manifest.roles[j];
      stats += [name + j, boot.launches[j].layer, r.cycles, r.read, r.written].join('\t') + '\n';
      if (name === 'rank' || name === 'contract') head += r.cycles;
    }
    assert.equal(head, predict ? measurements.head_cycles : 0);
    if (predict) ids.push(step.next);
    else assert.equal(step.next, null);
  }
  assert.equal(digest(stats), trace.statistics_sha256);
  assert.deepEqual(ids, example.output_ids);
  assert.equal(tokenizer.decode(ids), example.pieces.join(''));
  assert.equal(total, example.architectural_cycles);
  const kv = m.call('tangCache', {}).output;
  assert.equal(kv.length, example.kv_bytes);
  assert.equal(digest(kv), example.kv_sha256);
  assert.ok((await matchesBoard(manifest.default, ids, total, kv)).match);
  assert.equal((await matchesBoard(manifest.default, ids.slice(1), total, kv)).match, false);
  kv[0] ^= 1;
  assert.equal((await matchesBoard(manifest.default, ids, total, kv)).match, false);

  // Neither a host substitute ID during decode nor corrupted queue text may silently succeed.
  assert.equal(m.call('tangToken', { id: 37, predict: true }).summary.ok, false);
  image[manifest.bytes - 1] ^= 1;
  await assert.rejects(load([new File([image], 'image.bin')]), /SHA-256/);
  assert.equal(m.call('tangImage', {}, [image]).summary.ok, false);
  assert.equal(m.call('tangToken', { id: 37, predict: true }).summary.ok, false);
});

// Keep hashes, never a text transcript or an expected continuation in the public site.
// Revisit every restart after generation, when the live cache has changed many times.
test('every TinyStories-8M cycle page has identical live and historical ISS tables', async () => {
  const m = new Module();
  const { machine, prime } = m.call('tangMachine', {}).summary;
  assert.equal(machine.profile, 'tang138k');
  assert.equal(machine.queues.length, 80);
  assert.equal(machine.queues.filter(q => q.unit.startsWith('MEM')).length, 24);
  assert.equal(machine.vlanes, 32);
  assert.equal(digest(machine.config), manifest.profile);
  const loaded = await load(files(Object.keys(manifest.files)));
  const s = await Sequence.boot(m, manifest, stages, prime, loaded, example.prompt);
  s.target = example.output_ids.length;
  await assert.rejects(s.trace(1), /unknown launch/);
  const tables = () => Array.from({ length: 6 }, (_, k) => m.result(k));
  const fingerprint = ({ summary, output }, parts) => {
    const r = summary.recording;
    assert.equal(r.truncated_at, null);
    assert.deepEqual(r.diagnostics, []);
    assert.deepEqual(r.lints, []);
    return [digest(JSON.stringify(r)), ...parts.map(digest), digest(output)];
  };
  const live = [fingerprint(await s.trace(0), tables())];
  while (!s.done) {
    const reply = await s.advance(true);
    const page = s.pages.at(-1);
    const { summary, output } = reply;
    const parts = tables();
    live.push(fingerprint(reply, parts));
    assert.equal(summary.launch, page.index);
    assert.equal(summary.last_cycle, page.prime + page.cycles);
    assert.deepEqual(locate(s.pages, page.base), [page.index, page.prime]);
    assert.equal(overall(page, 0), page.base);
    assert.equal(overall(page, summary.last_cycle), s.total);
    assert.equal(summary.recording.counts.dispatches, page.dispatches);
    if (page.index === 1) {
      assert.equal(m.call('tangAdvance', { id: 42, predict: true }).summary.ok, false);
      assert.equal(m.call('tangToken', { id: 42, predict: false }).summary.ok, false);
    }
    if (page.k === 131 && page.step.position === 3) {
      const rec = new Recording({ ...summary, machine }, parts);
      const dma = new Uint32Array(output.buffer, output.byteOffset, output.length / 4);
      assert.equal(dma.filter(v => (v & 3) === 0).length, page.read);
      assert.ok(rec.memory.time.includes(0), 'SRAM carried over from an earlier launch');
      assert.equal(rec.exec.count, 205969);
      assert.equal(rec.stream.count, 138752);
      assert.ok(rec.executing(32888).length > 1 && rec.flowing(32888).length > 1);
      assert.deepEqual(busAt(rec, dma, 0).io, ['DDR → FIFO']);
      assert.equal(busAt(rec, dma, 32888).stores.length, 2);
    }
  }
  assert.equal(s.pages.length, 1619);
  assert.equal(s.total, example.architectural_cycles);
  assert.deepEqual(s.ids, example.output_ids);
  assert.equal((await s.verify()).match, true);
  for (let i = live.length - 1; i >= 0; i--) {
    assert.deepEqual(fingerprint(await s.trace(i), tables()), live[i], 'launch ' + i);
  }
  assert.equal((await s.verify()).match, true);
  assert.equal(m.call('tangTrace', { launch: -1 }).summary.ok, false);
  assert.equal(m.call('tangAdvance', { id: 37, predict: true }).summary.ok, false);
  // A batched advance may follow a seek without substituting a different input token.
  s.target++;
  await s.advance(false);
  assert.equal(s.steps.at(-1).input, example.output_ids.at(-1));
  assert.ok(s.k > 1);
});

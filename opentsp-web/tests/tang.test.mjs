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

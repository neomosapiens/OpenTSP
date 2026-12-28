// The whole-model example of a site built with `--tinystories`: the page's host logic drives the module from token to token, as
// the numerical reference chose them, and the native simulator gives the same output.
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { gunzipSync } from 'node:zlib';
import { bindCheckpoint } from '../site/js/checkpoint.js';
import { Recording } from '../site/js/recording.js';
import { Stages, parseStages } from '../site/js/stages.js';
import { Story } from '../site/js/story.js';
import { Tokenizer } from '../site/js/tokens.js';
import { Module, config, execute, root, site } from './harness.mjs';

const read = end => readFileSync(join(site, 'examples', `tinystories.${end}`));
assert(existsSync(join(site, 'examples/tinystories.ots')), `${site} holds no story: just web-story-test`);
const source = String(read('ots'));
const first = String(read('txt'));
const online = existsSync(join(site, 'examples/tinystories.layout.gz'));
const reference = end => online ? readFileSync(join(root, 'target/tinystories', `tinystories.${end}`)) : read(end);
const weights = gunzipSync(reference('safetensors.gz'));
const host = JSON.parse(gunzipSync(reference('json.gz')));

if (online) test('the public layout has empty weight slots and binds to the exact reference package', async () => {
  const files = readdirSync(join(site, 'examples')).filter(f => f.startsWith('tinystories.'));
  assert.deepEqual(files.sort(), ['tinystories.layout.gz', 'tinystories.ots', 'tinystories.txt']);
  const raw = gunzipSync(read('layout.gz'));
  const start = raw.indexOf(10) + 1;
  const layout = JSON.parse(raw.subarray(0, start));
  for (const key of ['tokens', 'words', 'positions', 'embedding', 'reference', 'opening']) assert(!(key in layout.host));
  for (const [, , width, ...planes] of layout.plan.rows) {
    for (const offset of planes) assert(raw.subarray(start + offset, start + offset + width).every(b => b === 0));
  }
  const directory = process.env.OPENTSP_TINYSTORIES ?? join(root, 'target/checkpoint');
  const local = ['model.safetensors', 'vocab.json'].map(name => new File([readFileSync(join(directory, name))], name));
  await assert.rejects(bindCheckpoint(raw, [new File(['corrupt'], local[0].name), local[1]]), /SHA-256/);
  const bound = await bindCheckpoint(raw, local);
  assert(weights.equals(bound.bytes));
  for (const [key, value] of Object.entries(bound.host)) {
    const actual = value instanceof Uint8Array ? Buffer.from(value).toString('base64') : value;
    assert.deepEqual(actual, host[key], key);
  }
});

const m = new Module();
const run = (data, more = {}) => {
  const r = m.call('run', { source, data, ...more }, [weights]);
  assert(r.summary.ok && !r.summary.error, JSON.stringify(r.summary.error));
  assert.equal(r.summary.diagnostic_count, 0);
  return r;
};

/** The output of the native simulator for the input of a run. */
async function native(input) {
  const program = join(process.env.CARGO_TARGET_DIR ?? join(root, 'target'), 'release/tsp-iss');
  const r = await execute(program, [config('ref'), '--trace', '--lint'], input);
  assert.equal(r.code, 0, r.err);
  return r.out;
}

test('every layer gives the words of the numerical reference, and the native simulator the same output', async t => {
  const r = run(first, { trace: true });
  assert.equal(r.summary.expectations_met, true);
  assert.equal(r.summary.results.length, 3 * host.layers + 1 + host.scores.length);
  assert.equal(r.summary.recording.truncated_at, null);
  const output = await native(r.input);
  assert(output.length > 1e6 && output.equals(r.output));
  t.diagnostic(`${r.summary.last_cycle + 1} cycles, ${output.length} bytes equal`);
});

/** The instructions of `kind` that lie outside the stages called `name`, and the number inside. */
function strays(r, stages, kind, name) {
  let [outside, inside] = [0, 0];
  for (let i = 0; i < r.exec.count; i++) {
    if (!kind.test(r.texts[r.exec.text[i]])) continue;
    if (name.test(stages.at(r.exec.cycle[i])?.name)) inside++;
    else outside++;
  }
  return [outside, inside];
}

test('the stages named in the program are those the chip is in', () => {
  const { summary } = run(first);
  const r = new Recording(summary, Array.from({ length: 6 }, (_, k) => m.result(k)));
  const named = parseStages(source);
  const stages = new Stages(named, r.last, r.exec.cycle);
  assert.deepEqual(stages.groups.map(g => [g.name, g.stages.length]), [...Array.from({ length: host.layers }, (_, k) => [`Layer ${k + 1}`, 8]), ['Final normalization', 1], ['Output head', 1]]);
  // instructions only one kind of stage needs: the maximum of the softmax, the tanh of the GELU, the mask, and the
  // reciprocal root, by which the normalization and the softmax divide
  const layers = host.layers;
  const calls = 4; // 16 heads, five to a softmax call
  const only = [
    [/^reduce\.max\.f32/, /^Softmax$/, calls * layers],
    [/^tanh\.f32/, /^Feed-forward$/, 2 * layers],
    [/^rsqrt\.f32/, /ormali|^Softmax$/, 2 * layers + 1 + calls * layers],
    [/^mask\.f16/, /^Attention scores$/, 16 * layers],
  ];
  for (const [kind, name, count] of only) assert.deepEqual(strays(r, stages, kind, name), [0, count], String(kind));
  // where each layer stores its output: the last word is written in its last stage
  host.outputs.slice(0, layers).forEach((at, l) => {
    const [slice, addr] = at[0];
    const k = r.memory.slice.findIndex((s, i) => s === slice && r.memory.addr[i] === addr);
    assert.equal(stages.at(r.memory.time[k] - 1).parent.name, `Layer ${l + 1}`);
  });
  // stages that are off by one softmax are noticed
  const shifted = new Stages(named.map(s => ({ ...s, from: s.from + 520 })), r.last, r.exec.cycle);
  assert.notEqual(strays(r, shifted, only[0][0], only[0][1])[0], 0);
});

// twelve tokens fill cache slots in two rows of the key memory
test('the story goes on as the reference tells it', async () => {
  const story = new Story(host, first);
  const shares = [];
  for (let k = 0; k < 12; k++) {
    const data = k ? story.next() : first;
    assert(story.read(run(data).summary.results));
    shares.push(story.choices[0].share);
  }
  assert.deepEqual(story.chosen, host.reference.slice(0, 12));
  assert.equal(story.text + story.last, host.prompt + Buffer.from(story.chosen.map(k => host.tokens[k]).join(''), 'latin1'));

  // the last sheet: the native simulator agrees, and one cache word less gives other scores
  const last = run(story.sheet, { trace: true });
  assert((await native(last.input)).equals(last.output));
  const slot = story.sheet.split('\n').findLast(l => / = hex /.test(l));
  assert(story.read(run(story.sheet.replace(`${slot}\n`, '')).summary.results));
  assert.notEqual(story.choices[0].share, shares.at(-1));
  assert.equal(story.read(run('').summary.results), false);
});

/** Run `count` steps from the sheet `data`. */
function tell(story, data, count) {
  for (let k = 0; k < count; k++) assert(story.read(run(k ? story.next() : data).summary.results));
}

test('an opening of the reader is read token by token, and the story goes on as the reference tells it', async () => {
  const { tokens, reference } = host.opening;
  const story = new Story(host, first);
  const sheet = story.begin(tokens);
  assert.equal(story.text, '');
  tell(story, sheet, tokens.length - 1);
  assert(story.reading);
  assert.deepEqual(story.chosen, []);
  const words = list => String(Buffer.from(list.map(k => host.tokens[k]).join(''), 'latin1'));
  assert.equal(story.text + story.last + story.rest, words(tokens));
  tell(story, story.next(), 6);
  assert.deepEqual(story.chosen, reference.slice(0, 6));
  assert.equal(story.text + story.last, words(tokens) + words(story.chosen));
  const last = run(story.sheet, { trace: true });
  assert((await native(last.input)).equals(last.output));

  // begun again, nothing of the first time is left
  tell(story, story.begin(tokens), tokens.length);
  assert.deepEqual(story.chosen, reference.slice(0, 1));
  // another opening of the same length gives other scores
  const share = story.choices[0].share;
  tell(story, story.begin([tokens[1], ...tokens.slice(1)]), tokens.length);
  assert.notEqual(story.choices[0].share, share);
});

test('openings are split as the tokenizer of GPT-2 does it', { skip: !host.words.length && 'the synthetic weights have no vocabulary' }, () => {
  const tokenizer = new Tokenizer(host.words);
  for (const [text, ids] of JSON.parse(readFileSync(new URL('tokens.json', import.meta.url)))) assert.deepEqual(tokenizer.split(text).flatMap(p => p.ids), ids, text);
  const story = new Story(host, first);
  assert.deepEqual(story.split(host.opening.text), { tokens: host.opening.tokens, unknown: [] });
  // the quotes and spaces of a phone's keyboard
  assert.deepEqual(story.split('  Tom said, \u201cI\u2019m  sad!\u201d '), story.split('Tom said, "I\'m sad!"'));
  assert.deepEqual(story.split('A quantum chip met a quantum bird in Japan.').unknown, ['quantum', 'Japan']);
  assert.deepEqual(story.split('   '), { tokens: [], unknown: [] });
  // read from its first token, the prompt goes on as it does from the cache that comes with the example
  tell(story, story.begin(story.split(host.prompt).tokens), 8);
  assert.deepEqual(story.chosen, host.reference.slice(0, 3));
});

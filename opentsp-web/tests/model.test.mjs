// The page's own arithmetic: the flow of values, lane types, shared links, highlighting. No browser and no build needed.
import assert from 'node:assert/strict';
import test from 'node:test';
import { Tokenizer, tidy } from '../site/js/tokens.js';
import { highlight, LANGUAGES } from '../site/js/editor.js';
import { columns, flowing, lowerBound } from '../site/js/recording.js';
import { pack, unpack } from '../site/js/share.js';
import { Stages, parseStages } from '../site/js/stages.js';
import { tick } from '../site/js/timeline.js';
import { elements } from '../site/js/values.js';

const STREAM = ['cycle', 'row', 'stream', 'gap', 'value'];
const table = rows => columns(new Uint8Array(new Uint32Array(rows.flat()).buffer), STREAM, 'cycle');

test('columns are ordered by their key and keep ties in order', () => {
  const t = table([[5, 0, 1, 2, 10], [3, 0, 2, 2, 11], [5, 0, 3, 2, 12]]);
  assert.deepEqual([...t.cycle], [3, 5, 5]);
  assert.deepEqual([...t.value], [11, 10, 12]);
  assert.equal(lowerBound(t.cycle, 5), 1);
  assert.equal(lowerBound(t.cycle, 6), 3);
});

test('a value moves one register a cycle and leaves after the last', () => {
  const t = table([[10, 0, 7, 40, 0]]);
  const at = c => flowing(t, 45, c).map(v => v.gap);
  assert.deepEqual([at(10), at(11), at(14), at(15)], [[], [41], [44], []]);
});

test('a later write on the way takes the place of the value, one beside it does not', () => {
  const t = table([[10, 0, 7, 20, 0], [13, 0, 7, 23, 1], [13, 0, 7, 24, 2], [13, 1, 7, 23, 3]]);
  const seen = flowing(t, 45, 14).map(v => [v.row, v.gap, v.value]);
  assert.deepEqual(seen.sort(), [[0, 24, 1], [0, 25, 2], [1, 24, 3]].sort());
  assert.deepEqual(flowing(t, 45, 13).map(v => v.value), [0]);
});

test('lanes read as the types of the data sheet', () => {
  const planes = (...p) => p.map(b => Uint8Array.of(b));
  assert.deepEqual(elements('i8', planes(0xfe)), ['-2']);
  assert.deepEqual(elements('hex', planes(7)), ['07']);
  assert.deepEqual(elements('i16', planes(0, 0x80)), ['-32768']);
  assert.deepEqual(elements('u32', planes(255, 255, 255, 255)), ['4294967295']);
  assert.deepEqual(elements('f16', planes(0, 0x3c)), ['1']);
  assert.deepEqual(elements('f16', planes(1, 0)), ['5.96046e-8']);
  assert.deepEqual(elements('f16', planes(0, 0xfc)), ['-Infinity']);
  assert.deepEqual(elements('f32', planes(0, 0, 0, 0x80)), ['-0']);
  assert.equal(elements('i16', [Uint8Array.of(1), null]), null);
});

test('stages begin at the cycle their comment gives and last until the next', () => {
  const source = `; stage @cycle=20: Output${'  '}
; stage @cycle=5: replaced by the later name
bundle @cycle=5 { ; stage @cycle=6: not a line of its own
}
; stage @cycle=5: Layer 1 / Softmax
  ;stage @cycle=10:Layer 1 / Up / down
; stage @cycle=30: Output
; stage @cycle=99: after the end
; stage: without a cycle
; stage @cycle=7:
; the stage @cycle=8: is a comment`;
  const named = parseStages(source);
  assert.deepEqual(named.map(s => [s.from, s.group, s.name]), [
    [5, 'Layer 1', 'Softmax'],
    [10, 'Layer 1', 'Up / down'],
    [20, 'Output', 'Output'],
    [30, 'Output', 'Output'],
    [99, 'after the end', 'after the end'],
  ]);
  const stages = new Stages(named, 40, [4, 6, 9, 9, 10, 25, 40]);
  assert.deepEqual(stages.list.map(s => [s.from, s.to]), [[5, 9], [10, 19], [20, 29], [30, 40]]);
  // a jump goes to the first instruction
  assert.deepEqual(stages.list.map(s => s.start), [6, 10, 25, 40]);
  assert.equal(new Stages(named, 40, []).list[1].start, 10);
  assert.deepEqual(stages.groups.map(g => [g.name, g.from, g.to, g.stages.length]), [['Layer 1', 5, 19, 2], ['Output', 20, 29, 1], ['Output', 30, 40, 1]]);
  assert.deepEqual([4, 5, 9, 10, 40].map(t => stages.at(t)?.name), [undefined, 'Softmax', 'Softmax', 'Up / down', 'Output']);
  assert.deepEqual(stages.totals().map(r => [r.name, r.count, r.cycles, r.instructions]), [['Softmax', 1, 5, 3], ['Up / down', 1, 10, 1], ['Output', 2, 21, 2]]);
  assert.deepEqual(parseStages('bundle @cycle=1 {\n}'), []);
});

test('a project survives its link', async () => {
  const p = { source: '; é\n'.repeat(3000), data: 'x = i8 1' };
  const packed = await pack(p);
  assert.match(packed, /^[\w-]+$/);
  assert.deepEqual(await unpack(packed), p);
  assert.deepEqual(await unpack(await pack({ source: 'a', data: '' })), { source: 'a', data: '' });
  await assert.rejects(unpack(await pack({ source: 'a' })), /no program/);
  await assert.rejects(unpack('AAAA'));
  await assert.rejects(unpack(packed.slice(0, -20)));
  // a short link that unpacks to 40 MB
  const bomb = await new Response(new Blob([new Uint8Array(40 << 20)]).stream().pipeThrough(new CompressionStream('deflate-raw'))).arrayBuffer();
  await assert.rejects(unpack(Buffer.from(bomb).toString('base64url')), /too large/);
});

test('highlighting keeps the text and escapes it', () => {
  const plain = html => html.replace(/<[^>]*>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&');
  for (const [language, line] of [
    ['ots', '  MXM[0].LW: lw.i8 W:0 ; <b> & "x"'],
    ['ots', 'bundle @cycle=12 {'],
    ['data', '4:0x10 5:1 = f32 -1.5e-3 random 7 <img src=x>'],
  ]) {
    const html = highlight(line, LANGUAGES[language]);
    assert.equal(plain(html), line);
    assert.doesNotMatch(html, /<(?!\/?span)/);
  }
  assert.match(highlight('  VXM[0]: add.i8 E:8, W:0.chain, E:4', LANGUAGES.ots), /t-queue">VXM\[0\]<.*t-east">E:8<.*t-west">W:0\.chain</);
});

test('the ticks of the schedule are round and far enough apart', () => {
  assert.deepEqual([0.2, 1, 1.5, 3, 7, 12, 99, 101].map(tick), [1, 1, 2, 5, 10, 20, 100, 200]);
});

test('text is joined to tokens in the order of the vocabulary', () => {
  const t = new Tokenizer(['a', 'b', 'c', ' ', '\xc3', '\xa9', 'bc', 'ab', ' a', 'abc', '\xc3\xa9', 'aa', "'", 's', "'s"]);
  const ids = text => t.split(text).map(p => p.ids);
  assert.deepEqual(ids('abcab'), [[9, 7]]); // b and c first, and only then a with them
  assert.deepEqual(ids('ab a'), [[7], [8]]);
  assert.deepEqual(ids('aaaaa'), [[11, 11, 0]]);
  assert.deepEqual(ids("ab's"), [[7], [14]]);
  assert.deepEqual(ids('\u00e9'), [[10]]);
  assert.deepEqual(ids(''), []);
  assert.equal(tidy(' \u201cHi\u201d,\n it\u2019s '), '"Hi", it\'s');
});

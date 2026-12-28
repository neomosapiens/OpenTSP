// The built site in a browser: it loads, runs programs, shows results, cycles and schedule, and says what is wrong and where.
// Programs arrive from links and files and leave as such. Needs Playwright and its browser: Chromium, or the one named by
// OPENTSP_BROWSER (firefox, webkit). OPENTSP_SHOTS=DIR also writes screenshots.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import test, { after, before } from 'node:test';
import { pathToFileURL } from 'node:url';
import { Module, execute, root, site } from './harness.mjs';

const engine = createRequire(import.meta.url)('playwright')[process.env.OPENTSP_BROWSER ?? 'chromium'];
const TYPES = { '.svg': 'image/svg+xml', '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const shots = process.env.OPENTSP_SHOTS;
const online = existsSync(join(site, 'examples/tinystories.layout.gz'));
const modelDir = process.env.OPENTSP_TINYSTORIES ?? join(root, 'target/checkpoint');
const modelURL = 'https://huggingface.co/calum/tinystories-gpt2-3M/resolve/e417318f6fe8533d87dc9ac1baae2df5e739931a/';
const modelFiles = ['model.safetensors', 'vocab.json'];

/** Nested loops of 65,535 reads: some seconds until the cycle budget ends them. */
const LONG = `.arch opentsp-tsa
.profile mini
.section text
bundle @cycle=0 {
  MEM[4]: read 0x0, E:0, 0x0
}
bundle @cycle=1 {
  MEM[4]: iterations 0xffff
}
bundle @cycle=2 {
  MEM[4]: iterations 0xffff
}
`;

let server;
let browser;
let base;

before(async () => {
  server = createServer((q, a) => {
    const path = join(site, normalize(new URL(q.url, 'http://x').pathname).replace(/\/$/, '/index.html'));
    if (!existsSync(path) || !statSync(path).isFile()) return a.writeHead(404).end();
    a.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream' });
    createReadStream(path).pipe(a);
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  base = `http://127.0.0.1:${server.address().port}/`;
  browser = await engine.launch();
});

after(async () => {
  await browser?.close();
  server?.close();
});

/** Open the panel `name` over the chip, and wait until it stands still. */
const panel = (page, name) =>
  page.evaluate(async name => {
    document.querySelector(`[data-panel=${name}][aria-expanded=false]`)?.click();
    await Promise.all(document.getElementById(`panel-${name}`).getAnimations().map(a => a.finished));
  }, name);
/** What a page or a locator does with a part of the page, and what it says about it. */
const USES = ['click', 'fill', 'focus', 'hover', 'press', 'selectOption', 'boundingBox', 'isVisible', 'isHidden', 'waitForSelector', 'scrollIntoViewIfNeeded'];
/** Let `target` open the panel that holds a part of the page before it uses the part, as a reader does. */
function reaching(page, target, find) {
  for (const use of USES.filter(u => typeof target[u] === 'function')) {
    const plain = target[use].bind(target);
    target[use] = async (...words) => {
      const [holder] = await find(words[0]).evaluateAll(all => all.slice(0, 1).map(e => e.closest('.sheet')?.id.slice('panel-'.length)));
      if (holder) await panel(page, holder);
      return plain(...words);
    };
  }
  return target;
}

/** A fresh page. Serve the two pinned downloads from disk in tests of the online build. */
async function open(t, options = {}, url = base, fragment = '') {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, ...options });
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  const errors = [];
  if (online) for (const name of modelFiles) {
    await page.route(modelURL + name, route => route.fulfill({ path: join(modelDir, name), headers: { 'Access-Control-Allow-Origin': '*' } }));
  }
  page.on('pageerror', e => errors.push(String(e)));
  page.on('console', m => m.type() === 'error' && errors.push(m.text()));
  page.on('request', r => {
    if (online && modelFiles.some(name => r.url() === modelURL + name) && r.method() === 'GET' && !r.headers().referer) return;
    if (!r.url().startsWith(url) && !/^(blob|data):/.test(r.url())) errors.push(`a request to ${r.url()}`);
  });
  t.after(async () => {
    await context.close();
    assert.deepEqual(errors, []);
  });
  const locator = page.locator.bind(page);
  page.locator = (...words) => reaching(page, locator(...words), () => locator(...words));
  reaching(page, page, sel => locator(sel));
  await page.goto(url + fragment);
  await page.waitForFunction(() => !document.getElementById('run').disabled);
  return page;
}

const says = (page, words) => page.waitForFunction(w => document.getElementById('status').textContent.includes(w), words);
/** The page shows the results of the text as it is, no longer those of an earlier one. */
const fresh = page => page.waitForFunction(() => !document.querySelector('.stale'));
const shot = async (page, name, options = {}) => shots && (await page.screenshot({ path: join(shots, `${name}.png`), ...options }));
const edit = async (page, from, to) => {
  const source = await page.inputValue('#source');
  assert(source.includes(from), `the program has no ${from}`);
  await page.fill('#source', source.replace(from, to));
};
/** The text of the line the caret of an editor is on. */
const caretLine = (page, id) =>
  page.$eval(id, a => {
    const start = a.value.lastIndexOf('\n', a.selectionStart - 1) + 1;
    return a.value.slice(start).split('\n')[0];
  });

test('the first example runs and shows its result', async t => {
  const page = await open(t);
  await shot(page, '1-ready');
  assert.equal(await page.isDisabled('#play'), true);
  assert.match(await page.textContent('#pane-results'), /^Run the program/);
  await page.click('#run');
  await says(page, 'Ran 17 cycles. Every result is as expected');
  assert.match(await page.textContent('#pane-results'), /44:0x9.*as expected.*100.*101.*115/s);
  assert.equal(await page.isVisible('#pane-problems'), false);
  await shot(page, '2-add');
});

test('the chip profile and the simulation speed are shown', async t => {
  const page = await open(t);
  const profile = () => page.textContent('#profile summary');
  // before a run too
  await page.waitForFunction(() => document.querySelector('#profile summary').textContent);
  assert.match(await profile(), /^Chip profile mini: 16 lanes/);
  // while it runs, too
  await page.setInputFiles('#files', { name: 'long.ots', mimeType: '', buffer: Buffer.from(LONG) });
  await page.waitForFunction(() => document.getElementById('source').value.includes('iterations'));
  await page.click('#run');
  await page.waitForFunction(() => /cycle [\d,]+ · simulation speed: [\d,]+ cycles\/s/.test(document.getElementById('status').textContent));
  await page.click('#run');
  await page.selectOption('#example', 'block');
  await page.waitForFunction(() => /Chip profile ref/.test(document.querySelector('#profile summary').textContent));
  assert.match(await profile(), /320 lanes.*220 MiB of SRAM.*4 matrix planes of 320 × 320.*16 vector ALUs/);
  await page.click('#profile summary');
  assert.match(await page.textContent('#profile table'), /20 superlanes of 16.*88 slices of 8,192 words, 320 bytes a word/s);
  await page.click('#run');
  await says(page, 'Ran 1,896 cycles');
  const [, ms, speed] = /simulated in (\d+) ms · simulation speed: ([\d,]+) cycles\/s/.exec(await page.textContent('#status'));
  // the two agree within their rounding
  assert(Math.abs((Number(speed.replaceAll(',', '')) * Number(ms)) / 1000 / 1_896 - 1) < 0.1, `${speed} in ${ms} ms`);
});

if (online) test('TinyStories rejects damaged downloads and can use local files without reloading the page', async t => {
  const page = await open(t);
  assert.equal(await page.evaluate(() => performance.getEntriesByType('resource').some(e => e.name.includes('huggingface.co'))), false);
  await page.route(modelURL + modelFiles[0], r => r.fulfill({ body: 'corrupt', headers: { 'Access-Control-Allow-Origin': '*' } }));
  await page.click('#try-story');
  await page.waitForFunction(() => document.getElementById('notice').textContent.includes('Unexpected SHA-256'));
  assert.equal(await page.inputValue('#example'), 'add');
  assert.equal(await page.isVisible('#open-story'), false);
  await page.setInputFiles('#notice input[type=file]', modelFiles.map(name => join(modelDir, name)));
  await page.waitForFunction(() => document.getElementById('tale').textContent.startsWith('Once upon a time there was a little'));
  assert.equal(await page.inputValue('#example'), 'tinystories');
  assert.equal(await page.isVisible('#notice'), false);
});

test('the model writes a story, word by word and by itself', { skip: !existsSync(join(site, 'examples/tinystories.ots')) && 'the site has no story: just web-story-test' }, async t => {
  const page = await open(t);
  page.setDefaultTimeout(20_000);
  const prompt = 'Once upon a time there was';
  const chosen = count => page.waitForFunction(c => document.querySelectorAll('#choices li').length === 5 && window.told >= c, count);
  await page.selectOption('#example', 'tinystories');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; A GPT-2'));
  assert((await page.textContent('#tale')).startsWith(prompt));
  await page.evaluate(() => {
    window.told = 0;
    let before = '';
    new MutationObserver(() => {
      const now = document.getElementById('tale').textContent;
      if (now !== before) window.told++;
      before = now;
    }).observe(document.getElementById('tale'), { childList: true });
  });
  // it writes without being asked to, and the chip shows each run
  await chosen(3);
  assert.equal(await page.textContent('#run'), 'Stop');
  assert.equal(await page.textContent('#tell'), 'Stop writing');
  assert.equal(await page.isDisabled('#word'), true);
  await shot(page, '8-writing');
  const ready = () => page.waitForFunction(() => !document.getElementById('word').disabled);
  const tale = () => page.textContent('#tale');
  await page.click('#tell');
  await ready();
  const some = await tale();
  assert(some.length > prompt.length && some.startsWith(prompt));
  // one word, then on by itself with Run, and Stop holds it at once
  await page.click('#word');
  await page.waitForFunction(s => document.getElementById('tale').textContent !== s, some);
  await ready();
  assert((await tale()).startsWith(some));
  const told = await page.evaluate(() => window.told);
  await page.click('#run');
  await chosen(told + 2);
  // a jump to a cycle holds it too, or the next word would take the run away
  await page.fill('#cycle', '900');
  await page.press('#cycle', 'Enter');
  await says(page, 'Stopped');
  const held = await tale();
  await page.waitForTimeout(1500);
  assert.equal(await tale(), held);
  assert.equal(await page.inputValue('#cycle'), '900');
  await page.click('#run');
  await page.waitForFunction(s => document.getElementById('tale').textContent.length > s.length, held);
  assert((await tale()).startsWith(held));
  await page.click('#tell');
  await ready();
  assert.match(await page.textContent('#attached'), /^tinystories\.safetensors, 9\.\d MB/);
  // no edits are lost by leaving, and the sheet the page wrote is no example any more
  await page.click('#share');
  await says(page, 'too large for a link');
  await shot(page, '8-story');
  await page.click('#tab-data');
  await page.fill('#sheet', '; other');
  assert.match(await page.textContent('#host'), /^The data sheet was edited/);
  assert.equal(await page.isDisabled('#tell'), true);
});

test('the reader begins the story', { skip: !existsSync(join(site, 'examples/tinystories.ots')) && 'the site has no story: just web-story-test' }, async t => {
  const page = await open(t, {}, base, '#example=tinystories');
  page.setDefaultTimeout(20_000);
  await page.waitForFunction(() => document.querySelectorAll('#choices li').length === 5);
  if (await page.isHidden('#opening')) return; // synthetic weights have no vocabulary to type in
  const note = () => page.textContent('#opening-note');
  assert.equal(await page.isDisabled('#opening-go'), true);
  await page.fill('#begin', 'A quantum chip');
  assert.match(await note(), /does not know: quantum\. Please/);
  assert.equal(await page.isDisabled('#opening-go'), true);
  await page.fill('#begin', 'very '.repeat(60));
  assert.match(await note(), /^That is 60 tokens, and an opening can have 48/);
  await page.fill('#begin', 'A little dragon wanted a friend. One day');
  assert.match(await note(), /^9 tokens of 64/);
  // while the other story is being written
  await page.press('#begin', 'Enter');
  await page.waitForFunction(() => /token [3-7] of 9/.test(document.getElementById('host').textContent));
  assert.equal(await page.textContent('#tale'), 'A little dragon wanted a friend. One day');
  await shot(page, '8-opening');
  await page.waitForFunction(() => document.getElementById('tale').textContent.length > 50);
  assert.match(await page.textContent('#tale'), /^A little dragon wanted a friend\. One day, the/);
  // Stop holds the only writer there is, although two were set going
  await page.fill('#begin', 'The cat');
  await page.click('#opening-go');
  await page.waitForFunction(() => /^The cat ?\S+/.test(document.getElementById('tale').textContent));
  await page.click('#tell');
  await page.waitForFunction(() => !document.getElementById('word').disabled);
  const held = await page.textContent('#tale');
  await page.waitForTimeout(1200);
  assert.equal(await page.textContent('#tale'), held);
  // an edited data sheet can be had back
  await page.click('#tab-data');
  await page.fill('#sheet', '; mine');
  await page.click('#opening-go');
  await page.waitForFunction(() => /^The cat ?\S+/.test(document.getElementById('tale').textContent) && document.getElementById('sheet').value !== '; mine');
  assert.match(await page.textContent('#notice'), /replaced/);
});

test('a large weight package stays a file beside the sheet', async t => {
  const page = await open(t);
  // words of sevens in the format of the packer: a header, then the words
  const names = Array.from({ length: 80 }, (_, k) => `x${k}`);
  const size = 256 * 16;
  const digest = createHash('sha256').update(Buffer.alloc(size, 7)).digest('hex');
  const header = Object.fromEntries(names.map((name, k) => [name, { dtype: 'U8', shape: [256, 16], data_offsets: [k * size, (k + 1) * size] }]));
  const text = Buffer.from(JSON.stringify({ __metadata__: { 'opentsp.profile': 'mini', ...Object.fromEntries(names.flatMap(name => [[`dtype.${name}`, '255'], [`sha256.${name}`, digest]])) }, ...header }));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(text.length));
  const body = Buffer.alloc(names.length * size, 7);
  const files = [
    { name: 'big.safetensors', mimeType: '', buffer: Buffer.concat([length, text, body]) },
    { name: 'big.ots', mimeType: '', buffer: Buffer.from(LONG.replace('.section', '.extern x4, slice=4, addr=0x0, size=0x100\n.section').replace(/bundle @cycle=1 [^]*/, '')) },
    { name: 'big.txt', mimeType: '', buffer: Buffer.from('expect 4:0x10 = i8 7\n') },
  ];
  await page.setInputFiles('#files', files);
  await page.waitForFunction(() => document.getElementById('source').value.includes('.extern x4'));
  await page.click('#run');
  await says(page, 'Every result is as expected');
  assert.equal(await page.inputValue('#sheet'), 'expect 4:0x10 = i8 7\n');
  await page.click('#tab-data');
  await page.click('#attached button');
  assert.equal(await page.isVisible('#attached'), false);
  await page.click('#run');
  await says(page, 'A result is not the expected one');
});

test('the stages a program names are a map of its run', async t => {
  const page = await open(t);
  await page.click('#run');
  await says(page, 'Every result is as expected');
  assert.equal(await page.isVisible('#map'), false);
  assert.equal(await page.isVisible('#tab-stages'), false);
  const plain = await page.inputValue('#source');
  // the example reads, adds and stores
  const bundles = [...plain.matchAll(/^bundle @cycle=(\d+)/gm)].map(m => Number(m[1]));
  const names = ['Work / Read', 'Work / Add', 'Store'];
  const starts = [bundles[0], bundles.at(-2), bundles.at(-1)];
  // the add is dispatched at 7 and executes at 9, when its operands arrive: that is where a jump goes
  assert.deepEqual(starts, [0, 7, 15]);
  const add = 9;
  const named = names.map((name, k) => `; stage @cycle=${starts[k]}: ${name}\n`).join('') + plain;
  await page.setInputFiles('#files', [
    { name: 'staged.ots', mimeType: '', buffer: Buffer.from(named) },
    { name: 'staged.txt', mimeType: '', buffer: Buffer.from(await page.inputValue('#sheet')) },
  ]);
  await page.waitForFunction(() => document.getElementById('source').value.includes('; stage @'));
  await page.click('#run');
  await says(page, 'Every result is as expected');
  await page.click('#play');
  const at = async () => [Number(await page.inputValue('#cycle')), await page.$eval('#stage', s => s.selectedOptions[0].textContent)];
  await page.selectOption('#stage', '1');
  assert.deepEqual(await at(), [add, 'Work / Add']);
  assert.equal(await page.textContent('#groups .now'), 'Work');
  await page.click('#stage-next');
  assert.deepEqual(await at(), [starts[2], 'Store']);
  assert.equal(await page.isDisabled('#stage-next'), true);
  assert.match(await page.textContent('#stage-about'), new RegExp(`^cycles ${starts[2]} to 16, `));
  // back to the start of the stage, then to the one before
  await page.click('#next');
  await page.click('#stage-back');
  assert.deepEqual(await at(), [starts[2], 'Store']);
  await page.click('#stage-back');
  await page.click('#stage-back');
  assert.deepEqual(await at(), [starts[0], 'Work / Read']);
  await page.click('#groups > div:not(.gap) >> nth=1');
  assert.deepEqual(await at(), [starts[2], 'Store']);
  // the table: the shares are those of the whole run
  await page.click('#tab-stages');
  const cells = await page.$$eval('#pane-stages tr', rows => rows.slice(1).map(r => [...r.cells].slice(0, 5).map(c => c.textContent)));
  assert.deepEqual(cells.map(c => [c[0], c[3]]), [['Read', String(starts[1] - starts[0])], ['Add', String(starts[2] - starts[1])], ['Store', String(17 - starts[2])]]);
  assert.equal(cells[2][4], `${((100 * (17 - starts[2])) / 17).toFixed(1)}%`);
  await page.click('#pane-stages .link >> nth=1');
  assert.deepEqual(await at(), [add, 'Work / Add']);
  // the band of the schedule zooms to a stage
  await page.click('#tab-schedule');
  const box = await page.locator('#schedule').boundingBox();
  await page.mouse.click(box.x + box.width - 14, box.y + 32);
  assert.deepEqual(await at(), [starts[2], 'Store']);
  // without the comments there is no map
  await page.fill('#source', plain);
  await page.click('#run');
  await page.waitForSelector('#map', { state: 'hidden' });
  assert.equal(await page.isVisible('#tab-stages'), false);
});

test('the utilization of the units, for the run and for a part of it', async t => {
  const page = await open(t);
  await page.click('#run');
  await says(page, 'Every result is as expected');
  await page.click('#tab-usage');
  assert.equal(await page.textContent('#usage-sum'), '17 cycles · 0.2 instructions per cycle on average · 4 of 144 queues used');
  const row = name => page.$eval(`#units tr:has([data-unit="${name}"])`, r => [...r.cells].slice(1).map(c => c.textContent));
  assert.deepEqual(await row('VXM'), ['5.9%', '', '0.4%', 'VXM[0] 5.9%', '1 of 16', '1']);
  assert.deepEqual(await row('SXM W'), ['0.0%', '', '0.0%', 'none', '0 of 14', '0']);
  // nothing to choose from without stages
  assert.equal(await page.isVisible('#part'), false);
  assert.equal(await page.isVisible('#heat'), false);
  await page.click('#units .link:text("VXM[0]")');
  assert.equal(await page.inputValue('#cycle'), '9');
  await page.click('[data-unit="MEM W"]');
  assert.equal(await page.locator('#units .queues li').count(), 44);
  assert.equal(await page.locator('#units .queues li:not(.idle)').count(), 2);
  assert.equal(await page.evaluate(() => document.activeElement.dataset.unit), 'MEM W');
  // with stages: the choice stays over the next run, and falls back when its stage is gone
  const plain = await page.inputValue('#source');
  await page.fill('#source', `; stage @cycle=0: Work / Read\n; stage @cycle=7: Work / Add\n; stage @cycle=15: Store\n${plain}`);
  await page.click('#run');
  await page.waitForSelector('#by-stage tr >> nth=3');
  assert.deepEqual(await page.$$eval('#part option', o => o.map(x => x.textContent)), ['Whole run', 'Read', 'Add', 'Store', 'Work']);
  assert.deepEqual(await page.$$eval('#by-stage tr:nth-child(3) td', c => c.map(x => x.textContent)), ['–', '–', '–', '12.5%', '–', '–', '–']);
  await page.click('#by-stage .link:text("Add")');
  assert.match(await page.textContent('#usage-sum'), /^8 cycles .* 1 of 144 queues used$/);
  assert.equal((await row('VXM'))[0], '12.5%');
  await shot(page, '9-utilization');
  await page.click('#run');
  await page.waitForFunction(() => !document.getElementById('pane-usage').classList.contains('stale'));
  assert.equal(await page.$eval('#part', s => s.selectedOptions[0].textContent), 'Add');
  await page.fill('#source', plain);
  assert.equal(await page.$eval('#pane-usage', p => p.classList.contains('stale')), true);
  await page.click('#run');
  await page.waitForFunction(() => /^17 cycles/.test(document.getElementById('usage-sum').textContent));
});

test('the memory after any cycle, and who wrote it', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.click('#run');
  await says(page, 'Every result is as expected');
  await page.click('#tab-memory');
  const sum = () => page.textContent('#memory-sum');
  const rows = () => page.$$eval('#words tr', r => r.map(x => [...x.cells].map(c => c.textContent)));
  assert.equal(await sum(), 'After cycle 0: 2 words in use, 0 of them written by the program');
  assert.equal(await page.$eval('#memory-slice', s => s.selectedOptions[0].textContent), 'MEM[4]');
  assert.deepEqual(await rows(), [['0x10', 'x', '0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15', 'before the run']]);
  assert.equal(await page.isDisabled('#memory-next'), true);
  // the slice of the sum is empty until the program writes it
  await page.selectOption('#memory-slice', '44');
  assert.equal(await page.textContent('#memory-range'), 'MEM[44] is empty');
  await page.click('#memory-next');
  const when = await page.inputValue('#cycle');
  assert.equal(await sum(), `After cycle ${when}: 3 words in use, 1 of them written by the program`);
  const line = (await page.inputValue('#source')).split('\n').findIndex(l => l.includes('write 0x9')) + 1;
  assert.deepEqual(await rows(), [['0x9', '', '100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115', `cycle ${when}, line ${line}`]]);
  assert.equal(await page.locator('#words tr.now').count(), 1);
  await page.click('#words .fold');
  assert.equal(await page.locator('#words .lanes span').count(), 16);
  assert.match(await page.textContent('#words .whole p'), new RegExp(`^The only write to MEM\\[44\\] 0x9: cycle ${when}, line ${line}\\.$`));
  // as 16 bits the word above it is the one of an empty slice, which is zero
  await page.selectOption('#memory-type', 'u16');
  assert.match((await rows())[0][2], /^100 101 102 /);
  assert.equal(await page.textContent('#memory-range'), 'MEM[44] to MEM[45]: words 1 to 1 of 1 in use');
  await shot(page, '9-memory');
  // one cycle earlier it is not there yet
  await page.click('#back');
  assert.equal(await page.textContent('#memory-range'), 'MEM[44] to MEM[45] is empty');
  // a place in the map leads to its slice
  await page.locator('#memory-map').scrollIntoViewIfNeeded();
  const box = await page.locator('#memory-map').boundingBox();
  const step = (box.width - 14) / 88;
  // the small chip has 256 words in a slice, four to a row of the map
  const y = box.y + (8.5 * (box.height - 18)) / 64;
  await page.mouse.move(box.x + 5.5 * step, y);
  assert.equal(await page.textContent('#tip'), 'MEM[5], 0x20 to 0x23\n1 word in use');
  await page.mouse.click(box.x + 5.5 * step, y);
  await page.selectOption('#memory-type', 'i8');
  assert.deepEqual((await rows()).map(r => r.slice(0, 2)), [['0x20', 'y']]);
});

test('two runs side by side: the last of another program, or one that was kept', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  const go = async source => {
    if (source) await page.fill('#source', source);
    await page.click('#run');
    await page.waitForFunction(() => /^Ran/.test(document.getElementById('status').textContent) && !document.getElementById('pane-compare').classList.contains('stale'));
  };
  const said = id => page.textContent(id);
  const cycles = () => page.$$eval('#figures tr:first-child td', c => c.map(x => x.textContent));
  const plain = await page.inputValue('#source');
  const later = late => plain.replace(/@cycle=(\d+) \{/g, (_, c) => `@cycle=${Number(c) + late} {`);
  await page.click('#run');
  await says(page, 'Every result is as expected');
  await page.click('#tab-compare');
  assert.match(await said('#compared'), /^Change the program or open another version/);
  assert.equal(await page.isVisible('#has-compare'), false);
  // the same program again is nothing to compare with, and an edited one is
  await go();
  assert.equal(await page.isVisible('#has-compare'), false);
  await go(later(5));
  assert.match(await said('#compared'), /last run of another program: Add two vectors\. Now is the run in view: Add two vectors, edited\.$/);
  assert.equal(await said('#verdict'), '5 cycles more than before (29.4%, 1.29 times as slow).');
  assert.deepEqual(await cycles(), ['17', '22', '+5']);
  const bars = await page.$$eval('#lengths .strip', s => s.map(x => x.getBoundingClientRect().width));
  assert(Math.abs(bars[0] / bars[1] - 17 / 22) < 0.01, bars.join());
  await shot(page, '9-compare');
  // the one before moves on with every program, the kept one does not
  await go(later(9));
  assert.deepEqual(await cycles(), ['22', '26', '+4']);
  await page.click('#keep');
  assert.match(await said('#compared'), /^The run in view is kept/);
  await go(later(3));
  await go(later(1));
  assert.deepEqual(await cycles(), ['26', '18', '−8']);
  assert.match(await said('#compared'), /^Before is the run you kept/);
  // an example from the menu is a program like any other, and its run is still compared with the kept one
  await page.selectOption('#example', 'matmul');
  await says(page, 'Ready');
  assert.match(await said('#compared'), /^Run the program to compare it with Add two vectors, edited, 26 cycles\.$/);
  // the program of the kept run comes back whole, and gives the same run
  await page.click('#reopen');
  assert.equal(await page.inputValue('#source'), later(9));
  await go();
  assert.equal(await said('#verdict'), 'Both runs take the same number of cycles.');
  await page.click('#unkeep');
  assert.deepEqual(await cycles(), ['18', '26', '+8']);
  assert.equal(await page.isVisible('#unkeep'), false);
  // stages in both
  const named = (late, names) => names.map(([c, s]) => `; stage @cycle=${c}: ${s}\n`).join('') + later(late);
  await go(named(5, [[5, 'Read'], [12, 'Add']]));
  assert.equal(await page.isVisible('#no-stage-changes'), true);
  await go(named(0, [[0, 'Read'], [7, 'Add']]));
  assert.deepEqual(await page.$$eval('#stage-changes tr', r => r.map(x => [...x.cells].slice(0, 4).map(c => c.textContent))), [['Before the first stage', '5', '–', '−5'], ['Read', '7', '7', '0'], ['Add', '10', '10', '0']]);
});

test('an edited program gives another result, and the keyboard runs it', async t => {
  const page = await open(t);
  await page.click('#run');
  await says(page, 'as expected');
  await edit(page, 'add.i8', 'sub.i8');
  await says(page, 'Edited since the last run');
  assert.match(await page.getAttribute('#pane-results', 'class'), /stale/);
  await page.press('#source', 'Control+Enter');
  await says(page, 'A result is not the expected one');
  assert.match(await page.textContent('#pane-results'), /differs, first in lane 0.*got.*-100.*expected.*100/s);
  assert.equal(await page.locator('#pane-results .wrong').count(), 16);
  await shot(page, '3-wrong');
  await page.click('#tab-data');
  await page.fill('#sheet', 'x = i8 5\ny = i8 3\nshow 44:0x9 as i8\n');
  await page.click('#run');
  await fresh(page);
  assert.match(await page.textContent('#pane-results'), /^44:0x9i8(2){16}$/);
});

test('a run-time problem is explained at its line, and the repair makes it right', async t => {
  const page = await open(t);
  await page.selectOption('#example', 'late');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; late'));
  await page.click('#run');
  await says(page, '2 problems; a result is not the expected one');
  assert.match(
    await page.textContent('#problem-list li'),
    /line 21.*cycle 10.*VXM\[0\].*OTS-E-TIM-001.*the value had passed 1 cycle earlier, in cycle 9\..*To repair it: Start it 1 cycle earlier: in cycle 7, not 8\..*In the specification: /s,
  );
  // the second one follows from the first, and leads to its line
  await page.click('#problem-list li:nth-child(2) .fix .link:text("line 21")');
  assert.match(await caretLine(page, '#source'), /add\.i8/);
  // the page stands at the first problem
  assert.equal(await page.inputValue('#cycle'), '10');
  assert.equal(await page.textContent('#play'), 'Play');
  await shot(page, '4-late');
  await page.click('#problem-list li:nth-child(2) .link:text("cycle 15")');
  assert.equal(await page.inputValue('#cycle'), '15');
  await page.click('#problem-list .link');
  assert.match(await caretLine(page, '#source'), /add\.i8/);
  await edit(page, 'bundle @cycle=8', 'bundle @cycle=7');
  await says(page, 'Edited since the last run');
  assert.equal(await page.isVisible('#pane-problems'), false);
  await page.click('#run');
  await says(page, 'Every result is as expected');
});

test('a collision names both lines, and a lesson keeps the repair until it is asked for', async t => {
  const page = await open(t);
  await edit(page, 'MEM[5]: read y, E:4', 'MEM[5]: read y, E:0');
  await page.click('#run');
  await page.waitForFunction(() => /same place of E:0/.test(document.getElementById('problem-list').textContent));
  const lines = await page.locator('#problem-list li').filter({ hasText: 'OTS-E-SRF-002' }).locator('.where .link:text("line")').allTextContents();
  assert.equal(lines.length, 2);
  assert.notEqual(lines[0], lines[1]);
  await page.selectOption('#example', 'lesson-meet');
  await page.waitForFunction(() => /MEM\[8\]/.test(document.getElementById('source').value));
  await page.click('#run');
  await page.waitForSelector('#problem-list .what');
  assert.equal(await page.locator('#problem-list .fix p').first().isVisible(), false);
  await page.click('#problem-list .fix summary');
  assert.match(await page.locator('#problem-list .fix p').first().textContent(), /^MEM\[8\] in line \d+ cannot start 1 cycle earlier\. So start MEM\[4\] in line \d+ and VXM\[0\] in line \d+ 1 cycle later\.$/);
});

test('a mistake is marked while typing, in the program and in the data', async t => {
  const page = await open(t);
  await edit(page, 'add.i8', 'add.i9');
  await says(page, 'The program has a mistake in line 20');
  assert.match(await page.textContent('#problem-list'), /OTS-E-DEC-003.*add is an instruction, but not with this type.*It is written as add\.type dst, lhs, rhs\..*The assembler says: .*add\.i9/s);
  assert.equal(await page.locator('#pane-ots .gutter .error').textContent(), '20');
  await shot(page, '5-mistake');
  await page.click('#run');
  await says(page, 'The program has a mistake in line 20');
  await edit(page, 'add.i9', 'add.i8');
  await says(page, 'Ready to run');
  await page.click('#tab-data');
  await page.fill('#sheet', 'x = i8 1\ny = i8 300\n');
  await says(page, 'The data sheet has a mistake in line 2');
  await page.click('#tab-ots');
  await page.click('#problem-list .link');
  assert.equal(await caretLine(page, '#sheet'), 'y = i8 300');
  await shot(page, '6-data');
  // text that looks like markup stays text
  await page.fill('#sheet', '<img src=x onerror=alert(1)> = i8 1');
  await says(page, 'The data sheet has a mistake in line 1');
  assert.equal(await page.locator('img:not(.logo), [onerror]').count(), 0);
  assert.equal(await page.locator('img').count(), 1);
});

test('an example does not lose the edits it replaces', async t => {
  const page = await open(t);
  await edit(page, '; add:', '; mine:');
  await page.selectOption('#example', 'chain');
  await page.click('#notice button');
  assert.match(await page.inputValue('#source'), /^; mine:/);
  assert.equal(await page.inputValue('#example'), '');
  await page.click('#run');
  await says(page, 'Every result is as expected');
  await page.selectOption('#example', 'chain');
  await page.waitForSelector('#notice button');
  await page.selectOption('#example', 'add');
  await page.waitForSelector('#notice', { state: 'hidden' });
});

test('Run waits for the example that was chosen just before', async t => {
  const page = await open(t);
  await page.route('**/examples/late.*', async r => {
    await new Promise(done => setTimeout(done, 400));
    await r.continue();
  });
  await page.selectOption('#example', 'late');
  await page.click('#run');
  await says(page, 'Ran 17 cycles with 2 problems');
  assert.match(await page.inputValue('#source'), /^; late/);
});

test('every example runs, and the simulator is not surprised by any', async t => {
  const page = await open(t);
  const listed = JSON.parse(readFileSync(join(site, 'examples/index.json')));
  assert(listed.length > 15);
  // what the examples about mistakes show
  const special = { late: /2 problems; a result is not/, timing: /4 problems/, banks: /2 problems/, rotate: /1 problem;/, host: /^Ran 312 cycles\w/, refused: /mistake in line 7/ };
  // the lessons begin with a program that does not do its task
  const unsolved = /A result is not the expected one|a result is not the expected one/;
  for (const { id, lesson } of listed) {
    const before = await page.inputValue('#source');
    await page.selectOption('#example', id);
    // the page is ready again once the example is loaded, or names its mistake (the one before may have named its own)
    // the story begins by itself, so it is there when it ran
    if (id !== listed[0].id) await page.waitForFunction(s => document.getElementById('source').value !== s && /^(Ready|The|Ran 16,)/.test(document.getElementById('status').textContent), before);
    if (id !== 'tinystories') await page.click('#run');
    await page.waitForFunction(() => /^(Ran|The)/.test(document.getElementById('status').textContent));
    assert.match(await page.textContent('#status'), special[id] ?? (lesson ? unsolved : /^Ran [\d,]+ cycles\. Every result is as expected/), id);
  }
});

test('Stop ends a long run, an edit does too, and the next run works', async t => {
  const page = await open(t);
  const quick = await page.inputValue('#source');
  await page.click('#tab-data');
  await page.fill('#sheet', '');
  await page.click('#tab-ots');
  const running = () => page.waitForFunction(() => document.getElementById('status').textContent.includes('cycle '));
  await page.fill('#source', LONG);
  await page.click('#run');
  await running();
  assert.equal(await page.textContent('#run'), 'Stop');
  await page.click('#run');
  await says(page, 'Stopped');
  assert.equal(await page.textContent('#run'), 'Run');
  await page.click('#run');
  await running();
  await page.fill('#source', quick);
  await says(page, 'Ready to run');
  await page.click('#run');
  await says(page, 'Ran 17 cycles');
});

/** Stop at cycle `t`, as the slider does. */
const scrub = (page, t) =>
  page.$eval('#scrub', (e, v) => {
    e.value = v;
    e.dispatchEvent(new Event('input'));
  }, t);
/** Where register `r` of a stream is on the floorplan. */
const spot = async (page, row, stream, r) => {
  await page.locator('#chip').scrollIntoViewIfNeeded();
  const b = await page.locator('#chip').boundingBox();
  const lane = (b.height - 112) / 64;
  return [b.x + (r + 0.5) * (b.width / 45), b.y + 90 + row * (32 * lane + 16) + (stream + 0.5) * lane];
};

test('the cycles of a run: buttons, slider, number and play', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.click('#run');
  await says(page, 'Ran 17 cycles');
  // without animation the run stands at its first cycle
  assert.equal(await page.inputValue('#cycle'), '0');
  assert.match(await page.textContent('#now'), /MEM\[4\]read 0x10, E:0, 0x0.*MEM\[5\]/);
  assert.deepEqual(await page.locator('#pane-ots .code .line.now').allTextContents(), ['  MEM[4]: read x, E:0, 0x0', '  MEM[5]: read y, E:4, 0x0']);
  await page.click('#next');
  assert.equal(await page.inputValue('#scrub'), '1');
  await page.click('#back');
  await page.click('#back');
  assert.equal(await page.inputValue('#cycle'), '0');
  await scrub(page, 9);
  assert.match(await page.textContent('#now'), /^VXM\[0\]add\.i8 E:8, E:0, E:4$/);
  await page.fill('#cycle', '99');
  await page.press('#cycle', 'Enter');
  await page.click('#tab-data');
  assert.equal(await page.inputValue('#cycle'), '16');
  assert.equal(await page.inputValue('#scrub'), '16');
  await page.click('#tab-ots');
  await page.selectOption('#speed', '20');
  await page.click('#play');
  await page.waitForFunction(() => Number(document.getElementById('scrub').value) > 3);
  await page.waitForFunction(() => document.getElementById('scrub').value === '16' && document.getElementById('play').textContent === 'Play');
  // a line number leads to the cycle of its instruction
  await page.click('#pane-ots .gutter >> text="25"');
  assert.equal(await page.inputValue('#cycle'), '15');
});

test('a run plays by itself, and an edit stops and dims it', async t => {
  const page = await open(t);
  await page.click('#run');
  await page.waitForFunction(() => Number(document.getElementById('scrub').value) > 1);
  assert.equal(await page.textContent('#play'), 'Pause');
  assert.equal(await page.textContent('#values'), 'pause to choose');
  await edit(page, 'add.i8', 'sub.i8');
  assert.equal(await page.textContent('#play'), 'Play');
  assert.notEqual(await page.textContent('#values'), 'pause to choose');
  assert.match(await page.getAttribute('#theater', 'class'), /stale/);
  assert.equal(await page.locator('#pane-ots .line.now').count(), 0);
  await page.selectOption('#example', 'chain');
  await says(page, 'Ready');
  assert.equal(await page.isDisabled('#play'), true);
  assert.equal((await page.getAttribute('#theater', 'class')) ?? '', '');
});

test('a value is where the program says it is, and shows its lanes', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.click('#run');
  await says(page, 'Ran 17 cycles');
  await scrub(page, 9);
  // both operands are in the register the VXM reads, 21 from the west edge
  for (const [stream, words] of [[0, '0 1 2 3 4 5 6 7 …\nE:0'], [4, '100 100 100 100 100 100 100 100 …\nE:4']]) {
    await page.mouse.move(...(await spot(page, 0, stream, 21)));
    assert((await page.textContent('#tip')).startsWith(words), await page.textContent('#tip'));
  }
  await page.mouse.move(...(await spot(page, 0, 0, 24)));
  // no value there: the tip is about the unit
  assert.match(await page.textContent('#tip'), /^MEM E\nMemory/);
  await page.mouse.click(...(await spot(page, 0, 0, 21)));
  assert.match(await page.textContent('#vector'), /^E:0 as .*written in cycle 5, now 4 registers on/);
  await shot(page, '8-value');
  await scrub(page, 2);
  assert.match(await page.textContent('#vector'), /later than this one/);
  await scrub(page, 13);
  // the same from the list, with the keyboard
  await page.selectOption('#values', { label: 'E:8, written in cycle 12' });
  assert.match(await page.textContent('#vector'), /^E:8 as .*now 1 register on.*100.*101.*115$/);
});

test('the schedule shows every queue and leads to its cycles', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.selectOption('#example', 'matmul');
  await says(page, 'Ready');
  await page.click('#run');
  await says(page, 'Ran 109 cycles');
  // it is drawn to its full width at once, not in the frame after
  await panel(page, 'results');
  const inFirstFrame = await page.evaluate(() => {
    document.getElementById('tab-schedule').click();
    const canvas = document.getElementById('schedule');
    const r = canvas.getBoundingClientRect();
    canvas.dispatchEvent(new PointerEvent('pointermove', { clientX: r.x + 92 + (6.5 * (r.width - 100)) / 109, clientY: r.y + 33 }));
    return document.getElementById('tip').textContent;
  });
  assert.match(inFirstFrame, /^read 0x10.*cycle 6$/s);
  const box = async () => page.locator('#schedule').boundingBox();
  let b = await box();
  // the first row is MEM[0], which reads in cycle 6
  const x = t => b.x + 92 + (t + 0.5) * ((b.width - 100) / 109);
  await page.mouse.move(x(6), b.y + 33);
  assert.equal(await page.textContent('#tip'), 'read 0x10, W:0, 0x0\nMEM[0], cycle 6');
  await page.mouse.click(x(30), b.y + 33);
  assert.equal(await page.inputValue('#cycle'), '30');
  assert.match(await page.textContent('#now'), /MXM\[0\]\.LWlw\.i8 W:0/);
  await shot(page, '9-schedule');
  await page.press('#timeline', 'ArrowRight');
  assert.equal(await page.inputValue('#cycle'), '31');
  await page.click('#zoom-in');
  await page.click('#zoom-fit');
  b = await box();
  await page.mouse.click(x(100), b.y + 33);
  assert.equal(await page.inputValue('#cycle'), '100');
});

test('a run too long to record says where the picture ends', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.click('#tab-data');
  await page.fill('#sheet', '');
  await page.click('#tab-ots');
  // 65,535 rounds of 16 reads: more than the recording holds
  await page.fill('#source', LONG.replace(/0xffff/, '0x10'));
  await page.click('#run');
  await page.waitForFunction(() => /^Ran/.test(document.getElementById('status').textContent), null, { timeout: 60_000 });
  assert.match(await page.textContent('#status'), /too long to show in full: the chip and the schedule end at cycle [\d,]+/);
  const last = Number(await page.getAttribute('#scrub', 'max'));
  assert(last > 100_000, `ends at ${last}`);
  // the last cycle shown is a whole one
  await scrub(page, last);
  assert.match(await page.textContent('#now'), /MEM\[4\]read/);
});

const notice = page => page.textContent('#notice');
/** The link the button makes, which is also in the address. */
const link = async page => {
  await page.click('#share');
  await page.waitForFunction(() => location.hash);
  await page.waitForSelector('#notice:not([hidden])');
  return page.url();
};
/** The bytes of the file an entry of the Save menu gives, and its name. */
async function saved(page, kind) {
  await page.click('#save summary');
  const [d] = await Promise.all([page.waitForEvent('download'), page.click(`[data-save="${kind}"]`)]);
  return { name: d.suggestedFilename(), bytes: readFileSync(await d.path()) };
}

test('a link carries an edited program and its data, and an example by its name', async t => {
  const page = await open(t);
  assert.match(await link(page), /#example=add$/);
  await page.selectOption('#example', 'late');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; late') && !location.hash);
  assert.match(await link(page), /#example=late$/);
  await page.fill('#source', (await page.inputValue('#source')).replace('; late:', '; mine & <b>:'));
  assert(!page.url().includes('#'), 'the address still names the example');
  await page.click('#tab-data');
  await page.fill('#sheet', 'x = i8 5\ny = i8 3\n');
  const url = await link(page);
  assert.match(url, /#p=[\w-]+$/);
  const [source, data] = [await page.inputValue('#source'), await page.inputValue('#sheet')];
  // the program does not reach the server: the test fails on a request to another place, and the server saw no fragment
  const other = await open(t, {}, base, url.slice(base.length));
  assert.equal(await other.inputValue('#source'), source);
  assert.equal(await other.inputValue('#sheet'), data);
  assert.equal(await other.inputValue('#example'), '');
  // it waits for its reader to run it
  await says(other, 'Ready to run');
  await other.click('#run');
  await says(other, 'Ran 17 cycles with 2 problems');
  // another link in the same tab
  await other.evaluate(() => (location.hash = '#example=chain'));
  await other.waitForFunction(() => document.getElementById('example').value === 'chain');
  await shot(page, '10-link');
});

test('a damaged link says so and leaves a page that works', async t => {
  const page = await open(t, {}, base, '#p=AAAA');
  assert.match(await notice(page), /damaged or was cut short.*first example/);
  await page.click('#run');
  await says(page, 'Every result is as expected');
  const { source, data } = { source: await page.inputValue('#source'), data: await page.inputValue('#sheet') };
  await page.evaluate(() => (location.hash = '#example=nothing'));
  await says(page, 'There is no such example');
  assert.deepEqual([await page.inputValue('#source'), await page.inputValue('#sheet')], [source, data]);
  await page.click('#run');
  await says(page, 'Every result is as expected');
});

test('what is saved is what the simulator gives, and opens again', async t => {
  const page = await open(t);
  await edit(page, 'add.i8', 'sub.i8');
  const source = await page.inputValue('#source');
  const sheet = await page.inputValue('#sheet');
  await page.click('#run');
  await says(page, 'A result is not the expected one');
  const files = {};
  for (const kind of ['ots', 'txt', 'elf', 'input.txt', 'trace.txt']) {
    const f = await saved(page, kind);
    assert.equal(f.name, `add.${kind}`);
    files[kind] = f.bytes;
  }
  await says(page, 'A result is not the expected one'); // the run stays in view
  assert.equal(await page.locator('.stale').count(), 0);
  assert.equal(String(files.ots), source);
  assert.equal(String(files.txt), sheet);
  const m = new Module();
  const r = m.call('run', { source, data: sheet, trace: true });
  assert(files['input.txt'].equals(r.input) && files['trace.txt'].equals(r.output));
  assert.match(String(files['trace.txt']), /^T /m);
  assert(files.elf.equals(m.call('object', { source, data: sheet }).output));

  // both texts together, then the object alone
  await page.selectOption('#example', 'chain');
  await page.waitForFunction(() => !document.getElementById('source').value.includes('sub.i8'));
  const text = (name, buffer) => ({ name, mimeType: 'application/octet-stream', buffer });
  await page.setInputFiles('#files', [text('mine.txt', files.txt), text('mine.ots', files.ots)]);
  await page.waitForFunction(() => document.getElementById('source').value.includes('sub.i8'));
  assert.equal(await page.inputValue('#sheet'), sheet);
  assert.equal(await page.inputValue('#example'), '');
  assert.equal((await saved(page, 'ots')).name, 'mine.ots');
  await page.setInputFiles('#files', [text('mine.elf', files.elf)]);
  await page.waitForFunction(() => !document.getElementById('source').value.includes('; Slices'));
  assert.match(await page.inputValue('#source'), /VXM\[0\]: sub\.i8/);
  // a sheet alone belongs to the program that is here
  await page.setInputFiles('#files', [text('more.txt', files.txt)]);
  await page.waitForFunction(() => document.getElementById('sheet').value.includes('expect'));
  await page.click('#run');
  await says(page, 'Ran 17 cycles. A result is not the expected one');
  await page.setInputFiles('#files', [text('photo.png', Buffer.from('no'))]);
  await says(page, 'The page opens programs (.ots)');
});

test('weights fill the names of the program, and files can be dropped', async t => {
  const page = await open(t);
  const lines = await page.inputValue('#sheet');
  const weights = readFileSync(join(root, 'opentsp-sw-toolchain/crates/ots-asm/tests/data/example_mini.safetensors'));
  const names = new Module().call('open', { kind: 'weights' }, [weights]).summary.data.trim().split('\n').map(l => l.split(' ')[0]);
  await page.click('#tab-data');
  await page.fill('#sheet', `${names[0]} = i8 1\n${lines}`);
  const drop = async (type, bytes) => {
    const data = await page.evaluateHandle(b => {
      const d = new DataTransfer();
      d.items.add(new File([new Uint8Array(b)], 'w.safetensors'));
      return d;
    }, [...bytes]);
    await page.dispatchEvent('main', type, { dataTransfer: data });
  };
  await drop('dragover', weights);
  assert.equal(await page.isVisible('#drop'), true);
  await drop('drop', weights);
  await page.waitForFunction(name => document.getElementById('sheet').value.startsWith(`${name} = hex`), names[0]);
  assert.equal(await page.isVisible('#drop'), false);
  const sheet = (await page.inputValue('#sheet')).split('\n');
  for (const name of names) assert.equal(sheet.filter(l => l.startsWith(`${name} =`)).length, 1, name);
});

test('the page says that the simulator runs in it, and counts what it did', async t => {
  const page = await open(t);
  assert.match(await page.textContent('#engine summary'), /Running in this tab: the Rust instruction-set simulator, compiled to WebAssembly/);
  await page.click('#run');
  await says(page, 'Ran 17 cycles');
  assert.match(await page.textContent('#odometer'), /^17 cycles so far$/);
  await page.click('#run');
  await page.waitForFunction(() => document.getElementById('odometer').textContent === '34 cycles so far');
  await page.click('#engine summary');
  const size = statSync(join(site, 'tsp_iss_web.wasm')).size / 1e6;
  assert.equal(await page.textContent('#module'), `a ${size.toFixed(1)} MB simulator`);
  assert.equal(await page.textContent('#runs'), '2');
});

test('the die is drawn, and a unit lights up where it works', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.waitForFunction(() => !document.getElementById('view').hidden);
  await panel(page, 'chip');
  // With reduced motion the panel opens before ResizeObserver sizes and paints the canvas.
  await page.waitForFunction(() => {
    const c = document.getElementById('chip');
    return c.clientWidth && c.width === Math.round(c.clientWidth * devicePixelRatio) && c.height === Math.round(c.clientHeight * devicePixelRatio);
  });
  /** The mean light of a part of the canvas, given in parts of its width and height. */
  const light = (x, y, w, h) =>
    page.$eval(
      '#chip',
      (c, [x, y, w, h]) => {
        const d = c.getContext('2d').getImageData(x * c.width, y * c.height, w * c.width, h * c.height).data;
        return d.reduce((sum, v, k) => sum + (k % 4 < 3 ? v : 0), 0) / (d.length * 0.75);
      },
      [x, y, w, h],
    );
  const vector = () => light(0.455, 0.62, 0.05, 0.06);
  assert((await light(0.25, 0.4, 0.1, 0.1)) > 25, 'the memory is not drawn');
  await page.click('#run');
  await says(page, 'Ran 17 cycles');
  const [still, first] = [await vector(), await page.inputValue('#cycle')];
  assert.equal(first, '0');
  await scrub(page, 9);
  assert((await vector()) > 1.3 * still, 'the vector unit does not light up when it adds');
  // pointing at a unit says what it is
  const box = await page.locator('#chip').boundingBox();
  await page.mouse.move(box.x + 0.25 * box.width, box.y + 0.9 * box.height);
  await page.waitForFunction(() => /^MEM W\nMemory/.test(document.getElementById('tip').textContent));
});

test('a lesson checks the program, helps, and keeps what was made of it', async t => {
  const page = await open(t);
  const part = (name, end) => readFileSync(join(site, `examples/lesson-${name}${end}`), 'utf8');
  const end = words => page.waitForFunction(w => document.getElementById('lesson-end').textContent.startsWith(w), words);
  const marks = () => page.locator('#goals [role=img]').evaluateAll(all => all.map(e => e.getAttribute('aria-label')));
  assert.equal(await page.isHidden('#lesson'), true);
  await page.click('#learn');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; Lesson 1:'));
  assert.equal(await page.inputValue('#example'), 'lesson-cross');
  assert.deepEqual(await marks(), ['open', 'open']);
  await page.click('#run');
  await end('Not there yet');
  assert.deepEqual(await marks(), ['met', 'not met']);
  assert.equal(await page.isHidden('#lesson-next'), true);
  await shot(page, 'lesson');
  // one hint after the other
  for (const k of [1, 2, 3]) {
    await page.click('#hint');
    assert.equal(await page.locator('#hints li').count(), k);
  }
  assert.equal(await page.isDisabled('#hint'), true);
  // another expectation in the data sheet does not solve it
  await page.click('#tab-data');
  await page.fill('#sheet', part('cross', '.txt').replace('ramp 0 1\n', 'ramp 0 1\n').replace(/expect.*/, 'expect 56:0x9 = i8 0'));
  await page.click('#run');
  await end('It works for the numbers on the data sheet, but not for others');
  await page.fill('#sheet', part('cross', '.txt'));
  // a program the other numbers do not fit is not called wrong for no reason
  await page.click('#tab-ots');
  await page.fill('#source', part('cross', '.ots').replaceAll(/\bx, /g, 'z, '));
  await page.click('#tab-data');
  await page.fill('#sheet', part('cross', '.txt').replace('x = ', 'z = '));
  await page.click('#run');
  await end('The check could not run your program: ');
  await page.fill('#sheet', part('cross', '.txt'));
  // the solution can be seen and does not count, and the own program comes back
  await page.click('#tab-ots');
  await page.fill('#source', '; mine\n' + part('cross', '.ots'));
  await page.click('#solution');
  assert.equal(await page.inputValue('#source'), part('cross', '.solution.ots'));
  await page.click('#run');
  await end('This is the solution.');
  assert.equal(await page.textContent('#lessons :first-child'), '1');
  await page.click('#solution');
  assert.match(await page.inputValue('#source'), /^; mine\n; Lesson 1:/);
  assert.deepEqual(await marks(), ['open', 'open']);
  // solved by an edit
  await edit(page, 'MEM[44]', 'MEM[56]');
  await edit(page, '@cycle=12', '@cycle=15');
  await page.click('#run');
  await end('Solved.');
  assert.deepEqual(await marks(), ['met', 'met']);
  await shot(page, 'lesson-solved');
  assert.equal(await page.locator('#lesson-next').evaluate(b => b.getBoundingClientRect().bottom <= b.closest('#lesson').getBoundingClientRect().bottom), true);
  await page.click('#lesson-next');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; Lesson 2:'));
  assert.equal(await page.isHidden('#notice'), true);
  assert.equal(await page.getAttribute('#lessons :first-child', 'aria-label'), 'Lesson 1: A word crosses the chip, solved');
  // back to the first one, as it was left, and from its start
  await page.click('#lessons :first-child');
  await page.waitForFunction(() => document.getElementById('source').value.includes('MEM[56]'));
  assert.match(await page.inputValue('#source'), /^; mine/);
  await page.click('#again');
  assert.equal(await page.inputValue('#source'), part('cross', '.ots'));
  // another example closes the lesson, and the button leads to the first one that is not solved
  await page.selectOption('#example', 'block');
  await page.waitForFunction(() => document.getElementById('lesson').hidden);
  await page.click('#run');
  await page.waitForFunction(() => /^Ran/.test(document.getElementById('status').textContent));
  assert.equal(await page.isVisible('#tab-stages'), true); // the block names its stages
  await page.click('#learn');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; Lesson 2:'));
});

test('a lesson with a limit wants the cycles too', async t => {
  const page = await open(t, {}, base, '#example=lesson-loop');
  // the four pairs one after the other: right, but slow
  const pair = k => `bundle @cycle=${20 * k} {\n  MEM[8]: read y+0x${k}, E:4, 0x0\n}\nbundle @cycle=${20 * k + 1} {\n  MEM[4]: read x+0x${k}, E:0, 0x0\n}\nbundle @cycle=${20 * k + 8} {\n  VXM[0]: add.i8 E:8, E:0, E:4\n}\nbundle @cycle=${20 * k + 16} {\n  MEM[44]: write 0x${(9 + k).toString(16)}, E:8, 0x0\n}\n`;
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; Lesson 4:'));
  const head = (await page.inputValue('#source')).split('bundle')[0];
  await page.fill('#source', head + [0, 1, 2, 3].map(pair).join(''));
  await page.click('#run');
  await page.waitForFunction(() => document.getElementById('lesson-end').textContent.startsWith('Not there yet'));
  assert.deepEqual(await page.locator('#goals [role=img]').evaluateAll(all => all.map(e => e.getAttribute('aria-label'))), ['met', 'met', 'not met']);
});

test('the browser asks before edits are lost, and not after they are saved', async t => {
  const page = await open(t);
  let asked = 0;
  page.on('dialog', async d => {
    asked++;
    await d.accept();
  });
  const again = async () => {
    await page.reload();
    await page.waitForFunction(() => !document.getElementById('run').disabled);
  };
  await page.click('#run');
  await again();
  assert.equal(asked, 0);
  await edit(page, 'add.i8', 'sub.i8');
  await again();
  assert.equal(asked, 1);
  await edit(page, 'add.i8', 'sub.i8');
  await link(page);
  await again();
  assert.equal(asked, 1);
  assert.match(await page.inputValue('#source'), /sub\.i8/);
  // the program of a lesson that is not in view counts too
  await page.selectOption('#example', 'lesson-cross');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; Lesson 1:'));
  await edit(page, 'MEM[44]', 'MEM[48]');
  await page.click('#lessons :nth-child(2)');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; Lesson 2:'));
  await again();
  assert.equal(asked, 2);
});

test('an example that does not arrive does not block the page', async t => {
  const page = await open(t);
  await page.route('**/examples/basic.vxm_chain.mini.case.json', r => r.fulfill({ status: 200, body: 'no case' }));
  await page.selectOption('#example', 'chain');
  await says(page, 'That did not work');
  await page.selectOption('#example', 'add');
  await page.waitForFunction(() => document.getElementById('status').textContent.startsWith('Ready'));
  await page.click('#run');
  await says(page, 'Every result is as expected');
});

/** The file of the logo in view, once it is there. */
async function logo(page) {
  await page.waitForFunction(() => document.querySelector('.logo').naturalWidth > 0);
  return page.$eval('.logo', i => i.currentSrc);
}

test('it fits a phone, in the dark too', async t => {
  const page = await open(t, { viewport: { width: 390, height: 844 }, colorScheme: 'dark', isMobile: true, hasTouch: true });
  assert.match(await logo(page), /images\/opentsp-logo-dark\.svg$/);
  await page.selectOption('#example', 'late');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; late'));
  await page.click('#run');
  await says(page, '2 problems');
  const [content, view] = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
  assert(content <= view, `${content} px wide in ${view}`);
  // every tab is in view, with room for its name
  const tight = await page.$$eval('#output [role=tab]:not([hidden])', tabs => tabs.filter(t => t.scrollWidth > t.clientWidth || t.getBoundingClientRect().right > innerWidth).map(t => t.textContent));
  assert.deepEqual(tight, []);
  await page.click('#tab-schedule');
  await shot(page, '7-phone', { fullPage: true });
});

test('the one-file build runs from disk without a server', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'opentsp-page-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, 'playground.html');
  const built = await execute(process.env.PYTHON ?? 'python3', [join(root, 'opentsp-web/build.py'), '--out', join(dir, 'site'), '--single', file], '');
  assert.equal(built.code, 0, built.err);
  const page = await open(t, {}, pathToFileURL(file).href);
  assert.match(await logo(page), /^data:image\/svg/);
  await page.click('#run');
  await says(page, 'Every result is as expected');
  await page.selectOption('#example', 'block');
  await says(page, 'Ready');
  await page.click('#run');
  await says(page, 'Ran 1,896 cycles. Every result is as expected');
  await page.selectOption('#example', 'late');
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; late'));
  await link(page);
  assert.match(await notice(page), /works only here/);
});

test('the program follows its run: the lines that execute are lit and in view', async t => {
  const page = await open(t, { reducedMotion: 'reduce' }, base, '#example=block');
  await page.click('#run');
  await says(page, 'Every result is as expected');
  /** The lit lines, or those of the cycle that worked last: their numbers, queues and colors, and whether the first is in view. */
  const lit = kind =>
    page.evaluate(kind => {
      const pane = document.querySelector('#pane-ots .editor').getBoundingClientRect();
      const lines = [...document.querySelectorAll(`#pane-ots .code .${kind}`)];
      const numbers = [...document.querySelectorAll(`#pane-ots .gutter .${kind}`)].map(e => Number(e.dataset.line));
      const box = lines[0]?.getBoundingClientRect();
      const color = e => getComputedStyle(e).getPropertyValue('--unit').trim();
      return { numbers, units: lines.map(e => [e.textContent.trim().split(':')[0], color(e)]), inView: Boolean(box) && box.top >= pane.top && box.bottom <= pane.bottom };
    }, kind);
  /** The same of the list of the cycle. */
  const listed = () => page.$$eval('#now li:not(.quiet)', all => all.map(e => [e.querySelector('b').textContent, getComputedStyle(e).getPropertyValue('--unit').trim()]));
  const sorted = list => list.map(String).sort();
  for (const c of [0, 640, 641, 1300, 1890]) {
    await scrub(page, c);
    const now = await lit('now');
    assert.deepEqual(sorted(now.units), sorted(await listed()), `cycle ${c}`);
    const shown = now.numbers.length ? now : await lit('past');
    assert(shown.numbers.length > 0, `nothing lit in cycle ${c}`);
    assert(shown.inView, `cycle ${c}: line ${shown.numbers[0]} is out of view`);
  }
  await scrub(page, 640);
  assert.deepEqual((await lit('now')).numbers, [2285, 2294, 2295, 2296]);
  // the reader who scrolls is left alone until the next step in time
  await page.hover('#source');
  await page.mouse.wheel(0, -1000000);
  await page.waitForFunction(() => document.getElementById('source').scrollTop === 0);
  assert.equal(await page.isVisible('#follow'), true);
  await page.click('#follow');
  assert.equal(await page.isVisible('#follow'), false);
  assert((await lit('now')).inView);
  await page.hover('#source');
  await page.mouse.wheel(0, -1000000);
  await page.waitForFunction(() => document.getElementById('source').scrollTop === 0);
  await page.click('#next');
  assert.equal(await page.isVisible('#follow'), false);
  assert(await page.$eval('#source', e => e.scrollTop > 0));
  // an edited program is not the one that ran
  await page.focus('#source');
  await page.keyboard.type(' ');
  await says(page, 'Edited since the last run');
  assert.deepEqual([...(await lit('now')).numbers, ...(await lit('past')).numbers], []);
});

test('the scene shows the cycle', async t => {
  const page = await open(t, { reducedMotion: 'reduce' });
  await page.click('#run');
  await says(page, 'Ran 17 cycles');
  /** The part of the scene right of the program, as light from 0 to 255 per point. */
  const scene = async cycle => {
    await scrub(page, cycle);
    return page.$eval('#theater', c => {
      const x = Math.ceil(c.width * 0.45);
      const { data } = c.getContext('2d').getImageData(x, 0, c.width - x, c.height);
      return Array.from({ length: data.length / 4 }, (_, k) => Math.max(data[4 * k], data[4 * k + 1], data[4 * k + 2]));
    });
  };
  await page.waitForFunction(() => performance.getEntriesByType('resource').some(r => r.name.endsWith('images/stage.webp') && r.responseEnd));
  await page.waitForTimeout(300);
  const [rest, add] = [await scene(16), await scene(9)];
  const share = list => list.filter(Boolean).length / list.length;
  assert(share(rest.map(v => v > 40)) > 0.1, 'the chip is not drawn');
  // the vector unit adds, and two values are at it
  assert(share(add.map((v, k) => v > rest[k] + 60)) > 0.0005, 'nothing lights up');
  assert.equal(share((await scene(16)).map((v, k) => v !== rest[k])), 0);
});

test('a panel opens over the chip, one at a time, and closes with Escape', async t => {
  const page = await open(t);
  const opened = () => page.$$eval('.sheet:not([hidden])', all => all.map(e => e.id));
  assert.equal(await page.locator('#open-story').isVisible(), false); // no story in this example
  await page.click('[data-panel=chip]');
  assert.deepEqual(await opened(), ['panel-chip']);
  await page.click('[data-panel=results]');
  assert.deepEqual(await opened(), ['panel-results']);
  // the program stays in reach beside it
  await page.click('#source');
  await page.keyboard.press('Escape');
  assert.deepEqual(await opened(), []);
  assert.equal(await page.evaluate(() => document.activeElement.dataset.panel), 'results');
  // on a phone the program is under it: a line of a problem closes it
  await page.setViewportSize({ width: 390, height: 844 });
  await page.selectOption('#example', 'late');
  await says(page, 'Ready');
  await page.click('#run');
  await says(page, '2 problems');
  assert.deepEqual(await opened(), ['panel-results']);
  await page.click('#problem-list .link >> nth=0');
  assert.deepEqual(await opened(), []);
  assert.match(await caretLine(page, '#source'), /^ {2}VXM\[0\]: add\.i8/);
});

test('an instruction that a queue fetched from memory is listed, and is no line of the program', async t => {
  const page = await open(t, { reducedMotion: 'reduce' }, base, '#example=pager');
  await page.click('#run');
  await says(page, 'Ran ');
  const fetched = page.locator('#now li', { hasText: 'fetched from memory' });
  /** Go to the first cycle whose list has a part like `selector`. */
  const first = selector =>
    page.$eval('#scrub', (e, selector) => {
      for (let t = 0; t <= Number(e.max); t++) {
        e.value = t;
        e.dispatchEvent(new Event('input'));
        if (document.querySelector(`#now ${selector}`)) return t;
      }
      return null;
    }, selector);
  assert.notEqual(await first('li > small'), null, 'no cycle has one');
  assert.match(await fetched.first().textContent(), /^\w+\[\d+\]/);
  assert.equal(await fetched.locator('button').count(), 0);
  // a written instruction leads to its line
  assert.notEqual(await first('li > button'), null);
  const words = await page.locator('#now li button').first().textContent();
  await page.click('#now li button >> nth=0');
  assert.equal((await caretLine(page, '#source')).trim().split(':')[0], /^[\w.]+(\[\d+\])?/.exec(words.replace(/\](.*)/, ']'))[0]);
});

test('a jump holds its cycle also when the model writes a story', { skip: !existsSync(join(site, 'examples/tinystories.ots')) && 'the site has no story: just web-story-test' }, async t => {
  const page = await open(t, {}, base, '#example=tinystories');
  page.setDefaultTimeout(20_000);
  // every word is a run that begins to play while the one before may still do so
  await page.waitForFunction(() => {
    window.seen ??= new Set();
    window.seen.add(document.getElementById('tale').textContent);
    return window.seen.size > 4;
  });
  await page.click('#tell');
  await page.waitForFunction(() => !document.getElementById('word').disabled);
  await page.selectOption('#speed', '20');
  await scrub(page, 7000);
  assert.equal(await page.textContent('#play'), 'Play');
  await page.waitForTimeout(500);
  assert.equal(await page.inputValue('#cycle'), '7000');
  // a jump right after the stop holds, too: the word in progress does not take it back
  await page.click('#tell');
  await page.waitForFunction(() => document.getElementById('tell').textContent === 'Stop writing');
  await page.waitForTimeout(700);
  await page.evaluate(() => {
    document.getElementById('tell').click();
    const slider = document.getElementById('scrub');
    slider.value = 7000;
    slider.dispatchEvent(new Event('input'));
  });
  await page.waitForTimeout(1500);
  assert.equal(await page.inputValue('#cycle'), '7000');
  // the story goes on from there, until a part of the chip is chosen in the view from above
  await page.click('#tell');
  await page.waitForFunction(() => document.getElementById('tell').textContent === 'Stop writing');
  await panel(page, 'chip');
  const box = await page.locator('#chip').boundingBox();
  await page.mouse.click(box.x + box.width / 2, box.y + 40);
  assert.equal(await page.textContent('#tell'), 'Write on');
  const held = await page.inputValue('#cycle');
  await page.waitForTimeout(1500);
  assert.equal(await page.inputValue('#cycle'), held);
});

test('a file with the line ends of Windows is not an edited program', async t => {
  const page = await open(t);
  const source = await page.inputValue('#source');
  const buffer = Buffer.from(source.replaceAll('\n', '\r\n'));
  await page.setInputFiles('#files', { name: 'windows.ots', mimeType: '', buffer });
  await page.waitForFunction(() => document.getElementById('example').value === '');
  assert.equal(await page.inputValue('#source'), source);
  // neither leaving the page nor another choice loses anything
  const asks = () => page.evaluate(() => !dispatchEvent(new Event('beforeunload', { cancelable: true })));
  assert.equal(await asks(), false);
  await page.selectOption('#example', 'chain');
  // The previous program also says Ready while the new example is being fetched.
  await page.waitForFunction(() => document.getElementById('source').value.startsWith('; basic/vxm_chain'));
  await says(page, 'Ready');
  assert.equal(await page.isVisible('#notice'), false);
  await edit(page, 'bundle', ' bundle');
  assert.equal(await asks(), true);
});

test('TinyStories-8M opens the linked program and rejects a short local image before boot', async t => {
  const page = await open(t);
  for (const width of [320, 390, 1001, 1280]) {
    await page.setViewportSize({ width, height: 844 });
    for (const id of ['run', 'try-tang', ...(online ? ['try-story'] : [])]) {
      const rect = await page.locator('#' + id).boundingBox();
      assert.ok(rect && rect.x >= 0 && rect.x + rect.width <= width, id + ' at ' + width);
      assert.ok(await page.locator('#' + id).evaluate(b => b.scrollWidth <= b.clientWidth + 1), id + ' fits at ' + width);
    }
  }
  await page.selectOption('#example', 'tinystories-8m');
  await page.waitForURL(base + '#example=tinystories-8m');
  assert.ok(await page.isVisible('#t8-request'));
  assert.match(await page.textContent('#profile'), /tang138k.*192 KiB.*80/s);
  assert.equal(await page.isVisible('#source'), false);
  await page.setInputFiles('#t8-files', { name: 'image.bin', mimeType: 'application/octet-stream', buffer: Buffer.alloc(64) });
  assert.equal(await page.inputValue('#t8-prompt'), '7454 2402 257 640');
  await page.click('#run');
  await says(page, '41286816-byte image.bin');
  assert.equal(await page.isVisible('#t8-nav'), false);
  await page.click('#t8-online');
  assert.equal(await page.inputValue('#t8-prompt'), 'Once upon a time');
  await page.goto(base + 'tang/');
  await page.waitForSelector('#run:enabled');
  assert.equal(await page.locator('#stage option').count(), 158);
  assert.equal(await page.inputValue('#stage'), '131');
  assert.match(await page.textContent('#name'), /contract131/);
  assert.match(await page.textContent('#hex'), /00000000/);
  await page.setInputFiles('#files', { name: 'image.bin', mimeType: 'application/octet-stream', buffer: Buffer.alloc(64) });
  assert.equal(await page.inputValue('#prompt'), '7454 2402 257 640');
  await page.click('#run');
  await says(page, '41286816-byte image.bin');
  assert.equal(await page.textContent('#generated'), '');
  await page.click('#online');
  assert.equal(await page.inputValue('#prompt'), 'Once upon a time');
  for (const width of [320, 390, 768, 1280]) {
    await page.setViewportSize({ width, height: 844 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), String(width));
  }
});

if (process.env.OPENTSP_TANG8M) test('TinyStories-8M runs a different opening, continues on chip and resets', async t => {
  const page = await open(t);
  await page.goto(base + 'tang/');
  await page.waitForSelector('#run:enabled');
  await page.setInputFiles('#files', ['pytorch_model.bin', 'tokenizer.json'].map(name => join(process.env.OPENTSP_TANG8M, name)));
  const done = async () => {
    await page.waitForFunction(() => document.getElementById('stop').hidden, null, { timeout: 120000 });
    assert.equal(await page.textContent('#phase'), 'Complete', await page.textContent('#status'));
  };
  await page.fill('#prompt', 'The cat');
  await page.fill('#count', '4');
  await page.click('#run');
  await done();
  // Native tang-sim, four outputs from input IDs 464 and 3797 on this board package.
  assert.deepEqual(await page.locator('#tokens button').allTextContents(), ['373', '523', '3772', '290']);
  assert.equal(await page.textContent('#generated'), ' was so happy and');
  assert.equal(await page.textContent('#total'), '5,850,745');
  assert.equal(await page.textContent('#kv'), 'e52eecb204e7567fdecca94ec825b11e8db602c8b6e80406752a2bdf2d16376e');
  assert.doesNotMatch(await page.textContent('#comparison'), /matches/);
  await page.selectOption('#step', '0');
  assert.match(await page.textContent('#head'), /No LM head/);
  await page.click('#tokens button:last-child');
  await page.click('[data-idx="131"]');
  assert.match(await page.textContent('#head'), /810,445 cycles/);
  assert.equal(await page.textContent('#cycles'), '65,264');
  assert.equal(await page.textContent('#reads'), '65,024');
  await page.fill('#count', '1');
  await page.click('#continue');
  await done();
  assert.equal(await page.textContent('#total'), '7,193,605');
  assert.equal(await page.textContent('#generated'), ' was so happy and thanked');
  await page.click('#reset');
  await page.click('#run');
  await page.waitForFunction(() => /Prefill|Decode/.test(document.getElementById('phase').textContent));
  await page.click('#stop');
  await page.waitForFunction(() => document.getElementById('phase').textContent === 'Stopped');
  await page.click('#run');
  await done();
  assert.match(await page.textContent('#comparison'), /matches/);
  assert.equal(await page.textContent('#total'), '12,180,327');
});

if (process.env.OPENTSP_TANG8M) test('TinyStories-8M uses the editor chip, including boot, live execution, rewind and LM head', async t => {
  const page = await open(t);
  const first = await page.inputValue('#example');
  const launch = name => page.waitForFunction(s => document.getElementById('t8-name').textContent.includes(s), name, { timeout: 60000 });
  const at = async (id, number) => {
    await page.fill('#' + id, String(number));
    await page.press('#' + id, 'Tab');
  };
  const done = async () => page.waitForFunction(() => document.getElementById('t8-progress').textContent.includes('Board example matches'), null, { timeout: 180000 });
  await page.click('#try-tang');
  await page.waitForURL(base + '#example=tinystories-8m');
  await page.setInputFiles('#t8-files', ['pytorch_model.bin', 'tokenizer.json'].map(name => join(process.env.OPENTSP_TANG8M, name)));
  await page.click('#t8-walk');
  await launch('Boot');
  await says(page, 'Sequencer paused');
  assert.equal(await page.inputValue('#cycle'), '0');
  assert.equal(await page.inputValue('#t8-arch'), '0');
  assert.match(await page.textContent('#t8-bus'), /Prime 1.*DDR/);
  const bootEnd = Number(await page.getAttribute('#cycle', 'max'));
  await at('cycle', bootEnd);
  assert.equal(await page.inputValue('#t8-arch'), '234');
  await page.click('#next');
  await launch('vector0');
  assert.equal(await page.inputValue('#cycle'), '0');
  await page.click('#back');
  await launch('Boot');
  assert.equal(await page.inputValue('#cycle'), String(bootEnd));
  await page.click('#next');
  await launch('vector0');
  await at('cycle', 728);
  assert.equal(await page.inputValue('#t8-arch'), '902');
  assert.equal(await page.locator('#t8-list button.on').count(), 4);
  assert.match(await page.textContent('#now'), /MEM\[4\].*write/);
  await page.click('#t8-code');
  assert.match(await page.textContent('#t8-words'), /0000 +[0-9a-f]{8}/);
  await page.click('#t8-code');
  await page.click('#run');
  await page.waitForFunction(() => document.getElementById('t8-live').textContent === 'Live' && +document.getElementById('t8-launch').value > 1);
  await page.click('#play');
  const held = await page.inputValue('#t8-launch');
  await page.click('#run');
  await says(page, 'Sequencer paused');
  assert.equal(await page.inputValue('#t8-launch'), held);
  await page.click('#run');
  await page.waitForFunction(() => !document.getElementById('t8-head').disabled, null, { timeout: 120000 });
  await page.click('#t8-head');
  await launch('contract131');
  assert.equal(await page.getAttribute('#cycle', 'max'), '65520');
  await at('cycle', 32888);
  assert.equal(await page.inputValue('#t8-arch'), '2001977');
  assert.ok(await page.locator('#values option').count() > 1);
  assert.match(await page.textContent('#now'), /pci_receive/);
  await page.selectOption('#values', { index: 1 });
  const vector = await page.textContent('#vector');
  assert.ok(vector.length > 30);
  await page.click('#tab-schedule');
  assert.ok(await page.isVisible('#timeline'));
  await page.click('#tab-memory');
  assert.equal(await page.locator('#memory-slice option').count(), 24);
  await page.click('#tab-usage');
  assert.match(await page.textContent('#usage-sum'), /65,521 ISS ticks.*256.*205,969 instructions.*46 of 80 queues/);
  await page.keyboard.press('Escape');
  await done();
  assert.equal(await page.textContent('#tale'), 'Once upon a time, there was a little girl named Lily');
  assert.equal(await page.locator('#choices button').count(), 8);
  assert.equal(await page.getAttribute('#t8-arch', 'max'), '12180327');
  assert.equal(await page.locator('#t8-step option').count(), 12);
  assert.equal(await page.locator('#t8-launch option').count(), 158);
  await page.selectOption('#t8-step', '1');
  await launch('vector0');
  assert.equal(await page.locator('#t8-launch option').count(), 118);
  await at('t8-arch', 2001977);
  await launch('contract131');
  assert.equal(await page.inputValue('#cycle'), '32888');
  await page.selectOption('#values', { index: 1 });
  assert.equal(await page.textContent('#vector'), vector);
  await page.keyboard.press('Escape');
  await page.click('#choices li:last-child button');
  await page.waitForFunction(() => document.getElementById('t8-step').value === '11');
  await shot(page, '8m-lm-head');
  for (const width of [320, 390, 768, 1001, 1280]) {
    await page.setViewportSize({ width, height: 844 });
    assert.ok(await page.evaluate(() => {
      const ids = ['t8-nav', 'cycle', 't8-arch', 't8-launch', 't8-head', 'scrub', 'play'];
      return ids.every(id => {
        const b = document.getElementById(id).getBoundingClientRect();
        return b.width > 0 && b.left >= 0 && b.right <= innerWidth + 1 && b.bottom <= innerHeight + 1;
      });
    }), 'cycle controls fit at ' + width);
  }
  await page.selectOption('#example', first);
  await page.waitForSelector('#source:visible');
  assert.equal(await page.isVisible('#t8-nav'), false);
  await page.click('#run');
  await says(page, 'Ran 17 cycles. Every result is as expected');
});

if (online) test('a scheduled 3M story word cannot assemble the new TinyStories-8M binary as editor text', async t => {
  const page = await open(t);
  await page.click('#try-story');
  await page.waitForFunction(() => !document.getElementById('tell').hidden && document.getElementById('run').textContent === 'Stop');
  // A 3M word may finish while the 8M assets are arriving. Hold the manifest
  // until the previous run has had time to queue a follow-up word.
  await page.route('**/tang/manifest.json', async request => {
    await page.waitForFunction(() => document.getElementById('tale').textContent.length > 0);
    await request.continue();
  });
  await page.click('#try-tang');
  await page.waitForURL(base + '#example=tinystories-8m');
  await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  assert.equal(await page.textContent('#run'), 'Run 8M');
  assert.match(await page.textContent('#status'), /Ready to run/);
  assert.ok(await page.isVisible('#story'));
  assert.ok(await page.evaluate(() => document.getElementById('panel-results').hidden));
});

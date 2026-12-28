// The built website: the recorded run is current and shows what the playground shows, the links lead somewhere, the numbers are
// those of the repository, and the page works in a browser. Needs Playwright and Chromium. OPENTSP_SHOTS=DIR also writes screenshots.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { extname, join, normalize } from 'node:path';
import test, { after, before } from 'node:test';
import { root } from '../../opentsp-web/tests/harness.mjs';
import { flowing } from '../../opentsp-web/site/js/recording.js';
import { position } from '../../opentsp-web/site/js/chip.js';
import { file, reduce, simulate, text } from '../record.mjs';

const site = join(root, 'target/site');
const html = readFileSync(join(site, 'index.html'), 'utf8');
const read = path => readFileSync(join(root, path), 'utf8');
const REPOSITORY = 'https://github.com/neomosapiens/OpenTSP';
const TYPES = { '.jpg': 'image/jpeg', '.txt': 'text/plain', '.svg': 'image/svg+xml', '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm' };

/** The anchor that GitHub gives a heading. */
const slug = heading => heading.trim().toLowerCase().replace(/[^\p{L}\p{N} _-]/gu, '').replaceAll(' ', '-');

let server;
let browser;
let base;

before(async () => {
  // under a path, as on a project page
  server = createServer((q, a) => {
    const url = new URL(q.url, 'http://x').pathname;
    const path = join(site, normalize(url.replace(/^\/project\//, '/')).replace(/\/$/, '/index.html'));
    if (!url.startsWith('/project/') || !existsSync(path) || !statSync(path).isFile()) return a.writeHead(404).end();
    a.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream' });
    createReadStream(path).pipe(a);
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  base = `http://127.0.0.1:${server.address().port}/project/`;
  browser = await createRequire(import.meta.url)('playwright').chromium.launch();
});

after(async () => {
  await browser?.close();
  server?.close();
});

/** The page in a new window; `troubles` collects errors, failed requests and requests to other hosts. */
async function open(options = {}, path = '') {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, ...options });
  const troubles = [];
  page.on('pageerror', e => troubles.push(e.message));
  page.on('console', m => m.type() === 'error' && troubles.push(m.text()));
  page.on('request', q => !/^(data|blob):/.test(q.url()) && !q.url().startsWith(base) && troubles.push(q.url()));
  page.on('response', a => a.status() >= 400 && troubles.push(`${a.status()} ${a.url()}`));
  await page.goto(base + path);
  if (!path) await page.waitForSelector('.controls:not([hidden])');
  return { page, troubles };
}

const cycle = page => page.locator('.cycle').textContent().then(t => Number(t.replace(/\D/g, '')));

test('the recorded run is current, and its values are where the playground shows them', () => {
  const simulated = simulate();
  const run = reduce(simulated);
  assert.ok(readFileSync(file, 'utf8') === text(run), 'run.json is not current: node opentsp-site/record.mjs');
  const n = run.registers;
  let seen = 0;
  for (let t = 0; t <= run.last; t++) {
    const shown = run.values.filter(([from, , , moves]) => from <= t && t <= from + moves);
    const mine = shown.map(([from, stream, at]) => `${stream} ${stream < 32 ? at + t - from : at - t + from}`);
    const theirs = flowing(simulated.recording.stream, n, t).map(v => `${v.row * 32 + v.stream} ${position(v.row, v.gap, n)}`);
    assert.deepEqual(mine.sort(), theirs.sort(), `cycle ${t}`);
    seen += mine.length;
  }
  assert.ok(seen > 10000, `${seen} values`);
  assert.equal(run.stages[0][0], 0);
  assert.equal(run.stages.length, 8);
});

const hardwareSources = new Set([
  'https://en.wiki.sipeed.com/hardware/en/tang/tang-mega-138k/mega-138k-pro.html',
  'https://dl.sipeed.com/shareURL/TANG/Mega_138K_Pro/02_Schematic',
  'https://cdn.gowinsemi.com.cn/DS1239E.pdf',
  'https://www.gowinsemi.com/en/product/arora-v-fpga/',
  'https://github.com/sipeed/TangMega-138KPro-example/tree/d3cebf1703f1bcd06dca8a53bf2b660c86a5ec16/ddr_test/Hynix_400MHz',
]);

function checkLinks(html, directory, minimumLinks) {
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m => m[1]);
  assert.equal(new Set(ids).size, ids.length);
  const links = [...html.matchAll(/ href="([^"]+)"/g)].map(m => m[1]);
  assert.ok(links.length > minimumLinks);
  const examples = JSON.parse(readFileSync(join(site, 'playground/examples/index.json'))).map(x => x.id);
  // The linked TSPC binary is loaded dynamically, outside the assembly catalogue.
  if (existsSync(join(site, 'playground/tang/manifest.json')) &&
      existsSync(join(site, 'playground/tang/playground.js')) &&
      readFileSync(join(site, 'playground/js/app.js'), 'utf8').includes("'tinystories-8m'")) examples.push('tinystories-8m');
  for (const link of links) {
    const [address, anchor] = link.split('#');
    if (link.startsWith(REPOSITORY)) {
      const path = address.slice(REPOSITORY.length).replace(/^\/(blob|tree)\/main\//, '/');
      if (path === '/issues') continue;
      const target = path ? path.slice(1) : 'README.md';
      assert.ok(existsSync(join(root, target)), link);
      if (anchor) assert.ok([...read(target).matchAll(/^#+ (.+)$/gm)].some(m => slug(m[1]) === anchor), link);
    } else if (hardwareSources.has(link)) {
      assert.ok(read('docs/fpga-prototype.md').includes(link), link);
    } else if (link.startsWith('https://')) {
      assert.match(link, /^https:\/\/doi\.org\//);
      assert.ok(read('README.md').includes(link) || read('opentsp-arch-spec/README.md').includes(link), link);
    } else {
      const path = join(site, directory, address || 'index.html');
      assert.ok(existsSync(path.endsWith('/') ? join(path, 'index.html') : path), link);
      if (address.endsWith('playground/') && anchor) assert.ok(examples.includes(anchor.replace('example=', '')), link);
      if (!address) assert.ok(ids.includes(anchor), link);
      if (address === '../' && anchor) assert.ok(readFileSync(join(site, 'index.html'), 'utf8').includes(`id="${anchor}"`), link);
    }
  }
}

test('every link leads to a file, a heading or a part of the page', () => {
  checkLinks(html, '.', 50);
  checkLinks(story, 'ai-native', 20);
  assert.ok(html.includes('href="playground/#example=tinystories-8m"'));
  assert.ok(story.includes('href="../playground/#example=tinystories-8m"'));
  assert.equal(html.includes('href="playground/#example=tinystories"'), existsSync(join(site, 'playground/examples/tinystories.layout.gz')));
});

test('the numbers are those of the repository', () => {
  const shown = id => html.match(new RegExp(`id="${id}">([^<]+)<`))[1];
  const encoding = JSON.parse(read('opentsp-arch-spec/isa-db/generated/encoding.json'));
  assert.equal(shown('n-instructions'), String(encoding.instructions.length));
  const vectors = ['ref', 'mini'].map(p => Number(read('opentsp-arch-spec/docs/bring-up.md').match(new RegExp(`^\\| \`${p}\` \\|.* (\\d+) \\|$`, 'm'))[1]));
  assert.equal(shown('n-vectors'), (vectors[0] + vectors[1]).toLocaleString('en-US'));
  assert.equal(shown('n-queues'), String(simulate().recording.machine.queues.length));
  assert.ok(read('README.md').includes(shown('n-cycles')));
  assert.ok(read('README.md').includes(`| Software ISS, measured | ${shown('n-speed')} |`));
});

test('the program on the page is the example of the playground', () => {
  const plain = s => s.replace(/<[^>]+>/g, '').replace(/;.*$/gm, '').replace(/\s+/g, ' ').trim();
  const page = plain(html.match(/<pre class="code"[^>]*>([\s\S]*?)<\/pre>/)[1]);
  const example = plain(read('opentsp-web/examples/add.ots'));
  assert.equal(page, example.slice(example.indexOf('bundle')));
});

test('the chip plays, pauses and goes to a stage', async () => {
  const { page, troubles } = await open();
  const first = await cycle(page);
  await page.waitForFunction(first => Number(document.querySelector('.cycle').textContent.replace(/\D/g, '')) > first + 3, first);
  await page.getByRole('button', { name: 'Pause' }).click();
  await page.getByRole('button', { name: 'Go to Softmax' }).click();
  assert.equal(await cycle(page), 590);
  assert.equal(await page.locator('.stage').textContent(), 'Softmax');
  await page.waitForTimeout(300);
  assert.equal(await cycle(page), 590, 'it stands still');
  // the 44 values of this cycle all move west
  const lit = await page.evaluate(() => {
    const canvas = document.querySelector('canvas');
    const dots = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let n = 0;
    for (let i = 0; i < dots.length; i += 4) if (dots[i] === 0xdf && dots[i + 1] === 0xe7 && dots[i + 2] === 0xfb) n++;
    return n;
  });
  assert.ok(lit > 44 * 20, `${lit} pixels of values`);
  await page.getByRole('button', { name: 'Play' }).click();
  await page.waitForFunction(() => document.querySelector('.cycle').textContent !== 'cycle 590');
  assert.deepEqual(troubles, []);
  await page.close();
});

test('a reader who asks for less motion gets a chip that stands still', async () => {
  const { page } = await open({ reducedMotion: 'reduce' });
  const first = await cycle(page);
  await page.waitForTimeout(300);
  assert.equal(await cycle(page), first);
  assert.ok(await page.getByRole('button', { name: 'Play' }).isVisible());
  await page.close();
});

test('the page fits screens of every width', async () => {
  for (const width of [1920, 1440, 1024, 900, 760, 390, 320]) {
    const { page, troubles } = await open({ viewport: { width, height: 900 }, reducedMotion: 'reduce' });
    await page.evaluate(() => document.fonts.ready);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    const cut = await page.evaluate(() =>
      [...document.querySelectorAll('h1, h2, h3, p, li, a, dt, dd, td, th')].filter(e => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'inline').map(e => e.textContent.trim().slice(0, 50)),
    );
    assert.deepEqual(cut, [], `cut off at ${width}`);
    assert.ok(await page.evaluate(() => [...document.fonts].every(f => f.status === 'loaded')));
    assert.deepEqual(troubles, []);
    if (process.env.OPENTSP_SHOTS) await page.screenshot({ path: join(process.env.OPENTSP_SHOTS, `site-${width}.png`), fullPage: true });
    await page.close();
  }
});

test('the links to the playground open it', async () => {
  const { page, troubles } = await open();
  await page.getByRole('link', { name: 'Run it in the browser playground' }).click();
  await page.waitForFunction(() => /VXM\[0\]: add\.i8/.test(document.body.textContent) || /VXM\[0\]: add\.i8/.test(document.querySelector('textarea')?.value ?? ''));
  assert.match(page.url(), /\/project\/playground\/(index\.html)?#example=add$/);
  assert.deepEqual(troubles, []);
  await page.close();
});

const story = readFileSync(join(site, 'ai-native/index.html'), 'utf8');
const record = JSON.parse(read('docs/tang138k-run.json'));

test('the case study reports the recorded clock differences and target files', () => {
  assert.equal(readFileSync(join(site, 'ai-native/run.json'), 'utf8'), read('docs/tang138k-run.json'));
  const { hardware, compiler, example, measurements: m } = record;
  const digest = file => createHash('sha256').update(readFileSync(join(root, file))).digest('hex');
  assert.equal(digest('opentsp-fpga/config/tang138k.json'), compiler.profile_sha256);
  assert.equal(digest('opentsp-arch-spec/config/tang138k.json'), compiler.profile_sha256);
  assert.equal(digest('opentsp-compiler/compiler/machines/tang138k.json'), compiler.machine_sha256);
  assert.equal(compiler.image_sha256, record.paired_runs.final.image);
  assert.equal(example.architectural_cycles, example.boot_cycles +
    (example.input_ids.length - 1) * m.prefill_cycles + example.output_ids.length * m.decode_cycles);
  const clocks = (pairs, extra) => pairs.reduce((sum, [a, b]) => sum + Math.abs(a - b), 0) / pairs.length / extra;
  const prefill = clocks(m.prefill_clocks_1_2_inputs, 1);
  const decode = clocks(m.decode_clocks_1_36_outputs, 35);
  const head = clocks(m.head_clocks_1_9_repeats, 8);
  const guide = read('docs/fpga-prototype.md');
  for (const [id, expected, actual] of [
    ['pre-rate', hardware.fpga_hz / prefill, m.prefill_tokens_s],
    ['dec-rate', hardware.fpga_hz / decode, m.decode_tokens_s],
    ['lm-ms', 1000 * head / hardware.fpga_hz, m.head_ms],
  ]) {
    assert.ok(Math.abs(expected - actual) < 1e-9);
    assert.ok(story.includes(`id="${id}">${expected.toFixed(3)}<`), id);
    assert.ok(guide.includes(expected.toFixed(3)), id);
  }
  assert.ok(html.includes(m.decode_tokens_s.toFixed(3)));
  assert.ok(story.includes((100 * head / decode).toFixed(1) + '%'));
  assert.ok(story.includes((example.fpga_clocks / hardware.fpga_hz).toFixed(3) + ' seconds'));
  for (const type of ['Setup', 'Hold']) assert.ok(story.includes(hardware.minimum_slack_ns[type].toFixed(3) + ' ns'));
  assert.ok(story.includes(`All ${hardware.pnr_used_available.BSRAM[0]} block RAMs`));
});

test('the FPGA replay shows precisely the recorded IDs and text, including pauses and rewinds', async () => {
  const { page, troubles } = await open({ reducedMotion: 'reduce' });
  const { prompt, pieces, output_ids: ids } = record.example;
  await page.locator('.case-link a').click();
  assert.equal(page.url(), base + 'ai-native/');
  const slider = page.getByRole('slider');
  await slider.waitFor();
  assert.equal(await page.locator('#prompt').textContent(), prompt);
  assert.equal(await slider.inputValue(), String(ids.length));
  await page.getByRole('button', { name: 'Replay' }).click();
  await page.waitForFunction(() => document.querySelector('#position').valueAsNumber > 0);
  await page.getByRole('button', { name: 'Pause' }).click();
  const paused = await slider.inputValue();
  await page.waitForTimeout(650);
  assert.equal(await slider.inputValue(), paused);
  await slider.press('Home');
  for (let i = 0; i <= ids.length; i++) {
    if (i) await slider.press('ArrowRight');
    assert.equal(await page.locator('#counter').textContent(), `${i} / ${ids.length}`);
    assert.equal(await page.locator('#continuation').textContent(), pieces.slice(0, i).join(''));
    assert.equal(await page.locator('#ids').textContent(), i ? ids.slice(0, i).join(' ') : '—');
  }
  await slider.press('ArrowLeft');
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await page.getByRole('button', { name: 'Replay' }).waitFor();
  assert.equal(await slider.inputValue(), String(ids.length));
  await page.getByRole('link', { name: 'Status' }).first().click();
  assert.equal(page.url(), base + '#status');
  assert.deepEqual(troubles, []);
  await page.close();
});

test('the complete run is readable without scripts', async () => {
  const { page, troubles } = await open({ javaScriptEnabled: false }, 'ai-native/');
  assert.equal(await page.locator('#continuation').textContent(), record.example.pieces.join(''));
  assert.equal(await page.locator('#ids').textContent(), record.example.output_ids.join(' '));
  assert.equal(await page.locator('.transport').isVisible(), false);
  assert.deepEqual(troubles, []);
  await page.close();
});

test('the FPGA case study, program and controls fit each screen without external requests', async () => {
  for (const width of [1920, 1440, 1024, 900, 760, 390, 320]) {
    const { page, troubles } = await open({ viewport: { width, height: 900 }, reducedMotion: 'reduce' }, 'ai-native/');
    await page.getByRole('slider').waitFor();
    await page.evaluate(() => document.fonts.ready);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    const cut = await page.evaluate(() =>
      [...document.querySelectorAll('h1, h2, h3, p, li, a, dt, dd, pre, button, .transport, .events-grid div')]
        .filter(e => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'inline').map(e => e.textContent.trim().slice(0, 50)),
    );
    assert.deepEqual(cut, [], `cut off at ${width}`);
    assert.ok(await page.evaluate(() => [...document.fonts].every(f => f.status === 'loaded')));
    if (process.env.OPENTSP_SHOTS) await page.screenshot({ path: join(process.env.OPENTSP_SHOTS, `story-${width}.png`), fullPage: true });
    const y = () => page.locator('#position').evaluate(e => e.getBoundingClientRect().top + window.scrollY);
    const end = await y();
    await page.locator('#position').press('Home');
    assert.equal(await y(), end, `slider moves at ${width}`);
    assert.deepEqual(troubles, []);
    await page.close();
  }
});

test('the product photo, notices and technical figures are served from this build', () => {
  for (const page of [html, story]) {
    assert.ok(page.includes('images/tang-mega-138k-pro.jpg'));
    assert.ok(page.includes('images/LICENSE.sipeed.txt'));
    assert.ok(page.includes('138,240 LUT4s') && page.includes('1 GB DDR3'));
    for (const link of page.matchAll(/href="(https:\/\/github.com\/[^"]+)"/g)) {
      const url = new URL(link[1]);
      if (url.pathname.split('/')[2] === 'OpenTSP') {
        assert.equal(url.origin + '/' + url.pathname.split('/')[1] + '/OpenTSP', REPOSITORY);
      }
    }
  }
  const photoPath = 'opentsp-compiler/tspc/docs/tang/';
  for (const file of ['tang-mega-138k-pro.jpg', 'LICENSE.sipeed.txt']) {
    assert.deepEqual(readFileSync(join(site, 'images', file)), readFileSync(join(root, photoPath, file)));
  }
  const sha = createHash('sha256').update(readFileSync(join(site, 'images/tang-mega-138k-pro.jpg'))).digest('hex');
  assert.ok(read(photoPath + 'LICENSE.sipeed.txt').includes(sha));
  const figures = new Set([...story.matchAll(/(?:href|src)="\.\.\/images\/(tang138k-[\w-]+\.svg)"/g)].map(m => m[1]));
  assert.ok(figures.size >= 8);
  for (const name of figures) {
    const source = ['docs/images/', photoPath].find(folder => existsSync(join(root, folder, name)));
    assert.ok(source, name);
    assert.equal(readFileSync(join(site, 'images', name), 'utf8'), read(source + name));
  }
});

test('the launch series reconstructs the measured program boundaries', () => {
  const { compiler, paired_runs: { final }, stage_profile: { rows } } = record;
  const sum = (list, field) => list.reduce((total, row) => total + row[field], 0);
  assert.equal(rows.length, compiler.generation_stages);
  assert.equal(sum(rows.slice(0, compiler.prefix_stages), 1), final.pre_arch);
  assert.equal(sum(rows, 1), final.gen_arch);
  assert.equal(rows[compiler.prefix_stages - 1][0], 'update');
  assert.equal(rows.at(-1)[0], 'index');
  const head = rows.filter(([role]) => role === 'rank' || role === 'contract');
  assert.equal(sum(head, 1), final.lm_arch);
  assert.deepEqual(head, rows.slice(130, 157));
  const projection = head.filter(([role]) => role === 'contract');
  assert.equal(projection.length, 13);
  assert.equal(sum(projection, 2), 1571 * 8 * 64);
  assert.equal(sum(rows, 2), 1266049);
  assert.equal(sum(rows, 3), 4224);
  for (const [label, [used, available]] of Object.entries(record.hardware.pnr_used_available)) {
    assert.ok(story.includes('max="' + available + '" value="' + used + '"'), label);
  }
});

test('the board keys, FPGA diagrams and compiler stages are accessible by keyboard', async () => {
  const { page, troubles } = await open({ reducedMotion: 'reduce' }, 'ai-native/');
  for (const part of ['power', 'pcie', 'jtag', 'ddr', 'fpga']) {
    const target = page.locator('[data-spot="' + part + '"]');
    await target.press('Enter');
    assert.equal(await target.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('#part-readout p:visible').getAttribute('data-part'), part);
  }
  for (const group of ['.maps', '.lowering']) {
    const deck = page.locator(group);
    const keys = deck.getByRole('tab');
    const count = await keys.count();
    assert.ok(count >= 5);
    for (let i = 0; i < count; i++) {
      const selected = keys.nth(i);
      const visible = deck.getByRole('tabpanel');
      assert.equal(await selected.getAttribute('aria-selected'), 'true');
      assert.equal(await visible.count(), 1);
      assert.equal(await visible.getAttribute('id'), await selected.getAttribute('aria-controls'));
      if (group === '.maps') {
        await visible.locator('img').evaluate(image => image.decode());
        assert.equal(await visible.locator('img').evaluate(image => image.naturalWidth), 1120);
      }
      await selected.press('ArrowRight');
    }
    assert.equal(await keys.first().getAttribute('aria-selected'), 'true');
    await keys.first().press('End');
    assert.equal(await keys.last().getAttribute('aria-selected'), 'true');
    await keys.last().press('Home');
  }
  await page.goto(base + 'ai-native/#ir-3');
  await page.locator('#ir-3').waitFor();
  assert.ok((await page.locator('#ir-3').textContent()).includes('576 window definitions'));
  assert.deepEqual(troubles, []);
  await page.close();
});

test('each launch and metric agrees with the ISS record', async () => {
  const { page, troubles } = await open({ reducedMotion: 'reduce' }, 'ai-native/');
  const select = page.locator('#stage-select');
  await select.waitFor();
  const { rows } = record.stage_profile;
  const names = await select.locator('option').allTextContents();
  assert.deepEqual(names, rows.map(([role], i) => role + i));
  for (const index of [0, 2, 6, 117, 118, 131, 155, 157]) {
    await select.selectOption(String(index));
    const values = await page.locator('.stage-values dd').allTextContents();
    assert.deepEqual(values.map(x => Number(x.replaceAll(',', ''))), rows[index].slice(1));
  }
  assert.ok(await page.getByRole('button', { name: 'Next launch' }).isDisabled());
  await page.getByRole('button', { name: 'Previous launch' }).click();
  assert.equal(await select.inputValue(), '156');
  await page.locator('[data-launch="131"]').click();
  assert.equal(await select.inputValue(), '131');
  for (const [column, name] of ['ISS cycles', 'Reads', 'Writes'].entries()) {
    await page.getByRole('button', { name, exact: true }).click();
    const heights = await page.locator('.plot i').evaluateAll(a => a.map(bar => parseFloat(bar.style.height)));
    const peak = Math.max(...rows.map(row => row[column + 1]));
    assert.equal(heights.length, rows.length);
    heights.forEach((v, i) => assert.ok(Math.abs(v - rows[i][column + 1] / peak * 100) < .001));
  }
  await page.locator('.plot span').nth(6).click();
  assert.equal(await select.inputValue(), '6');
  assert.deepEqual(troubles, []);
  await page.close();
});

test('the full visual guide is readable with scripting off and fits narrow screens with every view selected', async () => {
  for (const javaScriptEnabled of [false, true]) {
    const { page, troubles } = await open({ javaScriptEnabled, reducedMotion: 'reduce',
      viewport: { width: 320, height: 780 } }, 'ai-native/');
    if (!javaScriptEnabled) {
      assert.equal(await page.locator('[data-part]:visible').count(), 5);
      assert.equal(await page.locator('.lowering [data-view]:visible').count(), 5);
      assert.equal(await page.locator('.maps [data-view]:visible').count(), await page.locator('.maps [data-view]').count());
    } else {
      for (const key of await page.getByRole('tab').all()) {
        await key.click();
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
      }
    }
    await page.locator('.stall-check summary').click();
    await page.locator('.comparison summary').click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
    assert.deepEqual(troubles, []);
    await page.close();
  }
});

test('a full drawing opens, zooms, scrolls and returns to its trigger on a phone', async () => {
  const { page, troubles } = await open({ viewport: { width: 360, height: 790 }, reducedMotion: 'reduce' }, 'ai-native/');
  await page.locator('#show-package').click();
  const trigger = page.locator('#map-package .drawing a');
  await trigger.click();
  const modal = page.getByRole('dialog');
  const diagram = modal.locator('img');
  await modal.waitFor();
  await diagram.evaluate(image => image.decode());
  assert.ok((await diagram.boundingBox()).width < 360);
  assert.equal(await modal.locator('a').getAttribute('download'), 'tang138k-package.svg');
  await modal.getByRole('button', { name: 'Zoom in' }).click();
  assert.ok((await diagram.boundingBox()).width > 1120);
  assert.ok(await modal.locator('.pan').evaluate(el => { el.scrollLeft = 200; return el.scrollLeft === 200; }));
  await modal.getByRole('button', { name: 'Fit diagram' }).click();
  assert.ok((await diagram.boundingBox()).width < 360);
  await page.keyboard.press('Escape');
  assert.equal(await modal.count(), 0);
  assert.ok(await trigger.evaluate(el => document.activeElement === el));
  assert.deepEqual(troubles, []);
  await page.close();
});
test('the exported hard blocks map one-to-one to the placed hierarchy', () => {
  const csv = read('docs/tang138k-placement.csv');
  const chart = read('docs/images/tang138k-placement.svg');
  assert.equal(readFileSync(join(site, 'ai-native/placement.csv'), 'utf8'), csv);
  const placement = record.placement_export;
  assert.equal(createHash('sha256').update(csv).digest('hex'), placement.csv_sha256);
  assert.equal(placement.reports_sha256['tang138k_syn_rsc.xml'], record.hardware.reports_sha256['tang138k_syn_rsc.xml']);
  const mapped = new Map([...chart.matchAll(/<g class="(\w+)" data-site="([^"]+)"/g)].map(m => [m[2], m[1]]));
  const rows = csv.trim().split('\n').slice(1).map(row => row.split(','));
  const expected = { BSRAM: placement.bsram_instances, DSP: placement.dsp_instances };
  assert.equal(rows.length, expected.BSRAM + expected.DSP);
  for (const [kind, row, site, side, column, owner, instance] of rows) {
    const id = kind + '_R' + row + '[' + site + ']' + (side ? '[' + side + ']' : '');
    assert.equal(mapped.get(id), owner, instance);
    const title = chart.split('data-site="' + id + '"><title>')[1].split('</title>')[0];
    assert.equal(title.split(' • ').at(-1), instance);
    if (column) assert.ok(title.includes(' • R' + row + 'C' + column + ' • '));
    assert.ok(mapped.delete(id));
    assert.ok(story.includes('<option value="' + owner + '"'));
    if (kind === 'BSRAM') assert.equal(column, '');
    expected[kind]--;
  }
  assert.deepEqual(expected, { BSRAM: 0, DSP: 0 });
  assert.equal(mapped.size, 0);
  for (const [owner, count] of Object.entries({ sram: 87, pending: 75, committed: 46, bridge: 17, ddr: 24 })) {
    assert.equal(rows.filter(row => row[5] === owner).length, count);
  }
  assert.equal(rows.filter(row => row[6].includes('/u_dot/g_mul[')).length, 16);
});

test('selecting a physical owner changes the actual diagram and survives zoom', async () => {
  const { page, troubles } = await open({ reducedMotion: 'reduce' }, 'ai-native/');
  await page.locator('#show-placement').click();
  const image = page.locator('#map-placement img');
  const selected = page.locator('#owner-select');
  await image.evaluate(el => el.decode());
  const before = await image.screenshot();
  await selected.selectOption('mxm');
  await image.evaluate(el => el.decode());
  // Chromium can omit an SVG fragment from currentSrc when the base image was cached.
  assert.match(await image.getAttribute('src'), /placement\.svg#mxm$/);
  assert.ok((await page.locator('#owner-info').textContent()).includes('16 dot multipliers'));
  assert.ok(!(await image.screenshot()).equals(before));
  await page.locator('#map-placement .drawing a').click();
  assert.match(await page.locator('dialog img').getAttribute('src'), /placement\.svg#mxm$/);
  await page.keyboard.press('Escape');
  await selected.selectOption('pending');
  assert.ok((await page.locator('#owner-info').textContent()).includes('5,072'));
  assert.deepEqual(troubles, []);
  await page.close();
});

test('an individual site connects the placement to its RTL instance on desktop and touch screens', async () => {
  for (const width of [1440, 360]) {
    const { page, troubles } = await open({ viewport: { width, height: 830 }, hasTouch: true,
      reducedMotion: 'reduce' }, 'ai-native/');
    await page.locator('#show-placement').click();
    await page.locator('.lookup summary').click();
    const sites = page.locator('#site-select');
    const label = page.locator('#site-owner');
    const owner = page.locator('#owner-select');
    assert.equal(await sites.locator('option').count(), 415);
    await page.getByRole('button', { name: 'Dot product' }).click();
    assert.equal(await sites.inputValue(), 'DSP_R73[56]');
    assert.match(await label.textContent(), /R73C170/);
    assert.equal(await label.locator('code').textContent(), 'u_board/u_core/u_mxm/u_dot/g_mul[0].u/g_in.u');
    await owner.selectOption('pending');
    assert.equal(await sites.locator('option').count(), 75);
    await page.getByRole('button', { name: 'Pending write' }).click();
    assert.match(await label.textContent(), /g_pending\[1\]\.u_ram\/g_part\[0\]\.u/);
    await sites.press('ArrowUp');
    assert.equal(await sites.inputValue(), 'BSRAM_R82[23][A]');
    const image = page.locator('#map-placement .drawing img');
    await image.evaluate(el => el.scrollIntoView({ block: 'center' }));
    const box = await image.boundingBox();
    await page.touchscreen.tap(box.x + box.width * 405.55 / 1120, box.y + box.height * 551.25 / 860);
    assert.equal(await owner.inputValue(), 'sram');
    assert.equal(await sites.inputValue(), 'BSRAM_R100[11][A]');
    assert.equal(await sites.locator('option').count(), 87);
    assert.equal(await label.locator('code').textContent(), 'u_board/u_core/u_store/g_pair[0].u_mem/g_part[0].u');
    assert.equal(await page.locator('dialog[open]').count(), 0);
    const pin = page.locator('.site-pin');
    const rect = await pin.boundingBox();
    assert.ok(Math.abs(rect.x + rect.width / 2 - box.x - box.width * 405.55 / 1120) < 1);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await page.locator('.lookup summary').click();
    await pin.waitFor({ state: 'hidden' });
    assert.deepEqual(troubles, []);
    await page.close();
  }
});

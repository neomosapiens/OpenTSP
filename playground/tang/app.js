import { Simulator, Stopped } from '../js/sim.js';
import { sha256, verify } from '../js/checkpoint.js';
import { $, el, gunzip } from '../js/util.js';
import { loadFiles, matchesBoard } from './image.js';
import { directory, Inspector } from './inspect.js';

const fmt = n => n.toLocaleString('en-US');
const online = $('source').textContent;
let spec, code, inspector, sim, controller, loaded, local, session, report;
const idsOnly = () => local?.some(f => f.name === 'image.bin') && !local.some(f => f.name === 'tokenizer.json');

function status(phase, message, fraction = 0, error = false) {
  $('phase').textContent = phase;
  $('status').textContent = message;
  $('status').classList.toggle('error', error);
  $('progress').value = fraction;
}

function controls(busy) {
  document.body.classList.toggle('running', busy);
  $('run').hidden = busy;
  $('stop').hidden = !busy;
  for (const id of ['reset', 'prompt', 'count', 'choose', 'online']) $(id).disabled = busy;
  $('continue').hidden = busy || !session?.resumable;
}

function clear() {
  session = report = null;
  $('download').hidden = $('continue').hidden = true;
  $('tokens').replaceChildren();
  $('total').textContent = $('speed').textContent = '—';
  $('produced').textContent = '0';
  $('generated').textContent = $('comparison').textContent = '';
  $('comparison').className = '';
  $('opening').textContent = $('prompt').value;
  $('story').classList.toggle('long', $('prompt').value.length > 100);
  $('kv').textContent = 'Run the program first';
  inspector.reset();
}

function example() {
  $('prompt').value = idsOnly() ? spec.default.inputs.join(' ') : spec.default.prompt;
  $('count').value = spec.default.count;
  clear();
  status('Ready', 'Run the board example to compare IDs, cycles and the final KV digest.');
}

function choose(files) {
  if (controller || !spec || !files?.length) return;
  const wasIds = idsOnly();
  local = Array.from(files);
  loaded = null;
  $('source').textContent = local.map(f => f.name).join(' + ');
  $('label').textContent = idsOnly() ? 'Input token IDs' : 'Story opening';
  if (Boolean(wasIds) !== Boolean(idsOnly())) example();
  else clear();
  $('online').hidden = false;
  status('Local files', idsOnly() ? 'IDs only. Include tokenizer.json to use text.' : 'Run 8M will check the files in this tab.');
}

function update(name, at, size) {
  if (size) {
    status('Downloading', name + ' · ' + (at / 1e6).toFixed(1) + ' / ' + (size / 1e6).toFixed(1) + ' MB', at / size);
  } else status('Loading', name + '…');
}

async function call(op, args, files, progress) {
  const reply = await sim.call(op, args, files, progress);
  if (!reply.summary.ok) throw new Error(reply.summary.error?.message ?? 'The ISS rejected the request.');
  return reply;
}

async function begin(signal) {
  clear();
  status('Loading', 'Checking the tokenizer and program…');
  loaded ??= await loadFiles(spec, local, signal, update, () => code);
  signal.throwIfAborted();
  const { image, tokenizer } = loaded;
  $('source').textContent = 'Verified image.bin · ' + fmt(image.length) + ' bytes · cached in this tab.';
  const text = $('prompt').value;
  const inputs = tokenizer ? tokenizer.encode(text) : text.trim().split(/[\s,]+/).map(s => /^\d+$/.test(s) ? Number(s) : NaN);
  if (!inputs.length || inputs.some(n => !Number.isInteger(n) || n < 0 || n >= 50257)) {
    throw new Error('Enter at least one valid input. Token IDs range from 0 to 50256.');
  }
  if (inputs.length > 256) throw new Error('The opening has ' + inputs.length + ' tokens. The image accepts up to 256.');
  status('Booting', 'Reading the three entry lists and starting the simulated chip…');
  const { summary: boot } = await call('tangImage', { kv: spec.kv }, [image]);
  signal.throwIfAborted();
  if (boot.launches.length !== inspector.stages.length ||
      boot.launches.some((v, i) => v.address !== '@' + inspector.stages[i].address)) {
    throw new Error('The linked image does not match the launch directory.');
  }
  session = { inputs, ids: [], boot, opening: text, total: boot.cycles, resumable: false };
  $('total').textContent = fmt(boot.cycles);
}

function display(step, ms) {
  const { ids, opening } = session;
  session.total = step.total;
  session.stages = step.stages;
  $('total').textContent = fmt(step.total);
  if (step.next != null) {
    ids.push(step.next);
    const output = loaded.tokenizer ? loaded.tokenizer.decode(ids) : ' → ' + ids.join(' ');
    $('generated').textContent = output;
    $('story').classList.toggle('long', opening.length + output.length > 100);
    $('produced').textContent = fmt(ids.length);
    $('speed').textContent = (ms / 1000).toFixed(2) + ' s';
    const pos = step.position;
    const title = loaded.tokenizer?.decode([step.next]) ?? String(step.next);
    $('tokens').append(el('button', { type: 'button', title, 'data-pos': pos, onclick: () => inspector.show(pos) }, String(step.next)));
  }
  inspector.add({ ...step, ms });
}

async function finish(signal) {
  const { inputs, ids, boot, total, stages } = session;
  const kv = (await call('tangCache', {})).output;
  const standard = JSON.stringify(inputs) === JSON.stringify(spec.default.inputs) && ids.length === spec.default.count;
  const check = standard ? await matchesBoard(spec.default, ids, total, kv) : { digest: await sha256(kv), match: null };
  signal.throwIfAborted();
  $('kv').textContent = check.digest;
  $('comparison').className = standard ? (check.match ? 'pass' : 'error') : '';
  $('comparison').textContent = standard
    ? (check.match ? 'Board example matches · IDs, cycles and KV' : 'Mismatch with the reference IDs, cycles or KV.')
    : 'KV digest computed · ' + fmt(kv.length) + ' bytes';
  session.resumable = inputs.length - 1 + ids.length < boot.positions && ids.at(-1) !== boot.stop;
  report = {
    image_sha256: spec.image, ir4_sha256: spec.ir4, profile_sha256: spec.profile, input_ids: inputs, output_ids: ids.slice(),
    boot_cycles: boot.cycles, total_cycles: total, total_launches: stages, kv_sha256: check.digest,
    matches_board_example: check.match, launches: inspector.stages.map(s => s.name), steps: inspector.steps,
  };
  $('download').hidden = false;
  const end = ids.at(-1) === boot.stop ? 'End token' : session.resumable ? 'Complete' : 'Position limit';
  status(end, fmt(stages) + ' launches including boot · ' + fmt(inputs.length - 1) + ' prefill · ' + fmt(ids.length) + ' decode', 1);
}

async function run(resume = false) {
  if (controller || !$('request').reportValidity()) return;
  controller = new AbortController();
  const { signal } = controller;
  controls(true);
  try {
    if (!resume) await begin(signal);
    const { boot, inputs, ids } = session;
    session.resumable = false;
    $('comparison').textContent = '';
    $('download').hidden = true;
    $('kv').textContent = 'Running…';
    const first = inspector.steps.length;
    const end = Math.min(boot.positions, inputs.length - 1 + ids.length + $('count').valueAsNumber);
    for (let pos = first; pos < end; pos++) {
      const predict = pos >= inputs.length - 1;
      const title = predict ? 'Decode ' + (ids.length + 1) : 'Prefill ' + (pos + 1) + ' / ' + (inputs.length - 1);
      const length = predict ? boot.launches.length : boot.prefix;
      // The first decode includes launches beyond the end of the prefill map.
      if (length > inspector.size) inspector.show(-1);
      let k = 0;
      const show = cycles => {
        inspector.live(k);
        const stage = inspector.stages[k];
        status(title, stage.name + ' · launch ' + (k + 1) + ' / ' + length + ' · ' + fmt(cycles) + ' step cycles',
          (pos - first + k / length) / (end - first));
      };
      show(0);
      const reply = await call('tangToken', { id: inputs[pos], predict }, [], cycles => {
        if (++k < length && !signal.aborted) show(cycles);
      });
      signal.throwIfAborted();
      display(reply.summary, reply.ms);
      if (reply.summary.next === boot.stop) break;
    }
    await finish(signal);
  } catch (e) {
    if (signal.aborted || e instanceof Stopped) {
      status('Stopped', 'Stopped. Run 8M starts a fresh sequence.');
    } else {
      status('Unable to run', e.message + (loaded ? '' : ' Retry or open local files.'), 0, true);
      if (!loaded) $('files-help').open = true;
    }
    session = null;
    $('kv').textContent = 'No completed run';
  } finally {
    controller = null;
    inspector.live();
    controls(false);
  }
}

async function bytes(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(path + ' returned HTTP ' + response.status);
  return new Uint8Array(await response.arrayBuffer());
}

async function init() {
  if (!globalThis.crypto?.subtle) throw new Error('Open this page over HTTPS or localhost to verify the image.');
  const [json, compressed, wasm] = await Promise.all([bytes('manifest.json'), bytes('tspc.code.gz'), bytes('../tsp_iss_web.wasm')]);
  spec = JSON.parse(new TextDecoder().decode(json));
  code = await gunzip(compressed);
  await verify(code, spec.code, 'TSPC queue text');
  inspector = new Inspector(spec, directory(spec, code));
  sim = await Simulator.load(wasm, new URL('../js/worker.js', import.meta.url));
  $('model-link').href = spec.source + 'pytorch_model.bin';
  $('tokenizer-link').href = spec.source + 'tokenizer.json';
  $('sha').textContent = spec.image;
  $('ir').textContent = spec.ir4;
  $('files').onchange = e => {
    choose(e.target.files);
    e.target.value = '';
  };
  $('choose').onclick = () => $('files').click();
  $('online').onclick = () => {
    const restore = idsOnly();
    local = loaded = null;
    $('label').textContent = 'Story opening';
    $('source').textContent = online;
    $('online').hidden = true;
    if (restore) example();
    else clear();
    status('Ready', 'Choose Run 8M to load the online model.');
  };
  document.addEventListener('dragover', e => e.preventDefault());
  document.addEventListener('drop', e => { e.preventDefault(); choose(e.dataTransfer.files); });
  $('help').onclick = () => { $('files-help').open = true; };
  $('reset').onclick = example;
  $('prompt').oninput = () => { clear(); status('Ready', 'Run 8M starts a new sequence.'); };
  $('request').onsubmit = e => { e.preventDefault(); run(); };
  $('stop').onclick = () => { controller?.abort(); sim.stop(); };
  $('continue').onclick = () => run(true);
  $('download').onclick = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(report) + '\n'], { type: 'application/json' }));
    el('a', { href: url, download: 'tang138k-run.json' }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  $('reset').disabled = $('choose').disabled = $('run').disabled = false;
}

init().catch(e => status('Unable to initialize', e.message, 0, true));

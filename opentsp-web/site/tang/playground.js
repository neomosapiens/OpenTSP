// Linked-image mode of the existing Playground. The chip, streams, slider,
// schedule, memory inspector and utilization panel consume the same Recording
// as an assembled program. Only launch navigation and the source pane differ.
import { $, el, download, gunzip } from '../js/util.js';
import { lowerBound } from '../js/recording.js';
import { verify } from '../js/checkpoint.js';
import { loadFiles } from './image.js';
import { boundaries, directory, role } from './inspect.js';
import { checked, Sequence } from './sequence.js';
import { busAt, fmt, group, Instructions, locate, overall, overview, title } from './cycles.js';

const online = 'First run downloads 114.5 MB from Hugging Face. Your prompt stays here.';
const stageName = (spec, k) => k < 0 ? 'Boot' : spec.roles[k] + k;
const active = (rec, p) => {
  // Land within actual activity when opening a launch. Cycle 0 is always
  // reachable, including the DMA prime before the first issue.
  const at = lowerBound(rec.exec.cycle, p.prime + Math.floor(p.cycles / 2));
  return rec.exec.cycle[at] ?? rec.exec.cycle[0] ?? 0;
};

export class TangPlayground {
  static async load(ui) {
    const [json, code, { summary }] = await Promise.all([
      ui.files.bytes('tang/manifest.json'), ui.files.bytes('tang/tspc.code.gz'), checked(ui.sim, 'tangMachine', {}),
    ]);
    const spec = JSON.parse(new TextDecoder().decode(json));
    const text = await gunzip(code);
    await verify(text, spec.code, 'TSPC queue text');
    return new TangPlayground(ui, spec, code, directory(spec, text), directory(spec, text, true)[0], summary);
  }

  constructor(ui, spec, code, stages, bootStage, { machine, prime }) {
    Object.assign(this, { ui, spec, code, stages, bootStage, machine, prime });
    this.version = 0;
    this.ticket = 0;
  }

  open() {
    document.body.classList.add('tang', 'told');
    $('t8').hidden = $('story').hidden = false;
    $('tab-compare').hidden = true;
    $('speed').options[0].text = 'Launch in 8 s';
    this.speeds = [1000, 10000, 100000].map(n => new Option(fmt(n) + ' cycles/s', n));
    $('speed').append(...this.speeds);
    this.instructions = new Instructions(this.ui.jump);
    this.resize = new ResizeObserver(() => {
      if (this.seq) overview(this.seq.steps, this.seq.total);
      this.instructions.recenter();
    });
    this.resize.observe($('t8-overview'));
    this.resize.observe($('t8-window'));
    $('t8-request').onsubmit = e => { e.preventDefault(); this.run(); };
    $('t8-walk').onclick = () => this.run('walk');
    $('t8-choose').onclick = () => $('t8-files').click();
    $('t8-files').onchange = e => {
      this.choose(e.target.files);
      e.target.value = '';
    };
    $('t8-prompt').oninput = () => {
      if (!this.seq) this.story();
      else this.controls();
    };
    $('t8-online').onclick = () => this.choose(null);
    $('t8-reset').onclick = () => this.reset(true);
    $('t8-new').onclick = () => this.reset();
    $('t8-more').onclick = () => this.run('more');
    $('t8-live').onclick = () => this.follow();
    for (const id of ['t8-step', 't8-launch', 't8-arch', 'cycle']) {
      $(id).onfocus = () => { if (this.live) this.hold(); };
    }
    $('t8-step').onchange = e => this.seek(this.seq.steps[+e.target.value].first, +e.target.value ? 'active' : 0);
    $('t8-launch').onchange = e => this.seek(+e.target.value);
    $('t8-prev').onclick = () => this.move(-1);
    $('t8-next').onclick = () => this.move(1);
    $('t8-head').onclick = () => {
      const step = this.current.step.projection != null ? this.current.step : this.seq.steps.findLast(s => s.projection != null);
      if (step) this.seek(step.projection);
    };
    $('t8-arch').onchange = e => {
      const value = Math.max(0, Math.min(this.seq.total, Math.round(+e.target.value) || 0));
      e.target.value = value;
      this.seek(...locate(this.seq.pages, value));
    };
    $('t8-all').oninput = e => this.seek(...locate(this.seq.pages, +e.target.value));
    $('t8-all').onpointermove = e => {
      const { width, left } = e.target.getBoundingClientRect();
      const [index, t] = locate(this.seq.pages, Math.round((e.clientX - left) * this.seq.total / width));
      const p = this.seq.pages[index];
      e.target.title = p.step.name + ' · ' + stageName(this.spec, p.k) + ' · cycle ' + t;
    };
    $('t8-code').onclick = () => this.codeView($('t8-iq').hidden);
    $('t8-queue').onchange = () => this.words();
    $('t8-layers').replaceChildren(...boundaries.slice(0, -1).map((k, i) =>
      el('button', { title: title(k), onclick: () => this.seek(this.current.step.first + k) }, i === 8 ? 'Head' : i + 1)));
    this.reset(true);
  }

  dispose() {
    this.cancel();
    this.resize.disconnect();
    $('cycle').onfocus = null;
    $('run').disabled = false;
    $('run').title = 'Ctrl+Enter or ⌘+Enter';
    $('play').removeAttribute('title');
    // Release both the large WASM heap and the linked image on leaving this example.
    this.ui.sim.stop(true);
    this.seq = this.loaded = this.local = this.current = this.rec = this.instructions.rec = this.dma = null;
    $('t8').hidden = $('t8-nav').hidden = true;
    $('tab-compare').hidden = false;
    for (const option of this.speeds) option.remove();
    $('speed').options[0].text = 'Whole run in 8 s';
    for (const id of ['t8-step', 't8-launch', 't8-list', 't8-words', 't8-layers', 'choices']) $(id).replaceChildren();
    document.body.classList.remove('tang', 'told');
  }

  cancel() {
    this.version++;
    this.hold();
    this.controller?.abort();
    this.controller = null;
    this.wantPause = this.paused = this.single = false;
  }

  choose(files) {
    if (this.controller || (files && !files.length)) return;
    const was = this.idsOnly;
    this.local = files ? Array.from(files) : null;
    this.loaded = null;
    this.idsOnly = !!(this.local?.some(f => f.name === 'image.bin') && !this.local.some(f => f.name === 'tokenizer.json'));
    this.reset(!!was !== this.idsOnly);
  }

  reset(example = false) {
    this.cancel();
    if (this.seq) this.ui.sim.stop(true);
    this.seq = this.current = this.rec = this.instructions.rec = this.dma = null;
    for (const id of ['t8-name', 't8-caption', 't8-bus', 't8-total']) $(id).textContent = '';
    $('t8-words').replaceChildren();
    $('t8-queue').replaceChildren();
    this.shownSteps = this.shownIds = 0;
    this.pendingTrace = null;
    this.ui.clear(this.machine);
    if (example) {
      $('t8-prompt').value = this.idsOnly ? this.spec.default.inputs.join(' ') : this.spec.default.prompt;
      $('t8-count').value = this.spec.default.count;
    }
    $('t8-prompt-label').textContent = this.idsOnly ? 'Input token IDs' : 'Opening';
    $('t8-online').hidden = !this.local;
    $('t8-source').textContent = this.loaded ? 'Verified image.bin cached in this tab.' :
      this.local ? this.local.map(f => f.name).join(' + ') : online;
    $('t8-settings').open = true;
    $('t8-intro').hidden = false;
    $('t8-nav').hidden = $('t8-inspector').hidden = true;
    for (const id of ['t8-step', 't8-launch', 't8-list', 'choices']) $(id).replaceChildren();
    $('pane-results').replaceChildren(el('p', { class: 'quiet' }, 'Run the binary or step through boot to inspect a launch.'));
    this.story();
    this.controls();
    this.status('Ready to run', 'Step starts at boot cycle 0. Run 8M follows live execution.');
  }

  status(line, detail, error = false) {
    $('t8-progress').textContent = $('t8-progress').title = detail;
    $('t8-progress').classList.toggle('error', error);
    this.ui.status(line, detail, error ? 'bad' : '');
  }

  controls() {
    const busy = !!this.controller;
    const booting = busy && !this.seq;
    $('run').textContent = booting ? 'Cancel' : busy ? 'Pause' : this.paused ? 'Resume' : 'Run 8M';
    $('run').disabled = !!this.single || !!this.wantPause;
    $('run').title = booting ? 'Cancel loading' : busy ? 'Pause the sequencer after the current batch' :
      this.paused ? 'Resume generation and follow live execution' : 'Start a new sequence';
    $('play').title = this.live ? 'Hold the view while the sequencer continues' : 'Play or pause the ISS trace';
    for (const id of ['t8-start', 't8-walk', 't8-reset', 't8-prompt', 't8-choose', 't8-online']) {
      $(id).disabled = busy || this.paused || this.single;
    }
    $('t8-count').disabled = busy || this.paused;
    $('t8-new').disabled = busy || this.single;
    $('t8-more').hidden = busy || !this.seq?.done || this.seq.ended || this.seq.text !== $('t8-prompt').value;
    $('t8-live').classList.toggle('following', !!this.live);
    $('t8-live').textContent = this.live ? 'Live' : busy ? 'Go live' : 'Latest';
    $('t8-live').title = this.live ? 'Hold this launch while generation continues' : 'Show the most recent launch';
  }

  story() {
    const { text, ids } = this.seq ?? { text: $('t8-prompt').value, ids: [] };
    const tokenizer = this.loaded?.tokenizer;
    const continuation = tokenizer ? tokenizer.decode(ids) : ids.length ? ' → ' + ids.join(' ') : '';
    $('tale').title = text + continuation;
    $('tale').replaceChildren(text, el('b', {}, continuation));
    if (ids.length <= this.shownIds) return;
    this.shownIds = ids.length;
    const step = this.seq.steps.at(-1);
    const next = ids.at(-1);
    const piece = tokenizer ? tokenizer.decode([next]) : 'ID ' + next;
    $('choices').append(el('li', {}, el('button', {
      title: step.name + ' · ' + piece + ' · inspect LM head', 'data-id': next,
      onclick: () => this.seek(step.projection ?? step.last),
    }, piece, el('span', {}, next))));
    $('choices').scrollLeft = $('choices').scrollWidth;
  }

  start() {
    if (this.controller) {
      if (!this.seq) return this.controller.abort();
      this.wantPause = true;
      this.controls();
      return;
    }
    this.run(this.paused ? 'resume' : 'new');
  }

  async begin(signal) {
    this.status('Loading TinyStories-8M', 'Checking the program and model files…');
    const update = (name, at, size) => {
      if (signal.aborted) return;
      const progress = size ? ' · ' + (at / 1e6).toFixed(1) + ' / ' + (size / 1e6).toFixed(1) + ' MB' : '…';
      this.status('Loading TinyStories-8M', name + progress);
    };
    this.loaded ??= await loadFiles(this.spec, this.local, signal, update, () => this.code);
    signal.throwIfAborted();
    $('t8-source').textContent = 'Verified image.bin · ' + fmt(this.spec.bytes) + ' bytes · cached here';
    this.status('Starting the ISS', 'Booting the linked TSPC image…');
    const seq = await Sequence.boot(this.ui.sim, this.spec, this.stages, this.prime, this.loaded, $('t8-prompt').value);
    signal.throwIfAborted();
    this.seq = seq;
    this.story();
    this.ui.count(seq.total, 1);
    $('t8-settings').open = false;
    $('t8-intro').hidden = true;
    $('t8-nav').hidden = $('t8-inspector').hidden = false;
    this.controls();
    this.progress();
    const boot = await seq.trace(0);
    signal.throwIfAborted();
    if (this.live || !this.current) this.present(boot, 0);
  }

  async run(mode = 'new') {
    if (this.controller || this.single || !$('t8-request').reportValidity()) return;
    const fresh = mode === 'new' || mode === 'walk';
    if (fresh) this.reset();
    this.hold();
    const epoch = this.version;
    this.controller = new AbortController();
    const { signal } = this.controller;
    this.live = mode !== 'walk';
    this.paused = this.wantPause = false;
    this.controls();
    try {
      if (fresh) await this.begin(signal);
      const s = this.seq;
      if (mode !== 'resume') s.target = s.ids.length + $('t8-count').valueAsNumber;
      s.check = null;
      let due = 0;
      while (!s.done && !this.wantPause && mode !== 'walk') {
        // Never let queued tables accumulate behind rendering. At full speed
        // the display follows the ISS, with every skipped launch still seekable.
        const capture = this.live && (performance.now() >= due || s.k === 0);
        const ticket = this.ticket;
        const reply = await s.advance(capture);
        signal.throwIfAborted();
        this.accept(reply);
        if (capture && ticket === this.ticket && this.live) {
          this.present(reply, 'live');
          due = performance.now() + 180;
        }
      }
      this.paused = !s.done;
      if (this.paused) {
        this.status('Sequencer paused', 'Play or step through launches. Resume continues generation.');
      }
      if (this.live && this.current !== s.pages.at(-1)) {
        const ticket = this.ticket;
        const reply = await s.trace(s.pages.length - 1);
        if (this.live && ticket === this.ticket) this.present(reply, 'active');
      }
      if (s.done) await this.finish(s, signal);
    } catch (e) {
      if (this.version !== epoch) return;
      this.paused = false;
      if (!this.seq) $('t8-settings').open = true;
      if (signal.aborted) this.status('Stopped', 'Run 8M to start again.');
      else this.status('Could not run the binary', e.message, true);
    } finally {
      if (this.version === epoch) {
        this.controller = null;
        this.wantPause = false;
        if (this.live) this.hold();
        this.controls();
        this.navigation();
        this.results();
      }
    }
  }

  accept(reply) {
    this.ui.count(reply.summary.cycles, reply.summary.rows.length);
    this.progress();
    if (reply.summary.next != null) this.story();
    const step = this.seq.steps.at(-1);
    this.status(step.name + ' · ' + fmt(this.seq.total) + ' cycles',
      step.name + ' · launch ' + (step.last - step.first + 1) + ' / ' + step.length + ' · ' + this.seq.ids.length + ' generated');
  }

  async finish(s, signal) {
    const check = await s.verify();
    if (signal?.aborted || this.seq !== s) return;
    const match = check.match === null ? 'KV digest in Results' :
      check.match ? 'Board example matches · IDs, cycles and KV' : 'Board example mismatch';
    this.status(fmt(s.total) + ' cycles · ' + fmt(s.pages.length) + ' launches', match, check.match === false);
    this.results();
  }

  // Holding the view releases the live cursor. It does not roll the sequencer
  // back or cancel useful work. The header Pause button stops the sequencer.
  hold() {
    this.ticket++;
    cancelAnimationFrame(this.animation);
    const wasLive = this.live;
    this.live = false;
    this.ui.pause();
    if (wasLive && this.current) this.ui.goto(this.time);
    this.controls();
  }

  get hasNext() {
    return this.current && (this.current.index < this.seq.pages.length - 1 || this.paused);
  }

  async follow() {
    if (this.live) return this.ui.jump(this.time);
    const p = this.current;
    this.hold();
    if (!p || !this.seq || this.single) return;
    if (!this.controller) return this.seek(this.seq.pages.length - 1);
    this.live = true;
    this.controls();
  }

  async seek(index, at = 'active', autoplay = false) {
    const s = this.seq;
    if (!s || index < 0 || index > s.pages.length || this.single) return;
    this.hold();
    const ticket = this.ticket;
    try {
      if (index === s.pages.length) {
        if (!this.paused || s.done || this.controller) return;
        this.single = true;
        this.controls();
        // Step at the frontier executes exactly one further launch with the tap attached.
        const reply = await s.advance(true);
        if (s !== this.seq) return;
        this.accept(reply);
        if (s.done) {
          this.paused = false;
          await this.finish(s);
        } else this.status('Sequencer paused', 'Step through this launch or resume generation.');
        if (ticket === this.ticket) this.present(reply, at, autoplay);
      } else if (index === this.current?.index) {
        this.ui.goto(this.localCycle(at));
        if (autoplay) this.ui.play();
      } else {
        // Dragging over many LM chunks must not enqueue a 15 MB reply for
        // every pointer event. Only the latest request follows the in-flight one.
        if (this.pendingTrace) await this.pendingTrace.catch(() => {});
        if (ticket !== this.ticket) return;
        const pending = this.pendingTrace = s.trace(index);
        try {
          const reply = await pending;
          if (ticket === this.ticket) this.present(reply, at, autoplay);
        } finally {
          if (pending === this.pendingTrace) this.pendingTrace = null;
        }
      }
    } catch (e) {
      if (ticket === this.ticket) this.status('Unable to show this launch', e.message, true);
    } finally {
      if (s === this.seq && this.single) {
        this.single = false;
        this.controls();
        this.navigation();
      }
    }
  }

  move(by, at = 'active', autoplay = false) {
    if (!this.current) return;
    const next = this.current.index + by;
    if (next < 0 || (next >= this.seq.pages.length && !this.paused)) return;
    return this.seek(next, at, autoplay);
  }

  localCycle(at) {
    if (at === 'end') return this.rec.last;
    if (at === 'active' || (at === 'live' && matchMedia('(prefers-reduced-motion: reduce)').matches)) {
      if (this.spec.roles[this.current.k] === 'index') {
        const sent = this.dma.find(v => (v & 3) === 2);
        if (sent != null) return sent >>> 2;
      }
      return active(this.rec, this.current);
    }
    if (at === 'live') return this.current.prime;
    return at;
  }

  present(reply, at, autoplay = false) {
    cancelAnimationFrame(this.animation);
    this.ui.pause();
    const { summary: s, tables, output } = reply;
    this.current = this.seq.pages[s.launch];
    this.dma = new Uint32Array(output.buffer, output.byteOffset, output.byteLength / 4);
    this.ui.present({ ...s, machine: this.machine, prime: this.current.prime }, tables, at);
    this.results();
    if (autoplay) this.ui.play();
    else if (at === 'live' && this.live && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      const page = this.current;
      const start = performance.now();
      const tick = now => {
        if (!this.live || page !== this.current) return;
        const part = Math.min(1, Math.max(0, (now - start) / 180));
        const t = page.prime + Math.floor(page.cycles * part);
        if (t !== this.time) this.ui.goto(t);
        if (part < 1) this.animation = requestAnimationFrame(tick);
      };
      this.animation = requestAnimationFrame(tick);
    }
  }

  // Called by the same renderer as the source editor, before displaying a cycle.
  attach(rec, colors, at) {
    this.rec = rec;
    this.instructions.show(rec, colors);
    const p = this.current;
    this.initial = p.k < 0 ? this.bootStage : this.stages[p.k];
    $('t8-name').textContent = $('t8-name').title = title(p.k) + (p.k < 0 ? '' : ' · ' + stageName(this.spec, p.k));
    $('t8-caption').textContent = (role[this.spec.roles[p.k]] ?? 'Initialization') + ' · ' + fmt(rec.exec.count) + ' ops';
    $('t8-queue').replaceChildren(...Array.from(this.initial.queues, ([q, w]) =>
      new Option(this.spec.queues[q] + ' · ' + w.length + ' words', q)));
    this.codeView(!$('t8-iq').hidden);
    this.navigation();
    return this.localCycle(at);
  }

  codeView(words) {
    $('t8-code').textContent = words ? 'Instructions' : 'Queue words';
    $('t8-trace').hidden = words;
    $('t8-iq').hidden = !words;
    if (words) this.words();
    else this.instructions.draw();
  }

  words() {
    const ws = this.initial.queues.get(+$('t8-queue').value) ?? [];
    $('t8-words').textContent = ws.map((v, i) => (i * 4).toString(16).padStart(4, '0') + '    ' + v.toString(16).padStart(8, '0')).join('\n');
  }

  frame(t) {
    this.time = t;
    const p = this.current;
    const at = overall(p, t);
    $('t8-all').value = at;
    if (document.activeElement !== $('t8-arch')) $('t8-arch').value = at;
    if (this.live) $('play').textContent = 'Hold';
    this.instructions.goto(t);
    const { io, stores, dispatched } = busAt(this.rec, this.dma, t);
    const label = t < p.prime ? 'Prime ' + (t + 1) + '/' + p.prime : 'ISS ' + fmt(t);
    const fields = [label, ...io];
    if (dispatched.length) fields.push(dispatched.length + ' dispatched');
    if (stores.length) fields.push(stores.length + ' SRAM writes');
    fields.push(this.rec.written(t).length + ' stream writes');
    $('t8-bus').textContent = fields.join(' · ');
    $('t8-bus').title = [...fields, ...dispatched, ...stores].join('\n');
    return [...io, ...stores.map(place => 'Write ' + place), ...dispatched.map(q => 'Dispatch ' + q)];
  }

  progress() {
    const s = this.seq;
    for (let k = this.shownSteps; k < s.steps.length; k++) {
      const step = s.steps[k];
      $('t8-step').add(new Option(step.name + (step.input == null ? '' : ' · ' + step.input), k));
    }
    this.shownSteps = s.steps.length;
    const step = s.steps.at(-1);
    if (step.output != null) $('t8-step').options[step.number].text = step.name + ' → ' + step.output;
    $('t8-all').max = $('t8-arch').max = s.total;
    $('t8-total').textContent = '/ ' + fmt(s.total);
    overview(s.steps, s.total);
    this.navigation();
  }

  navigation() {
    if (!this.current || !this.seq) return;
    const p = this.current;
    const { step } = p;
    const menu = $('t8-launch');
    if (menu.firstChild?.value !== String(step.first)) menu.replaceChildren();
    for (let i = step.first + menu.length; i <= step.last; i++) {
      const { k, cycles } = this.seq.pages[i];
      menu.add(new Option(stageName(this.spec, k) + ' · ' + fmt(cycles), i));
    }
    const active = $('choices').querySelector('[aria-current]');
    if (active) active.removeAttribute('aria-current');
    if (step.predict) $('choices').querySelectorAll('button')[step.number - this.seq.inputs.length]?.setAttribute('aria-current', 'true');
    $('t8-step').value = step.number;
    menu.value = p.index;
    $('t8-prev').disabled = p.index === 0;
    $('t8-next').disabled = p.index === this.seq.pages.length - 1 && !this.paused;
    $('t8-head').disabled = !this.seq.steps.some(s => s.projection != null);
    const layer = group(p.k);
    for (const [i, b] of Array.from($('t8-layers').children).entries()) {
      b.disabled = p.k < 0 || step.first + boundaries[i] > step.last;
      b.setAttribute('aria-pressed', i === layer);
    }
  }

  results() {
    if (!this.rec || !this.seq) return;
    const s = this.seq, p = this.current;
    const { executed, stream_writes, memory_writes, dispatches } = this.rec.summary.recording.counts;
    const detail = (key, value) => el('div', {}, el('dt', {}, key), el('dd', {}, value));
    $('pane-results').replaceChildren(
      el('h3', {}, p.step.name + ' · ' + stageName(this.spec, p.k) + ' · launch #' + p.index),
      el('dl', { class: 't8-report' },
        detail('Architectural range', fmt(p.base) + ' → ' + fmt(p.base + p.cycles)),
        detail('ISS cycle range', '0 → ' + fmt(this.rec.last)),
        detail('FIFO prime', fmt(p.prime) + ' ticks'),
        detail('Instructions', fmt(executed)),
        detail('Dispatches', fmt(dispatches)),
        detail('Stream writes', fmt(stream_writes)),
        detail('SRAM writes', fmt(memory_writes)),
        detail('DDR vectors in / out', fmt(p.read) + ' / ' + fmt(p.written))),
      el('p', { class: 'quiet' }, 'The upper slider covers the whole sequence. Blue marks prefill, violet marks decode and amber marks the vocabulary projection and selection. The lower slider covers one ISS launch, including FIFO prime. Only the cycles after prime contribute to Overall.'),
      el('p', { class: 'quiet' }, 'The chip, utilization, memory and schedule show this launch. SRAM survives the restart. These are architectural events from the ISS. FPGA clock ticks and physical routing are outside this view.'),
      el('h3', {}, 'Linked TSPC program'),
      el('p', { class: 't8-transcript' }, $('tale').title),
      el('p', {}, 'Input IDs · ' + s.inputs.join(' ')), el('p', {}, 'Output IDs · ' + (s.ids.join(' ') || '—')),
      el('p', { class: 't8-hash' }, 'image.bin SHA-256 · ' + this.spec.image),
      el('p', { class: 't8-hash' }, 'KV SHA-256 · ' + (s.check?.digest ?? 'Available after generation')),
      s.check ? el('button', { onclick: () => download('tang138k-sequence.json', JSON.stringify(s.report(), null, 2), 'application/json') }, 'Save launch report') : null);
  }
}

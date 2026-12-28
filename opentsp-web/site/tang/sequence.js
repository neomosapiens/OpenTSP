// Only the WASM sequencer supplies launch counters, predictions and KV. The
// timeline indexes those results and never runs a model operation in JavaScript.
import { sha256 } from '../js/checkpoint.js';
import { inputsFor, matchesBoard } from './image.js';

export async function checked(sim, op, head, files = []) {
  const reply = await sim.call(op, head, files);
  if (!reply.summary.ok) throw new Error(reply.summary.error?.message ?? 'The ISS rejected the request.');
  return reply;
}

export class Sequence {
  static async boot(sim, spec, stages, prime, loaded, text) {
    const inputs = inputsFor(loaded.tokenizer, text);
    const { summary: boot } = await checked(sim, 'tangImage', { kv: spec.kv, history: true }, [loaded.image]);
    if (boot.launches.length !== stages.length ||
        boot.launches.some((v, i) => v.address !== '@' + stages[i].address)) {
      throw new Error('The linked image does not match the launch directory.');
    }
    return new Sequence(sim, spec, boot, prime, inputs, text);
  }

  constructor(sim, spec, boot, prime, inputs, text) {
    Object.assign(this, { sim, spec, boot, prime, inputs, text });
    this.pages = [];
    this.steps = [];
    this.ids = [];
    this.total = this.position = this.k = 0;
    this.add({ name: 'Boot', base: 0, first: 0, length: 1, cycles: 0 }, -1, boot);
  }

  get ended() {
    return this.ids.at(-1) === this.boot.stop || this.position >= this.boot.positions;
  }

  get done() {
    return this.ended || this.ids.length >= this.target;
  }

  add(step, k, { cycles, read, written, dispatch }) {
    if (step.first === this.pages.length) {
      step.number = this.steps.length;
      this.steps.push(step);
    }
    const role = this.spec.roles[k];
    if (role === 'rank' || role === 'contract') step.head ??= this.total;
    if (role === 'contract') step.projection ??= this.pages.length;
    const page = {
      index: this.pages.length, step, k, base: this.total, cycles, read, written,
      prime: Math.min(this.prime, read), dispatches: dispatch?.reduce((n, [, count]) => n + count, 0),
    };
    this.pages.push(page);
    this.total += cycles;
    step.cycles += cycles;
    step.last = page.index;
  }

  async advance(capture) {
    if (this.done) throw new Error('The sequence is complete.');
    const predict = this.position >= this.inputs.length - 1;
    const head = this.k ? {} : { id: this.inputs[this.position], predict };
    // Yield often even when the renderer is busy. A captured call always returns
    // exactly one complete launch, regardless of the length of its instruction loops.
    const reply = await checked(this.sim, 'tangAdvance', { ...head, capture, budget: 16384 });
    const s = reply.summary;
    if (s.position !== this.position || s.start !== this.k || !s.rows.length ||
        s.stages !== this.pages.length + s.rows.length || (capture && s.launch !== this.pages.length)) {
      throw new Error('Non-contiguous sequence of ISS launches.');
    }
    const step = this.k ? this.steps.at(-1) : {
      name: predict ? 'Decode ' + (this.ids.length + 1) : 'Prefill ' + (this.position + 1),
      input: s.input, predict, position: this.position, base: this.total, first: this.pages.length, cycles: 0,
      length: predict ? this.boot.launches.length : this.boot.prefix,
    };
    for (const row of s.rows) this.add(step, this.k++, row);
    if (s.total !== this.total || s.complete !== (this.k === step.length)) throw new Error('Inconsistent ISS counters.');
    if (s.complete) {
      this.position++;
      this.k = 0;
      if (s.next != null) {
        step.output = s.next;
        this.ids.push(s.next);
      }
    }
    return reply;
  }

  async trace(index) {
    const reply = await checked(this.sim, 'tangTrace', { launch: index });
    const s = reply.summary;
    const p = this.pages[index];
    if (s.launch !== index || s.last_cycle !== p.cycles + p.prime ||
        (p.dispatches != null && p.dispatches !== s.recording.counts.dispatches)) {
      throw new Error('Trace and sequencer disagree at launch ' + index + '.');
    }
    return reply;
  }

  async verify() {
    const { output } = await checked(this.sim, 'tangCache', {});
    const ref = this.spec.default;
    const standard = JSON.stringify(this.inputs) === JSON.stringify(ref.inputs) && this.ids.length === ref.count;
    this.check = standard ? await matchesBoard(ref, this.ids, this.total, output) : { digest: await sha256(output), match: null };
    return this.check;
  }

  report() {
    return {
      image_sha256: this.spec.image, ir4_sha256: this.spec.ir4, profile_sha256: this.spec.profile,
      input_ids: this.inputs, output_ids: this.ids, total_cycles: this.total, total_launches: this.pages.length,
      kv_sha256: this.check?.digest, matches_board_example: this.check?.match,
      steps: this.steps,
      launches: this.pages.map(({ step, ...row }) => ({ step: step.number, ...row })),
    };
  }
}

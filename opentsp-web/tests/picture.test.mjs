// What the page draws against what the simulator did: a memory slice that stores a stream takes the value that passes it, so
// the vector stored in a cycle must be the one the page shows at that slice, on that stream, in that cycle.
import assert from 'node:assert/strict';
import test from 'node:test';
import { Recording } from '../site/js/recording.js';
import { Module, browser, cases } from './harness.mjs';

const TABLES = 6;

/** The plain writes of a recorded run as {slice, row, stream, cycle, gap, stored}; a write that was refused stored nothing. */
function* writes(r) {
  const { memory, exec, texts } = r;
  const stored = new Map();
  for (let i = 0; i < memory.count; i++) stored.set(`${memory.time[i] - 1} ${memory.slice[i]} ${memory.addr[i]}`, memory.value[i]);
  const reads = new Map(r.machine.queues.map(q => [q.id, q.read]));
  for (let i = 0; i < exec.count; i++) {
    const [, addr, side, stream] = /^write 0x([0-9a-f]+), ([EW]):(\d+)(?:,|$)/.exec(texts[exec.text[i]]) ?? [];
    if (!addr) continue;
    const [cycle, slice, row] = [exec.cycle[i], exec.queue[i], 'EW'.indexOf(side)];
    const value = stored.get(`${cycle} ${slice} ${parseInt(addr, 16)}`);
    if (value !== undefined) yield { slice, row, stream: Number(stream), cycle, gap: reads.get(slice)[row], stored: value };
  }
}

/** Does the picture of cycle `t` have the stored vector where the slice reads? */
function drawn(r, w, t) {
  const v = r.flowing(t).find(x => x.row === w.row && x.stream === w.stream && x.gap === w.gap);
  return v !== undefined && Buffer.compare(r.bytes(v.value), r.bytes(w.stored)) === 0;
}

test('every stored vector is drawn at its slice in the cycle it is stored, and not a cycle earlier', () => {
  const m = new Module();
  const wrong = [];
  const count = { stored: 0, early: 0 };
  for (const c of cases().filter(x => !x.json.expect.asm_error)) {
    const { summary } = browser(m, c);
    const r = new Recording(summary, Array.from({ length: TABLES }, (_, k) => m.result(k)));
    for (const w of writes(r)) {
      count.stored++;
      if (!drawn(r, w, w.cycle)) wrong.push(`${c.json.program}: slice ${w.slice}, cycle ${w.cycle}`);
      if (drawn(r, w, w.cycle - 1)) count.early++;
    }
  }
  assert.deepEqual(wrong, []);
  assert(count.stored > 20_000, `only ${count.stored} vectors compared`);
  // the control: equal vectors in a row do look right a cycle early, most do not
  assert(count.early < count.stored / 2, `${count.early} of ${count.stored} also fit a cycle early`);
});

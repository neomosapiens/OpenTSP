// Record the run that the chip at the top of the homepage plays, into site/run.json:
//
//   node opentsp-site/record.mjs
//
// It runs one transformer block of tests/programs on the WebAssembly simulator of the playground (`just web-build`) and keeps where
// values are and which units act, not the values themselves. tests/site.test.mjs checks that the file is current.
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Module, browser, cases } from '../opentsp-web/tests/harness.mjs';
import { blocks, position } from '../opentsp-web/site/js/chip.js';
import { Recording } from '../opentsp-web/site/js/recording.js';

export const PROGRAM = 'model/ts_block_p15.ref';
export const file = fileURLToPath(new URL('site/run.json', import.meta.url));
const NAMES = { MXM: 'Matrix', SXM: 'Switch', MEM: 'Memory', VXM: 'Vector' };

/** The simulator's own recording of the program, and its source. */
export function simulate() {
  const m = new Module();
  const c = cases().find(c => c.path.endsWith(`${PROGRAM}.case.json`));
  const { summary } = browser(m, c);
  return { recording: new Recording(summary, Array.from({ length: 6 }, (_, kind) => m.result(kind))), source: String(c.source) };
}

/** What the page needs of it (site/chip.js says how the lists are read). */
export function reduce({ recording: r, source }) {
  const n = r.machine.registers;
  // As in the playground, a picture shows the stream registers at the start of a cycle: a value written at a gap is in the next
  // register one cycle later. It moves on until it leaves the chip or a later write takes its place on the way.
  const lanes = new Map();
  for (let i = 0; i < r.stream.count; i++) {
    const [row, stream, gap, cycle] = [r.stream.row[i], r.stream.stream[i], r.stream.gap[i], r.stream.cycle[i]];
    const key = `${row} ${stream} ${gap - cycle}`;
    if (!lanes.has(key)) lanes.set(key, []);
    lanes.get(key).push({ row, stream, gap, cycle });
  }
  const values = [...lanes.values()].flatMap(lane => {
    lane.sort((a, b) => a.cycle - b.cycle);
    return lane.map((v, i) => {
      const gone = i + 1 < lane.length ? lane[i + 1].cycle : v.cycle + n - 1 - v.gap; // the last cycle in which it is seen
      return [v.cycle + 1, v.row * 32 + v.stream, position(v.row, v.gap + 1, n), gone - v.cycle - 1];
    });
  });
  const queues = new Map(r.machine.queues.map(q => [q.id, q]));
  const acts = new Map();
  for (let i = 0; i < r.exec.count; i++) {
    const q = queues.get(r.exec.queue[i]);
    if (!q) continue;
    const row = [0, 1].find(row => (q.read[row] ?? q.write[row]) !== null);
    const act = [r.exec.cycle[i], position(row, q.read[row] ?? q.write[row], n)];
    acts.set(`${act}`, act);
  }
  const order = (a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
  return {
    program: PROGRAM,
    last: r.last,
    registers: n,
    units: blocks(r.machine).map(b => [NAMES[b.name.split(' ')[0]], b.from, b.to]),
    stages: [...source.matchAll(/^; stage @cycle=(\d+): (.+)$/gm)].map(m => [+m[1], m[2]]),
    values: values.filter(v => v[3] >= 0).sort(order),
    acts: [...acts.values()].sort(order),
  };
}

export const text = run => `${JSON.stringify(run)}\n`;

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  writeFileSync(file, text(reduce(simulate())));
  console.log(file);
}

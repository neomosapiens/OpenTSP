// Runs the simulator away from the page, so that a long program never blocks it. A classic script without imports: the
// page sends the compiled module first, then one message per call.
'use strict';
const TABLES = 6;
const SUMMARY = 16, OUTPUT = 17, INPUT = 18, PANIC = 19;
const RUN = 1, OBJECT = 3, TANG_TOKEN = 5, TANG_CACHE = 6, TANG_ADVANCE = 7, TANG_TRACE = 8;

let module = null;
let instance = null;
let current = 0;

/** The first and the last report of a run enclose the simulation: assembling and copying are not in it. */
let clock = null;
function progress(cycle) {
  const now = performance.now();
  clock ??= { began: now };
  clock.ms = now - clock.began;
  if (cycle) postMessage({ id: current, cycle, ms: clock.ms });
}
const imports = { env: { tsp_progress: progress } };

function result(kind) {
  const x = instance.exports;
  const at = x.tsp_result(kind);
  const len = x.tsp_result_len();
  return new Uint8Array(x.memory.buffer, at, len).slice();
}

function call(op, args) {
  // the main thread may not instantiate a module of this size synchronously, a worker may
  instance ??= new WebAssembly.Instance(module, imports);
  const x = instance.exports;
  for (const bytes of args) {
    const at = x.tsp_alloc(bytes.length);
    new Uint8Array(x.memory.buffer, at, bytes.length).set(bytes);
    x.tsp_arg(at, bytes.length);
  }
  clock = null;
  x.tsp_call(op);
  const reply = { summary: JSON.parse(new TextDecoder().decode(result(SUMMARY))) };
  if (op === RUN || op === OBJECT || op === TANG_CACHE) reply.output = result(OUTPUT);
  if (op === TANG_TOKEN || op === TANG_ADVANCE) reply.ms = clock?.ms;
  if ((op === TANG_TRACE || op === TANG_ADVANCE) && reply.summary.recording) {
    reply.output = result(OUTPUT);
    reply.tables = Array.from({ length: TABLES }, (_, k) => result(k));
  }
  if (op === RUN) {
    reply.input = result(INPUT);
    reply.ms = clock?.ms;
    if (reply.summary.ok) reply.tables = Array.from({ length: TABLES }, (_, k) => result(k));
  }
  return reply;
}

onmessage = ({ data }) => {
  if (data.module) {
    module = data.module;
    return;
  }
  current = data.id;
  try {
    const reply = call(data.op, data.args);
    const move = [reply.output, reply.input, ...(reply.tables ?? [])].filter(Boolean).map(b => b.buffer);
    postMessage({ id: data.id, reply }, move);
  } catch (e) {
    // a trap: the module holds the panic's message, and its state is not to be used again
    let message = String(e);
    try {
      message = new TextDecoder().decode(result(PANIC)) || message;
    } catch {}
    instance = null;
    postMessage({ id: data.id, error: message });
  }
};

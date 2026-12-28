// What the tests of the built site share: the simulator module without a browser, and the program cases.
import { spawn } from 'node:child_process';
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
export const site = resolve(process.env.OPENTSP_WEB ?? join(root, 'target/web'));

const OPS = { check: 0, run: 1, open: 2, object: 3, tangImage: 4, tangToken: 5, tangCache: 6, tangAdvance: 7, tangTrace: 8, tangMachine: 9 };
const module = new WebAssembly.Module(readFileSync(join(site, 'tsp_iss_web.wasm')));

/** The module behind the interface of `abi.rs`, as `site/js/worker.js` drives it. */
export class Module {
  constructor() {
    this.x = new WebAssembly.Instance(module, { env: { tsp_progress() {} } }).exports;
  }

  result(kind) {
    const at = this.x.tsp_result(kind);
    return Buffer.from(new Uint8Array(this.x.memory.buffer, at, this.x.tsp_result_len()));
  }

  call(op, head, files = []) {
    for (const bytes of [Buffer.from(JSON.stringify(head)), ...files]) {
      const at = this.x.tsp_alloc(bytes.length);
      new Uint8Array(this.x.memory.buffer, at, bytes.length).set(bytes);
      this.x.tsp_arg(at, bytes.length);
    }
    try {
      this.x.tsp_call(OPS[op]);
    } catch (e) {
      throw new Error(`${e.message}: ${this.result(19)}`);
    }
    return { summary: JSON.parse(this.result(16)), output: this.result(17), input: this.result(18) };
  }
}

/** The program cases of tests/programs. */
export function cases() {
  const base = join(root, 'tests/programs');
  return readdirSync(base, { withFileTypes: true })
    .filter(d => d.isDirectory())
    .flatMap(d => readdirSync(join(base, d.name)).filter(f => f.endsWith('.case.json')).map(f => join(base, d.name, f)))
    .sort()
    .map(path => ({ path, bytes: readFileSync(path) }))
    .map(c => ({ ...c, json: JSON.parse(c.bytes) }))
    .map(c => ({ ...c, source: readFileSync(join(dirname(c.path), c.json.program)) }));
}

export const config = profile => join(root, 'opentsp-arch-spec/config', `${profile}.json`);

export const budget = c => c.json.budget?.cycles ?? 1 << 20;

/** The case as the page runs it. */
export function browser(m, c) {
  const { summary } = m.call('open', { kind: 'case' }, [c.bytes, c.source]);
  if (!summary.ok) throw new Error(summary.error?.message);
  const builtin = ['ref', 'mini'].includes(c.json.profile);
  const request = { source: summary.source, data: summary.data, max_cycles: budget(c), trace: true };
  if (!builtin) request.config = readFileSync(config(c.json.profile), 'utf8');
  return { request, ...m.call('run', request) };
}

/** Run a program with `input` on its standard input. */
export function execute(program, args, input) {
  return new Promise((done, fail) => {
    const p = spawn(program, args);
    const out = [];
    const err = [];
    p.stdout.on('data', b => out.push(b));
    p.stderr.on('data', b => err.push(b));
    p.on('error', fail);
    p.stdin.on('error', () => {}); // the program may refuse its input before it has read all of it
    p.on('close', code => done({ code, out: Buffer.concat(out), err: Buffer.concat(err).toString() }));
    p.stdin.end(input);
  });
}

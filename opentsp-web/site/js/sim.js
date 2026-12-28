// The page's side of the simulator: calls to the worker as promises, and a stop that ends whatever it does.
const OPS = { check: 0, run: 1, open: 2, object: 3, tangImage: 4, tangToken: 5, tangCache: 6, tangAdvance: 7, tangTrace: 8, tangMachine: 9 };

/** The run was stopped by the user or replaced by a newer one. */
export class Stopped extends Error {}

export class Simulator {
  #module;
  #worker = null;
  #calls = new Map();
  #next = 1;
  #workerUrl;

  /** `wasm`: the module's bytes. */
  static async load(wasm, workerUrl) {
    const s = new Simulator();
    s.#module = await WebAssembly.compile(wasm);
    s.#workerUrl = workerUrl;
    s.#start();
    return s;
  }

  #start() {
    const w = new Worker(this.#workerUrl);
    this.#worker = w;
    w.onmessage = ({ data }) => {
      const c = this.#calls.get(data.id);
      if (!c) return;
      if (data.cycle !== undefined) {
        c.progress?.(data.cycle, data.ms);
        return;
      }
      this.#calls.delete(data.id);
      if (data.error !== undefined) c.reject(new Error(data.error));
      else c.resolve(data.reply);
    };
    w.onerror = e => {
      e.preventDefault();
      this.#abandon(new Error(e.message || 'the simulator did not start'));
    };
    w.postMessage({ module: this.#module });
  }

  #abandon(error) {
    for (const c of this.#calls.values()) c.reject(error);
    this.#calls.clear();
  }

  /** Call `op` with `head` (a JSON value) and files (byte arrays). */
  call(op, head, files = [], progress = null) {
    const args = [new TextEncoder().encode(JSON.stringify(head)), ...files];
    const id = this.#next++;
    return new Promise((resolve, reject) => {
      this.#calls.set(id, { resolve, reject, progress });
      this.#worker.postMessage({ id, op: OPS[op], args });
    });
  }

  get busy() {
    return this.#calls.size > 0;
  }

  /** End what runs. The next call finds a fresh simulator. */
  stop(reset = false) {
    if (!this.busy && !reset) return;
    this.#worker.terminate();
    this.#abandon(new Stopped('stopped'));
    this.#start();
  }
}

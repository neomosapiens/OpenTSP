// Bind the linked, weight-free TSPC fixture to the original checkpoint. Read only
// verified fixed f32 spans. There is no pickle parser, compiler or model operator here.
import { half, sha256, verify } from '../js/checkpoint.js';
import { gunzip } from '../js/util.js';

async function obtain(name, spec, local, signal, update) {
  const [length, digest] = spec.files[name];
  let data;
  if (local) {
    const file = local.find(f => f.name === name);
    if (!file || file.size !== length) throw new Error('Expected the pinned ' + name + ' (' + length + ' bytes).');
    data = new Uint8Array(await file.arrayBuffer());
  } else {
    const response = await fetch(spec.source + name, {
      signal: AbortSignal.any([signal, AbortSignal.timeout(180000)]),
      credentials: 'omit', referrerPolicy: 'no-referrer',
    });
    if (!response.ok) throw new Error(name + ' returned HTTP ' + response.status + '.');
    data = new Uint8Array(length);
    const stream = response.body.getReader();
    let at = 0;
    for (;;) {
      const { value, done } = await stream.read();
      if (done) break;
      if (at + value.length > length) {
        await stream.cancel();
        throw new Error('Unexpected length for ' + name + '.');
      }
      data.set(value, at);
      at += value.length;
      update(name, at, length);
    }
    if (at !== length) throw new Error('Incomplete download of ' + name + '.');
  }
  signal.throwIfAborted();
  await verify(data, digest, name);
  return data;
}

/** Mirror Windows.cpp: f16 tiles [row block, column block, row, byte, lane]
 * and f32 planar vectors. Duplicate the last valid row of a partial block. */
export async function bindImage(spec, model, code, signal) {
  await verify(code, spec.code, 'linked code');
  const image = new Uint8Array(spec.bytes);
  image.set(code, image.length - code.length);
  const raw = new DataView(model.buffer, model.byteOffset, model.length);
  for (const [at, ...planes] of spec.constants) {
    planes.forEach((b, i) => image.fill(b, at + i * 32, at + (i + 1) * 32));
  }
  for (const [start, dst, n, cols] of spec.slots) {
    let p = dst;
    if (cols) {
      const rows = n / cols;
      for (let y = 0; y < rows; y += 32) {
        if (y % 8192 === 0 && rows > 8192) {
          await new Promise(done => setTimeout(done, 0));
          signal.throwIfAborted();
        }
        for (let x = 0; x < cols; x += 32) {
          for (let r = 0; r < 32; r++, p += 64) {
            const src = start + 4 * (Math.min(y + r, rows - 1) * cols + x);
            for (let lane = 0; lane < 32; lane++) {
              const v = half(raw.getUint32(src + 4 * lane, true));
              image[p + lane] = v;
              image[p + 32 + lane] = v >>> 8;
            }
          }
        }
      }
    } else {
      for (let i = 0; i < n; i += 32) {
        for (let b = 0; b < 4; b++) {
          for (let lane = 0; lane < 32; lane++) image[p++] = model[start + (i + lane) * 4 + b];
        }
      }
    }
  }
  return image;
}

/** An original local image bypasses binding entirely. The same digest gates both paths. */
export async function loadFiles(spec, local, signal, update, codeBytes) {
  const binary = local?.find(f => f.name === 'image.bin');
  let image, tokenizer;
  if (!binary || local.some(f => f.name === 'tokenizer.json')) {
    tokenizer = await obtain('tokenizer.json', spec, local, signal, update);
  }
  if (binary) {
    if (binary.size !== spec.bytes) throw new Error('Expected a ' + spec.bytes + '-byte image.bin.');
    image = new Uint8Array(await binary.arrayBuffer());
  } else {
    const model = await obtain('pytorch_model.bin', spec, local, signal, update);
    update('Binding weights to the TSPC binary');
    image = await bindImage(spec, model, await gunzip(await codeBytes()), signal);
  }
  signal.throwIfAborted();
  await verify(image, spec.image, 'TSPC image.bin');
  return { image, tokenizer: tokenizer ? new Codec(JSON.parse(new TextDecoder().decode(tokenizer))) : null };
}

// ByteLevel BPE, with the actual ordered pair ranks from the board's tokenizer.json.
// Keep the original UTF-8 bytes, including repeated spaces and line breaks.
const pieces = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
export class Codec {
  constructor({ model }) {
    this.vocab = new Map(Object.entries(model.vocab));
    this.ranks = new Map(model.merges.map((pair, rank) => [pair, rank]));
    let extra = 256;
    this.chars = Array.from({ length: 256 }, (_, i) =>
      String.fromCharCode((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : extra++));
    const byChar = new Map(this.chars.map((c, b) => [c, b]));
    this.words = [];
    for (const [s, id] of this.vocab) this.words[id] = Array.from(s, c => byChar.get(c));
  }

  encode(text) {
    const ids = [];
    for (const part of text.split(/(<\|endoftext\|>)/)) {
      if (part === '<|endoftext|>') {
        ids.push(this.vocab.get(part));
        continue;
      }
      for (const piece of part.match(pieces) ?? []) {
        let tokens = Array.from(new TextEncoder().encode(piece), b => this.chars[b]);
        for (;;) {
          let min = Infinity, left, right;
          for (let i = 1; i < tokens.length; i++) {
            const rank = this.ranks.get(tokens[i - 1] + ' ' + tokens[i]);
            if (rank < min) [min, left, right] = [rank, tokens[i - 1], tokens[i]];
          }
          if (min === Infinity) break;
          const merged = [];
          for (let i = 0; i < tokens.length; i++) {
            if (tokens[i] === left && tokens[i + 1] === right) {
              merged.push(left + right);
              i++;
            } else merged.push(tokens[i]);
          }
          tokens = merged;
        }
        ids.push(...tokens.map(s => this.vocab.get(s)));
      }
    }
    return ids;
  }

  decode(ids) {
    return new TextDecoder().decode(Uint8Array.from(ids.flatMap(id => this.words[id])));
  }
}

export async function matchesBoard(reference, ids, total, kv) {
  const digest = await sha256(kv);
  const outputs = await sha256(new TextEncoder().encode(JSON.stringify(ids)));
  return { digest, match: digest === reference.kv_sha256 && total === reference.cycles && outputs === reference.ids_sha256 };
}

// Both views accept the same prompts. With a bare linked image there is no BPE.
export function inputsFor(tokenizer, text) {
  const ids = tokenizer ? tokenizer.encode(text) : text.trim().split(/[\s,]+/).map(s => /^\d+$/.test(s) ? Number(s) : NaN);
  if (!ids.length || ids.some(n => !Number.isInteger(n) || n < 0 || n >= 50257)) {
    throw new Error('Enter at least one valid input. Token IDs range from 0 to 50256.');
  }
  if (ids.length > 256) throw new Error('The opening has ' + ids.length + ' tokens. The image accepts up to 256.');
  return ids;
}

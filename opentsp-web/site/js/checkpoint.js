// Bind the public TinyStories program to the research checkpoint in this tab. tinystories_online.py
// writes byte offsets so this code does not have to know a chip's SRAM layout or parse arbitrary tensors.
const decoder = new TextDecoder();

export async function sha256(data) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(digest, b => b.toString(16).padStart(2, '0')).join('');
}

export async function verify(data, expected, name) {
  if (await sha256(data) !== expected) {
    throw new Error('Unexpected SHA-256 for ' + name + '.');
  }
}

// The pinned checkpoint has finite f32 weights. Round their bits to binary16, ties to even.
// A subnormal loses one more bit for each step below the minimum normal exponent (127 - 14).
export function half(bits) {
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 255;
  if (exponent < 102) return sign;
  if (exponent > 142) throw new Error('Weight out of range.');
  const significand = (bits & 0x7fffff) | 0x800000;
  const shift = Math.max(13, 126 - exponent);
  const bias = (1 << (shift - 1)) - 1 + ((significand >>> shift) & 1);
  return sign | ((Math.max(0, exponent - 113) << 10) + ((significand + bias) >>> shift));
}

// Same byte alphabet as read_words in tinystories.py.
function vocabulary(data) {
  const byte = new Map();
  let extra = 256;
  for (let b = 0; b < 256; b++) {
    const plain = (33 <= b && b <= 126) || (161 <= b && b <= 172) || b >= 174;
    byte.set(String.fromCharCode(plain ? b : extra++), String.fromCharCode(b));
  }
  const words = [];
  for (const [token, id] of Object.entries(JSON.parse(decoder.decode(data)))) {
    words[id] = Array.from(token, c => byte.get(c)).join('');
  }
  return words;
}

async function read(name, url, digest, local) {
  let data;
  if (local) {
    const file = Array.from(local).find(f => f.name === name);
    if (!file) throw new Error('Select both model.safetensors and vocab.json.');
    if (file.size > 16 << 20) throw new Error(name + ' is too large.');
    data = await file.arrayBuffer();
  } else {
    const response = await fetch(url + name, { credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(90000) });
    if (!response.ok) throw new Error(name + ' returned HTTP ' + response.status + '.');
    data = await response.arrayBuffer();
  }
  await verify(data, digest, name);
  return data;
}

/** The uncompressed layout contains a line of JSON and a template with empty weight slots. */
export async function bindCheckpoint(layout, local) {
  const end = layout.indexOf(10);
  const { url, files, host, plan } = JSON.parse(decoder.decode(layout.subarray(0, end)));
  const bytes = layout.subarray(end + 1);
  const [model, vocab] = await Promise.all(['model.safetensors', 'vocab.json'].map(name => read(name, url, files[name], local)));
  const source = new DataView(model);
  for (const [first, stride, count, ...planes] of plan.rows) {
    for (let i = 0; i < count; i++) {
      const bits = source.getUint32(first + i * stride, true);
      const value = planes.length === 2 ? half(bits) : bits;
      for (let j = 0; j < planes.length; j++) bytes[planes[j] + i] = value >>> (8 * j);
    }
  }
  await verify(bytes, plan.sha256, 'the OpenTSP weight package');
  function table(start, ids) {
    const out = new DataView(new ArrayBuffer(2 * host.hidden * ids.length));
    let pos = 0;
    for (const id of ids) {
      for (let i = 0; i < host.hidden; i++) {
        out.setUint16(pos, half(source.getUint32(start + 4 * (id * host.hidden + i), true)), true);
        pos += 2;
      }
    }
    return new Uint8Array(out.buffer);
  }
  host.words = vocabulary(vocab);
  host.tokens = host.ids.map(id => host.words[id]);
  host.embedding = table(plan.tokens, host.ids);
  host.positions = table(plan.positions, Array.from({ length: host.slots }, (_, i) => i));
  return { bytes, host };
}

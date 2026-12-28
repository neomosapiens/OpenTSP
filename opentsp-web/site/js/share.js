// A program and its data in the address: JSON, deflated, base64url. They stand in the fragment, which browsers do not send
// to the server.
const LIMIT = 8 << 20;

async function through(bytes, stream) {
  const reader = new Blob([bytes]).stream().pipeThrough(stream).getReader();
  const parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    // a short link can unpack to a very long text
    if (size > LIMIT) {
      await reader.cancel();
      throw new Error('the program of the link is too large');
    }
    parts.push(value);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

export async function pack({ source, data }) {
  const text = new TextEncoder().encode(JSON.stringify({ source, data }));
  const bytes = await through(text, new CompressionStream('deflate-raw'));
  let s = '';
  for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(s).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '');
}

export async function unpack(text) {
  const s = atob(text.replaceAll('-', '+').replaceAll('_', '/'));
  const bytes = Uint8Array.from(s, c => c.charCodeAt(0));
  const { source, data } = JSON.parse(new TextDecoder().decode(await through(bytes, new DecompressionStream('deflate-raw'))));
  if (typeof source !== 'string' || typeof data !== 'string') throw new Error('the link holds no program');
  return { source, data };
}

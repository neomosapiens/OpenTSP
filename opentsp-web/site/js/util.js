// Small helpers for the page.
const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

/** Text for use inside HTML. */
export const escape = s => String(s).replace(/[&<>"']/g, c => ESCAPES[c]);

/** An element with attributes (`on...` functions become listeners) and children; strings become text. */
export function el(name, attributes = {}, ...children) {
  const e = document.createElement(name);
  for (const [k, v] of Object.entries(attributes)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...children.flat().filter(c => c !== null && c !== undefined));
  return e;
}

/** Text with its `code` as elements. */
export const prose = text => text.split('`').map((part, k) => (k % 2 ? el('code', {}, part) : part));

export const $ = id => document.getElementById(id);

/** A canvas sized to its box in device pixels; returns its context, scaled to CSS pixels, and the size. */
export function surface(canvas) {
  const { clientWidth: w, clientHeight: h } = canvas;
  const r = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) {
    canvas.width = Math.round(w * r);
    canvas.height = Math.round(h * r);
  }
  const g = canvas.getContext('2d');
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}

/** The colours of the style sheet for a canvas. */
export function palette(element) {
  const probe = el('span', { hidden: true });
  element.append(probe);
  const out = {};
  for (const name of ['ink', 'soft', 'faint', 'line', 'paper', 'panel', 'east', 'west', 'signal', 'on-signal', 'wait']) {
    probe.style.color = `var(--${name})`;
    out[name] = getComputedStyle(probe).color;
  }
  probe.remove();
  return out;
}

/** A small cross: a problem is never told by its colour alone. */
export function cross(g, x, y, r, colour) {
  g.strokeStyle = colour;
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(x - r, y - r);
  g.lineTo(x + r, y + r);
  g.moveTo(x + r, y - r);
  g.lineTo(x - r, y + r);
  g.stroke();
}

/** The bytes of a gzip file. A server may have unpacked it already. */
export async function gunzip(bytes) {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

export const plural = (n, one, many = `${one}s`) => `${n.toLocaleString('en')} ${n === 1 ? one : many}`;

/** Offer bytes or text as a file. */
export function download(name, content, type = 'application/octet-stream') {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = el('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

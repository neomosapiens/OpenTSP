// Vector bytes as numbers. An element of w bytes lies in w vectors, byte plane 0 first.
export const TYPES = ['hex', 'i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'f16', 'f32'];

export function width(type) {
  return type === 'hex' ? 1 : Number(type.slice(1)) / 8;
}

function half(x) {
  const sign = x & 0x8000 ? -1 : 1;
  const exp = (x >> 10) & 31;
  const frac = x & 1023;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return exp ? sign * 2 ** (exp - 25) * (1024 + frac) : sign * 2 ** -24 * frac;
}

const f32 = new DataView(new ArrayBuffer(4));

/** The elements of `planes` (byte arrays) as text; null where a plane is missing. */
export function elements(type, planes) {
  if (planes.some(p => !p)) return null;
  const w = width(type);
  return Array.from(planes[0], (_, lane) => {
    let x = 0;
    for (let k = w - 1; k >= 0; k--) x = x * 256 + planes[k][lane];
    if (type === 'hex') return x.toString(16).padStart(2, '0');
    if (type[0] === 'u') return String(x);
    if (type[0] === 'i') return String(x >= 2 ** (8 * w - 1) ? x - 2 ** (8 * w) : x);
    let v;
    if (type === 'f16') v = half(x);
    else {
      f32.setUint32(0, x);
      v = f32.getFloat32(0);
    }
    if (Object.is(v, -0)) return '-0';
    return Number.isFinite(v) ? String(Number(v.toPrecision(6))) : String(v);
  });
}

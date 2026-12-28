//! The data sheet: what goes into SRAM before cycle 0, what the host does, and which words to show and to check.
//!
//! One statement per line; `;` starts a comment.
//!
//! ```text
//! x = i8 3                                   ; every lane of the extern x is 3
//! y = i8 ramp 0 1                            ; 0, 1, 2, ...
//! 4:0x10 = hex 00 01 02                      ; bytes of slice 4, address 0x10; the lanes not given are zero
//! 0:0x8 1:0x8 2:0x8 3:0x8 = i32 random 7     ; four words holding the byte planes of one vector of i32
//! H dma 0 1 2 3                              ; a host line of the reference harness (`H`, `P` or `F`), passed on as it is
//! show 44:0x9 as i8                          ; list the word after the run
//! expect 44:0x9 = i8 7                       ; list it and compare
//! ```
//!
//! A target is the name of an extern (all its words) or a list of `slice:address` words, both numbers decimal or `0x` hex.
//! An element of `w` bytes takes `w` words, byte plane 0 first, as streams carry it (`assembly.md` section 4): the first
//! `w` words of the target hold the first vector, the next `w` the second one. The values are repeated to fill the target.
//! `hex` gives the bytes of the words themselves, in target order.
use crate::{hex, Assembled, Problem, DATA};
use ots_format::Extern;
use serde_json::{json, Value};
use tsp_iss::Geom;
use tsp_numerics::fp::{fp_convert, FMT16, FMT32};

/// An element type of the sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    /// Raw bytes.
    Hex,
    /// Signed integers of so many bytes.
    Int(usize),
    /// Unsigned integers of so many bytes.
    Uint(usize),
    /// binary16.
    F16,
    /// binary32.
    F32,
}

impl Type {
    /// The type of a name of the sheet.
    pub fn of(name: &str) -> Option<Type> {
        Some(match name {
            "hex" => Type::Hex,
            "i8" => Type::Int(1),
            "i16" => Type::Int(2),
            "i32" => Type::Int(4),
            "u8" => Type::Uint(1),
            "u16" => Type::Uint(2),
            "u32" => Type::Uint(4),
            "f16" => Type::F16,
            "f32" => Type::F32,
            _ => return None,
        })
    }

    fn name(self) -> String {
        match self {
            Type::Hex => "hex".into(),
            Type::Int(w) => format!("i{}", 8 * w),
            Type::Uint(w) => format!("u{}", 8 * w),
            Type::F16 => "f16".into(),
            Type::F32 => "f32".into(),
        }
    }

    /// The bytes of an element: the words that hold one vector.
    pub fn width(self) -> usize {
        match self {
            Type::Hex => 1,
            Type::Int(w) | Type::Uint(w) => w,
            Type::F16 => 2,
            Type::F32 => 4,
        }
    }

    /// The bit pattern of a number written in the sheet.
    fn parse(self, s: &str) -> Result<u32, String> {
        let bad = || format!("{s:?} is not a value of type {}", self.name());
        match self {
            Type::F32 => Ok(s.parse::<f32>().map_err(|_| bad())?.to_bits()),
            // the decimal goes through f64 to f32 to f16; the last step is the simulator's own conversion
            Type::F16 => Ok(fp_convert(FMT32, FMT16, s.parse::<f32>().map_err(|_| bad())?.to_bits())),
            Type::Hex => Err(bad()),
            Type::Int(w) | Type::Uint(w) => {
                let (neg, digits) = match s.strip_prefix('-') {
                    Some(d) => (true, d),
                    None => (false, s),
                };
                let v = number(digits).ok_or_else(bad)?;
                let v = if neg { -i128::from(v) } else { i128::from(v) };
                let bits = 8 * w as u32;
                let (lo, hi) = match self {
                    Type::Uint(_) => (0, (1i128 << bits) - 1),
                    _ => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
                };
                if v < lo || v > hi {
                    return Err(format!("{s} is outside {lo}..{hi}, the range of {}", self.name()));
                }
                Ok(v as u32)
            }
        }
    }

    /// The element of bit pattern `x`, as the sheet writes it.
    fn show(self, x: u32) -> String {
        match self {
            Type::Hex => format!("{x:02x}"),
            Type::Int(1) => (x as u8 as i8).to_string(),
            Type::Int(2) => (x as u16 as i16).to_string(),
            Type::Int(_) => (x as i32).to_string(),
            Type::Uint(_) => x.to_string(),
            Type::F16 => format!("{}", f32::from_bits(fp_convert(FMT16, FMT32, x))),
            Type::F32 => format!("{}", f32::from_bits(x)),
        }
    }
}

/// A decimal or `0x` hex number.
fn number(s: &str) -> Option<u64> {
    match s.strip_prefix("0x") {
        Some(h) if !h.starts_with('+') => u64::from_str_radix(h, 16).ok(),
        None if !s.starts_with('+') => s.parse().ok(),
        _ => None,
    }
}

/// An SRAM word before cycle 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    /// The MEM slice, 0..87.
    pub slice: u8,
    /// The address in the slice.
    pub addr: u32,
    /// The bytes, lane 0 first.
    pub bytes: Vec<u8>,
}

/// A `show` or `expect` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    /// The target as written.
    pub label: String,
    /// The words of the target.
    pub at: Vec<(u8, u32)>,
    /// How to read them.
    pub ty: Type,
    /// `expect`: the bytes of each word.
    pub want: Option<Vec<Vec<u8>>>,
    /// The line of the statement.
    pub line: usize,
}

/// A data sheet that was read against a program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sheet {
    /// The words before cycle 0, in statement order (a later one wins).
    pub words: Vec<Word>,
    /// The harness lines, with the line of the sheet each is on.
    pub host: Vec<(usize, String)>,
    /// The words to show and to check, in statement order.
    pub views: Vec<View>,
}

/// The words a sheet may preload: enough for every shipped case, and a bound on what one line can ask for.
const MAX_WORDS: usize = 1 << 18;

impl Sheet {
    /// Read the sheet for a program that assembled.
    pub fn parse(text: &str, a: &Assembled) -> Result<Sheet, Problem> {
        let mut sheet = Sheet::default();
        for (i, raw) in text.split('\n').enumerate() {
            let line = i + 1;
            let s = raw.split(';').next().unwrap_or("").trim();
            if !s.is_empty() {
                sheet.statement(s, line, a).map_err(|m| Problem::new(DATA, Some(line), m))?;
            }
        }
        Ok(sheet)
    }

    fn statement(&mut self, s: &str, line: usize, a: &Assembled) -> Result<(), String> {
        let (g, externs) = (&a.geom, &a.program.externs[..]);
        let vlanes = g.vlanes as usize;
        let mut words = s.split_whitespace();
        let head = words.next().unwrap_or("");
        // an extern may be called H, P, F, show or expect: then the line has `=` behind the name
        let assigns = words.next() == Some("=");
        if matches!(head, "H" | "P" | "F") && !assigns {
            self.host.push((line, s.to_string()));
            return Ok(());
        }
        if head == "show" && !assigns {
            let rest = s["show".len()..].trim();
            let (target, ty) = match rest.split_once(" as ") {
                Some((t, ty)) => {
                    (t, Type::of(ty.trim()).ok_or_else(|| format!("unknown type {:?} ({TYPES})", ty.trim()))?)
                }
                None => (rest, Type::Hex),
            };
            let at = target_words(target, g, externs)?;
            whole(ty, at.len())?;
            self.views.push(View { label: tidy(target), at, ty, want: None, line });
            return Ok(());
        }
        let expect = head == "expect" && !assigns;
        let body = if expect { s["expect".len()..].trim() } else { s };
        let Some((target, values)) = body.split_once('=') else {
            return Err("expected `target = values`, `show target as type`, `expect target = values` or a harness line (H, P, F)".into());
        };
        let at = target_words(target, g, externs)?;
        if self.words.len() + at.len() > MAX_WORDS {
            return Err(format!("the sheet fills more than {MAX_WORDS} words"));
        }
        let (ty, bytes) = fill(values.trim(), at.len(), vlanes)?;
        if expect {
            self.views.push(View { label: tidy(target), at, ty, want: Some(bytes), line });
        } else {
            self.words.extend(at.iter().zip(bytes).map(|(&(slice, addr), bytes)| Word { slice, addr, bytes }));
        }
        Ok(())
    }

    /// The words the harness prints after the run: those of the views, each once, in statement order.
    pub fn dumps(&self) -> Vec<(u8, u32)> {
        let mut seen = std::collections::HashSet::new();
        self.views.iter().flat_map(|v| v.at.iter().copied()).filter(|w| seen.insert(*w)).collect()
    }

    /// The views with the words of the machine, and whether every `expect` holds (`None` without one).
    pub fn results(&self, word: &dyn Fn(u8, u32) -> Vec<u8>) -> (Vec<Value>, Option<bool>) {
        let mut all = None;
        let results = self
            .views
            .iter()
            .map(|v| {
                let got: Vec<Vec<u8>> = v.at.iter().map(|&(s, a)| word(s, a)).collect();
                let mut r = json!({
                    "target": v.label,
                    "type": v.ty.name(),
                    "line": v.line,
                    "words": v.at.iter().map(|(s, a)| json!([s, a])).collect::<Vec<_>>(),
                    "values": elements(v.ty, &got).iter().map(|&x| v.ty.show(x)).collect::<Vec<_>>(),
                    "hex": got.iter().map(|w| hex(w)).collect::<Vec<_>>(),
                });
                if let Some(want) = &v.want {
                    let ok = *want == got;
                    all = Some(all.unwrap_or(true) && ok);
                    r["ok"] = json!(ok);
                    if !ok {
                        let (g, w) = (elements(v.ty, &got), elements(v.ty, want));
                        r["expected"] = json!(w.iter().map(|&x| v.ty.show(x)).collect::<Vec<_>>());
                        r["first_wrong"] = json!(g.iter().zip(&w).position(|(a, b)| a != b));
                    }
                }
                r
            })
            .collect();
        (results, all)
    }
}

const TYPES: &str = "hex, i8, u8, i16, u16, i32, u32, f16, f32";

fn tidy(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn whole(ty: Type, words: usize) -> Result<(), String> {
    if !words.is_multiple_of(ty.width()) {
        return Err(format!("{words} words do not hold whole vectors of {} ({} words each)", ty.name(), ty.width()));
    }
    Ok(())
}

/// The words of a target.
fn target_words(target: &str, g: &Geom, externs: &[Extern]) -> Result<Vec<(u8, u32)>, String> {
    let mut out = Vec::new();
    for t in target.split_whitespace() {
        if let Some((s, a)) = t.split_once(':') {
            let (Some(slice), Some(addr)) = (number(s), number(a)) else {
                return Err(format!("{t:?} is not `slice:address`"));
            };
            tsp_iss::harness::input::check_word(g, slice, addr).map_err(|m| format!("{t}: {m}"))?;
            out.push((slice as u8, addr as u32));
        } else {
            let x = externs
                .iter()
                .find(|x| x.name == t)
                .ok_or_else(|| format!("{t:?} is neither an extern of the program nor `slice:address`"))?;
            if out.len() as u64 + x.size > MAX_WORDS as u64 {
                return Err(format!("{t} has more than {MAX_WORDS} words"));
            }
            out.extend((0..x.size).map(|k| (x.slice as u8, (x.addr + k) as u32)));
        }
    }
    if out.is_empty() {
        return Err("no target".into());
    }
    Ok(out)
}

/// The bytes of `words` words described by `<type> <values>`.
fn fill(spec: &str, words: usize, vlanes: usize) -> Result<(Type, Vec<Vec<u8>>), String> {
    let mut it = spec.split_whitespace();
    let name = it.next().ok_or("no values")?;
    let ty = Type::of(name).ok_or_else(|| format!("unknown type {name:?} ({TYPES})"))?;
    let args: Vec<&str> = it.collect();
    if ty == Type::Hex {
        let digits = args.concat();
        if !digits.is_ascii() || digits.len() % 2 != 0 {
            return Err("hex: an even number of hex digits".into());
        }
        if digits.len() / 2 > words * vlanes {
            return Err(format!("hex: {} bytes, the target holds {}", digits.len() / 2, words * vlanes));
        }
        let mut bytes = vec![0u8; words * vlanes];
        for (k, b) in bytes.iter_mut().enumerate().take(digits.len() / 2) {
            let pair = &digits[2 * k..2 * k + 2];
            // the parser alone would take a sign for a digit
            let digits = pair.bytes().all(|d| d.is_ascii_hexdigit());
            let byte = u8::from_str_radix(pair, 16).ok().filter(|_| digits);
            *b = byte.ok_or_else(|| format!("hex: {pair:?} is not two hex digits"))?;
        }
        return Ok((ty, bytes.chunks(vlanes).map(<[u8]>::to_vec).collect()));
    }
    whole(ty, words)?;
    let w = ty.width();
    let n = words / w * vlanes;
    let elems: Vec<u32> = match args.first().copied() {
        None => return Err("no values".into()),
        Some("ramp") => {
            let [_, start, step] = args[..] else { return Err("ramp takes a start and a step".into()) };
            ramp(ty, start, step, n)?
        }
        Some("random") => {
            let seed = match args[..] {
                [_] => 1,
                [_, s] => number(s).ok_or_else(|| format!("{s:?} is not a seed"))?,
                _ => return Err("random takes one seed".into()),
            };
            random(ty, seed, n)
        }
        Some(_) => {
            let given = args.iter().map(|s| ty.parse(s)).collect::<Result<Vec<u32>, String>>()?;
            if given.len() > n {
                return Err(format!("{} values, the target holds {n}", given.len()));
            }
            given.iter().copied().cycle().take(n).collect()
        }
    };
    let mut out = vec![vec![0u8; vlanes]; words];
    for (k, x) in elems.into_iter().enumerate() {
        let (vector, lane) = (k / vlanes, k % vlanes);
        for (plane, b) in x.to_le_bytes().into_iter().enumerate().take(w) {
            out[vector * w + plane][lane] = b;
        }
    }
    Ok((ty, out))
}

/// `start`, `start + step`, ...: integers wrap at their width.
fn ramp(ty: Type, start: &str, step: &str, n: usize) -> Result<Vec<u32>, String> {
    if matches!(ty, Type::F16 | Type::F32) {
        let f = |s: &str| s.parse::<f64>().map_err(|_| format!("{s:?} is not a number"));
        let (a, d) = (f(start)?, f(step)?);
        let bits = |k: usize| ((a + d * k as f64) as f32).to_bits();
        return Ok((0..n).map(|k| if ty == Type::F16 { fp_convert(FMT32, FMT16, bits(k)) } else { bits(k) }).collect());
    }
    let (a, d) = (ty.parse(start)?, signed(ty, step)?);
    Ok((0..n).map(|k| mask(ty, a.wrapping_add(d.wrapping_mul(k as u32)))).collect())
}

/// The step of a ramp may be negative whatever the type.
fn signed(ty: Type, s: &str) -> Result<u32, String> {
    let n = s.strip_prefix('-').unwrap_or(s);
    let v = number(n).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| format!("{s:?} is not a step"))?;
    Ok(mask(ty, if s.starts_with('-') { v.wrapping_neg() } else { v }))
}

fn mask(ty: Type, x: u32) -> u32 {
    match ty.width() {
        1 => x & 0xff,
        2 => x & 0xffff,
        _ => x,
    }
}

/// Reproducible values: any bits for an integer, a multiple of 1/256 in [-4, 4) for a float.
fn random(ty: Type, seed: u64, n: usize) -> Vec<u32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            let r = tsp_iss::harness::links::splitmix(&mut state);
            match ty {
                Type::F16 | Type::F32 => {
                    let v = ((r % 2048) as f32 - 1024.0) / 256.0;
                    if ty == Type::F16 {
                        fp_convert(FMT32, FMT16, v.to_bits())
                    } else {
                        v.to_bits()
                    }
                }
                _ => mask(ty, r as u32),
            }
        })
        .collect()
}

/// The elements of a target's words, vector after vector.
fn elements(ty: Type, words: &[Vec<u8>]) -> Vec<u32> {
    words
        .chunks(ty.width())
        .flat_map(|planes| {
            (0..planes[0].len()).map(|lane| planes.iter().rev().fold(0u32, |x, plane| x << 8 | u32::from(plane[lane])))
        })
        .collect()
}

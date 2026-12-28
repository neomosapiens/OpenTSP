//! Files of the toolchain as text the page can edit: objects (`.elf`), weight packages (`.safetensors`) and the program
//! cases of `tests/programs`.
use crate::{hex, Problem, DATA, PROGRAM};
use ots_format::weights::Tensor;
use ots_format::{object_preloads, read_object, read_weights};
use ots_isa::{AsmError, Isa};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write;

/// A program and its data sheet, as text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Project {
    /// The `.ots` text.
    pub source: String,
    /// The data sheet.
    pub data: String,
}

pub(crate) fn refused(place: &'static str, e: &AsmError) -> Problem {
    Problem { place, line: None, code: Some(e.code.as_str()), message: e.msg.clone() }
}

/// `name = hex ...` for every tensor.
fn tensor_lines(tensors: &BTreeMap<String, Tensor>) -> String {
    let mut s = String::new();
    for (name, t) in tensors {
        let words: Vec<String> = t.words().map(hex).collect();
        let _ = writeln!(s, "{name} = hex {}", words.join(" "));
    }
    s
}

/// The data-sheet lines of a weight package. The package names its profile, which must be `ref` or `mini`.
pub fn weights(package: &[u8]) -> Result<String, Problem> {
    Ok(tensor_lines(&read_weights(package, None, None).map_err(|e| refused(DATA, &e))?))
}

/// An object with its weight packages. The listing is the disassembler's: it lowers to the object's text again. The
/// tensors, embedded ones included, become lines of the data sheet.
pub fn object(elf: &[u8], packages: &[Vec<u8>]) -> Result<Project, Problem> {
    let (name, images, externs) = read_object(elf, None, None).map_err(|e| refused(PROGRAM, &e))?;
    let mut tensors = object_preloads(elf, &name, &externs, None, 1).map_err(|e| refused(PROGRAM, &e))?;
    for p in packages {
        let more = read_weights(p, Some(&name), None).map_err(|e| refused(DATA, &e))?;
        ots_format::merge_preloads(&mut tensors, more).map_err(|e| refused(DATA, &e))?;
    }
    let isa = Isa::new(&ots_format::load_profile(&name, None).map_err(|e| refused(PROGRAM, &e))?);
    let (source, _) = ots_asm::disassemble(&isa, &images, &externs);
    Ok(Project { source, data: tensor_lines(&tensors) })
}

/// A program case (`*.case.json`): its weights, preloads and host vectors become data lines, and every word it dumps an
/// `expect` line with the case's golden value (a `show` line where it has none). `file` reads a weight file the case names
/// instead of holding its bytes.
pub fn case(text: &str, source: &str, file: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Project, Problem> {
    let bad = |m: &str| Problem::new(DATA, None, format!("not a program case: {m}"));
    let c: Value = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
    if c["schema"] != "opentsp.program-case" {
        return Err(bad("its schema is not opentsp.program-case"));
    }
    let mut data = String::new();
    for (name, w) in c["weights"].as_object().into_iter().flatten() {
        let bytes =
            match (w["hex"].as_str(), w["data"].as_str()) {
                (Some(h), _) => h.to_string(),
                (None, Some(path)) => hex(&file(path)
                    .ok_or_else(|| bad(&format!("the weights of {name} are in {path}, open that file too")))?),
                _ => return Err(bad(&format!("no weights for {name}"))),
            };
        let _ = writeln!(data, "{name} = hex {bytes}");
    }
    for (place, bytes) in c["preload"].as_object().into_iter().flatten() {
        let _ = writeln!(data, "{place} = hex {}", bytes.as_str().ok_or_else(|| bad("preload"))?);
    }
    for v in c["host"]["dma"].as_array().into_iter().flatten() {
        let (Some(cycle), Some(bytes)) = (v[0].as_u64(), v[1].as_str().filter(|b| b.is_ascii())) else {
            return Err(bad("host.dma"));
        };
        let pairs: Vec<&str> = (0..bytes.len() / 2).map(|k| &bytes[2 * k..2 * k + 2]).collect();
        let _ = writeln!(data, "H dma {cycle:x} {}", pairs.join(" "));
    }
    for place in c["dump"].as_array().into_iter().flatten() {
        let place = place.as_str().ok_or_else(|| bad("dump"))?;
        let _ = match c["expect"]["words"][place].as_str() {
            Some(bytes) => writeln!(data, "expect {place} = hex {bytes}"),
            None => writeln!(data, "show {place}"),
        };
    }
    Ok(Project { source: source.to_string(), data })
}

//! The opentsp assembler and instruction-set simulator as one in-memory call, for a host without files, threads or
//! standard streams: a browser tab.
//!
//! [`run`] takes a program (`.ots` text), a data sheet ([`data`]) and optionally a machine profile (JSON text). It
//! assembles the program, writes the text input of the reference harness (`Q`, `S`, `H`, `F` and `D` lines), reads that
//! text back with the harness's own parser and runs it on one chip through [`tsp_iss::Machine::run`]. So
//! [`Outcome::input`] given to the native `tsp-iss CONFIG --trace --lint` reproduces the run, and [`Outcome::output`] is
//! the standard output it must print. What the page draws is recorded beside that ([`record`]).
//!
//! [`check`] assembles without running; [`open`] turns objects, weight packages and program cases into text; `abi` holds
//! the exported functions of the WebAssembly module.
#![warn(missing_docs)]
pub mod abi;
pub mod data;
pub mod open;
pub mod record;
mod tang;

use data::{Sheet, Word};
use ots_asm::Program;
use ots_format::text::Images;
use ots_isa::{queue_name, AsmError, Isa};
use ots_profile::Profile;
use record::{Limits, Recording, Tap};
use serde_json::{json, Value};
use std::sync::Arc;
use tsp_iss::geom::{MAX_LANES, NARROW_LANES};
use tsp_iss::harness::cli::LinkMode;
use tsp_iss::harness::links::{LinkPlan, PlanLinks};
use tsp_iss::harness::{input, output::TraceObserver};
use tsp_iss::host::{HostEvent, PktEvent};
use tsp_iss::layout::{issuer_of, queue_present, read_gap, write_gap, RowId};
use tsp_iss::{Geom, Machine, RunError, RunSummary};

/// What diagnostics call the program and the data sheet.
pub const PROGRAM: &str = "program";
/// See [`PROGRAM`].
pub const DATA: &str = "data";

/// What to run.
#[derive(Clone, Debug)]
pub struct Request {
    /// The program, `.ots` text.
    pub source: String,
    /// The data sheet: weights, preloaded words, host events, words to show and to check.
    pub data: String,
    /// Weight packages (`.safetensors`), as `--weights` takes them. They fill the externs before the data sheet does.
    pub weights: Vec<Vec<u8>>,
    /// A machine profile (JSON text). It wins over the program's `.profile` line, as `--config` does.
    pub config: Option<String>,
    /// The run stops with an error before a cycle beyond this one.
    pub max_cycles: u64,
    /// How much of the run to record for display.
    pub limits: Limits,
    /// Keep the `T` lines: [`Outcome::output`] is then the whole output of the harness.
    pub trace: bool,
}

impl Request {
    /// A run of `source` with `data`, with the default limits and without the trace text.
    pub fn new(source: impl Into<String>, data: impl Into<String>) -> Request {
        Request {
            source: source.into(),
            data: data.into(),
            weights: Vec::new(),
            config: None,
            max_cycles: DEFAULT_MAX_CYCLES,
            limits: Limits::default(),
            trace: false,
        }
    }
}

/// The cycle budget when the request names none.
pub const DEFAULT_MAX_CYCLES: u64 = 10_000_000;

const DIGITS: &[u8; 16] = b"0123456789abcdef";

/// The largest budget: a cycle fits the 32-bit columns of the event tables.
pub const MAX_CYCLES: u64 = u32::MAX as u64 - 1;

/// A refusal: where it is (`program`, `data` or `profile`), the line when there is one, the diagnostic code when the
/// toolchain gave one, and the message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// `program`, `data` or `profile`.
    pub place: &'static str,
    /// The 1-based line of the text.
    pub line: Option<usize>,
    /// An `OTS-E-...` code.
    pub code: Option<&'static str>,
    /// The message, without the code and the line.
    pub message: String,
}

impl Problem {
    pub(crate) fn new(place: &'static str, line: Option<usize>, message: impl Into<String>) -> Problem {
        Problem { place, line, code: None, message: message.into() }
    }

    /// An assembler error; its location is `program:<line>`, `program:end` or nothing.
    fn assembler(e: &AsmError) -> Problem {
        Problem {
            place: PROGRAM,
            line: e.where_.as_deref().and_then(line_of),
            code: Some(e.code.as_str()),
            message: e.msg.clone(),
        }
    }

    fn json(&self) -> Value {
        json!({"place": self.place, "line": self.line, "code": self.code, "message": self.message})
    }
}

fn line_of(place: &str) -> Option<usize> {
    place.rsplit(':').next()?.parse().ok()
}

/// A program that assembled, with its machine.
pub struct Assembled {
    /// The profile it runs on.
    pub profile: Profile,
    /// The machine's geometry.
    pub geom: Geom,
    /// The instruction set of the profile.
    pub isa: Isa,
    /// The program.
    pub program: Program,
    /// The text of each queue.
    pub images: Images,
    /// The assembler's warnings, as problems.
    pub warnings: Vec<Problem>,
    /// The source line of each record of `program`.
    pub lines: Vec<usize>,
}

/// Read a profile given as JSON text, with the checks of `--config`.
fn read_profile(name: &str, text: &str) -> Result<Profile, Problem> {
    let bad = |m: String| Problem::new("profile", None, m);
    Profile::from_validated_bytes(text.as_bytes()).map_err(|e| bad(e.message))?;
    let p = Profile::from_bytes(name, text.as_bytes()).map_err(|e| bad(e.to_string()))?;
    ots_format::check_profile(p).map_err(|e| bad(e.msg))
}

/// Assemble `source`. `config` is a profile's JSON text, which wins over the program's `.profile` line.
pub fn assemble(source: &str, config: Option<&str>) -> Result<Assembled, Problem> {
    let mut warnings = Vec::new();
    // a refusal of the profile text itself belongs to the profile, not to the `.profile` line that made the assembler read it
    let mut refused = None;
    let refused_cell = std::cell::RefCell::new(&mut refused);
    let isa_of = |name: &str| match config {
        None => {
            if !matches!(name, "ref" | "mini") {
                return Err(AsmError::new(
                    ots_isa::Code::Asm003,
                    format!("profile {name:?} is not built in: use ref or mini, or give its configuration"),
                ));
            }
            Ok(Isa::new(&ots_format::load_profile(name, None)?))
        }
        Some(text) => match read_profile(name, text) {
            Ok(p) => Ok(Isa::with_where(&p, format!("profile {name} (edited)"))),
            Err(p) => {
                let e = AsmError::new(ots_isa::Code::Asm003, p.message.clone());
                **refused_cell.borrow_mut() = Some(p);
                Err(e)
            }
        },
    };
    let done = ots_asm::assemble_with(source.as_bytes(), PROGRAM, &isa_of, &mut |w| {
        warnings.push(Problem {
            place: PROGRAM,
            line: line_of(&w.where_),
            code: Some(w.code.as_str()),
            message: w.msg.clone(),
        })
    });
    if let Some(p) = refused {
        return Err(p);
    }
    let (isa, program) = done.map_err(|e| Problem::assembler(&e))?;
    let profile = isa.profile().clone();
    let geom = Geom::new(&profile);
    geom.check_link_latency().and_then(|()| geom.check_lanes()).map_err(|m| Problem::new("profile", None, m))?;
    let images = program.images();
    let lines = slot_lines(source);
    debug_assert_eq!(lines.len(), program.records.len());
    Ok(Assembled { profile, geom, isa, program, images, warnings, lines })
}

/// The lines that hold an instruction, in order: one per record of the program they assemble to.
fn slot_lines(source: &str) -> Vec<usize> {
    let mut inside = false;
    let mut out = Vec::new();
    for (i, line) in source.split('\n').enumerate() {
        let s = line.split(';').next().unwrap_or("").trim_matches(' ');
        if inside {
            if s == "}" {
                inside = false;
            } else if !s.is_empty() {
                out.push(i + 1);
            }
        } else if s.starts_with("bundle") {
            inside = true;
        }
    }
    out
}

impl Assembled {
    /// The object file (`.elf`) of the program.
    pub fn object(&self) -> Vec<u8> {
        ots_format::write_object(&self.profile, &self.images, &self.program.externs)
    }

    /// The input of the reference harness for this program and data sheet.
    pub fn harness_input(&self, sheet: &Sheet) -> String {
        let mut s = ots_format::text::input_text(&self.images);
        for w in &sheet.words {
            s += &format!("S {:x} {:x}", w.slice, w.addr);
            // ten million bytes for a whole model: each is written without the formatter
            for &b in &w.bytes {
                s.push(' ');
                if b > 15 {
                    s.push(DIGITS[usize::from(b >> 4)] as char);
                }
                s.push(DIGITS[usize::from(b & 15)] as char);
            }
            s.push('\n');
        }
        for (_, l) in &sheet.host {
            s += l;
            s.push('\n');
        }
        for (slice, addr) in &sheet.dumps() {
            s += &format!("D {slice:x} {addr:x}\n");
        }
        s
    }

    /// The machine as the page draws it: sizes, and for each queue its unit and the stream registers it reads and writes.
    pub fn machine_json(&self) -> Value {
        let mut machine = machine_json(&self.profile, &self.geom);
        machine["externs"] = Value::Array(
            self.program
                .externs
                .iter()
                .map(|x| json!({"name": x.name, "slice": x.slice, "addr": x.addr, "size": x.size}))
                .collect(),
        );
        machine
    }
}

fn machine_json(profile: &Profile, g: &Geom) -> Value {
    let gap = |v: Option<u8>| v.map_or(Value::Null, Value::from);
    let queues: Vec<Value> = (0..tsp_iss::geom::DATA_QUEUES)
        .filter(|&q| queue_present(g, q))
        .map(|q| {
            let u = issuer_of(q);
            let inst = u.slice as usize;
            json!({
                "id": q,
                "name": queue_name(q as u16),
                "unit": u.unit.name(),
                "read": [gap(read_gap(g, u.unit, inst, RowId::E)), gap(read_gap(g, u.unit, inst, RowId::W))],
                "write": [gap(write_gap(g, u.unit, inst, RowId::E)), gap(write_gap(g, u.unit, inst, RowId::W))],
            })
        })
        .collect();
    json!({
        "profile": profile.name(),
        "config": String::from_utf8_lossy(profile.bytes()),
        "vlanes": g.vlanes,
        "superlanes": g.superlanes,
        "words_per_slice": g.words_per_slice,
        "registers": profile.uint("geometry.srf_positions").unwrap_or(45),
        "queues": queues,
        "externs": [],
    })
}

/// What a run gave.
pub struct Outcome {
    /// The summary: machine, warnings, end line, diagnostics, shown words, checks and counts.
    pub summary: Value,
    /// The standard output of the harness (without the `T` lines unless the request asked for them).
    pub output: Vec<u8>,
    /// The harness input that reproduces the run on the native simulator.
    pub input: String,
    /// The recorded events.
    pub recording: Recording,
}

/// The words of the weight packages, then those of the data sheet, which win.
fn read_data(r: &Request, a: &Assembled) -> Result<Sheet, Problem> {
    let mut tensors = std::collections::BTreeMap::new();
    for package in &r.weights {
        ots_format::read_weights(package, Some(a.profile.name()), r.config.as_deref())
            .and_then(|more| ots_format::merge_preloads(&mut tensors, more))
            .map_err(|e| open::refused(DATA, &e))?;
    }
    // an extern without a tensor is left to the sheet
    let bound: Vec<_> = a.program.externs.iter().filter(|x| tensors.contains_key(&x.name)).cloned().collect();
    let words = ots_format::bind_weights(&bound, &tensors).map_err(|e| open::refused(DATA, &e))?;
    let mut sheet = Sheet::parse(&r.data, a)?;
    let first = words.iter().map(|w| Word { slice: w.slice as u8, addr: w.addr as u32, bytes: w.word.to_vec() });
    sheet.words.splice(0..0, first);
    Ok(sheet)
}

/// Assemble the program and read its data without running: the machine, or every problem found.
pub fn check(r: &Request) -> Value {
    let a = match assemble(&r.source, r.config.as_deref()) {
        Ok(a) => a,
        Err(p) => return refusal(&p, &[]),
    };
    let warnings: Vec<Value> = a.warnings.iter().map(Problem::json).collect();
    match read_data(r, &a).and_then(|s| parse_input(&a, &s).map(|_| ())) {
        Ok(()) => json!({"ok": true, "machine": a.machine_json(), "warnings": warnings}),
        Err(p) => refusal(&p, &a.warnings),
    }
}

/// The JSON of a refused request.
pub fn refusal(p: &Problem, warnings: &[Problem]) -> Value {
    json!({"ok": false, "error": p.json(), "warnings": warnings.iter().map(Problem::json).collect::<Vec<_>>()})
}

/// The harness's reading of the program and the sheet. An error can only be in a host line (the rest is made here and
/// checked before), so it is reported at that line of the sheet.
fn parse_input(a: &Assembled, sheet: &Sheet) -> Result<(String, input::Program), Problem> {
    let text = a.harness_input(sheet);
    let limits = input::Limits { geom: &a.geom, chips: 1, topo: None };
    let program = input::parse(text.as_bytes(), limits).map_err(|e| {
        let first_host = text.lines().take_while(|l| l.starts_with(['Q', 'S'])).count();
        let line = e.line.checked_sub(first_host + 1).and_then(|k| sheet.host.get(k)).map(|h| h.0);
        Problem::new(if line.is_some() { DATA } else { PROGRAM }, line, e.msg)
    })?;
    Ok((text, program))
}

/// Assemble and run. `progress` is told the cycle now and then; the host may use it to show that a long run is alive. The
/// first call comes when the machine is ready to start and the last when it has stopped, so the time between them is that
/// of the simulation.
pub fn run(r: &Request, progress: &mut dyn FnMut(u64)) -> Result<Outcome, Problem> {
    let a = assemble(&r.source, r.config.as_deref())?;
    let sheet = read_data(r, &a)?;
    let (text, program) = parse_input(&a, &sheet)?;
    // the width the native harness picks: a narrow machine for the profiles of at most 20 superlanes
    if a.geom.vlanes as usize <= NARROW_LANES {
        run_lanes::<NARROW_LANES>(r, &a, &sheet, text, &program, progress)
    } else {
        run_lanes::<MAX_LANES>(r, &a, &sheet, text, &program, progress)
    }
}

/// One chip with every link looped back, set up as `tsp-iss CONFIG` sets it up.
fn run_lanes<const L: usize>(
    r: &Request,
    a: &Assembled,
    sheet: &Sheet,
    text: String,
    program: &input::Program,
    progress: &mut dyn FnMut(u64),
) -> Result<Outcome, Problem> {
    let broken = |m: String| Problem::new(PROGRAM, None, m);
    let plan = LinkPlan::new(LinkMode::Nominal, &a.geom, 1).map_err(broken)?;
    let port = PlanLinks::new(Arc::new(plan), 0, &a.geom);
    let links = port.state();
    links.lock().unwrap().set_faults(program.link_faults.iter().copied());
    // boxed at once: the machine's registers are too large for a small stack to hold twice
    let mut m = Box::new(Machine::<L>::with_lanes(&a.profile, 0, Box::new(port)).map_err(broken)?);
    let chip = &program.chips[0];
    for (q, units) in chip.images.iter() {
        m.load_image(q, units).map_err(|e| broken(e.to_string()))?;
    }
    for p in &chip.preloads {
        m.preload(p.slice, p.addr, &p.bytes).map_err(|e| broken(e.to_string()))?;
    }
    let host: Vec<HostEvent> =
        program.host.iter().map(|h| HostEvent { cycle: h.cycle, kind: h.kind.clone() }).collect();
    if !host.is_empty() || program.starts[0] != 0 {
        m.set_host_script(host, program.starts[0]);
    }
    m.set_ctl(program.pkts.iter().map(|p| PktEvent { cycle: p.cycle, id: p.id, link: p.link, kind: p.kind }).collect());

    let mut output = Vec::new();
    let mut recording = Recording::new(a.geom.vlanes as usize, r.limits);
    for w in &sheet.words {
        recording.preload(w.slice, w.addr, &w.bytes);
    }
    let mut trace = TraceObserver::new(&mut output, r.trace);
    trace.lint = r.trace;
    progress(0);
    let result = m.run(r.max_cycles.min(MAX_CYCLES), &mut Tap::new(&mut trace, &mut recording, progress));
    progress(recording.last_cycle().unwrap_or(0));
    let result = result.and_then(|sum| match links.lock().unwrap().unused_fault() {
        Some((link, cycle)) => {
            Err(RunError::Input(format!("F link: no vector is sent on link {link} in cycle {cycle:x}")))
        }
        None => Ok(sum),
    });
    if result.is_ok() {
        let words: Vec<_> =
            program.dumps.iter().map(|d| (d.slice, d.addr, m.sram_word(d.slice, d.addr).expect("checked"))).collect();
        trace.finish_lanes(&words, a.geom.vlanes as usize);
        let vl = a.geom.vlanes as usize;
        for (cycle, b) in &m.host().egress {
            let bytes: String = b[..vl].iter().map(|x| format!(" {x:02x}")).collect();
            trace.tail(&format!("Y {cycle}{bytes}\n"));
        }
    }
    let first = trace.first;
    let count = trace.diags;
    drop(trace);
    recording.resolve_lines(a);

    let word = |slice: u8, addr: u32| m.sram_word(slice, addr).expect("checked")[..a.geom.vlanes as usize].to_vec();
    let (results, passed) = sheet.results(&word);
    let egress: Vec<Value> =
        (m.host().egress.iter()).map(|(c, b)| json!({"cycle": c, "hex": hex(&b[..a.geom.vlanes as usize])})).collect();
    let (sum, error) = match result {
        Ok(s) => (s, None),
        Err(e) => (RunSummary { ticks: 0, last_cycle: recording.last_cycle() }, Some(run_error(&e))),
    };
    let summary = json!({
        "ok": true,
        "machine": a.machine_json(),
        "warnings": a.warnings.iter().map(Problem::json).collect::<Vec<_>>(),
        "error": error,
        "ticks": sum.ticks,
        "last_cycle": sum.last_cycle,
        "first": first.map(|(code, cycle)| json!({"code": code.as_str(), "cycle": cycle})),
        "diagnostic_count": count,
        "results": results,
        "expectations_met": passed,
        "egress": egress,
        "recording": recording.json(),
    });
    Ok(Outcome { summary, output, input: text, recording })
}

/// Why a run stopped early, with the exit status the native simulator gives for it.
fn run_error(e: &RunError) -> Value {
    let (kind, exit, message) = match e {
        RunError::MaxCycles { cycle, limit } => {
            ("budget", 3, format!("the program needs cycle {cycle}, beyond the budget of {limit} cycles"))
        }
        RunError::Input(m) => ("input", 2, m.clone()),
        RunError::Internal(m) => ("internal", 4, m.clone()),
    };
    json!({"kind": kind, "exit": exit, "message": message})
}

/// Lower-case hex, two digits per byte.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

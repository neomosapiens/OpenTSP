//! The tang138k prototype on the ISS (`docs/fpga-prototype.md`): the board logic around the chip, modelled in software.
//!
//! [`Board`] holds the DDR contents, one simulated chip and the token loop. For every stage it does what the sequencer and the DMA
//! engine do on the board: restart the chip (SRAM keeps its contents), load the queue images, stream the stage's vectors from DDR
//! through the ingress FIFO, and write what the chip sends back to DDR. It never computes on the data it moves.
#![warn(missing_docs)]
mod history;
mod image;
use history::History;
use ots_isa::Code;
use ots_profile::Profile;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use tsp_iss::driver::execute::ExecElement;
use tsp_iss::geom::MAX_LANES;
use tsp_iss::host::{HostEvent, HostKind};
use tsp_iss::observe::HostDma;
use tsp_iss::{Hold, Row};
use tsp_iss::{Machine, NoLinks, Observer};

/// Bytes of a vector: 32 lanes.
pub const VECTOR: usize = 32;
/// The chip starts a stage when this many vectors wait in the ingress FIFO, or all of the stage's if fewer.
pub const PRIMED: u64 = 256;
const MAX_CYCLES: u64 = 10_000_000;

type Error = String;

/// Which counter a transfer's address follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Index {
    None,
    Position,
    Token,
}

/// A DMA transfer: nested loops over DDR vectors, displaced by the layer and by the position or token number.
#[derive(Clone, Debug)]
struct Transfer {
    base: u64,
    levels: Vec<(u64, u64)>,
    layer: u64,
    index: Index,
    row: (u64, u64),
    /// Write only the byte lane `index % 32` of every vector.
    lane: bool,
}

/// What one run of a stage is about.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    /// The transformer layer.
    pub layer: u64,
    /// The position in the sequence.
    pub position: u64,
    /// The input token.
    pub token: u64,
}

impl Transfer {
    fn counter(&self, c: Counters) -> u64 {
        match self.index {
            Index::None => 0,
            Index::Position => c.position,
            Index::Token => c.token,
        }
    }

    fn addresses(&self, c: Counters) -> Vec<u64> {
        let i = self.counter(c);
        let mut out = vec![self.base + self.layer * c.layer + self.row.0 * (i >> 5) + self.row.1 * (i & 31)];
        for &(count, stride) in &self.levels {
            out = out.iter().flat_map(|a| (0..count).map(move |k| a + k * stride)).collect();
        }
        out
    }
}

#[derive(Clone, Debug)]
struct Stage {
    images: Vec<(u16, Vec<u32>)>,
    into: Vec<Transfer>,
    out: Vec<Option<Transfer>>,
}

/// The totals of the stages run so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Stages run.
    pub stages: u64,
    /// Architectural cycles, from each stage's start to its last event.
    pub cycles: u64,
    /// Vectors read from DDR.
    pub read: u64,
    /// Vectors written to DDR.
    pub written: u64,
}

/// A fault to inject, for the adverse controls.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fault {
    /// Cycles by which the DMA engine starts every stage's stream late.
    pub late: u64,
    /// Drop writes to the cache.
    pub drop_writes: bool,
}

struct Diagnostics<'a, 'b> {
    history: Option<&'a mut History>,
    tap: Option<&'b mut dyn Observer>,
    problems: Vec<String>,
    counts: &'a mut [u32],
}

// The live viewer needs the same data-plane hooks as a stand-alone ISS run. Keep
// diagnosis, dispatch counts and the restart journal active with or without a viewer.
impl Observer for Diagnostics<'_, '_> {
    fn sram(&mut self, c: u64, slice: u8, addr: u32, bytes: &[u8]) {
        if let Some(h) = &mut self.history {
            h.store(slice, addr, bytes);
        }
        if let Some(t) = &mut self.tap {
            t.sram(c, slice, addr, bytes);
        }
    }
    fn srf(&mut self, c: u64, row: Row, stream: u8, gap: u8, bytes: &[u8]) {
        if let Some(t) = &mut self.tap {
            t.srf(c, row, stream, gap, bytes);
        }
    }
    fn host_dma(&mut self, c: u64, what: HostDma) {
        if let Some(t) = &mut self.tap {
            t.host_dma(c, what);
        }
    }
    fn tracks_waits(&self) -> bool {
        self.tap.as_ref().is_some_and(|t| t.tracks_waits())
    }
    fn wait(&mut self, c: u64, q: u16, why: Hold, since: u64) {
        if let Some(t) = &mut self.tap {
            t.wait(c, q, why, since);
        }
    }
    fn profiling(&self) -> bool {
        self.tap.as_ref().is_some_and(|t| t.profiling())
    }
    fn exec_element(&mut self, e: &ExecElement) {
        if let Some(t) = &mut self.tap {
            t.exec_element(e);
        }
    }
    fn exec_begin(&mut self, entry: usize, queue: usize, c: u64) {
        if let Some(t) = &mut self.tap {
            t.exec_begin(entry, queue, c);
        }
    }
    fn horizon_event(&mut self, at: u64) {
        if let Some(t) = &mut self.tap {
            t.horizon_event(at);
        }
    }
    fn dispatch(&mut self, c: u64, queue: u16) {
        if let Some(t) = &mut self.tap {
            t.dispatch(c, queue);
        }
        if let Some(n) = self.counts.get_mut(queue as usize) {
            *n += 1;
        }
    }
    fn diag(&mut self, c: u64, queue: u16, code: Code) {
        self.problems.push(format!("cycle {c} queue {queue}: {}", code.as_str()));
    }
    fn lint(&mut self, c: u64, queue: u16, code: &'static str) {
        self.problems.push(format!("cycle {c} queue {queue}: {code}"));
    }
}

/// The board: DDR, chip and token loop.
pub struct Board {
    history: Option<History>,
    chip: Machine,
    ddr: Vec<u8>,
    stages: HashMap<String, Stage>,
    boot: Vec<(String, u64)>,
    prompt: Vec<(String, u64)>,
    generate: Vec<(String, u64)>,
    cache: Option<(usize, usize)>,
    end_token: u64,
    dispatches: Vec<u32>,
    /// The longest sequence.
    pub positions: u64,
    /// What has run.
    pub totals: Totals,
    /// The injected fault.
    pub fault: Fault,
}

fn uint(v: &Value) -> Result<u64, Error> {
    v.as_u64().ok_or_else(|| format!("{v} is not a count"))
}

fn list(v: &Value) -> Result<&Vec<Value>, Error> {
    v.as_array().ok_or_else(|| format!("{v} is not a list"))
}

fn transfer(v: &Value) -> Result<Transfer, Error> {
    let two = |v: &Value| Ok::<_, Error>((uint(&v[0])?, uint(&v[1])?));
    Ok(Transfer {
        base: uint(&v["base"])?,
        levels: list(&v["levels"])?.iter().map(two).collect::<Result<_, _>>()?,
        layer: uint(&v["layer"])?,
        index: match v["index"].as_str() {
            None => Index::None,
            Some("position") => Index::Position,
            Some("token") => Index::Token,
            Some(other) => return Err(format!("unknown index {other}")),
        },
        row: two(&v["row"])?,
        lane: v["lane"].as_bool().unwrap_or(false),
    })
}

fn stage(v: &Value) -> Result<Stage, Error> {
    let mut images = Vec::new();
    for (q, units) in v["images"].as_object().ok_or("a stage has no images")? {
        let units = list(units)?.iter().map(|u| Ok(uint(u)? as u32)).collect::<Result<_, Error>>()?;
        images.push((q.parse().map_err(|_| format!("queue {q}"))?, units));
    }
    let out = |t: &Value| if t["transfer"].is_null() { Ok(None) } else { transfer(&t["transfer"]).map(Some) };
    Ok(Stage {
        images,
        into: list(&v["in"])?.iter().map(|t| transfer(&t["transfer"])).collect::<Result<_, _>>()?,
        out: list(&v["out"])?.iter().map(out).collect::<Result<_, _>>()?,
    })
}

fn steps(v: &Value) -> Result<Vec<(String, u64)>, Error> {
    let step = |s: &Value| Ok((s[0].as_str().ok_or("a step has no stage")?.to_string(), uint(&s[1])?));
    list(v)?.iter().map(step).collect()
}

impl Board {
    /// A board with the DDR image `ddr.bin` and the program `program.json` of `package`, its chip out of reset and booted.
    pub fn new(profile: &Path, package: &Path) -> Result<Board, Error> {
        let bytes = std::fs::read(package.join("program.json")).map_err(|e| format!("program.json: {e}"))?;
        let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("program.json: {e}"))?;
        let mut stages = HashMap::new();
        for (name, s) in v["stages"].as_object().ok_or("the program has no stages")? {
            stages.insert(name.clone(), stage(s).map_err(|e| format!("stage {name}: {e}"))?);
        }
        let profile = Profile::load_file("tang138k", profile).map_err(|e| e.to_string())?;
        let board = Board {
            history: None,
            chip: Machine::new(&profile, 0, Box::new(NoLinks))?,
            ddr: std::fs::read(package.join("ddr.bin")).map_err(|e| format!("ddr.bin: {e}"))?,
            stages,
            boot: steps(&Value::Array(vec![v["boot"].clone()]))?,
            prompt: steps(&v["prompt"])?,
            generate: steps(&v["generate"])?,
            cache: match v.get("kv_vectors") {
                Some(pair) => {
                    let (lo, hi) = (uint(&pair[0])?, uint(&pair[1])?);
                    if lo > hi || hi > (usize::MAX / VECTOR) as u64 {
                        return Err("invalid KV interval".into());
                    }
                    Some((lo as usize * VECTOR, hi as usize * VECTOR))
                }
                None => None,
            },
            end_token: v.get("end_token").map(uint).transpose()?.unwrap_or(50256),
            dispatches: Vec::new(),
            positions: uint(&v["positions"])?,
            totals: Totals::default(),
            fault: Fault::default(),
        };
        board.boot()
    }

    fn boot(mut self) -> Result<Self, Error> {
        for (name, layer) in self.boot.clone() {
            self.run(&name, Counters { layer, ..Counters::default() })?;
        }
        Ok(self)
    }

    /// Raw cache in the same byte order and half-open interval as the board.
    pub fn cache(&self) -> Result<&[u8], Error> {
        let (start, end) = self.cache.ok_or("the program has no KV interval")?;
        self.ddr.get(start..end).ok_or_else(|| "KV interval outside DDR".into())
    }

    /// Stop token from the image header, defaulting to the original package ABI.
    pub fn end_token(&self) -> u64 {
        self.end_token
    }

    /// Run one stage. Returns the vectors the chip sent to the host itself. Any diagnostic or lint is an error.
    pub fn run(&mut self, name: &str, counters: Counters) -> Result<Vec<[u8; VECTOR]>, Error> {
        self.run_with(name, counters, None)
    }

    fn run_with(
        &mut self,
        name: &str,
        counters: Counters,
        tap: Option<&mut dyn Observer>,
    ) -> Result<Vec<[u8; VECTOR]>, Error> {
        let stage = self.stages.get(name).ok_or_else(|| format!("no stage {name}"))?;
        let fail = |e: String| format!("stage {name}, {counters:?}: {e}");
        let vectors = prepare(&mut self.chip, stage, counters, self.fault.late, &self.ddr, None).map_err(fail)?;
        let start = vectors.min(PRIMED);
        self.dispatches.fill(0);
        let mut seen =
            Diagnostics { problems: Vec::new(), counts: &mut self.dispatches, history: self.history.as_mut(), tap };
        let end = self.chip.run(MAX_CYCLES, &mut seen).map_err(|e| fail(format!("{e:?}")))?;
        if let Some(first) = seen.problems.first() {
            return Err(fail(format!("{} diagnostics, first: {first}", seen.problems.len())));
        }
        if self.chip.host().dma_pending() + self.chip.host().ingress_len() > 0 {
            return Err(fail("vectors are left in the ingress FIFO".into()));
        }
        self.totals.stages += 1;
        self.totals.cycles += end.last_cycle.unwrap_or(0).saturating_sub(start);
        self.totals.read += vectors;
        let mut sent = self.chip.host().egress.clone().into_iter().map(|(_, v)| v);
        let mut kept = Vec::new();
        for t in &stage.out {
            let Some(t) = t else {
                kept.extend(
                    sent.by_ref().map(|v| <[u8; VECTOR]>::try_from(&v[..VECTOR]).expect("a vector has 32 lanes")),
                );
                continue;
            };
            let lane = (t.counter(counters) % 32) as usize;
            for a in t.addresses(counters) {
                let v = sent.next().ok_or_else(|| fail("the chip sent too few vectors".into()))?;
                vector(&self.ddr, a)?;
                self.totals.written += 1;
                if self.fault.drop_writes {
                    continue;
                }
                let word = &mut self.ddr[a as usize * VECTOR..][..VECTOR];
                if let Some(h) = &mut self.history {
                    h.overwrite(a, word);
                }
                if t.lane {
                    word[lane] = v[lane];
                } else {
                    word.copy_from_slice(&v[..VECTOR]);
                }
            }
        }
        if sent.next().is_some() {
            return Err(fail("the chip sent too many vectors".into()));
        }
        if let Some(h) = &mut self.history {
            h.finish(name, counters, self.fault.late, end.last_cycle.unwrap_or(0));
        }
        Ok(kept)
    }

    /// The word at `address` of `slice`.
    pub fn sram(&self, slice: u8, address: u32) -> Result<[u8; VECTOR], Error> {
        let w = self.chip.sram_word(slice, address).map_err(|e| e.to_string())?;
        Ok(<[u8; VECTOR]>::try_from(&w[..VECTOR]).expect("a vector has 32 lanes"))
    }

    /// Run the indicated launch of a token, optionally observing its execution, streams,
    /// SRAM, DMA, dispatches and waits. Like `token`, return a prediction if the chip sent one.
    pub fn launch(
        &mut self,
        token: u64,
        position: u64,
        predict: bool,
        index: usize,
        tap: Option<&mut dyn Observer>,
    ) -> Result<Option<u64>, Error> {
        if position >= self.positions {
            return Err(format!("position {position}: the program holds {}", self.positions));
        }
        let (name, layer) = self.launches(predict).get(index).ok_or("unknown launch")?.clone();
        let kept = self.run_with(&name, Counters { layer, position, token }, tap)?;
        Ok(if let [low, high] = kept[..] { Some(u64::from(low[0]) | u64::from(high[0]) << 8) } else { None })
    }

    /// Run one token at `position`; the next token when `predict`, else only the cache is updated. `after` sees the board after
    /// every stage.
    pub fn token(
        &mut self,
        token: u64,
        position: u64,
        predict: bool,
        after: &mut dyn FnMut(&Board, &str, u64) -> Result<(), Error>,
    ) -> Result<Option<u64>, Error> {
        if position >= self.positions {
            return Err(format!("position {position}: the program holds {}", self.positions));
        }
        let mut next = None;
        for index in 0..self.launches(predict).len() {
            next = self.launch(token, position, predict, index, None)?.or(next);
            let (name, layer) = &self.launches(predict)[index];
            after(self, name, *layer)?;
        }
        Ok(next)
    }
}

fn vector(ddr: &[u8], address: u64) -> Result<&[u8], Error> {
    if address >= (ddr.len() / VECTOR) as u64 {
        return Err(format!("DDR vector {address} does not exist"));
    }
    let at = address as usize * VECTOR;
    Ok(&ddr[at..at + VECTOR])
}

// The same sequencer for live execution and historical inspection. Host events
// prime the FIFO before the chip starts, even for a stage shorter than PRIMED.
fn prepare(
    chip: &mut Machine,
    stage: &Stage,
    counters: Counters,
    late: u64,
    ddr: &[u8],
    past: Option<(&History, usize)>,
) -> Result<u64, Error> {
    chip.restart_with_links(Box::new(NoLinks));
    for (q, units) in &stage.images {
        chip.load_image(*q, units).map_err(|e| e.to_string())?;
    }
    let mut events = Vec::new();
    for t in &stage.into {
        for a in t.addresses(counters) {
            let mut lanes = Box::new([0; MAX_LANES]);
            let current = vector(ddr, a)?;
            let bytes = past.and_then(|(h, k)| h.original(k, a)).map_or(current, |w| &w[..]);
            lanes[..VECTOR].copy_from_slice(bytes);
            events.push(HostEvent { cycle: late + events.len() as u64, kind: HostKind::Dma(lanes) });
        }
    }
    let vectors = events.len() as u64;
    chip.set_host_script(events, vectors.min(PRIMED));
    Ok(vectors)
}

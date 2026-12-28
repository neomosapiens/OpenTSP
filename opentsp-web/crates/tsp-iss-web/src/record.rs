//! What a run did, for display: an observer that keeps the events in flat tables the page reads without copying.
//!
//! A stream value written at gap `g` in cycle `c` is in register `g + 1` at cycle `c + 1` and moves one register per cycle
//! (`microarchitecture.md` section 2), so the writes alone say where every value is in every cycle. The page therefore
//! records a run once and shows any cycle of it, earlier ones included.
//!
//! Every table is a sequence of little-endian `u32` columns; [`Table`] lists them.
use crate::Assembled;
use ots_isa::{encode, render, Code, Insn};
use serde_json::{json, Value};
use std::collections::HashMap;
use tsp_iss::driver::execute::ExecElement;
use tsp_iss::ecc::EccEvent;
use tsp_iss::harness::output::TraceObserver;
use tsp_iss::observe::HostDma;
use tsp_iss::{Hold, Observer, Row};

/// Text or line that is not known.
pub const NONE: u32 = u32::MAX;

/// Bounds on the recording. The run itself is not bounded by them: past a limit it goes on, unrecorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Events over all tables.
    pub events: usize,
    /// Bytes of vector values.
    pub bytes: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { events: 1_000_000, bytes: 64 << 20 }
    }
}

/// The tables of a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Table {
    /// Instructions executed: issue cycle, execute cycle, queue, text index, source line.
    Exec = 0,
    /// Stream writes: cycle, row (0 E, 1 W), stream, gap, value index.
    Stream = 1,
    /// SRAM words: cycle + 1 (0: before the run), slice, address, value index.
    Memory = 2,
    /// The values, `vlanes` bytes each.
    Values = 3,
    /// Parcels dispatched: cycle, queue, source line of the first instruction.
    Dispatch = 4,
    /// Waits of a queue: first cycle, last cycle, queue, reason (an index into [`REASONS`]).
    Wait = 5,
}

/// The names of the wait reasons, in the order of the `Wait` table.
pub const REASONS: [&str; 7] = ["parked", "busy", "path", "loop", "repeat", "configuration", "incomplete text"];

fn reason(h: Hold) -> u32 {
    match h {
        Hold::Parked => 0,
        Hold::Busy => 1,
        Hold::Path => 2,
        Hold::Loop => 3,
        Hold::Repeat => 4,
        Hold::Configuration => 5,
        Hold::IncompleteText => 6,
    }
}

/// The events of one run.
pub struct Recording {
    vlanes: usize,
    limits: Limits,
    exec: Vec<u32>,
    stream: Vec<u32>,
    memory: Vec<u32>,
    values: Vec<u8>,
    dispatch: Vec<u32>,
    wait: Vec<u32>,
    /// The machine word of each executed instruction, for its source line.
    exec_words: Vec<u64>,
    texts: Vec<String>,
    text_of: HashMap<Insn, u32>,
    /// Per queue the wait that goes on: its row in `wait`.
    open_wait: HashMap<u16, usize>,
    diags: Vec<Value>,
    lints: Vec<Value>,
    notes: Vec<Value>,
    events: usize,
    truncated: Option<u64>,
    last: Option<u64>,
}

/// Most diagnostics, lints and notes listed one by one; the rest is counted by the harness's `E` line.
const MAX_LISTED: usize = 10_000;

fn column(c: u64) -> u32 {
    u32::try_from(c).unwrap_or(NONE)
}

impl Recording {
    /// An empty recording for values of `vlanes` bytes.
    pub fn new(vlanes: usize, limits: Limits) -> Recording {
        Recording {
            vlanes,
            limits,
            exec: Vec::new(),
            stream: Vec::new(),
            memory: Vec::new(),
            values: Vec::new(),
            dispatch: Vec::new(),
            wait: Vec::new(),
            exec_words: Vec::new(),
            texts: Vec::new(),
            text_of: HashMap::new(),
            open_wait: HashMap::new(),
            diags: Vec::new(),
            lints: Vec::new(),
            notes: Vec::new(),
            events: 0,
            truncated: None,
            last: None,
        }
    }

    /// Is there room for one more event at cycle `c`? The first refusal ends the recording: a table never has a hole.
    fn room(&mut self, c: u64, value: bool) -> bool {
        if self.truncated.is_some() {
            return false;
        }
        let bytes = self.values.len() + if value { self.vlanes } else { 0 };
        if self.events >= self.limits.events || bytes > self.limits.bytes {
            self.truncated = Some(c);
            return false;
        }
        self.events += 1;
        true
    }

    fn value(&mut self, v: &[u8]) -> u32 {
        let index = self.values.len() / self.vlanes;
        self.values.extend_from_slice(v);
        self.values.resize((index + 1) * self.vlanes, 0);
        index as u32
    }

    /// A word that is in SRAM before cycle 0.
    pub fn preload(&mut self, slice: u8, addr: u32, bytes: &[u8]) {
        if self.room(0, true) {
            let v = self.value(bytes);
            self.memory.extend([0, u32::from(slice), addr, v]);
        }
    }

    /// The last cycle anything was seen in.
    pub fn last_cycle(&self) -> Option<u64> {
        self.last
    }

    /// The cycle at which the recording stopped for lack of room.
    pub fn truncated_at(&self) -> Option<u64> {
        self.truncated
    }

    /// A table as bytes.
    pub fn table(&self, t: Table) -> Vec<u8> {
        let words = match t {
            Table::Exec => &self.exec,
            Table::Stream => &self.stream,
            Table::Memory => &self.memory,
            Table::Values => return self.values.clone(),
            Table::Dispatch => &self.dispatch,
            Table::Wait => &self.wait,
        };
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The columns of the `Exec` table, row by row: issue cycle, execute cycle, queue, text index, source line.
    pub fn exec_rows(&self) -> impl Iterator<Item = &[u32]> {
        self.exec.chunks(5)
    }

    /// The instruction texts the `Exec` table refers to.
    pub fn texts(&self) -> &[String] {
        &self.texts
    }

    /// The diagnostics of the run, in order, each as `{"cycle", "queue", "code", "line"}`.
    pub fn diagnostics(&self) -> &[Value] {
        &self.diags
    }

    /// The lints of the run, in order, as [`Recording::diagnostics`].
    pub fn lints(&self) -> &[Value] {
        &self.lints
    }

    /// Fill in the source lines. The k-th parcel a queue dispatches is the k-th parcel of its text; an instruction
    /// executed at issue cycle `c` belongs to the last parcel at or before `c` that holds its word (Repeat and the address
    /// generators issue it again later). Text fetched from SRAM is not in the source, so from the first fetched parcel on
    /// a queue's instructions have no line.
    pub(crate) fn resolve_lines(&mut self, a: &Assembled) {
        type Parcel = (u64, Vec<(u64, u32)>);
        let mut parcels: HashMap<u16, Vec<Parcel>> = HashMap::new();
        for (r, &line) in a.program.records.iter().zip(&a.lines) {
            if ots_format::text::is_nop_word(r.word) {
                continue;
            }
            let queue = parcels.entry(r.queue).or_default();
            match queue.last_mut() {
                Some((cycle, slots)) if *cycle == r.cycle => slots.push((r.word, line as u32)),
                _ => queue.push((r.cycle, vec![(r.word, line as u32)])),
            }
        }
        let mut dispatched: HashMap<u16, Vec<u32>> = HashMap::new();
        for row in self.dispatch.chunks_mut(3) {
            let queue = row[1] as u16;
            let seen = dispatched.entry(queue).or_default();
            if let Some((_, slots)) = parcels.get(&queue).and_then(|p| p.get(seen.len())) {
                row[2] = slots[0].1;
            }
            seen.push(row[0]);
        }
        let mut by_queue: HashMap<u16, Vec<usize>> = HashMap::new();
        for (k, row) in self.exec.chunks(5).enumerate() {
            by_queue.entry(row[2] as u16).or_default().push(k);
        }
        for (queue, mut rows) in by_queue {
            rows.sort_by_key(|&k| self.exec[5 * k]);
            let empty = Vec::new();
            let at = dispatched.get(&queue).unwrap_or(&empty);
            let text = parcels.get(&queue).map_or(&[][..], |p| &p[..]);
            let mut line_of: HashMap<u64, u32> = HashMap::new();
            let mut next = 0;
            for k in rows {
                while next < at.len() && at[next] <= self.exec[5 * k] {
                    match text.get(next) {
                        Some((_, slots)) => line_of.extend(slots.iter().copied()),
                        None => line_of.clear(),
                    }
                    next += 1;
                }
                if let Some(&line) = line_of.get(&self.exec_words[k]) {
                    self.exec[5 * k + 4] = line;
                }
            }
        }
        // a diagnostic is reported at the cycle its instruction dispatches or executes: name the line when only one fits
        let mut lines: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for row in self.exec.chunks(5).filter(|r| r[4] != NONE) {
            lines.entry((row[2], row[1])).or_default().push(row[4]);
        }
        for row in self.dispatch.chunks(3).filter(|r| r[2] != NONE) {
            let e = lines.entry((row[1], row[0])).or_default();
            if e.is_empty() {
                e.push(row[2]);
            }
        }
        for d in self.diags.iter_mut().chain(&mut self.lints) {
            let key = (d["queue"].as_u64().unwrap_or(0) as u32, d["cycle"].as_u64().map_or(NONE, column));
            if let Some(l) = lines.get(&key) {
                if l.iter().all(|x| *x == l[0]) {
                    d["line"] = json!(l[0]);
                }
            }
        }
    }

    /// The part of the recording that is not a table.
    pub fn json(&self) -> Value {
        json!({
            "texts": self.texts,
            "reasons": REASONS,
            "diagnostics": self.diags,
            "lints": self.lints,
            "notes": self.notes,
            "truncated_at": self.truncated,
            "counts": {
                "executed": self.exec.len() / 5,
                "stream_writes": self.stream.len() / 5,
                "memory_writes": self.memory.chunks(4).filter(|r| r[0] != 0).count(),
                "dispatches": self.dispatch.len() / 3,
            },
        })
    }

    fn note(&mut self, c: u64, kind: &str, text: String) {
        if self.notes.len() < MAX_LISTED {
            self.notes.push(json!({"cycle": c, "kind": kind, "text": text}));
        }
    }
}

/// The observer of a run: it hands every event to the harness's trace writer and keeps it in the recording.
pub struct Tap<'a, 'b> {
    trace: &'a mut TraceObserver<'b>,
    rec: &'a mut Recording,
    progress: &'a mut dyn FnMut(u64),
    ticks: u32,
    dma: Option<&'a mut Vec<u8>>,
}

impl<'a, 'b> Tap<'a, 'b> {
    /// Observe into `rec`, forwarding to `trace`.
    pub fn new(trace: &'a mut TraceObserver<'b>, rec: &'a mut Recording, progress: &'a mut dyn FnMut(u64)) -> Self {
        Tap { trace, rec, progress, ticks: 0, dma: None }
    }

    /// Use a packed DMA table instead of bounded text notes. The low two bits of
    /// each little-endian u32 are In/Wait/Out (0/1/2), the upper bits the cycle.
    pub(crate) fn with_dma(mut self, output: &'a mut Vec<u8>) -> Self {
        self.dma = Some(output);
        self
    }
}

impl Observer for Tap<'_, '_> {
    fn horizon_event(&mut self, at: u64) {
        self.rec.last = Some(at);
        self.ticks = self.ticks.wrapping_add(1);
        if self.ticks.is_multiple_of(4096) {
            (self.progress)(at);
        }
    }

    fn srf(&mut self, c: u64, row: Row, stream: u8, gap: u8, v: &[u8]) {
        if self.rec.room(c, true) {
            let value = self.rec.value(v);
            let row = u32::from(row == Row::West);
            self.rec.stream.extend([column(c), row, u32::from(stream), u32::from(gap), value]);
        }
        self.trace.srf(c, row, stream, gap, v);
    }

    fn sram(&mut self, c: u64, slice: u8, addr: u32, v: &[u8]) {
        if self.rec.room(c, true) {
            let value = self.rec.value(v);
            self.rec.memory.extend([column(c) + 1, u32::from(slice), addr, value]);
        }
        self.trace.sram(c, slice, addr, v);
    }

    fn diag(&mut self, c: u64, queue: u16, code: Code) {
        if self.rec.diags.len() < MAX_LISTED {
            self.rec.diags.push(json!({"cycle": c, "queue": queue, "code": code.as_str(), "line": null}));
        }
        self.trace.diag(c, queue, code);
    }

    fn lint(&mut self, c: u64, queue: u16, code: &'static str) {
        if self.rec.lints.len() < MAX_LISTED {
            self.rec.lints.push(json!({"cycle": c, "queue": queue, "code": code, "line": null}));
        }
        self.trace.lint(c, queue, code);
    }

    fn parked_text(&mut self, queue: u16, since: u64, cause: &'static str) {
        let name = ots_isa::queue_name(queue).unwrap_or("?");
        self.rec.note(since, "parked", format!("{name} is parked for good ({cause}) with text it never dispatched"));
    }

    fn dispatch(&mut self, c: u64, queue: u16) {
        if let Some(k) = self.rec.open_wait.remove(&queue) {
            self.rec.wait[k + 1] = column(c.saturating_sub(1)).max(self.rec.wait[k]);
        }
        if self.rec.room(c, false) {
            self.rec.dispatch.extend([column(c), u32::from(queue), NONE]);
        }
    }

    fn tracks_waits(&self) -> bool {
        true
    }

    fn wait(&mut self, c: u64, queue: u16, why: Hold, since: u64) {
        let why = reason(why);
        let from = match self.rec.open_wait.get(&queue) {
            Some(&k) if self.rec.wait[k + 3] == why => {
                self.rec.wait[k + 1] = column(c);
                return;
            }
            // another reason: the earlier wait ends, this one starts now
            Some(&k) => {
                self.rec.wait[k + 1] = column(c.saturating_sub(1)).max(self.rec.wait[k]);
                c
            }
            None => since,
        };
        if self.rec.room(c, false) {
            let k = self.rec.wait.len();
            self.rec.open_wait.insert(queue, k);
            self.rec.wait.extend([column(from), column(c), u32::from(queue), why]);
        }
    }

    fn profiling(&self) -> bool {
        true
    }

    fn exec_element(&mut self, e: &ExecElement) {
        let issue = e.c0 + e.k;
        if !self.rec.room(issue, false) {
            return;
        }
        let next = self.rec.texts.len() as u32;
        let text = *self.rec.text_of.entry(e.instr).or_insert(next);
        if text == next {
            self.rec.texts.push(render(&e.instr));
        }
        // the execute cycle is filled in by `exec_begin`, which follows at once
        self.rec.exec.extend([column(issue), NONE, e.q as u32, text, NONE]);
        self.rec.exec_words.push(encode(&e.instr));
    }

    fn exec_begin(&mut self, _entry: usize, _queue: usize, c: u64) {
        let n = self.rec.exec.len();
        if n >= 5 && self.rec.exec[n - 4] == NONE {
            self.rec.exec[n - 4] = column(c);
        }
    }

    fn ecc(&mut self, e: &EccEvent) {
        let what = match (e.spare, e.unc) {
            (true, _) => "spare-bit report",
            (_, true) => "uncorrectable error",
            _ => "corrected error",
        };
        self.rec.note(e.cycle, "ecc", format!("{what}, {}", e.place()));
        self.trace.ecc(e);
    }

    fn scrub(&mut self, c: u64, slice: u8, addr: u32, sl: u8, unc: bool) {
        self.trace.scrub(c, slice, addr, sl, unc);
    }

    fn mxm_corr(&mut self, c: u64, queue: u16, plane: u8, lane: u16) {
        self.rec.note(c, "ecc", format!("sum check corrected lane {lane} of plane {plane}"));
        self.trace.mxm_corr(c, queue, plane, lane);
    }

    fn link_fec(&mut self, c: u64, link: u8, unc: bool, flit: u8) {
        let what = if unc { "uncorrectable" } else { "corrected" };
        self.rec.note(c, "link", format!("{what} transfer error on link {link}, flit {flit}"));
        self.trace.link_fec(c, link, unc, flit);
    }

    fn host_dma(&mut self, c: u64, what: HostDma) {
        if let Some(dma) = self.dma.as_mut() {
            let kind = match what {
                HostDma::In => 0,
                HostDma::Wait => 1,
                HostDma::Out => 2,
            };
            dma.extend(((column(c) << 2) | kind).to_le_bytes());
            return;
        }
        let text = match what {
            HostDma::In => "the host pushed a vector into the ingress FIFO",
            HostDma::Wait => "the ingress FIFO is full: the host's vector waits",
            HostDma::Out => "PciSend gave the host a vector",
        };
        self.rec.note(c, "host", text.to_string());
        self.trace.host_dma(c, what);
    }

    fn host_irq(&mut self, c: u64, vector: u8) {
        self.rec.note(c, "host", format!("interrupt vector {vector} reached the host"));
        self.trace.host_irq(c, vector);
    }

    fn host_csr(&mut self, c: u64, addr: u64, value: u64) {
        self.rec.note(c, "host", format!("CSR {addr:03x} reads {value:x}"));
        self.trace.host_csr(c, addr, value);
    }

    fn host_csr_remote(&mut self, c: u64, chip: u16, addr: u64, value: u64) {
        self.rec.note(c, "host", format!("CSR {addr:03x} of chip {chip} reads {value:x}"));
        self.trace.host_csr_remote(c, chip, addr, value);
    }

    fn host_pkt(&mut self, c: u64, ctrl: bool, link: u8) {
        self.trace.host_pkt(c, ctrl, link);
    }
}

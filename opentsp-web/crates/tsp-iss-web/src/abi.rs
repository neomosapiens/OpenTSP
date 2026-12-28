//! The exported functions of the WebAssembly module: a C interface that needs no generated glue.
//!
//! The page copies its arguments into memory it gets from [`tsp_alloc`], hands them over with [`tsp_arg`] and calls
//! [`tsp_call`]. The results stay in the module until the next call; [`tsp_result`] and [`tsp_result_len`] say where one
//! lies. Memory growth moves the buffer JavaScript sees, so a result is copied out at once.
//!
//! | Operation | Arguments | Results |
//! |---|---|---|
//! | [`CHECK`] | request JSON, weight packages | summary |
//! | [`RUN`] | request JSON, weight packages | summary, output, input, tables |
//! | [`OPEN`] | `{"kind": "object" \| "weights" \| "case"}`, then the files | summary with `source` and `data` |
//! | [`OBJECT`] | request JSON | summary, output (the `.elf`) |
//! | [`TANG_IMAGE`] | KV observation interval in vectors, linked `image.bin` | boot summary and IQ directory |
//! | [`TANG_TOKEN`] | input ID and prediction flag | next ID, counters per launch |
//! | [`TANG_CACHE`] | {} | summary, output (raw KV bytes) |
//! | [`TANG_ADVANCE`] | start or continue a token, optional capture | launches, optional tables and DMA |
//! | [`TANG_TRACE`] | zero-based launch number | tables and DMA for this restart |
//! | [`TANG_MACHINE`] | {} | chip geometry, no model required |
//!
//! The request is `{"source", "data", "config"?, "max_cycles"?, "trace"?}`. The module is built to abort on panic: a trap
//! leaves the message in the [`PANIC`] result, and the page starts a new instance.
use crate::record::{Recording, Table};
use crate::{check, open, refusal, run, Problem, Request, DATA, DEFAULT_MAX_CYCLES, PROGRAM};
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};

/// Assemble the program and read the data sheet.
pub const CHECK: u32 = 0;
/// Assemble and run.
pub const RUN: u32 = 1;
/// Turn files into text.
pub const OPEN: u32 = 2;
/// Assemble into an object file.
pub const OBJECT: u32 = 3;
/// Start a fresh indexed-dma-v1 deployment in this instance.
pub const TANG_IMAGE: u32 = 4;
/// Run one prefill or decode step on the resident image.
pub const TANG_TOKEN: u32 = 5;
/// Export the current KV interval for comparison with the native simulator.
pub const TANG_CACHE: u32 = 6;
/// Run one or more launches, yielding to the viewer at restart boundaries.
pub const TANG_ADVANCE: u32 = 7;
/// Inspect a completed launch on an isolated ISS, including boot (zero).
pub const TANG_TRACE: u32 = 8;
/// Describe the prototype before loading a linked image.
pub const TANG_MACHINE: u32 = 9;

/// Results 0..5 are the tables of [`Table`]; this one is the summary JSON.
pub const SUMMARY: u32 = 16;
/// The harness's standard output, or the object file.
pub const OUTPUT: u32 = 17;
/// The harness input of the run.
pub const INPUT: u32 = 18;
/// The message of the panic that stopped the module.
pub const PANIC: u32 = 19;

#[derive(Default)]
struct State {
    args: Vec<Vec<u8>>,
    summary: Vec<u8>,
    output: Vec<u8>,
    input: Vec<u8>,
    recording: Option<Recording>,
    /// The table asked for last.
    table: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
    static LEN: Cell<usize> = const { Cell::new(0) };
    // apart from the state, which is borrowed while a call panics
    static PANICKED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "wasm32")]
fn progress(cycle: u64) {
    #[link(wasm_import_module = "env")]
    extern "C" {
        fn tsp_progress(cycle: f64);
    }
    // SAFETY: an import that takes a number and returns nothing.
    unsafe { tsp_progress(cycle as f64) }
}

#[cfg(not(target_arch = "wasm32"))]
fn progress(_cycle: u64) {}

/// Room for an argument of `len` bytes.
#[no_mangle]
pub extern "C" fn tsp_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Hand over the next argument of the coming call.
///
/// # Safety
/// `ptr` came from [`tsp_alloc`] with this `len` and is not used again.
#[no_mangle]
pub unsafe extern "C" fn tsp_arg(ptr: *mut u8, len: usize) {
    // SAFETY: the caller's promise: the allocation is the boxed slice `tsp_alloc` made.
    let arg = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) };
    STATE.with_borrow_mut(|s| s.args.push(arg.into_vec()));
}

/// Run operation `op` on the arguments handed over. Returns 1 when the summary says `"ok": true`, else 0.
#[no_mangle]
pub extern "C" fn tsp_call(op: u32) -> u32 {
    #[cfg(target_arch = "wasm32")]
    std::panic::set_hook(Box::new(|info| {
        PANICKED.with_borrow_mut(|p| *p = info.to_string().into_bytes());
    }));
    STATE.with_borrow_mut(|s| {
        let args = std::mem::take(&mut s.args);
        *s = State::default();
        let summary = call(op, args, s).unwrap_or_else(|p| refusal(&p, &[]));
        s.summary = summary.to_string().into_bytes();
        u32::from(summary["ok"] == true)
    })
}

fn call(op: u32, args: Vec<Vec<u8>>, s: &mut State) -> Result<Value, Problem> {
    let mut args = args.into_iter();
    let head = args.next().unwrap_or_default();
    let head: Value =
        serde_json::from_slice(&head).map_err(|e| Problem::new(PROGRAM, None, format!("request: {e}")))?;
    match op {
        CHECK => Ok(check(&Request { weights: args.collect(), ..request(&head) })),
        RUN => {
            let done = run(&Request { weights: args.collect(), ..request(&head) }, &mut progress)?;
            s.output = done.output;
            s.input = done.input.into_bytes();
            s.recording = Some(done.recording);
            Ok(done.summary)
        }
        OPEN => {
            let files: Vec<Vec<u8>> = args.collect();
            let first = files.first().ok_or_else(|| Problem::new(DATA, None, "no file"))?;
            let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            let p = match head["kind"].as_str() {
                Some("object") => open::object(first, &files[1..])?,
                Some("weights") => open::Project { source: String::new(), data: open::weights(first)? },
                Some("case") => open::case(&text(first), &files.get(1).map_or(String::new(), |f| text(f)), &|_| None)?,
                _ => return Err(Problem::new(DATA, None, "unknown kind of file")),
            };
            Ok(json!({"ok": true, "source": p.source, "data": p.data}))
        }
        OBJECT => {
            let r = request(&head);
            s.output = crate::assemble(&r.source, r.config.as_deref())?.object();
            Ok(json!({"ok": true}))
        }
        TANG_IMAGE | TANG_TOKEN | TANG_CACHE | TANG_ADVANCE | TANG_TRACE | TANG_MACHINE => {
            crate::tang::call(op, &head, args.next(), &mut s.output, &mut s.recording, progress)
                .map_err(|e| Problem::new(PROGRAM, None, e))
        }
        _ => Err(Problem::new(PROGRAM, None, format!("unknown operation {op}"))),
    }
}

fn request(v: &Value) -> Request {
    let text = |k: &str| v[k].as_str().unwrap_or("").to_string();
    Request {
        config: v["config"].as_str().map(str::to_string),
        max_cycles: v["max_cycles"].as_u64().unwrap_or(DEFAULT_MAX_CYCLES),
        trace: v["trace"].as_bool().unwrap_or(false),
        ..Request::new(text("source"), text("data"))
    }
}

/// Where result `kind` of the last call lies. [`tsp_result_len`] gives its length.
#[no_mangle]
pub extern "C" fn tsp_result(kind: u32) -> *const u8 {
    if kind == PANIC {
        return PANICKED.with_borrow(|p| {
            LEN.set(p.len());
            p.as_ptr()
        });
    }
    STATE.with_borrow_mut(|s| {
        let table = match kind {
            0 => Some(Table::Exec),
            1 => Some(Table::Stream),
            2 => Some(Table::Memory),
            3 => Some(Table::Values),
            4 => Some(Table::Dispatch),
            5 => Some(Table::Wait),
            _ => None,
        };
        if let Some(t) = table {
            s.table = s.recording.as_ref().map(|r| r.table(t)).unwrap_or_default();
        }
        let b = match kind {
            SUMMARY => &s.summary,
            OUTPUT => &s.output,
            INPUT => &s.input,
            _ => &s.table,
        };
        LEN.set(b.len());
        b.as_ptr()
    })
}

/// The length in bytes of the result [`tsp_result`] was asked for last.
#[no_mangle]
pub extern "C" fn tsp_result_len() -> usize {
    LEN.get()
}

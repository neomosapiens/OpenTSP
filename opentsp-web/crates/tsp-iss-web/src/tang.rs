//! A sequencer session owns the ISS and DDR across calls. No model operators run here.
use crate::abi::{TANG_ADVANCE, TANG_CACHE, TANG_IMAGE, TANG_MACHINE, TANG_TOKEN, TANG_TRACE};
use crate::record::{Limits, Recording, Tap};
use ots_isa::queue_name;
use ots_profile::Profile;
use serde_json::{json, Value};
use std::cell::RefCell;
use tang_sim::{Board, PRIMED, VECTOR};
use tsp_iss::harness::output::TraceObserver;
use tsp_iss::Geom;

const PROFILE: &[u8] = include_bytes!("../../../../opentsp-fpga/config/tang138k.json");

struct Session {
    profile: Profile,
    board: Board,
    position: u64,
    next: Option<u64>,
    viewing: bool,
    pending: Option<Step>,
}

// The worker can yield between any two launches. Only the sequencer advances
// this cursor. A caller cannot change an input mid-token or supply a decode ID.
struct Step {
    input: u64,
    predict: bool,
    index: usize,
    result: Option<u64>,
}

thread_local! {
    static CURRENT: RefCell<Option<Box<Session>>> = const { RefCell::new(None) };
}

fn profile() -> Result<Profile, String> {
    Profile::from_bytes("tang138k", PROFILE).map_err(|e| e.to_string())
}

impl Session {
    fn begin(&self, head: &Value) -> Result<Step, String> {
        let predict = head["predict"].as_bool().ok_or("missing predict")?;
        let input = match self.next {
            Some(id) if id == self.board.end_token() => return Err("end token reached".into()),
            Some(_) if !predict || head.get("id").is_some() => return Err("decode already started".into()),
            Some(id) => id,
            None => head["id"].as_u64().filter(|&n| n < 65536).ok_or("invalid input ID")?,
        };
        if self.position >= self.board.positions {
            return Err("position limit reached".into());
        }
        Ok(Step { input, predict, index: 0, result: None })
    }

    fn record(&self, index: usize) -> Result<Recording, String> {
        let mut r = Recording::new(VECTOR, Limits::default());
        for (s, a, v) in self.board.initial_sram(index)? {
            r.preload(s, a, v);
        }
        Ok(r)
    }

    fn advance(&mut self, budget: u64, mut tap: Option<&mut Tap>, progress: fn(u64)) -> Result<Value, String> {
        let step = self.pending.as_mut().ok_or("missing token")?;
        let position = self.position;
        let count = self.board.launches(step.predict).len();
        let mut rows = Vec::new();
        let mut prev = self.board.totals;
        let start = prev.cycles;
        let first = step.index;
        progress(0);
        while step.index < count {
            let id = self.board.launch(
                step.input,
                position,
                step.predict,
                step.index,
                tap.take().map(|t| t as &mut dyn tsp_iss::Observer),
            )?;
            step.index += 1;
            step.result = id.or(step.result);
            let now = self.board.totals;
            let active: Vec<_> = self.board.dispatches().iter().enumerate().filter(|(_, n)| **n != 0).collect();
            rows.push(json!({"cycles": now.cycles - prev.cycles, "read": now.read - prev.read,
                             "written": now.written - prev.written, "dispatch": active}));
            prev = now;
            progress(now.cycles - start);
            if now.cycles - start >= budget {
                break;
            }
        }
        let complete = step.index == count;
        let input = step.input;
        let mut next = None;
        if complete {
            if step.result.is_some() != step.predict {
                return Err("unexpected sequencer output".into());
            }
            next = step.result;
            self.next = next;
            self.position += 1;
            self.pending = None;
        }
        Ok(json!({"ok": true, "input": input, "position": position, "next": next, "complete":complete,
            "start":first,"total": prev.cycles, "stages": prev.stages, "cycles": prev.cycles - start, "rows": rows}))
    }
}

// A page is a complete recording from exactly one restart. Refuse a partial
// recording rather than silently displaying an incomplete history.
fn page(summary: &mut Value, index: usize, r: &Recording) -> Result<(), String> {
    if let Some(c) = r.truncated_at() {
        return Err(format!("launch {index} exceeded the recording limit at cycle {c}"));
    }
    if !r.diagnostics().is_empty() || !r.lints().is_empty() {
        return Err(format!("diagnostic in launch {index}"));
    }
    summary["launch"] = json!(index);
    summary["last_cycle"] = json!(r.last_cycle().unwrap_or(0));
    summary["recording"] = r.json();
    Ok(())
}

pub(super) fn call(
    op: u32,
    head: &Value,
    image: Option<Vec<u8>>,
    output: &mut Vec<u8>,
    recording: &mut Option<Recording>,
    progress: fn(u64),
) -> Result<Value, String> {
    if op == TANG_MACHINE {
        let p = profile()?;
        return Ok(json!({"ok":true,"machine":crate::machine_json(&p,&Geom::new(&p)), "prime":PRIMED}));
    }
    CURRENT.with_borrow_mut(|slot| {
        if op == TANG_IMAGE {
            *slot = None;
            let profile = profile()?;
            let address = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("bad KV interval");
            let kv = match head.get("kv") {
                None => None,
                Some(pair) => Some((address(&pair[0])?, address(&pair[1])?)),
            };
            let viewing = head["history"] == true;
            let load = if viewing { Board::with_history } else { Board::from_image };
            let board = load(&profile, image.ok_or("missing image.bin")?, kv)?;
            let mut launches = Vec::new();
            for (name, layer) in board.launches(true) {
                let mut queues = Vec::new();
                for (q, words) in board.queue_images(name).ok_or("missing launch")? {
                    queues.push(json!([q, queue_name(*q), words.len(), words.first()]));
                }
                launches.push(json!({"address": name, "layer": layer, "queues": queues}));
            }
            let result = json!({
                "ok": true, "positions": board.positions, "stop": board.end_token(), "cycles": board.totals.cycles,
                "read":board.totals.read,"written":board.totals.written,
                "prefix": board.launches(false).len(), "launches": launches,
            });
            *slot = Some(Box::new(Session { profile, board, position: 0, next: None, viewing, pending: None }));
            return Ok(result);
        }
        let s = slot.as_mut().ok_or("load a linked image first")?;
        if op == TANG_CACHE {
            output.extend_from_slice(s.board.cache()?);
            return Ok(json!({"ok": true, "bytes": output.len()}));
        }
        if op == TANG_TRACE {
            let index = head["launch"].as_u64().and_then(|i| usize::try_from(i).ok()).ok_or("invalid launch")?;
            let mut r = s.record(index)?;
            let mut sink = std::io::sink();
            let mut trace = TraceObserver::new(&mut sink, false);
            s.board.replay(&s.profile, index, &mut Tap::new(&mut trace, &mut r, &mut |_| {}).with_dma(output))?;
            let mut summary = json!({"ok":true});
            page(&mut summary, index, &r)?;
            *recording = Some(r);
            return Ok(summary);
        }
        debug_assert!(op == TANG_TOKEN || op == TANG_ADVANCE);
        if op == TANG_ADVANCE && !s.viewing {
            return Err("enable history at boot".into());
        }
        if s.pending.is_none() {
            s.pending = Some(s.begin(head)?);
        } else if op == TANG_TOKEN || head.get("id").is_some() || head.get("predict").is_some() {
            return Err("cannot replace a token in progress".into());
        }
        let capture = op == TANG_ADVANCE && head["capture"] == true;
        let result = if capture {
            let index = s.board.totals.stages as usize;
            let mut r = s.record(index)?;
            let mut sink = std::io::sink();
            let mut trace = TraceObserver::new(&mut sink, false);
            let mut quiet = |_| {};
            let mut tap = Tap::new(&mut trace, &mut r, &mut quiet).with_dma(output);
            s.advance(0, Some(&mut tap), progress).and_then(|mut summary| {
                page(&mut summary, index, &r)?;
                *recording = Some(r);
                Ok(summary)
            })
        } else {
            let budget = if op == TANG_TOKEN { u64::MAX } else { head["budget"].as_u64().unwrap_or(0) };
            s.advance(budget, None, progress)
        };
        if result.is_err() {
            *slot = None; // A failed launch may have partially updated the persistent state.
        }
        result
    })
}

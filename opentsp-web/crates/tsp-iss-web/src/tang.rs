//! A sequencer session owns the ISS and DDR across calls. No model operators run here.
use crate::abi::{TANG_CACHE, TANG_IMAGE, TANG_TOKEN};
use ots_isa::queue_name;
use ots_profile::Profile;
use serde_json::{json, Value};
use std::cell::RefCell;
use tang_sim::Board;

const PROFILE: &[u8] = include_bytes!("../../../../opentsp-fpga/config/tang138k.json");

struct Session {
    board: Board,
    position: u64,
    next: Option<u64>,
}

thread_local! {
    static CURRENT: RefCell<Option<Box<Session>>> = const { RefCell::new(None) };
}

pub(super) fn call(
    op: u32,
    head: &Value,
    image: Option<Vec<u8>>,
    output: &mut Vec<u8>,
    progress: fn(u64),
) -> Result<Value, String> {
    CURRENT.with_borrow_mut(|slot| {
        if op == TANG_IMAGE {
            *slot = None;
            let profile = Profile::from_bytes("tang138k", PROFILE).map_err(|e| e.to_string())?;
            let address = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("bad KV interval");
            let kv = match head.get("kv") {
                None => None,
                Some(pair) => Some((address(&pair[0])?, address(&pair[1])?)),
            };
            let board = Board::from_image(&profile, image.ok_or("missing image.bin")?, kv)?;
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
                "prefix": board.launches(false).len(), "launches": launches,
            });
            *slot = Some(Box::new(Session { board, position: 0, next: None }));
            return Ok(result);
        }
        let s = slot.as_mut().ok_or("load a linked image first")?;
        if op == TANG_CACHE {
            output.extend_from_slice(s.board.cache()?);
            return Ok(json!({"ok": true, "bytes": output.len()}));
        }
        debug_assert_eq!(op, TANG_TOKEN);
        let predict = head["predict"].as_bool().ok_or("missing predict")?;
        let id = match s.next {
            Some(id) if id == s.board.end_token() => return Err("end token reached".into()),
            Some(_) if !predict || head.get("id").is_some() => return Err("decode already started".into()),
            Some(id) => id,
            None => head["id"].as_u64().filter(|&n| n < 65536).ok_or("invalid input ID")?,
        };
        let mut rows = Vec::new();
        let mut prev = s.board.totals;
        let start = prev.cycles;
        progress(0);
        let result = s.board.token(id, s.position, predict, &mut |b, _, _| {
            let now = b.totals;
            let active: Vec<_> = b.dispatches().iter().enumerate().filter(|(_, n)| **n != 0).collect();
            rows.push(json!({"cycles": now.cycles - prev.cycles, "read": now.read - prev.read,
                             "written": now.written - prev.written, "dispatch": active}));
            prev = now;
            progress(now.cycles - start);
            Ok(())
        });
        let next = match result {
            Ok(next) if next.is_some() == predict => next,
            other => {
                *slot = None; // A failed launch may have partially updated the persistent state.
                return Err(other.err().unwrap_or_else(|| "unexpected sequencer output".into()));
            }
        };
        s.next = next;
        s.position += 1;
        Ok(json!({"ok": true, "input": id, "position": s.position - 1, "next": next,
            "total": prev.cycles, "stages": prev.stages, "cycles": prev.cycles - start, "rows": rows}))
    })
}

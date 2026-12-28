//! Check the TSPC sequencer ABI independently of the JSON package loader.
use ots_profile::Profile;
use std::path::Path;
use tang_sim::Board;
use tsp_iss::Observer;

#[derive(Default)]
struct Writes {
    events: Vec<(u64, u8, u32, [u8; 32])>,
    dispatches: Vec<(u64, u16)>,
}
impl Observer for Writes {
    fn sram(&mut self, c: u64, s: u8, a: u32, v: &[u8]) {
        self.events.push((c, s, a, v[..32].try_into().unwrap()));
    }
    fn dispatch(&mut self, c: u64, q: u16) {
        self.dispatches.push((c, q));
    }
}

const PROFILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/tang138k.json");

fn image() -> Vec<u8> {
    // Empty launch, boot, empty prefix, one launch in the full list, header.
    let mut words = [0u32; 40];
    words[8] = 1 << 31;
    words[24] = 1 << 31;
    words[32..37].copy_from_slice(&[1, 2, 3, 256, 65535]);
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

// As in the ISS replay tests, the widest Machine and debug copies of the board exceed
// a test thread's default stack. The equivalence test holds two machines at once.
fn on_big_stack(body: fn()) {
    let t = std::thread::Builder::new().stack_size(32 << 20).spawn(body).unwrap();
    if let Err(e) = t.join() {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn linked_entry_points_and_rejections() {
    on_big_stack(check_entry_points);
}

fn check_entry_points() {
    let profile = Profile::load_file("tang138k", PROFILE).unwrap();
    let load = |data| Board::from_image(&profile, data, None);
    let board = load(image()).unwrap();
    assert_eq!(board.totals.stages, 1);
    let mut observer = Writes::default();
    assert!(board.replay(&profile, 0, &mut observer).is_err());
    let traced = Board::with_history(&profile, image(), None).unwrap();
    assert!(traced.replay(&profile, 0, &mut observer).is_ok());
    assert!(traced.replay(&profile, 1, &mut observer).is_err());
    assert_eq!(traced.totals, board.totals);
    assert!(board.launches(false).is_empty());
    assert_eq!(board.launches(true), &[("@0".to_string(), 0)]);
    assert_eq!(board.end_token(), 65535);
    assert!(load(vec![0; 31]).is_err());
    for (i, value) in [(0, 1), (2, 1), (8, 0), (9, 1), (24, 0x80000001), (32, 4), (35, 0)] {
        let mut data = image();
        data[i * 4..][..4].copy_from_slice(&u32::to_le_bytes(value));
        assert!(load(data).is_err(), "word {i} was accepted");
    }
    let mut data = image();
    data[24 * 4..32 * 4].fill(0x80);
    assert!(load(data).is_err());
}

// Supply the original package outside the checkout. Nothing in the public fixture includes the weights.
#[test]
#[ignore = "set TANG_TEST_PACKAGE to the compiled TinyStories-8M directory"]
fn linked_image_matches_the_separate_package_at_every_launch() {
    on_big_stack(compare_package);
}

fn compare_package() {
    let dir = std::env::var("TANG_TEST_PACKAGE").unwrap();
    let dir = Path::new(&dir);
    let profile = Profile::load_file("tang138k", PROFILE).unwrap();
    let mut linked =
        Board::from_image(&profile, std::fs::read(dir.join("image.bin")).unwrap(), Some((1197568, 1263104))).unwrap();
    let mut split = Board::new(Path::new(PROFILE), dir).unwrap();
    assert_eq!(linked.totals, split.totals);
    for predict in [false, true] {
        let a = linked.launches(predict);
        let b = split.launches(predict);
        assert_eq!(a.len(), b.len());
        for ((desc, l), (name, r)) in a.iter().zip(b) {
            assert_eq!(l, r);
            let queues = |board: &Board, key: &str| {
                let mut q = board.queue_images(key).unwrap().to_vec();
                q.sort_by_key(|e| e.0);
                q
            };
            assert_eq!(queues(&linked, desc), queues(&split, name));
        }
    }
    for (position, token) in [7454, 2402, 257, 640, 11, 612, 373, 257, 1310, 2576, 3706].into_iter().enumerate() {
        let mut reference = Vec::new();
        let next = split
            .token(token, position as u64, position >= 3, &mut |b, _, _| {
                reference.push(b.totals);
                Ok(())
            })
            .unwrap();
        let mut got = Vec::new();
        let result = linked
            .token(token, position as u64, position >= 3, &mut |b, _, _| {
                got.push(b.totals);
                Ok(())
            })
            .unwrap();
        assert_eq!(result, next);
        assert_eq!(got, reference);
        assert_eq!(linked.cache().unwrap(), split.cache().unwrap());
    }
    assert_eq!(linked.totals.cycles, 12180327);
}

// Check history in reverse order, after later launches have overwritten SRAM and
// updated the very same DDR vectors (including single-byte writes to transposed V).
#[test]
#[ignore = "set TANG_TEST_PACKAGE to the compiled TinyStories-8M directory"]
fn rewind_keeps_the_live_sequencer_intact() {
    on_big_stack(check_rewind);
}

fn check_rewind() {
    let dir = std::env::var("TANG_TEST_PACKAGE").unwrap();
    let profile = Profile::load_file("tang138k", PROFILE).unwrap();
    let image = std::fs::read(Path::new(&dir).join("image.bin")).unwrap();
    let mut b = Board::with_history(&profile, image, Some((1197568, 1263104))).unwrap();
    let mut snapshots = Vec::new();
    let mut next = None;
    for (pos, token) in [7454, 2402, 257, 640, 11, 612, 373, 257, 1310, 2576, 3706].into_iter().enumerate() {
        let predict = pos >= 3;
        if let Some(id) = next {
            assert_eq!(token, id);
        }
        for k in 0..b.launches(predict).len() {
            let mut live = Writes::default();
            next = b.launch(token, pos as u64, predict, k, Some(&mut live)).unwrap();
            snapshots.push(live);
        }
        assert_eq!(next.is_some(), predict);
    }
    assert_eq!(next, Some(20037));
    let kv = b.cache().unwrap().to_vec();
    let end = b.totals;
    assert_eq!(end.cycles, 12180327);
    for (i, live) in snapshots.into_iter().enumerate().rev() {
        let mut replay = Writes::default();
        b.replay(&profile, i + 1, &mut replay).unwrap();
        assert_eq!(live.dispatches, replay.dispatches, "dispatch launch {}", i + 1);
        assert_eq!(live.events, replay.events, "SRAM writes launch {}", i + 1);
    }
    for (s, a, v) in b.initial_sram(end.stages as usize).unwrap() {
        assert_eq!(*v, b.sram(s, a).unwrap());
    }
    assert_eq!(b.cache().unwrap(), kv);
    assert_eq!(b.totals, end);
}

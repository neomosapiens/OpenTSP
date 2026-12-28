//! Check the TSPC sequencer ABI independently of the JSON package loader.
use ots_profile::Profile;
use std::path::Path;
use tang_sim::Board;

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

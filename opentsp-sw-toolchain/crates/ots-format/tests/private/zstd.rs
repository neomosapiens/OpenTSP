//! The two Zstandard implementations against each other.
use super::{native, portable};

type Decompress = fn(&[u8], usize) -> Result<Vec<u8>, &'static str>;
const READERS: [Decompress; 2] = [native::decompress, portable::decompress];

/// Contents from constant to incompressible, around the sizes where the format changes its coding.
fn contents() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for size in [0, 1, 4, 31, 32, 255, 256, 1023, 1024, 16383, 16384, 131_071, 131_072, 131_073, 700_000] {
        for alphabet in [1u32, 2, 17, 256] {
            let mut x = 0x9e37_79b9u32 ^ size as u32;
            let random = (0..size).map(|_| {
                x = x.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
                ((x >> 16) % alphabet) as u8
            });
            out.push(random.collect());
        }
        // records as in an instruction image: a repeated word with a counter
        out.push((0..size).map(|i| if i % 8 == 0 { (i / 8) as u8 } else { [0x13, 0, 0x7f, 1][i % 4] }).collect());
    }
    out
}

#[test]
fn both_implementations_read_the_frames_of_both() {
    for raw in contents() {
        for frame in [native::compress(&raw), portable::compress(&raw)] {
            for read in READERS {
                assert_eq!(read(&frame, raw.len()).as_ref(), Ok(&raw), "{} bytes", raw.len());
            }
        }
    }
}

#[test]
fn both_implementations_refuse_what_is_not_one_frame_of_the_size() {
    let raw = contents().pop().unwrap();
    let frame = native::compress(&raw);
    // the same content with a checksum (flag 4 of the descriptor, then the low 32 bits of its XXH64), here a wrong one
    let mut summed = frame.clone();
    summed[4] |= 4;
    summed.extend([0; 4]);
    let twice = [&frame[..], &frame[..]].concat();
    let longer = [&frame[..], &[0]].concat();
    for read in READERS {
        assert!(read(&frame, raw.len()).is_ok());
        assert!(read(&frame, raw.len() - 1).is_err());
        assert!(read(&frame, raw.len() + 1).is_err());
        assert!(read(&frame[..frame.len() - 1], raw.len()).is_err());
        assert!(read(&longer, raw.len()).is_err());
        assert!(read(&twice, 2 * raw.len()).is_err());
        assert!(read(&summed, raw.len()).is_err());
        assert!(read(&[], 0).is_err());
        assert!(read(&raw, raw.len()).is_err());
    }
}

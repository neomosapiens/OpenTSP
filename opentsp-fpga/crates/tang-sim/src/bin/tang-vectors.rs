// SPDX-License-Identifier: Apache-2.0
//! Test vectors for the arithmetic RTL, with results from `tsp-numerics`: records of little-endian `u32` words on stdout, the
//! inputs of the unit and then its expected result.
//!
//! usage: tang-vectors lane|dot|exp|tanh|rsqrt COUNT [SEED] [--fault]
//!        tang-vectors exp|tanh|rsqrt --from X COUNT      COUNT consecutive inputs from the bit pattern X (hexadecimal)
//!
//! `--fault` flips one bit of the result in the middle of the stream, which the testbench must report.

use std::io::Write;
use tsp_numerics::lanes::{apply, LaneOp};
use tsp_numerics::mxm::f16_dot_reference;
use tsp_numerics::transcendental::fp_transcendental;
use tsp_numerics::types::EType;

/// xorshift64*
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.next() as u64 * n as u64) >> 32) as u32
    }
}

/// (exponent bits, fraction bits) of a float type.
fn shape(t: EType) -> Option<(u32, u32)> {
    match t {
        EType::F16 => Some((5, 10)),
        EType::F32 => Some((8, 23)),
        EType::E4M3 => Some((4, 3)),
        EType::E5M2 => Some((5, 2)),
        _ => None,
    }
}

/// An element: corner cases, small integers, a neighbour of `near` or anything.
fn element(r: &mut Random, t: EType, near: u32) -> u32 {
    let bits = t.nbits();
    let mask = (u64::from(u32::MAX) >> (32 - bits)) as u32;
    let sign = (r.next() & 1) << (bits - 1);
    if let Some((_, fraction)) = shape(t) {
        let top = (mask >> 1) & !((1 << fraction) - 1); // the exponent field, all ones
        return match r.below(12) {
            0 => sign,
            1 => sign | top,
            2 => sign | top | (r.next() & ((1 << fraction) - 1)),
            3 => sign | (r.next() & ((1 << fraction) - 1)),
            4 => sign | (top - 1 - r.below(4)),
            5 => sign | ((1 << fraction) - 2 + r.below(4)),
            6 => sign | (r.next() & (mask >> 1) & !((1 << fraction) - 1)),
            7 | 8 => (near ^ (r.next() & (1 << (bits - 1)))).wrapping_add(r.below(7)).wrapping_sub(3) & mask,
            // an exponent within the reach of the alignment
            9 => {
                (sign | (near & (mask >> 1))).wrapping_add(r.below(60) << fraction).wrapping_sub(30 << fraction) & mask
            }
            _ => r.next() & mask,
        };
    }
    match r.below(6) {
        0 => 0,
        1 => r.below(9).wrapping_sub(4) & mask,
        2 => (mask >> 1).wrapping_add(r.below(5)).wrapping_sub(2) & mask,
        3 => near.wrapping_add(r.below(3)).wrapping_sub(1) & mask,
        4 => (r.next() & mask) >> r.below(bits),
        _ => r.next() & mask,
    }
}

/// Every operation of the lane: its code in the RTL and its meaning.
fn lane_operations() -> Vec<(u32, LaneOp)> {
    let mut all = Vec::new();
    for t in EType::ALL {
        let code = |fn_: u32, d: EType| fn_ | (t.code() as u32) << 8 | (d.code() as u32) << 12;
        all.extend((0..14).map(|o| (code(o, t), LaneOp::Bin(o, t))));
        all.extend([14, 15, 16, 20].map(|o| (code(o, t), LaneOp::Un(o, t))));
        let modes = if t.is_bool() { 2 } else { 6 };
        all.extend((0..modes).map(|o| (code(32 + o, t), LaneOp::Cmp(o, t))));
        all.push((code(40, t), LaneOp::Mask(t)));
        all.push((code(41, t), LaneOp::Select(t)));
        all.extend(EType::ALL.map(|d| (code(42, d), LaneOp::Cvt(t, d))));
    }
    all
}

fn lane(count: usize, r: &mut Random, emit: &mut dyn FnMut(&[u32])) {
    let operations = lane_operations();
    for i in 0..count {
        let (code, op) = operations[i % operations.len()];
        let t = EType::from_code((code >> 8 & 15) as u8).unwrap();
        let near = r.next();
        let x = element(r, t, near);
        let y = element(r, t, x);
        let m = element(r, t, 0);
        emit(&[code, x, y, m, apply(op, x, y, m)]);
    }
}

fn dot(count: usize, r: &mut Random, emit: &mut dyn FnMut(&[u32])) {
    for i in 0..count {
        // Rows of ordinary values, of a narrow range, sparse, cancelling, and with special values.
        let kind = i % 8;
        let value = |r: &mut Random, lane: usize| -> u32 {
            match kind {
                0 => r.next() & 0xffff,
                1 | 2 => (r.next() & 0x83ff) | (10 + r.below(8)) << 10,
                3 if lane % 9 != 1 => r.next() & 0x8000,
                4 => (r.next() & 0x83ff) | r.below(3) << 10,
                5 => element(r, EType::F16, 0x3c00) & 0xffff,
                6 => (r.next() & 0x83ff) | r.below(31) << 10,
                _ => (r.next() & 0x83ff) | r.below(30) << 10,
            }
        };
        let mut w: Vec<u32> = (0..32).map(|l| value(r, l)).collect();
        let mut x: Vec<u32> = (0..32).map(|l| value(r, l)).collect();
        if kind == 7 {
            for l in 0..15 {
                (w[2 * l + 1], x[2 * l + 1]) = (x[2 * l], w[2 * l] ^ 0x8000);
            }
        }
        if i % 97 == 0 {
            w.fill(r.next() & 0x8000);
        }
        let plane = |v: &[u32], shift: u32| -> Vec<u8> { v.iter().map(|e| (e >> shift) as u8).collect() };
        let result = f16_dot_reference(&plane(&w, 0), &plane(&w, 8), &plane(&x, 0), &plane(&x, 8));
        let mut record: Vec<u32> = w.chunks(2).chain(x.chunks(2)).map(|p| p[0] | p[1] << 16).collect();
        record.push(result);
        emit(&record);
    }
}

fn function(op: u32, count: usize, r: &mut Random, emit: &mut dyn FnMut(&[u32])) {
    for i in 0..count {
        let x = match i % 4 {
            0 => element(r, EType::F32, 0x3f80_0000),
            1 => r.next(),
            _ => (r.next() & 0x807f_ffff) | (100 + r.below(36)) << 23,
        };
        let x = if op == 23 && i % 16 != 0 { x & 0x7fff_ffff } else { x };
        emit(&[op, x, fp_transcendental(op, tsp_numerics::fp::FMT32, x)]);
    }
}

fn consecutive(name: &str, from: u32, count: u32) {
    let op = match name {
        "tanh" => 21,
        "exp" => 22,
        _ => 23,
    };
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    for x in from..from + count {
        let mut record = [0u8; 12];
        for (d, v) in record.chunks_mut(4).zip([op, x, fp_transcendental(op, tsp_numerics::fp::FMT32, x)]) {
            d.copy_from_slice(&v.to_le_bytes());
        }
        out.write_all(&record).expect("the reader stopped");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.get(1).is_some_and(|a| a == "--from") {
        let from = u32::from_str_radix(&args[2], 16).expect("a hexadecimal bit pattern");
        return consecutive(&args[0], from, args[3].parse().expect("a count"));
    }
    let fault = args.iter().any(|a| a == "--fault");
    let args: Vec<&String> = args.iter().filter(|a| *a != "--fault").collect();
    let usage = "usage: tang-vectors lane|dot|exp|tanh|rsqrt COUNT [SEED] [--fault]";
    let count: usize = args.get(1).expect(usage).parse().expect(usage);
    let seed: u64 = args.get(2).map_or(1, |s| s.parse().expect(usage));
    let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    let mut n = 0;
    let mut emit = |words: &[u32]| {
        let mut words = words.to_vec();
        if fault && n == count / 2 {
            *words.last_mut().unwrap() ^= 1;
        }
        n += 1;
        for w in words {
            if out.write_all(&w.to_le_bytes()).is_err() {
                std::process::exit(0); // the reader stopped
            }
        }
    };
    match args[0].as_str() {
        "lane" => lane(count, &mut r, &mut emit),
        "dot" => dot(count, &mut r, &mut emit),
        "tanh" => function(21, count, &mut r, &mut emit),
        "exp" => function(22, count, &mut r, &mut emit),
        "rsqrt" => function(23, count, &mut r, &mut emit),
        _ => panic!("{usage}"),
    }
}

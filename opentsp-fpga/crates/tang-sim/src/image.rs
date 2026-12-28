//! Decode the linked indexed-dma-v1 image emitted by tspc/_indexed_io.py.
//! Addresses in the header, entry lists, launches and DMA descriptors are in 32-byte vectors.
use super::{Board, Error, Fault, Index, Machine, NoLinks, Profile, Stage, Totals, Transfer, MAX_CYCLES, VECTOR};
use std::collections::HashMap;

const ADDRESS: u32 = (1 << 25) - 1;
const HOST: u32 = 1 << 29;

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

fn vector(data: &[u8], at: usize) -> Result<[u32; 8], Error> {
    if at >= data.len() / VECTOR {
        return Err(format!("missing image vector {at}"));
    }
    let bytes = &data[at * VECTOR..];
    Ok(std::array::from_fn(|i| word(&bytes[4 * i..])))
}

fn descriptor(d: [u32; 8], output: bool, count: &mut u64) -> Result<Option<Transfer>, Error> {
    if output && d == [HOST, 0, 0, 0, 4096, 4096, 4096, 8192] {
        return Ok(None); // Two vectors to the sequencer carry the low and high bytes of the result.
    }
    if d[0] & !(ADDRESS | (7 << 26)) != 0 || d[1..4].iter().any(|&v| v > ADDRESS) {
        return Err("invalid DMA address or flags".into());
    }
    let index = match d[0] >> 26 & 3 {
        0 => Index::None,
        1 => Index::Position,
        2 => Index::Token,
        _ => return Err("invalid DMA index".into()),
    };
    let mut levels = Vec::new();
    let mut length = 1;
    for &level in &d[4..] {
        let n = u64::from(level >> 12);
        length *= n;
        if n == 0 || length > MAX_CYCLES {
            return Err("invalid DMA loop extent".into());
        }
        if n > 1 {
            levels.push((n, u64::from(level & 4095)));
        }
    }
    *count += length;
    if *count > MAX_CYCLES {
        return Err("DMA exceeds the simulator's stage horizon".into());
    }
    Ok(Some(Transfer {
        base: (d[0] & ADDRESS).into(),
        levels,
        layer: d[1].into(),
        index,
        row: (d[2].into(), d[3].into()),
        lane: d[0] & (1 << 28) != 0,
    }))
}

fn launch(data: &[u8], at: usize) -> Result<Stage, Error> {
    let h = vector(data, at)?;
    if h[2] > 0xffff || h[3..] != [0; 5] || u64::from(h[0]) + u64::from(h[1]) != at as u64 {
        return Err(format!("invalid launch header at {at}"));
    }
    let mut text = &data[h[0] as usize * VECTOR..at * VECTOR];
    let mut images = Vec::new();
    while !text.is_empty() {
        let tag = word(text);
        if tag == 0 && text.len() < VECTOR && text.iter().all(|&b| b == 0) {
            break;
        }
        let q = (tag >> 24) as u16;
        let n = (tag & 0xffffff) as usize;
        if q >= ots_isa::DATA_QUEUES
            || !(1..=128).contains(&n)
            || text.len() < 4 * (n + 1)
            || images.iter().any(|(other, _)| *other == q)
        {
            return Err(format!("invalid IQ record in launch {at}"));
        }
        let end = 4 * (n + 1);
        images.push((q, text[4..end].chunks_exact(4).map(word).collect()));
        text = &text[end..];
    }
    let mut into = Vec::new();
    let mut out = Vec::new();
    let inputs = (h[2] & 255) as usize;
    let (mut reads, mut writes) = (0, 0);
    for i in 0..inputs + (h[2] >> 8) as usize {
        let d = vector(data, at + 1 + i)?;
        if i < inputs {
            into.push(descriptor(d, false, &mut reads)?.ok_or("host descriptor on input")?);
        } else {
            out.push(descriptor(d, true, &mut writes)?);
        }
    }
    Ok(Stage { images, into, out })
}

impl Board {
    /// Boot a linked TSPC image, using only its binary lists, queue words and DMA descriptors.
    /// The optional KV interval (vector addresses, end exclusive) is for observation only.
    /// As with the directory loader, use a trusted deployment and verify its digest before loading.
    pub fn from_image(profile: &Profile, ddr: Vec<u8>, kv: Option<(usize, usize)>) -> Result<Self, Error> {
        Self::load_image(profile, ddr, kv, false)
    }

    /// Boot as in [`Board::from_image`], retaining restart boundaries for [`Board::replay`].
    pub fn with_history(profile: &Profile, ddr: Vec<u8>, kv: Option<(usize, usize)>) -> Result<Self, Error> {
        Self::load_image(profile, ddr, kv, true)
    }

    fn load_image(profile: &Profile, ddr: Vec<u8>, kv: Option<(usize, usize)>, record: bool) -> Result<Self, Error> {
        if ddr.is_empty() || !ddr.len().is_multiple_of(VECTOR) || ddr.len() / VECTOR > 1 << 25 {
            return Err("invalid linked image length".into());
        }
        let last = ddr.len() / VECTOR - 1;
        let h = vector(&ddr, last)?;
        let [a, b, c] = [h[0] as usize, h[1] as usize, h[2] as usize];
        if a >= b || b >= c || c >= last || !(1..=65536).contains(&h[3]) || h[4] > 65535 || h[5..] != [0; 3] {
            return Err("invalid indexed-dma-v1 header".into());
        }
        let cache = match kv {
            Some((lo, hi)) if lo <= hi && hi <= a => Some((lo * VECTOR, hi * VECTOR)),
            Some(_) => return Err("invalid KV interval".into()),
            None => None,
        };
        let mut stages = HashMap::new();
        let mut entries = |start: usize, end: usize| {
            let mut steps = Vec::new();
            let mut done = false;
            for raw in ddr[start * VECTOR..end * VECTOR].chunks_exact(4) {
                let entry = word(raw);
                if entry == 0 {
                    done = true;
                    continue;
                }
                if done || entry >> 31 == 0 {
                    return Err("invalid launch list entry".to_string());
                }
                let addr = (entry & ADDRESS) as usize;
                let name = format!("@{addr}");
                if !stages.contains_key(&name) {
                    stages.insert(name.clone(), launch(&ddr[..a * VECTOR], addr)?);
                }
                steps.push((name, u64::from(entry >> 25 & 63)));
            }
            if !done {
                return Err("unterminated launch list".into());
            }
            Ok(steps)
        };
        let boot = entries(a, b)?;
        let prompt = entries(b, c)?;
        let generate = entries(c, last)?;
        if boot.len() != 1 || generate.is_empty() || !generate.starts_with(&prompt) {
            return Err("invalid boot, prefill or decode lists".into());
        }
        Self {
            history: record.then(super::History::default),
            chip: Machine::new(profile, 0, Box::new(NoLinks))?,
            ddr,
            stages,
            boot,
            prompt,
            generate,
            cache,
            end_token: h[4].into(),
            dispatches: vec![0; usize::from(ots_isa::DATA_QUEUES)],
            positions: h[3].into(),
            totals: Totals::default(),
            fault: Fault::default(),
        }
        .boot()
    }

    /// Launch names (descriptor vector addresses for a binary image) and layer fields, in list order.
    pub fn launches(&self, predict: bool) -> &[(String, u64)] {
        if predict {
            &self.generate
        } else {
            &self.prompt
        }
    }

    /// Initial queue text, before any dynamically fetched pages.
    pub fn queue_images(&self, name: &str) -> Option<&[(u16, Vec<u32>)]> {
        self.stages.get(name).map(|s| s.images.as_slice())
    }

    /// Dispatch events per data queue in the last stage, collected for linked images.
    pub fn dispatches(&self) -> &[u32] {
        &self.dispatches
    }
}

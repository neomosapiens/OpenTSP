//! Optional launch history for a linked image. A restart retains SRAM. Outside the chip,
//! only the DMA destinations can change. Keep those two sets of words, not a second image,
//! a Machine per restart, or the event tables of every cycle of an entire sequence.
use super::{Board, Counters, Error, Machine, NoLinks, Observer, Profile, MAX_CYCLES, VECTOR};
use std::collections::{BTreeMap, HashMap};

type Word = [u8; VECTOR];
type Revisions = Vec<(usize, usize)>;

// A projection can overwrite the same location thousands of times. Only its
// final value crosses the restart. Share repeated data (including zero planes)
// without a hash table as large as the history. Lookups use stable indices,
// and a new slab never copies the old one during WebAssembly memory growth.
const SLAB: usize = 16384; // 512 KiB of vectors
#[derive(Default)]
struct Words {
    slabs: Vec<Vec<Word>>,
    recent: HashMap<Word, usize>,
}

impl Words {
    fn get(&self, i: usize) -> &Word {
        &self.slabs[i / SLAB][i % SLAB]
    }

    fn save(&mut self, word: Word) -> usize {
        if let Some(&i) = self.recent.get(&word) {
            return i;
        }
        if self.slabs.last().is_none_or(|s| s.len() == SLAB) {
            self.slabs.push(Vec::with_capacity(SLAB));
            self.recent.clear();
        }
        let base = (self.slabs.len() - 1) * SLAB;
        let slab = self.slabs.last_mut().expect("allocated above");
        let i = base + slab.len();
        slab.push(word);
        self.recent.insert(word, i);
        i
    }
}

#[derive(Default)]
struct Cell {
    value: Word,
    dirty: bool,
    versions: Revisions,
}

#[derive(Default)]
pub(super) struct History {
    // The last store to this address *during* a launch.
    sram: BTreeMap<(u8, u32), Cell>,
    words: Words,
    // The previous contents *before* the first overwrite in a launch, including masked writes.
    ddr: HashMap<u64, Revisions>,
    launches: Vec<(String, Counters, u64, u64)>,
}

impl History {
    pub(super) fn store(&mut self, slice: u8, address: u32, bytes: &[u8]) {
        let cell = self.sram.entry((slice, address)).or_default();
        cell.value.copy_from_slice(&bytes[..VECTOR]);
        cell.dirty = true;
    }

    pub(super) fn overwrite(&mut self, address: u64, bytes: &[u8]) {
        let versions = self.ddr.entry(address).or_default();
        let stage = self.launches.len();
        if versions.last().is_none_or(|(k, _)| *k != stage) {
            versions.push((stage, self.words.save(bytes.try_into().expect("32 lanes"))));
        }
    }

    pub(super) fn original(&self, index: usize, address: u64) -> Option<&Word> {
        let versions = self.ddr.get(&address)?;
        versions.get(versions.partition_point(|(k, _)| *k < index)).map(|&(_, i)| self.words.get(i))
    }

    pub(super) fn finish(&mut self, name: &str, counters: Counters, late: u64, last: u64) {
        for cell in self.sram.values_mut().filter(|c| c.dirty) {
            cell.dirty = false;
            if cell.versions.last().is_none_or(|&(_, i)| self.words.get(i) != &cell.value) {
                cell.versions.push((self.launches.len(), self.words.save(cell.value)));
            }
        }
        self.launches.push((name.to_owned(), counters, late, last));
    }
}

impl Board {
    /// Initialized words at a restart, before any stores by launch `index` (zero is boot).
    /// The boundary just after the most recent launch is also available.
    pub fn initial_sram(&self, index: usize) -> Result<impl Iterator<Item = (u8, u32, &[u8; VECTOR])>, Error> {
        let h = self.history.as_ref().ok_or("history not enabled")?;
        if index > h.launches.len() {
            return Err("unknown launch".into());
        }
        Ok(h.sram.iter().filter_map(move |(&(s, a), cell)| {
            let n = cell.versions.partition_point(|(k, _)| *k < index);
            Some((s, a, h.words.get(cell.versions.get(n.checked_sub(1)?)?.1)))
        }))
    }

    /// Execute an earlier launch again on a fresh chip with its original SRAM and DMA
    /// input. No egress can reach the live sequencer, its DDR, or the next token.
    pub fn replay(&self, profile: &Profile, index: usize, observer: &mut impl Observer) -> Result<u64, Error> {
        let h = self.history.as_ref().ok_or("history not enabled")?;
        let (name, counters, late, last) = h.launches.get(index).ok_or("unknown launch")?;
        let mut chip = Machine::new(profile, 0, Box::new(NoLinks))?;
        for (slice, address, word) in self.initial_sram(index)? {
            chip.preload(slice, address, word).map_err(|e| e.to_string())?;
        }
        super::prepare(&mut chip, &self.stages[name], *counters, *late, &self.ddr, Some((h, index)))?;
        let end = chip.run(MAX_CYCLES, observer).map_err(|e| format!("{e:?}"))?;
        if end.last_cycle.unwrap_or(0) != *last || chip.host().dma_pending() + chip.host().ingress_len() > 0 {
            return Err("replay disagrees with the live launch".into());
        }
        Ok(*last)
    }
}

//===- Sched.h - tspc L3: the space-first list scheduler and the instruction pager ----------------------------===//
//
// Schedules a tsp_tile function into OpenTSP assembly. Inter-op values have
// SRAM homes; fixed-timing templates reserve MEM ports, queue slots and stream
// diagonal spans. The Python reference scheduler supplies differential fixtures
// in tests/sched_diff.py. Stream chaining and instruction paging are native
// scheduler responsibilities. See tspc/docs/extending/README.md for extension rules.
//
// Reservations are flat: per slice and cycle one byte (R/W taken and their banks), per queue and cycle one byte,
// and per (row, stream, diagonal) a 64-bit mask of the occupied gaps. Every change goes to an undo log, so a
// template that fails half-way leaves nothing (Txn).
//
// The pager (Pager.cpp) plans the instruction fetches of every queue whose text outgrows its IQ against the same
// reservations, the algorithm of OpenTSP's `opentsp_tools.pager` restricted to the programs L3 emits (no
// barriers, repeats, AGT loops or SetVL).
//
//===--------------------------------------------------------------------------------------------------------===//
#ifndef TSPC_SCHED_SCHED_H
#define TSPC_SCHED_SCHED_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include "tspc/Sched/Machine.h"

namespace llvm {
class raw_ostream;
} // namespace llvm

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tspc::sched {

// ---- the machine: Machine.h (loaded from the profile's description); the ISA's fixed id spaces here
const QueueInfo *queueInfo(int id);
int queueId(llvm::StringRef name); // -1 when unknown
// the i-th 16-slice weight group (an LW reads 16 streams), cycling over both hemispheres
llvm::SmallVector<int, 16> weightGroup(int i, bool allSlices = false);
// Bank-zero immutable vectors can use the tail slices that are not part of an
// MXM install group. Runtime maps reserve bank one, not these bank-zero words.
llvm::SmallVector<int, 4> immutableSlices(int width, int &rotation,
                                        llvm::function_ref<int(int)> next);

constexpr int Slices = 88;     // MEM slice ids 0..87 (the ISA's id space; a profile may leave some absent)
constexpr int NumQueues = 144; // minimum queue id space (queues 0..143)
constexpr int MaccQ = 144;     // default MACC base for fixed tables; prefer maccQueueBase()
constexpr int QueueSlots = 148;
inline int numQueues() { return machine().numQueues; }
inline int maccQueueBase() { return machine().maccQueueBase(); }
inline int queueSlotCount() { return machine().queueSlotCount(); }
constexpr int MaxStreams = 32; // streams per row (the reservation tables' size)

enum Row : uint8_t { E = 0, W = 1 };
inline char rowChar(Row r) { return r == E ? 'E' : 'W'; }
inline Row hemi(int s) { return s < geometry().SlicesPerHemi ? W : E; }
inline int quadOf(int s) { return (s % geometry().SlicesPerHemi) / 4; }
// Station gap of slice s on row (the profile's station table): west slices are upstream (mem_up_gap_base - q) on
// the E row, mem_down_gap_base + q on W; east mirrored.
inline int gap(int s, Row row) {
  int q = quadOf(s);
  bool up = (hemi(s) == W) == (row == E);
  return up ? geometry().MemUpBase - q : geometry().MemDownBase + q;
}
inline llvm::SmallVector<int, 4> quadSlices(Row h, int q) {
  int base = h == W ? 0 : geometry().SlicesPerHemi;
  return {base + 4 * q, base + 4 * q + 1, base + 4 * q + 2, base + 4 * q + 3};
}

enum class DType : uint8_t { F32, F16, U8, E4M3, I8, I32 };
inline int widthOf(DType d) { return d == DType::F32 || d == DType::I32 ? 4 : d == DType::F16 ? 2 : 1; }
inline const char *dtypeName(DType d) {
  switch (d) {
  case DType::F32:
    return "f32";
  case DType::F16:
    return "f16";
  case DType::U8:
    return "u8";
  case DType::E4M3:
    return "e4m3";
  case DType::I8:
    return "i8";
  case DType::I32:
    return "i32";
  }
  return "f32";
}

struct Home {
  llvm::SmallVector<int, 4> slices; // plane k in slices[k]
  int addr = 0;
  DType dtype = DType::F32;
  int id = 0; // > 0: an inter-op value (its words can be reused after its last read); 0: preloaded or a pool row
  int patchScale = 1; // the runtime row's scale: the host writes base + patchScale * the argument's value
  int patchArg = -1; // >= 0: a pool row at the runtime row of function argument patchArg: addr is its base, and
                     // every read of it is a patch site (the host writes base + row into the text before the run)
  int patchLimit = 0; // exclusive bound on a runtime row or slot
  int width() const { return widthOf(dtype); }
  int bank() const { return (addr >> geometry().BankBit) & 1; }
};
struct ChainSrc { // a VXM result committed at the VXM station in cycle t on row:s0 (ALU chaining)
  long t = -1;
  Row row = E;
  int s0 = 0;
};
struct HS { // a home and the cycle from which it is safe to read
  Home h;
  int safe = 0;
  ChainSrc chain; // t >= 0: the value can also be taken from the VXM station (Scheduler::chain)
};

std::string hex(long v); // Python's f"{v:#x}"

// ---- the program: (cycle, queue, text) in placement order
struct Insn {
  int cycle;
  int queue;
  std::string text;
};

enum class PreKind : uint8_t { Arg, Const, Vec, Block, Bytes };
struct Preload {
  PreKind kind;
  Home home;                          // Arg / Const / Vec / Bytes
  int index = 0;                      // Arg: argument number
  std::vector<uint8_t> payload;       // Const: the value's bytes in its dtype
  std::vector<std::vector<uint8_t>> planes; // Bytes: one word per slice
  std::string sym;                    // Vec / Block
  int row = 0, col = 0, lanes = 0, rows = 0, cols = 0;
  llvm::SmallVector<int, 16> group;   // Block: the 16 slices
  int base = 0;
  DType blockDtype = DType::F16;
};

// ---- the undo log: one record per reservation, insn or allocation
struct UndoRec {
  enum Kind : uint8_t { Mem, Queue, Stream, Insn, Alloc, FreePop, LastRead, Patch, Live } kind;
  int a = 0, b = 0;
  long idx = 0;
  uint64_t old = 0;
  int oldValueSlots = 0;
  llvm::SmallVector<std::pair<int, int>, 16> allocOld; // Alloc: (slice, old next)
};

// A cycle-indexed table allocated in chunks on first write, so a chip that is busy only late in
// a long system schedule pays only for its own cycles.
template <typename T, int Bits = 12> class Chunked {
  static constexpr long Mask = (1L << Bits) - 1;
  std::vector<std::unique_ptr<T[]>> chunks;

public:
  T get(long i) const {
    if (i < 0)
      return T{};
    size_t c = size_t(i) >> Bits;
    return c < chunks.size() && chunks[c] ? chunks[c][i & Mask] : T{};
  }
  T &ref(long i) {
    assert(i >= 0);
    size_t c = size_t(i) >> Bits;
    if (c >= chunks.size())
      chunks.resize(c + 1);
    if (!chunks[c])
      chunks[c].reset(new T[size_t(1) << Bits]());
    return chunks[c][i & Mask];
  }
  // the highest index holding a non-zero entry (-1: none)
  long top() const {
    for (size_t c = chunks.size(); c-- > 0;)
      if (chunks[c])
        for (long i = Mask; i >= 0; --i)
          if (chunks[c][i] != T{})
            return long(c << Bits) + i;
    return -1;
  }
};

// ---- reservations
class Resources {
public:
  Resources();
  long notBefore = 0; // conservative paging fallback: leave inter-op fetch time
  // a fetch hole every Hole cycles on every queue (sched.py Resources.HOLE: 64 on ref, where a fetch brings 160
  // units; scaled to the profile's fetch block, Machine.h HolePeriod)
  static int holePeriod() { return geometry().HolePeriod; }
  // queues whose text needs more than one fetch slot per Hole cycles (a MEM slice can issue a read and a write each
  // cycle, 4 text units, and a fetch brings 160): a hole every Hole / 2 cycles. tspc-sched marks a queue the pager
  // could not plan and schedules again.
  std::vector<uint8_t> dense; // per queue: halvings of the hole period (0: none)
  static int maxDense();      // halvings down to a hole every 2 cycles
  static int maxDenseFor(int q); // max halvings leaving enough hole-free cycles for q (e.g. LW blocks on MEM)
  static constexpr int DiagOff = 64;

  bool hole(int q, long c) const;
  bool memFree(int s, long c, char path, int bank) const;
  void memTake(int s, long c, char path, int bank);
  bool qFree(int q, long c) const;
  void qTake(int q, long c);
  long earliestQ(int q, long lo) const;
  /// The free cycles among [64 * word, 64 * word + 63], one bit each.
  uint64_t openQ(int q, long word) const;
  long earliestMem(int s, long lo, char path, int bank) const;
  /// The first cycle from lo on at which all of these slices are free.
  long earliestMem(llvm::ArrayRef<int> slices, long lo, char path, int bank) const;
  bool streamFree(Row row, int st, long diag, int lo, int hi) const;
  void streamTake(Row row, int st, long diag, int lo, int hi);
  std::optional<int> findGroup(Row row, int width, long diag, int lo, int hi,
                               llvm::ArrayRef<int> avoid = {}) const;
  // raw access for the pager
  uint8_t memByte(int s, long c) const { return mem[s].get(c); }
  bool qTaken(int q, long c) const {
    return q >= 0 && q < int(queue.size()) && ((queue[q].get(c >> 6) >> (c & 63)) & 1u);
  }
  // the last cycles reserved: an SRAM port, a queue dispatch, a stream at its last gap (-1: none)
  long lastMem() const;
  long lastQueue() const;
  long lastStream() const;
  void clear();

  std::vector<UndoRec> *log = nullptr;
  void undo(const UndoRec &u);

private:
  int phase(int q) const;
  std::array<Chunked<uint8_t, 10>, Slices> mem;   // bit0 R, bit1 R bank, bit2 W, bit3 W bank
  std::vector<Chunked<uint64_t, 9>> queue;
  std::array<std::array<Chunked<uint64_t, 9>, MaxStreams>, 2> streams; // [row][stream][diag + DiagOff]
  mutable std::vector<long> nextFreeQ_;
  mutable std::array<std::array<long, 4>, Slices> nextFreeMem_{};
};

class Allocator {
public:
  Allocator();
  bool overflow = false; // a bank ran out (the scheduler stops; placement retries with a smaller budget)
  int overflowBank = -1;
  int valueWordCap = 0;   // > 0: limit distinct Bank 1 value word allocations (sram-words testing)
  int valueSlotsUsed = 0; // distinct Bank 1 allocations consumed
  void pin(const Home &home);
  int pinnedEnd(int s) const { return pinned[s].empty() ? 0 : *pinned[s].rbegin() + 1; }
  int available(llvm::ArrayRef<int> slices, int n, int bank) const;
  int words(llvm::ArrayRef<int> slices, int n, int bank);
  Home imageHome(DType dt);
  Home home(DType dt, int bank);
  Home immutableHome(DType dt);
  Home homeAt(DType dt, int bank, Row h, int q);
  int next(int s, int bank) const { return next_[s][bank]; }
  std::vector<UndoRec> *log = nullptr;
  void undo(const UndoRec &u);

private:
  std::array<std::set<int>, Slices> pinned;
  std::array<std::array<int, 2>, Slices> next_;
  int rr = 0;
};

struct Program {
  std::vector<Insn> insns;
  int lastCycle = 0; // restored by transaction rollback as well as updated by at()
  std::vector<Preload> preload;
  std::vector<UndoRec> *log = nullptr;
  void at(long cycle, int queue, std::string text);
  int last() const;
  void writeOts(llvm::raw_ostream &os) const;
  std::string ots() const; // the unpaged text, bundles in cycle order (sched.py Program.ots)
};

// ---- KV pools
llvm::DenseMap<mlir::Value, int> waveArgumentRows(mlir::Block &body);

struct PoolV {
  llvm::SmallVector<int, 2> pair;
  int base = 0, sink = 0;
  size_t map = 0; // index in Scheduler::runtime
  std::array<int, 16> nextScatter{};
};
struct PoolK {
  llvm::SmallVector<int, 16> group;
  std::map<int, int> bases; // first row of a 160-row block -> word base
  int sink = 0;
  std::vector<size_t> maps; // 8 indices in Scheduler::runtime
  std::array<int, 16> nextScatter{};
};
struct Pool {
  std::string sym;
  int rows = 0, cols = 0;
  bool load = false, matvec = false, write = false;
  int ready = 0, version = 0;
  int readFence = 0; // immutable snapshots must finish before a later aliasing write
  std::map<int, PoolV> v;
  std::map<int, PoolK> k;
};
struct RuntimeMap {
  std::string kind; // vmap | kmap | gmap
  std::string sym;
  int chunk = 0, lane = 0; // kmap: lane i of 8; gmap: lw row-group j
  int row = 0;             // the wave row whose slot it addresses
  Home home;
  int base = 0, stride = 0; // gmap: runtime address base + stride * args[arg]
  int arg = -1; // function argument providing the address (absent for an unused scatter map)
  int limit = 0; // exclusive bound on the selected resident row group
};

struct PlaneState {
  std::string key; // empty: none
  int iw = -1, lastAbc = -1, bufFree = 0;
  DType installedType = DType::F16;
  long fp8PairCycle = -1;
  bool fp8PairOpen = false;
};

// ---- the scheduler
class Scheduler {
public:
  int fetchPace = 0;  // operations start at least this far apart, but up to kPaceSlack cycles out of order
  long paceFloor = 0; // the next one does not start before this cycle
  static constexpr long kPaceSlack = 256;
  int fetchGap = 0;
  int searchWindow = 0;
  Scheduler();
  // Schedule function `func` of an L1 module. Returns false (with `error`) on an unsupported op.
  bool run(mlir::ModuleOp module, llvm::StringRef func = "tile");

  // residents of the module, in module order: (sym, rows, cols, role)
  struct Resident {
    std::string sym;
    int rows, cols;
    std::string role;
    int sequenceStride = 0; // explicit source storage; zero retains legacy use-derived selection
  };
  // The pieces of `run`, for the multi-chip driver: residents and the pools of the state tensors that ops
  // accepted by `mine` use (all of them, and the arguments preloaded in order, when `single`), then one op.
  bool begin(mlir::ModuleOp module, mlir::Block &body, llvm::function_ref<bool(mlir::Operation *)> mine,
             bool single);
  bool beginPrepared(llvm::ArrayRef<Resident> allResidents,
                     const std::map<std::string, DType> &stateDtypes,
                     const llvm::DenseMap<mlir::Value, int> &argRows,
                     llvm::ArrayRef<mlir::Operation *> myOps);
  bool beginImage(mlir::Block &body, const llvm::DenseMap<mlir::Value, int> &argRows,
                  const llvm::DenseSet<mlir::Operation *> &tails,
                  const llvm::DenseSet<mlir::Operation *> &snapshots, bool entry);
  bool op(mlir::Operation &op, llvm::DenseMap<mlir::Value, HS> &homes);
  Home argHome(int index, DType dt); // a vector argument the host writes into this chip

  // C2C (multi-chip): a value's planes onto `link` toward chip `dst` (exec cycles, in plane order), and their
  // receipt from chip `src` on this chip's end of the link, stored in one home. `minSend` (default 0) enforces
  // a monotonic per-link send floor to prevent FIFO inversion and RX FIFO overrun under chunked overlap.
  llvm::SmallVector<long, 4> send(const HS &x, int dst, int link, long minSend = 0);
  HS receive(int src, int link, DType dt, llvm::ArrayRef<long> sendExec, int linkLatMax = -1);
  int chipId = 0;
  // Value words: with `reuse`, the words of a value whose last use is scheduled go back to a free list, free from
  // the cycle after its last read (a later write may take them only then); keys of caches are value ids, so a
  // reused word never aliases the value it held before.
  bool reuse = false;
  bool resident = false; // so few operations that no queue will need text fetches
  bool imageBanks = false; // both SRAM banks can carry vector inputs and values in a static image
  bool chain = false; // VXM operands from the previous VXM op read as `.chain` when the timing allows
  int weightBanks = 1; // 1: weight blocks in bank 0 only; 2: spill weight blocks to bank 1
  llvm::DenseSet<mlir::Operation *> unobservedTails;
  llvm::DenseSet<mlir::Operation *> snapshotLoads;
  // cycles from a value's SRAM write to the first read that sees it: a Write updates SRAM in its execute cycle
  // (microarchitecture.md section 4, "SRAM writes are not delayed by d_func"), so 1; the prototype used 6
  int lag() const { return chain ? 1 : 6; }
  struct PatchSite {   // a read (or write) whose address the host patches each step: base + scale * argument arg
    int slice;
    long cycle;
    int base, arg;
    int scale = 1;
    bool write = false;
    int limit = 0;
  };
  std::vector<PatchSite> patchSites;
  void notePatch(const Home &h, int slice, long cycle, bool write = false);
  // state pools (tsp_tile.state_load / state_store): rows slot * stride + j of a resident [S * stride, lanes], row j
  // of a slot in quad j % nq at base[j % nq] + slot * (stride / nq) + j / nq (f32: a quad's 4 slices; f16: 2)
  struct SPool {
    std::string sym;
    int rows = 0, cols = 0, stride = 1, nq = 1;
    DType dt = DType::F32;
    std::vector<llvm::SmallVector<int, 4>> quads;
    std::vector<int> bases;
    int ready = 0;     // the cycle after which a load sees the last store
    long lastRead = -1; // a store may not precede an earlier load of the pool
  };
  std::vector<SPool> spools;
  SPool *spool(llvm::StringRef sym);
  HS stateLoad(SPool &P, int slotArg, int offset);
  int storeVector(HS src, const Home &target, long earliest, int sourceId);
  void stateStore(const HS &x, SPool &P, int slotArg, int offset, int lanes);
  bool trace = false; // record each op's operands' ready cycles and its result's (profiling)
  struct TraceRec {
    std::string name;
    long ready; // the latest operand safe cycle
    long done;  // the result's safe cycle
    int arg;    // the index (in this trace) of the latest operand's op, or -1
  };
  std::vector<TraceRec> traceRecs;
  llvm::DenseMap<mlir::Value, int> traceOf;
  void release(const HS &x);
  std::map<int, std::vector<long>> linkAccepts;                   // sender side: accept cycles per link
  std::map<int, std::vector<std::pair<long, long>>> linkPairs;    // receiver side: (send exec, receive exec)

  Resources res;
  Program prog;
  Allocator alloc;
  std::vector<std::pair<int, std::optional<Home>>> args;
  std::vector<Home> results;
  std::vector<Pool> pools;
  std::vector<RuntimeMap> runtime;
  std::map<std::string, long> stats, fail;
  std::string error;
  std::vector<std::pair<int, int>> valueHomes; // Bank-1 words handed to values: (slice, address), each once
  int64_t activeCycles() const;
  int64_t peakLiveSramBytes() const;

  llvm::json::Object manifest() const;

  // templates (public for tests)
  HS move(const HS &x, llvm::ArrayRef<int> avoid = {});
  HS vxm(llvm::SmallVector<HS, 3> ins, DType out, llvm::StringRef mnemonic, llvm::ArrayRef<int> avoidSlices = {},
         int forceRowOut = -1);
  HS matvecRes(const std::string &sym, int row, int rows, int col, int cols, const HS &x, DType wtType = DType::F16,
               bool maskTail = true);
  HS matvecDyn(llvm::ArrayRef<HS> rows, const HS &x, bool maskTail = true);
  // MXM against a constant f16 block ([rows, VL] little-endian f16 words), preloaded once in install layout.
  HS matvecConst(const void *id, llvm::ArrayRef<uint8_t> matrix, int rows, const HS &x, bool maskTail = true);
  HS gatherMatvec(const std::string &sym, int expertArg, int expertRows, int row, int rows, int col, int cols,
                  const HS &x, DType wtType = DType::F16, bool maskTail = true);
  HS shift(const HS &x, int n);
  HS permute(const HS &x, llvm::ArrayRef<int> map);
  HS distributeFirst(const HS &x);
  // v1: distribute_first, permute(map), distribute_first with the planes forwarded on streams between the units
  // (no SRAM between them, no zero shift after the first distribute)
  HS bcastTail(const HS &x, llvm::ArrayRef<int> map);
  HS reduceBcast(llvm::StringRef kind, const HS &x);
  void writeRow(const HS &src, Pool &P, int col, int arg, int row);
  llvm::DenseMap<mlir::Value, int> argRows;
  HS poolLoad(Pool &P, int row, int col);
  HS laneWindow(const HS &x, int first, int lanes);
  HS selectPrefix(const HS &x, const HS &y, int lanes);
  HS poolMatvec(Pool &P, int row, int rows, int col, int cols, const HS &x, bool maskTail = true);
  Pool *pool(llvm::StringRef sym);

private:
  friend class Txn;
  std::optional<int> readOnto(const Home &h, Row row, int arriveGap, long arriveCycle,
                              llvm::ArrayRef<int> avoid = {}, long notBefore = 0);
  std::optional<std::pair<Home, int>> writeFrom(DType dt, Row row, int srcGap, long srcCycle, int s0,
                                              llvm::ArrayRef<int> avoidSlices = {}, bool allowOverflow = true,
                                              int capPhase = 0, llvm::ArrayRef<int> preferAvoidSlices = {});
  std::optional<int> readPlane(const Home &h, int k, Row row, int arriveGap, long arriveCycle, long notBefore = 0);
  struct Wave {
    int stream, gap;
    long cycle;
  };
  std::optional<HS> storePlanes(DType dt, Row row, llvm::ArrayRef<Wave> waves, bool allowOverflow = true);
  std::vector<std::pair<Row, int>> quadOrder();
  std::vector<std::pair<Row, int>> quadOrder(Row row, int srcGap);
  Home preloadVec(PreKind kind, DType dt);
  std::pair<llvm::SmallVector<int, 16>, int> block(const std::string &sym, int row, int rows, int col, int cols,
                                                   DType wtType = DType::F16);
  std::pair<llvm::SmallVector<int, 16>, int> allocGroupWords(int lws);
  std::pair<llvm::SmallVector<int, 16>, int> allocGatherGroupWords(int lws);
  bool allowAllQuads = false;
  PlaneState &plane(int p) { return p == 0 ? planes[0] : planes[1]; }
  std::pair<int, bool> pickPlane(const std::string &key);
  using Words = llvm::SmallVector<std::array<int, 3>, 16>; // (slice, addr, bank)
  std::optional<int> install(int p, const std::string &key, const std::vector<Words> &lw, int notBefore,
                             DType wtType = DType::F16);
  HS abcAcc(int p, const HS &x, DType wtType = DType::F16);
  HS zeroMxmTail(const HS &x, int rows);
  std::vector<HS> replicas(const HS &val, int n, llvm::ArrayRef<int> avoid);
  std::pair<int, int> mapReady(Row side, llvm::ArrayRef<int> entries, bool wide);
  HS turn(const HS &x, bool permute, int shiftBy, llvm::ArrayRef<int> map);
  HS constHome(llvm::ArrayRef<float> vals, DType dt);
  void poolSetup();
  size_t runtimeMap(const std::string &kind, const std::string &sym, int chunk, int lane, Row h, int k);
  std::map<std::pair<size_t, int>, Home> scatterMaps; // (base map index, function argument) -> map home
  int scatterWord(const HS &src, llvm::ArrayRef<std::array<int, 2>> pairs, llvm::ArrayRef<Home> maps, int kb,
                  int &nextScatter);

  HS vxmCore(llvm::SmallVector<HS, 3> ins, DType out, llvm::StringRef mnemonic, llvm::SmallVector<HS, 3> &temps,
             llvm::ArrayRef<int> avoidSlices = {}, int forceRowOut = -1);
  bool valueRoom(llvm::ArrayRef<int> sl, long firstWrite) const;
  bool hasFreeWord(llvm::ArrayRef<int> sl, long firstWrite) const;
  bool anyFreeWord(int width, int forceRowOut = -1, llvm::ArrayRef<int> avoidSlices = {}) const;
  bool hasAnyValueRoom(int width, int forceRowOut = -1, llvm::ArrayRef<int> avoidSlices = {}) const;
  /// Record an overflow and return true if a word cap leaves an operation without a word, or without a slot by `cycle`.
  bool outOfCappedWords(int width, int forceRowOut = -1, llvm::ArrayRef<int> avoidSlices = {});
  bool capExhausted(long cycle, long first);
  long capStart(long start, int width, long latency) const;
  /// The machine does nothing from here on, so an operation that could start at `first` has nothing left to wait for.
  long idleFrom(long first) const { return std::max<long>(first, prog.last()); }
  int valueBank(llvm::ArrayRef<int> sl, long firstWrite) const;
  int valueWords(llvm::ArrayRef<int> sl, long firstWrite, int bank);
  void noteRead(int slice, int addr, long cycle);
  std::string homeKey(const Home &h) const;
  int nextId = 1;
  std::map<std::pair<int, int>, std::vector<std::pair<int, long>>> freeWords; // (first slice, width) -> (addr, free from)
  llvm::DenseMap<uint64_t, long> lastRead;                                   // (slice << 16 | addr) -> cycle
  int rot = 0, aluRr = 0, groupRr = 0, rowRr = 0;
  std::array<PlaneState, 2> planes; // planes 0 and 2
  std::map<std::string, std::pair<llvm::SmallVector<int, 16>, int>> blocks;
  std::map<const void *, std::pair<llvm::SmallVector<int, 16>, int>> constBlocks;
  std::map<std::string, Home> vecs;
  std::map<std::string, HS> consts;
  std::map<std::string, std::pair<int, int>> maps;
  std::array<int, 2> mapIds{0, 0};
  std::map<std::string, std::vector<HS>> copies;

public:
  std::vector<Resident> residents;
};

void spoolAlloc(Scheduler &s, Scheduler::SPool &P, int S); // place a state pool's rows (S slots)

// ---- the pager
struct TextWord {
  int slice, addr;
  std::vector<uint8_t> bytes;
};
struct PatchLoc { // a patch site in the paged text: the unit at byte `byte` of word `addr` of `slice`
  int slice, addr, byte;
  uint32_t unit;   // the unit as assembled (its low 16 bits: the address field)
  int base, arg;   // the host writes base + scale * the value of argument arg into the address field
  int scale = 1;
};
struct PagerState; // Pager.cpp
class Pager {
public:
  explicit Pager(Scheduler &s);
  ~Pager();
  // Plan the fetches of every queue whose text outgrows its IQ: adds the fetches (and their host reads) to the
  // program and reserves their resources. False with `error` where no legal plan exists.
  // With `all`, the plan goes on after a queue fails, so that failedQueues names each queue without a plan.
  bool plan(std::string &error, bool all = false);
  int failedQueue = -1; // the queue whose paging plan failed
  std::vector<int> failedQueues;
  bool textCapacityEncountered = false; // a text allocation alternative exhausted SRAM
  bool chipTextExhausted = false;       // all legal text allocation routes (local and stream-host) exhausted SRAM
  // Every entry, uncut, with the externs of the text blocks (the input of `ots-asm asm --input`).
  std::string fullOts() const;
  // Given the lowering of fullOts() (its Q lines), cut every paged queue into its initial image and its blocks:
  // the program to assemble (`ots`), and the words the host writes before the run.
  bool cut(llvm::StringRef qlines, std::string &ots, std::vector<TextWord> &words, std::string &error);
  // after cut: the patch sites of the scheduler, located in the text words
  std::vector<PatchLoc> patches;
  int blocks() const;
  long textNeeded() const;     // blocks the instructions fill in SRAM, without the waits between them
  static long textCapacity();  // blocks that fit the text bank of a chip without data
  struct PageFragment {
    std::string symbol;
    int queue, block, cycle, slice, addr, words;
  };
  /// Complete dispatch and storage obligations before the initial IQ cut.
  llvm::ArrayRef<Insn> addedInstructions() const;
  std::vector<PageFragment> pageFragments() const;

private:
  Scheduler &s;
  std::unique_ptr<PagerState> st;
};

} // namespace tspc::sched

#endif

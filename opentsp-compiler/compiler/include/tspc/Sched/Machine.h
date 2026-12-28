//===- Machine.h - tspc: the OpenTSP machine a program is compiled for --------------------------------------===//
//
// Every fact of the target OpenTSP profile the passes use: geometry, SRAM, MXM, timing, station gaps, the
// instruction front end and C2C. Loaded at start-up from a machine description (compiler/machines/<profile>.json,
// generated from OpenTSP's own tables by tools/gen_machine.py); no pass carries a machine
// constant. The default is the `ref` profile's description.
//
// Each invocation uses an immutable target snapshot. Explicit scopes propagate
// the snapshot to compiler workers and restore the previous target on exit.
//
//===--------------------------------------------------------------------------------------------------------===//
#ifndef TSPC_SCHED_MACHINE_H
#define TSPC_SCHED_MACHINE_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tspc::sched {

struct QueueInfo {
  int id;
  std::string name;
  int gap[2][2]; // [row E=0 / W=1][read=0 / write=1], -1: no station (or an absent slice)
};

struct Geometry {
  int VL = 320;            // lanes per vector (16 x superlanes)
  int Superlanes = 20;
  int SlicesPerHemi = 44;  // slice ids 0..43 W, 44..87 E (present: the first slicesPerHemisphere of each)
  int PresentPerHemi = 44; // MEM slices present per hemisphere
  int Quads = 11;          // quads (4 slices) present per hemisphere
  int StreamsPerRow = 32;
  int SliceWords = 8192; // words per slice
  int BankBit = 12;
  int ValueBase = 1 << 12; // values in bank 1, weights and constants in bank 0
  int TextBase = 7168;     // the top eighth of every slice is left to paged text
  int MapQuad = 9;         // the last two quads of each hemisphere hold the runtime maps only
  int BlockRows = 160;     // f16 rows of one MXM block (mxm.f16_rows)
  int Fp8BlockRows = 320;  // fp8 rows of one MXM block (mxm.rows)
  int BlockCols = 320;     // inputs of one MXM block (= VL)
  int LwPerBlock = 20;     // LWs of a full f16 block (8 f16 rows each)
  int Fp8LwPerBlock = 20;  // LWs of a full fp8 block (16 fp8 rows each)
  int HolePeriod = 64;     // a fetch slot on every queue every HolePeriod cycles (denser per queue on demand)
  // template timings (d_func / d_skew of the entries the templates use)
  int TMem = 5, TVxmF = 5, TVxmS = 2, TLw = 20, TIw = 1, TAbc = 20, TAcc = 20, TSxmCross = 20, TSxm = 5;
  int TRecv = 1;
  int TShift = 20; // the SXM shift's d_func (TSxmCross: the permute's)
  // station gaps (profile `layout`)
  int GapVxm = 21, GapMxmIn = 43, GapAcc = 2, GapDst = 39, GapTurnIn = 40, GapTurnOut = 4, GapTx = 38, GapRx = 5;
  int MemUpBase = 18, MemDownBase = 24;
  int MinMemGap = 8, MaxMemGap = 34; // the nearest and farthest MEM stations (quads present)
  // queue ids
  int VxmBase = 88, NumVxm = 16;
  std::vector<int> VxmQ{88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103};
  int MxmBase = 104; // MXM[p].LW / .ABC / .ACC = MxmBase + 3p + 0 / 1 / 2
  std::array<std::array<int, 3>, 4> MxmQ = {{
      {{104, 105, 106}},
      {{107, 108, 109}},
      {{110, 111, 112}},
      {{113, 114, 115}},
  }};
  int ShfQ[2][2] = {{136, 137}, {122, 123}}; // [row E/W][k]
  int PrmQ[2] = {138, 124};
  int DstQ[2][4] = {{130, 131, 132, 133}, {116, 117, 118, 119}};
};

struct Machine {
  Geometry geometry;
  std::string profile, asmName, path, sha256;
  int superlanes = 0, vlanes = 0, streams = 0, slicesPerHemisphere = 0, positions = 0;
  int words = 0, bankBit = 0, addrBits = 0;
  int mxmRows = 0, f16Rows = 0, planesPerHemisphere = 0, accDepth = 0, fp8Rate = 1, abcOccupancyF16 = 1;
  int iqUnits = 0, fetchBlock = 0, fetchRate = 0, fetchLatency = 0, fetchStagingDepth = 0, nopMax = 0;
  int links = 0, linkLatencyMin = 0, linkLatencyMax = 0, cyclesPerVector = 0, rxDepth = 0;
  int sxmMapReady = 0;
  std::vector<std::string> extensions;
  std::map<std::string, std::pair<int, int>> timing; // mnemonic[.type] -> (d_func, d_skew)
  std::vector<QueueInfo> queues;                      // by id order
  int numQueues = 144;
  std::vector<const QueueInfo *> queueById;           // O(1) lookup by queue id
  // A compact layout needs one free quad per side for vector operands,
  // in addition to the sixteen byte planes of a cross-hemisphere MXM load.
  bool supportsPlacement() const {
    return slicesPerHemisphere >= 16 ||
           (slicesPerHemisphere % 4 == 0 && 2 * (slicesPerHemisphere - 4) >= 16);
  }
  bool indexedDMA = false;
  // Optional implementation calibration, independent of a program.
  std::string ingress;
  std::vector<int> streamPlacement; // free quads, first issue, ACC delay, fetch phase, slice assignment
  int maccQueueBase() const { return numQueues; }
  int queueSlotCount() const { return numQueues + 4; }

  // (d_func, d_skew) of a mnemonic, typed when the profile gives typed rows ("add.f32"), else the bare row
  std::optional<std::pair<int, int>> findTime(llvm::StringRef mnemonic, llvm::StringRef type = "") const;
  std::pair<int, int> time(llvm::StringRef mnemonic, llvm::StringRef type = "") const;
  bool present(int slice) const; // the slice exists in this profile (an absent one has no SRAM)
  bool hasExtension(llvm::StringRef e) const;
};

const Machine &machine();
inline const Geometry &geometry() { return machine().geometry; }

using Target = std::shared_ptr<const Machine>;
bool hasActiveTarget();
Target currentTarget();
/// Scope the target of a nested compilation or a scheduler worker. Capturing
/// a Target by value also preserves the original profile across file changes.
class TargetScope {
public:
  explicit TargetScope(Target target);
  ~TargetScope();
  TargetScope(const TargetScope &) = delete;
  TargetScope &operator=(const TargetScope &) = delete;

private:
  Target previous;
};

/// Load into a private snapshot. Only publish to this thread on success.
bool loadMachine(llvm::StringRef path, std::string &error);
// The default description (the ref profile), from the directory the build names (TSPC_MACHINES_DIR).
std::string defaultMachinePath(llvm::StringRef profile = "ref");

} // namespace tspc::sched

#endif

//===- Machine.cpp - tspc: loading a machine description ---------------------------------------------------===//
#include "tspc/Sched/Machine.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <set>

using namespace tspc::sched;
namespace json = llvm::json;

#ifndef TSPC_MACHINES_DIR
#define TSPC_MACHINES_DIR ""
#endif

namespace {
thread_local Target activeTarget;

int geti(const json::Object &o, llvm::StringRef k, int dflt = 0) {
  if (auto v = o.getInteger(k)) {
    if (*v < std::numeric_limits<int>::min() || *v > std::numeric_limits<int>::max())
      return dflt;
    return int(*v);
  }
  return dflt;
}
} // namespace

std::optional<std::pair<int, int>> Machine::findTime(llvm::StringRef mnemonic, llvm::StringRef type) const {
  if (!type.empty()) {
    auto it = timing.find((mnemonic + "." + type).str());
    if (it != timing.end())
      return it->second;
  }
  auto it = timing.find(mnemonic.str());
  if (it != timing.end())
    return it->second;
  // VXM entries are stored typed only: take the f32 row
  it = timing.find((mnemonic + ".f32").str());
  if (it != timing.end())
    return it->second;
  return std::nullopt;
}

std::pair<int, int> Machine::time(llvm::StringRef mnemonic, llvm::StringRef type) const {
  if (auto found = findTime(mnemonic, type))
    return *found;
  llvm::report_fatal_error(llvm::Twine("tspc: the machine description has no timing row for ") + mnemonic + "." + type);
}

bool Machine::present(int slice) const {
  return slice >= 0 && slice < 88 && (slice % 44) < slicesPerHemisphere;
}

bool Machine::hasExtension(llvm::StringRef e) const {
  return std::find(extensions.begin(), extensions.end(), e.str()) != extensions.end();
}

const Machine &tspc::sched::machine() {
  if (!activeTarget) {
    std::string err;
    if (!loadMachine(defaultMachinePath(), err))
      llvm::report_fatal_error(llvm::Twine("tspc: no machine description: ") + err);
  }
  return *activeTarget;
}

bool tspc::sched::hasActiveTarget() { return bool(activeTarget); }

Target tspc::sched::currentTarget() {
  (void)machine();
  return activeTarget;
}

TargetScope::TargetScope(Target target) : previous(std::move(activeTarget)) {
  activeTarget = std::move(target);
}

TargetScope::~TargetScope() { activeTarget = std::move(previous); }

std::string tspc::sched::defaultMachinePath(llvm::StringRef profile) {
  const std::string filename = profile.str() + ".json";
  if (const char *directory = std::getenv("TSPC_MACHINES_DIR")) {
    llvm::SmallString<256> p(directory);
    llvm::sys::path::append(p, filename);
    return std::string(p);
  }
  const std::string executable = llvm::sys::fs::getMainExecutable(nullptr, reinterpret_cast<void *>(&defaultMachinePath));
  llvm::SmallString<256> installed(llvm::sys::path::parent_path(executable));
  llvm::sys::path::append(installed, TSPC_INSTALLED_MACHINES_DIR, filename);
  llvm::sys::path::remove_dots(installed, true);
  if (llvm::sys::fs::exists(installed))
    return std::string(installed);
  llvm::SmallString<256> source(TSPC_MACHINES_DIR);
  llvm::sys::path::append(source, filename);
  return std::string(source);
}

bool tspc::sched::loadMachine(llvm::StringRef path, std::string &error) {
  // a bare profile name ("ref", "test/sl8") names a description in the default directory
  std::string file = path.str();
  if (!path.ends_with(".json")) {
    std::string n = path.str();
    std::replace(n.begin(), n.end(), '/', '_');
    file = defaultMachinePath(n);
  }
  auto buf = llvm::MemoryBuffer::getFile(file);
  if (!buf) {
    error = "cannot read " + file;
    return false;
  }
  auto parsed = json::parse((*buf)->getBuffer());
  if (!parsed) {
    error = file + ": " + llvm::toString(parsed.takeError());
    return false;
  }
  const json::Object *o = parsed->getAsObject();
  if (!o) {
    error = file + ": not an object";
    return false;
  }
  auto snapshot = std::make_shared<Machine>();
  Machine &m = *snapshot;
  m.path = file;
  m.sha256 = llvm::toHex(llvm::SHA256::hash(arrayRefFromStringRef((*buf)->getBuffer())), /*LowerCase=*/true);
  m.profile = o->getString("profile").value_or("").str();
  m.asmName = o->getString("asm_name").value_or(m.profile).str();
  if (auto abi = o->getString("external_io")) {
    if (*abi != "indexed-dma-v1") {
      error = file + ": unknown external I/O ABI";
      return false;
    }
    m.indexedDMA = true;
    if (o->get("stream_placement")) {
      auto plan = o->getObject("stream_placement");
      auto fields = plan ? plan->getArray("assignment") : nullptr;
      m.ingress = plan ? plan->getString("ingress").value_or("").str() : "";
      if (!fields || fields->size() != 21 || m.ingress.empty()) {
        error = file + ": invalid stream placement fields";
        return false;
      }
      for (auto &field : *fields) {
        auto v = field.getAsInteger();
        if (!v || *v < 0 || *v > 255) {
          error = file + ": invalid stream placement integer";
          return false;
        }
        m.streamPlacement.push_back(*v);
      }
    }
  }
  m.superlanes = geti(*o, "superlanes");
  m.vlanes = geti(*o, "vlanes");
  m.streams = geti(*o, "streams");
  m.slicesPerHemisphere = geti(*o, "slices_per_hemisphere");
  m.positions = geti(*o, "positions");
  m.words = geti(*o, "words");
  m.bankBit = geti(*o, "bank_bit");
  m.addrBits = geti(*o, "addr_bits");
  m.iqUnits = geti(*o, "iq_units");
  m.fetchBlock = geti(*o, "fetch_block");
  m.fetchRate = geti(*o, "fetch_rate");
  m.fetchLatency = geti(*o, "fetch_latency");
  if (auto *icu = o->getObject("icu"))
    m.fetchStagingDepth = geti(*icu, "fetch_staging_depth");
  m.nopMax = geti(*o, "nop_max");
  m.sxmMapReady = geti(*o, "sxm_map_ready");
  m.abcOccupancyF16 = geti(*o, "abc_occupancy_f16", 1);
  if (auto *x = o->getObject("mxm")) {
    m.mxmRows = geti(*x, "rows");
    m.f16Rows = geti(*x, "f16_rows");
    m.planesPerHemisphere = geti(*x, "planes_per_hemisphere");
    m.accDepth = geti(*x, "acc_depth");
    m.fp8Rate = geti(*x, "fp8_rate", 1);
  }
  if (auto *x = o->getObject("c2c")) {
    m.links = geti(*x, "links");
    m.linkLatencyMin = geti(*x, "link_latency_min");
    m.linkLatencyMax = geti(*x, "link_latency_max");
    m.cyclesPerVector = geti(*x, "cycles_per_vector");
    m.rxDepth = geti(*x, "rx_depth");
  }
  if (auto *x = o->getArray("extensions"))
    for (const auto &e : *x)
      if (auto s = e.getAsString())
        m.extensions.push_back(s->str());
  if (auto *t = o->getObject("timing"))
    for (const auto &[k, v] : *t)
      if (auto *a = v.getAsArray(); a && a->size() == 2)
        m.timing[k.str()] = {int((*a)[0].getAsInteger().value_or(0)), int((*a)[1].getAsInteger().value_or(0))};
  std::set<int> ids;
  std::set<std::string> names;
  if (auto *qs = o->getArray("queues"))
    for (const auto &qv : *qs) {
      const json::Array *q = qv.getAsArray();
      if (!q || q->size() != 6) {
        error = file + ": invalid queue record";
        return false;
      }
      QueueInfo qi;
      auto id = (*q)[0].getAsInteger().value_or(-1);
      if (id < 0 || id >= 1024) {
        error = file + ": queue ID outside ISA range";
        return false;
      }
      qi.id = int(id);
      qi.name = (*q)[1].getAsString().value_or("").str();
      if (qi.name.empty() || !ids.insert(qi.id).second || !names.insert(qi.name).second) {
        error = file + ": unnamed or duplicate queue";
        return false;
      }
      qi.gap[0][0] = int((*q)[2].getAsInteger().value_or(-1));
      qi.gap[0][1] = int((*q)[3].getAsInteger().value_or(-1));
      qi.gap[1][0] = int((*q)[4].getAsInteger().value_or(-1));
      qi.gap[1][1] = int((*q)[5].getAsInteger().value_or(-1));
      m.queues.push_back(qi);
    }
  // Validate representability before using a field as a shift, divisor,
  // or table index. No partial descriptor can be observed by another pass.
  if (m.vlanes <= 0 || m.vlanes != int64_t(m.superlanes) * 16 || m.streams <= 0 || m.streams > 32) {
    error = file + ": inconsistent vector geometry";
    return false;
  }
  if (m.bankBit < 0 || m.bankBit >= 30 || m.words != (2 << m.bankBit) ||
      m.addrBits <= m.bankBit || m.slicesPerHemisphere <= 0 || m.slicesPerHemisphere > 44) {
    error = file + ": inconsistent SRAM geometry";
    return false;
  }
  if (m.fetchBlock <= 0 || int64_t(m.fetchBlock) * 4 > 2LL * m.vlanes || m.iqUnits <= 0 || m.fetchRate <= 0 ||
      m.fetchLatency < 0 || m.fetchStagingDepth <= 0 || m.fetchStagingDepth > 64) {
    error = file + ": invalid instruction fetch geometry";
    return false;
  }
  if (m.queues.empty() || m.f16Rows <= 0 || m.mxmRows <= 0 || !names.count("VXM[0]")) {
    error = file + ": incomplete machine description";
    return false;
  }
  const json::Object *lay = o->getObject("layout");
  const Machine &M = m;
  Geometry &g = m.geometry;
  // Always derive from a new set of defaults, never a previous profile.
  g.VL = M.vlanes;
  g.Superlanes = M.superlanes;
  g.StreamsPerRow = M.streams;
  g.SliceWords = M.words;
  g.BankBit = M.bankBit;
  g.ValueBase = 1 << M.bankBit;
  g.TextBase = M.words - M.words / 8;
  g.PresentPerHemi = M.slicesPerHemisphere;
  g.Quads = std::max(1, M.slicesPerHemisphere / 4);
  // The compact array has no room for two *exclusive* map quads.
  // Share the inner one using the same bank allocator as runtimeMap.
  g.MapQuad = std::max(1, g.Quads - (g.PresentPerHemi < 16 ? 1 : 2));
  g.BlockRows = M.f16Rows;
  g.Fp8BlockRows = M.mxmRows;
  g.BlockCols = M.vlanes;
  g.LwPerBlock = (M.f16Rows + 7) / 8;
  g.Fp8LwPerBlock = (M.mxmRows + 15) / 16;
  // every queue keeps a fetch slot every 64 cycles; a queue the pager cannot feed (a machine with small fetch
  // blocks, a dense queue) gets denser slots, halving per round (tspc-sched), so rigid multi-queue templates keep
  // their slack everywhere else
  g.HolePeriod = 64;
  auto reqTime = [&](llvm::StringRef mnemonic, llvm::StringRef ty, int &dst, int *skewDst = nullptr) -> bool {
    auto t = M.findTime(mnemonic, ty);
    if (!t) {
      error = file + ": missing required timing row for " + mnemonic.str() + (ty.empty() ? "" : ("." + ty.str()));
      return false;
    }
    dst = t->first;
    if (skewDst)
      *skewDst = t->second;
    return true;
  };
  if (!reqTime("read", "", g.TMem) ||
      !reqTime("add", "f32", g.TVxmF, &g.TVxmS) ||
      !reqTime("lw", "", g.TLw) ||
      !reqTime("iw", "", g.TIw) ||
      !reqTime("abc", "", g.TAbc) ||
      !reqTime("acc", "", g.TAcc) ||
      !reqTime("permute", "", g.TSxmCross) ||
      !reqTime("distribute", "", g.TSxm) ||
      !reqTime("shift", "", g.TShift) ||
      !reqTime("receive", "", g.TRecv))
    return false;
  if (lay) {
    g.GapVxm = geti(*lay, "vxm_gap", g.GapVxm);
    g.GapMxmIn = geti(*lay, "mxm_in_gap", g.GapMxmIn);
    g.GapAcc = geti(*lay, "mxm_acc_gap", g.GapAcc);
    g.GapDst = geti(*lay, "sxm_dst_gap", g.GapDst);
    g.GapTurnIn = geti(*lay, "sxm_turn_in_gap", g.GapTurnIn);
    g.GapTurnOut = geti(*lay, "sxm_turn_out_gap", g.GapTurnOut);
    g.GapTx = geti(*lay, "c2c_tx_gap", g.GapTx);
    g.GapRx = geti(*lay, "c2c_rx_gap", g.GapRx);
    g.MemUpBase = geti(*lay, "mem_up_gap_base", g.MemUpBase);
    g.MemDownBase = geti(*lay, "mem_down_gap_base", g.MemDownBase);
  }
  auto qid = [&](llvm::StringRef n) {
    for (const auto &q : M.queues)
      if (q.name == n)
        return q.id;
    return -1;
  };
  g.MinMemGap = g.MemUpBase - (g.Quads - 1);
  g.MaxMemGap = g.MemDownBase + (g.Quads - 1);
  g.VxmQ.clear();
  std::vector<std::pair<int, int>> vxmFound;
  for (const auto &q : M.queues) {
    llvm::StringRef name(q.name);
    if (name.consume_front("VXM[") && name.consume_back("]")) {
      int idx = -1;
      if (!name.getAsInteger(10, idx) && idx >= 0)
        vxmFound.emplace_back(idx, q.id);
    }
  }
  std::sort(vxmFound.begin(), vxmFound.end());
  for (auto [idx, id] : vxmFound) {
    (void)idx;
    g.VxmQ.push_back(id);
  }
  g.VxmBase = g.VxmQ.empty() ? -1 : g.VxmQ.front();
  g.NumVxm = int(g.VxmQ.size());
  g.MxmBase = qid("MXM[0].LW");
  for (int p = 0; p < 4; ++p) {
    const char *suf[3] = {".LW", ".ABC", ".ACC"};
    for (int s = 0; s < 3; ++s) {
      int id = qid(("MXM[" + llvm::Twine(p) + "]" + suf[s]).str());
      g.MxmQ[p][s] = id >= 0 ? id : (g.MxmBase >= 0 ? g.MxmBase + 3 * p + s : -1);
    }
  }
  for (int r = 0; r < 2; ++r) {
    const char *h = r == 0 ? "E" : "W";
    for (int k = 0; k < 2; ++k)
      g.ShfQ[r][k] = qid((llvm::Twine("SXM.") + h + ".SHF[" + llvm::Twine(k) + "]").str());
    g.PrmQ[r] = qid((llvm::Twine("SXM.") + h + ".PRM").str());
    for (int k = 0; k < 4; ++k)
      g.DstQ[r][k] = qid((llvm::Twine("SXM.") + h + ".DST[" + llvm::Twine(k) + "]").str());
  }
  int maxId = 143;
  for (const auto &q : m.queues)
    maxId = std::max(maxId, q.id);
  m.numQueues = maxId + 1;
  m.queueById.assign(m.numQueues, nullptr);
  for (const auto &q : m.queues)
    if (q.id >= 0 && q.id < m.numQueues)
      m.queueById[q.id] = &q;
  activeTarget = std::move(snapshot);
  return true;
}

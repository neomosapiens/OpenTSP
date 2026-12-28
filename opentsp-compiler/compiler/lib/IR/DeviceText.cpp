#include "DeviceBlock.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Source/Storage.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSet.h"
#include <algorithm>
#include <cctype>
#include <limits>
#include <utility>
#include <vector>

using namespace mlir;
namespace tspc::ir {
namespace {
struct TermSpec {
  int64_t size, offset, col;
  float weight;
};

SmallVector<int64_t, 4> flatCoords(int64_t idx, ArrayRef<int64_t> dims) {
  SmallVector<int64_t, 4> coords(dims.size(), 0);
  for (int64_t d = int64_t(dims.size()) - 1; d >= 0; --d) {
    if (dims[d] > 0) {
      coords[d] = idx % dims[d];
      idx /= dims[d];
    }
  }
  return coords;
}

int64_t broadcastElementOffset(int64_t outIdx, ArrayRef<int64_t> outDims, ArrayRef<int64_t> inDims) {
  auto coords = flatCoords(outIdx, outDims);
  int64_t shift = int64_t(outDims.size()) - int64_t(inDims.size());
  int64_t inIdx = 0;
  for (int64_t d = 0; d < int64_t(inDims.size()); ++d) {
    int64_t dim = inDims[d];
    int64_t c = dim == 1 ? 0 : coords[shift + d];
    inIdx = inIdx * dim + c;
  }
  return inIdx;
}

Value constI32Vec(OpBuilder &b, Location loc, int64_t lanes, ArrayRef<int32_t> vals) {
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  return arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, vals));
}

void readStringBatch(DeviceEmitter &device, Location loc, const DeviceTensor &src, ArrayRef<int64_t> elemOffsets,
                     Value &lenOut, SmallVectorImpl<Value> &byteCols) {
  int64_t lanes = device.lanes, live = elemOffsets.size(), srcB = src.stringCapacity;
  SmallVector<int64_t> lenOffs(lanes, elemOffsets.front());
  for (int64_t l = 0; l < live; ++l)
    lenOffs[l] = elemOffsets[l];
  lenOut = device.moves.take(loc, src.stringLengths, lenOffs);
  byteCols.resize(srcB);
  for (int64_t j = 0; j < srcB; ++j) {
    SmallVector<int64_t> bOffs(lanes, elemOffsets.front() * srcB + j);
    for (int64_t l = 0; l < live; ++l)
      bOffs[l] = elemOffsets[l] * srcB + j;
    byteCols[j] = device.moves.take(loc, src.low, bOffs);
  }
}

void packStringBytes(DeviceEmitter &device, Location loc, ArrayRef<DeviceTensor> byteCols, int64_t nElems,
                     int64_t strB, DeviceTensor &out) {
  int64_t lanes = device.lanes, totalBytes = nElems * strB;
  for (int64_t first = 0; first < totalBytes; first += lanes) {
    int64_t live = std::min(lanes, totalBytes - first);
    SmallVector<std::pair<int64_t, int64_t>> refs;
    refs.reserve(live);
    for (int64_t l = 0; l < live; ++l) {
      int64_t flat = first + l;
      refs.emplace_back(flat % strB, flat / strB);
    }
    out.low.push_back(device.assemble(loc, byteCols, refs).low);
  }
}

struct BoolOps {
  OpBuilder &b;
  Location loc;
  DeviceWords &words;
  Value zero, one;

  BoolOps(OpBuilder &b, Location loc, DeviceWords &words)
      : b(b), loc(loc), words(words), zero(words.constant(0)), one(words.constant(1)) {}

  Value eq(Value a, Value c) const {
    return words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, a, c));
  }
  Value lt(Value a, Value c) const {
    return words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, c));
  }
  Value ne(Value a, Value c) const {
    return arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, a, c), zero, one);
  }
  Value le(Value a, Value c) const {
    return arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, c, a), zero, one);
  }
  Value ge(Value a, Value c) const {
    return arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, c), zero, one);
  }
  Value andP(Value p, Value q) const { return arith::AndIOp::create(b, loc, p, q); }
  Value orP(Value p, Value q) const { return arith::SelectOp::create(b, loc, words.mask(p), one, q); }
  Value notP(Value p) const { return arith::SubIOp::create(b, loc, one, p); }
  Value xorP(Value p, Value q) const { return ne(p, q); }
  Value sel(Value p, Value t, Value f) const { return arith::SelectOp::create(b, loc, words.mask(p), t, f); }
  Value maxI32(Value a, Value c) const {
    return arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, c), c, a);
  }
  Value bitOr32(Value a, Value c) const {
    Value both = arith::AndIOp::create(b, loc, a, c);
    Value sum = arith::AddIOp::create(b, loc, a, c);
    return arith::SubIOp::create(b, loc, sum, both);
  }
};

Value asciiCase(BoolOps &bo, Value byteVec, bool toUpper) {
  Value lo = bo.words.constant(toUpper ? 'a' - 1 : 'A' - 1);
  Value hi = bo.words.constant(toUpper ? 'z' + 1 : 'Z' + 1);
  Value shifted = arith::AddIOp::create(bo.b, bo.loc, byteVec, bo.words.constant(toUpper ? -32 : 32));
  Value inRange = bo.andP(bo.lt(lo, byteVec), bo.lt(byteVec, hi));
  return bo.sel(inRange, shifted, byteVec);
}

std::string asciiLowerStr(StringRef s) {
  std::string out = s.str();
  for (char &ch : out)
    if (ch >= 'A' && ch <= 'Z')
      ch = char(ch + 32);
  return out;
}

Value splatLane0(DeviceEmitter &device, Location loc, Value v) {
  return device.moves.take(loc, {v}, SmallVector<int64_t>(device.lanes, 0));
}

// --- Compile-time Regex -> Byte-Level Bitmask NFA (K <= 128 significant states) ---
struct BitSet128 {
  uint64_t lo = 0, hi = 0;
  bool any() const { return lo || hi; }
  void set(int b) {
    if (b < 64)
      lo |= (1ULL << b);
    else
      hi |= (1ULL << (b - 64));
  }
  bool test(int b) const { return b < 64 ? ((lo >> b) & 1ULL) != 0 : ((hi >> (b - 64)) & 1ULL) != 0; }
  uint32_t word(int w) const { return w < 2 ? uint32_t(lo >> (32 * w)) : uint32_t(hi >> (32 * (w - 2))); }
  void operator|=(const BitSet128 &o) {
    lo |= o.lo;
    hi |= o.hi;
  }
  bool operator==(const BitSet128 &o) const { return lo == o.lo && hi == o.hi; }
};

struct ByteClass {
  uint64_t words[4] = {};
  void set(uint8_t b) { words[b >> 6] |= (1ULL << (b & 63)); }
  bool test(uint8_t b) const { return ((words[b >> 6] >> (b & 63)) & 1ULL) != 0; }
  void setRange(uint8_t lo, uint8_t hi) {
    for (int v = lo; v <= hi; ++v)
      set(uint8_t(v));
  }
  void invert() {
    for (auto &w : words)
      w = ~w;
  }
  void operator|=(const ByteClass &o) {
    for (int i = 0; i < 4; ++i)
      words[i] |= o.words[i];
  }
  bool operator==(const ByteClass &o) const {
    return words[0] == o.words[0] && words[1] == o.words[1] && words[2] == o.words[2] && words[3] == o.words[3];
  }
};

enum class RegexGuard : uint8_t { Start, End, WordB, NonWordB };

struct RegexNFA {
  struct CharEdge {
    int pred = -1, dst = -1;
  };
  struct GuardEdge {
    RegexGuard guard;
    int dst = -1;
  };
  struct State {
    SmallVector<CharEdge, 2> ch;
    SmallVector<int, 2> eps;
    SmallVector<GuardEdge, 1> guarded;
  };
  struct Frag {
    int start = -1, end = -1;
  };
  struct CompCharTrans {
    BitSet128 srcMask, dstMask;
    int pred = -1;
  };
  struct CompGuardTrans {
    BitSet128 srcMask, dstMask;
    RegexGuard guard;
  };
  std::vector<State> states;
  std::vector<ByteClass> preds;
  int startState = 0, acceptState = 0;
  int numSig = 0, numWords = 1, acceptSig = -1, guardRounds = 0;
  BitSet128 initMask;
  std::vector<CompCharTrans> charTrans;
  std::vector<CompGuardTrans> guardTrans;

  int newState() {
    if (states.size() >= 1024)
      return -1;
    states.emplace_back();
    return int(states.size()) - 1;
  }

  bool compress() {
    int rawCount = int(states.size());
    SmallVector<int> sigId(rawCount, -1);
    for (int s = 0; s < rawCount; ++s) {
      if (s == acceptState || !states[s].ch.empty() || !states[s].guarded.empty()) {
        if (numSig >= 128)
          return false;
        sigId[s] = numSig++;
      }
    }
    if (numSig == 0 || sigId[acceptState] < 0)
      return false;
    acceptSig = sigId[acceptState];
    numWords = std::max(1, (numSig + 31) / 32);

    SmallVector<BitSet128> closures(rawCount);
    for (int s = 0; s < rawCount; ++s) {
      SmallVector<bool> vis(rawCount, false);
      SmallVector<int, 16> stack{s};
      vis[s] = true;
      while (!stack.empty()) {
        int cur = stack.pop_back_val();
        if (sigId[cur] >= 0)
          closures[s].set(sigId[cur]);
        for (int nxt : states[cur].eps) {
          if (!vis[nxt]) {
            vis[nxt] = true;
            stack.push_back(nxt);
          }
        }
      }
    }

    initMask = closures[startState];
    charTrans.clear();
    guardTrans.clear();

    for (int u = 0; u < rawCount; ++u) {
      if (sigId[u] < 0)
        continue;
      int su = sigId[u];
      for (const auto &ce : states[u].ch) {
        BitSet128 dstMask = closures[ce.dst];
        if (!dstMask.any())
          continue;
        auto it = llvm::find_if(charTrans, [&](const CompCharTrans &t) {
          return t.pred == ce.pred && t.dstMask == dstMask;
        });
        if (it != charTrans.end())
          it->srcMask.set(su);
        else {
          BitSet128 sm;
          sm.set(su);
          charTrans.push_back({sm, dstMask, ce.pred});
        }
      }
      for (const auto &ge : states[u].guarded) {
        BitSet128 dstMask = closures[ge.dst];
        if (!dstMask.any())
          continue;
        auto it = llvm::find_if(guardTrans, [&](const CompGuardTrans &t) {
          return t.guard == ge.guard && t.dstMask == dstMask;
        });
        if (it != guardTrans.end())
          it->srcMask.set(su);
        else {
          BitSet128 sm;
          sm.set(su);
          guardTrans.push_back({sm, dstMask, ge.guard});
        }
      }
    }

    guardRounds = 0;
    if (!guardTrans.empty()) {
      // Bound sequential guard rounds by longest simple path in compressed guard graph.
      SmallVector<SmallVector<int, 2>> adj(numSig);
      for (const auto &gt : guardTrans) {
        for (int u = 0; u < numSig; ++u)
          if (gt.srcMask.test(u))
            for (int v = 0; v < numSig; ++v)
              if (gt.dstMask.test(v) && u != v)
                adj[u].push_back(v);
      }
      SmallVector<bool> onStack(numSig, false);
      auto depthFrom = [&](auto &self, int u) -> int {
        if (adj[u].empty() || onStack[u])
          return 0;
        onStack[u] = true;
        int best = 0;
        for (int v : adj[u])
          best = std::max(best, 1 + self(self, v));
        onStack[u] = false;
        return best;
      };
      int maxLen = 1;
      for (int u = 0; u < numSig; ++u)
        if (!adj[u].empty())
          maxLen = std::max(maxLen, depthFrom(depthFrom, u));
      guardRounds = std::clamp(maxLen, 1, 4);
    }
    return true;
  }

  int internPred(const ByteClass &c) {
    for (size_t i = 0; i < preds.size(); ++i)
      if (preds[i] == c)
        return int(i);
    preds.push_back(c);
    return int(preds.size()) - 1;
  }

  bool addEps(int u, int v) {
    if (u < 0 || v < 0)
      return false;
    states[u].eps.push_back(v);
    return true;
  }

  Frag emptyFrag() {
    int s = newState();
    return {s, s};
  }

  Frag byteClassFrag(const ByteClass &c) {
    int s = newState(), e = newState();
    if (s < 0 || e < 0)
      return {};
    states[s].ch.push_back({internPred(c), e});
    return {s, e};
  }

  Frag guardFrag(RegexGuard g) {
    int s = newState(), e = newState();
    if (s < 0 || e < 0)
      return {};
    states[s].guarded.push_back({g, e});
    return {s, e};
  }

  Frag concat(Frag a, Frag b) {
    if (a.start < 0 || b.start < 0)
      return {};
    addEps(a.end, b.start);
    return {a.start, b.end};
  }

  Frag alternate(Frag a, Frag b) {
    if (a.start < 0 || b.start < 0)
      return {};
    int s = newState(), e = newState();
    if (s < 0 || e < 0)
      return {};
    addEps(s, a.start);
    addEps(s, b.start);
    addEps(a.end, e);
    addEps(b.end, e);
    return {s, e};
  }

  Frag alternateList(ArrayRef<Frag> alts) {
    if (alts.empty())
      return emptyFrag();
    if (alts.size() == 1)
      return alts.front();
    int s = newState(), e = newState();
    if (s < 0 || e < 0)
      return {};
    for (auto f : alts) {
      if (f.start < 0 || !addEps(s, f.start) || !addEps(f.end, e))
        return {};
    }
    return {s, e};
  }

  // Deep-clone only states reachable from f.start -> f.end (used for {m,n} repeat).
  Frag cloneFrag(Frag f) {
    if (f.start < 0)
      return {};
    llvm::DenseMap<int, int> map;
    SmallVector<int, 8> order;
    auto mapState = [&](int s) -> int {
      auto it = map.find(s);
      if (it != map.end())
        return it->second;
      int n = newState();
      if (n < 0)
        return -1;
      map[s] = n;
      order.push_back(s);
      return n;
    };
    int newS = mapState(f.start);
    if (newS < 0)
      return {};
    for (size_t i = 0; i < order.size(); ++i) {
      int oldId = order[i], newId = map[oldId];
      if (oldId == f.end)
        continue;
      State copy = states[oldId];
      for (auto &ce : copy.ch) {
        ce.dst = mapState(ce.dst);
        if (ce.dst < 0)
          return {};
      }
      for (auto &dst : copy.eps) {
        dst = mapState(dst);
        if (dst < 0)
          return {};
      }
      for (auto &ge : copy.guarded) {
        ge.dst = mapState(ge.dst);
        if (ge.dst < 0)
          return {};
      }
      states[newId] = std::move(copy);
    }
    return {newS, map[f.end]};
  }

  Frag repeat(Frag f, int minC, int maxC) {
    if (f.start < 0)
      return {};
    Frag acc = emptyFrag();
    if (acc.start < 0)
      return {};
    for (int i = 0; i < minC; ++i) {
      Frag piece = cloneFrag(f);
      acc = concat(acc, piece);
      if (acc.start < 0)
        return {};
    }
    if (maxC < 0) {
      Frag body = cloneFrag(f);
      if (body.start < 0)
        return {};
      int s = newState(), e = newState();
      if (s < 0 || e < 0)
        return {};
      addEps(s, body.start);
      addEps(s, e);
      addEps(body.end, body.start);
      addEps(body.end, e);
      return concat(acc, {s, e});
    }
    for (int i = minC; i < maxC; ++i) {
      Frag piece = cloneFrag(f);
      if (piece.start < 0)
        return {};
      int s = newState(), e = newState();
      if (s < 0 || e < 0)
        return {};
      addEps(s, piece.start);
      addEps(s, e);
      addEps(piece.end, e);
      acc = concat(acc, {s, e});
      if (acc.start < 0)
        return {};
    }
    return acc;
  }

  Frag utf8Seqs(ArrayRef<std::pair<uint32_t, uint32_t>> cpRanges) {
    // Expand codepoint ranges into exact fixed-byte-length [loBytes..hiBytes] boxes.
    struct Box {
      int len;
      uint8_t lo[4], hi[4];
    };
    SmallVector<Box> boxes;
    auto splitRange = [&](uint32_t a, uint32_t b) {
      struct Band {
        int len;
        uint32_t minCp, maxCp;
      };
      static constexpr Band bands[] = {
          {1, 0x00, 0x7F}, {2, 0x80, 0x7FF}, {3, 0x800, 0xFFFF}, {4, 0x10000, 0x10FFFF}};
      for (auto band : bands) {
        uint32_t lo = std::max(a, band.minCp), hi = std::min(b, band.maxCp);
        if (lo > hi)
          continue;
        auto addBox = [&](auto &self, uint32_t x, uint32_t y) -> void {
          for (int k = 0; k < band.len; ++k) {
            uint32_t step = 1U << (6 * k);
            uint32_t mask = step - 1;
            if ((x & mask) != 0 && (x | mask) < y) {
              self(self, x, x | mask);
              x = (x | mask) + 1;
            }
            if ((y & mask) != mask && (y & ~mask) > x) {
              self(self, y & ~mask, y);
              y = (y & ~mask) - 1;
            }
          }
          Box box{band.len, {}, {}};
          auto byteFor = [&](uint32_t cp, int pos) -> uint8_t {
            if (band.len == 1)
              return uint8_t(cp);
            int shift = 6 * (band.len - 1 - pos);
            if (pos == 0) {
              uint8_t pfx = band.len == 2 ? 0xC0 : band.len == 3 ? 0xE0 : 0xF0;
              return uint8_t(pfx | (cp >> shift));
            }
            return uint8_t(0x80 | ((cp >> shift) & 0x3F));
          };
          for (int p = 0; p < band.len; ++p) {
            box.lo[p] = byteFor(x, p);
            box.hi[p] = byteFor(y, p);
          }
          boxes.push_back(box);
        };
        addBox(addBox, lo, hi);
      }
    };
    for (auto [lo, hi] : cpRanges)
      splitRange(lo, hi);

    int s = newState(), e = newState();
    if (s < 0 || e < 0)
      return {};
    ByteClass ascii;
    bool hasAscii = false;
    // Share byte 0..len-2 intermediate states across identical byte-class prefixes.
    for (const auto &box : boxes) {
      if (box.len == 1) {
        ascii.setRange(box.lo[0], box.hi[0]);
        hasAscii = true;
        continue;
      }
      int cur = s;
      for (int p = 0; p < box.len; ++p) {
        ByteClass bc;
        bc.setRange(box.lo[p], box.hi[p]);
        int pred = internPred(bc);
        if (p + 1 == box.len) {
          states[cur].ch.push_back({pred, e});
        } else {
          int next = -1;
          for (auto &ce : states[cur].ch)
            if (ce.pred == pred && ce.dst != e) {
              next = ce.dst;
              break;
            }
          if (next < 0) {
            next = newState();
            if (next < 0)
              return {};
            states[cur].ch.push_back({pred, next});
          }
          cur = next;
        }
      }
    }
    if (hasAscii)
      states[s].ch.push_back({internPred(ascii), e});
    return {s, e};
  }
};

struct RegexParser {
  StringRef pat;
  size_t pos = 0;
  RegexNFA nfa;

  static void addAsciiWord(ByteClass &c) {
    c.setRange('0', '9');
    c.setRange('A', 'Z');
    c.set('_');
    c.setRange('a', 'z');
  }
  static void addAsciiSpace(ByteClass &c) {
    c.setRange(0x09, 0x0D);
    c.set(' ');
  }

  FailureOr<RegexNFA::Frag> compileNamedClass(StringRef name) {
    if (name == "Han") {
      static constexpr std::pair<uint32_t, uint32_t> han[] = {
          {0x2E80, 0x2EF3}, {0x2F00, 0x2FD5}, {0x3005, 0x3005}, {0x3007, 0x3007},
          {0x3021, 0x3029}, {0x3038, 0x303B}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF},
          {0xF900, 0xFAFF}, {0x20000, 0x2EBE0}};
      return nfa.utf8Seqs(han);
    }
    return failure();
  }

  FailureOr<RegexNFA::Frag> parseAtom(Operation *op) {
    if (pos >= pat.size())
      return op->emitOpError("unexpected end of regex");
    char ch = pat[pos++];
    if (ch == '^')
      return nfa.guardFrag(RegexGuard::Start);
    if (ch == '$')
      return nfa.guardFrag(RegexGuard::End);
    if (ch == '.') {
      static constexpr std::pair<uint32_t, uint32_t> dot[] = {{0x00, 0x09}, {0x0B, 0x10FFFF}};
      return nfa.utf8Seqs(dot);
    }
    if (ch == '(') {
      if (pos + 1 < pat.size() && pat[pos] == '?' && pat[pos + 1] == ':')
        pos += 2;
      auto inner = parseAlternation(op);
      if (failed(inner) || pos >= pat.size() || pat[pos++] != ')')
        return op->emitOpError("unterminated regex group");
      return inner;
    }
    if (ch == '[') {
      bool neg = false;
      if (pos < pat.size() && pat[pos] == '^') {
        neg = true;
        ++pos;
      }
      ByteClass bc;
      bool first = true;
      auto nextBracketChar = [&]() -> FailureOr<int> {
        if (pos >= pat.size())
          return failure();
        char c = pat[pos++];
        if (c != '\\')
          return uint8_t(c);
        if (pos >= pat.size())
          return failure();
        char esc = pat[pos++];
        if (esc == 'w')
          return -1;
        if (esc == 'd')
          return -2;
        if (esc == 's')
          return -3;
        if (esc == 'n')
          return '\n';
        if (esc == 'r')
          return '\r';
        if (esc == 't')
          return '\t';
        if (esc == 'f')
          return '\f';
        if (esc == 'v')
          return '\v';
        return uint8_t(esc);
      };
      while (pos < pat.size() && (first || pat[pos] != ']')) {
        first = false;
        auto item = nextBracketChar();
        if (failed(item))
          return op->emitOpError("malformed regex character class");
        if (*item == -1) {
          addAsciiWord(bc);
          continue;
        }
        if (*item == -2) {
          bc.setRange('0', '9');
          continue;
        }
        if (*item == -3) {
          addAsciiSpace(bc);
          continue;
        }
        if (pos + 1 < pat.size() && pat[pos] == '-' && pat[pos + 1] != ']') {
          ++pos;
          auto end = nextBracketChar();
          if (failed(end) || *end < *item)
            return op->emitOpError("invalid regex character range");
          bc.setRange(uint8_t(*item), uint8_t(*end));
        } else {
          bc.set(uint8_t(*item));
        }
      }
      if (pos >= pat.size() || pat[pos++] != ']')
        return op->emitOpError("unterminated regex character class");
      if (!neg)
        return nfa.byteClassFrag(bc);
      // Negated class matches any single ASCII byte not in bc OR any multi-byte UTF-8 codepoint.
      SmallVector<std::pair<uint32_t, uint32_t>> cp;
      for (int c = 0; c < 128; ++c)
        if (!bc.test(uint8_t(c)))
          cp.emplace_back(uint32_t(c), uint32_t(c));
      cp.emplace_back(0x80, 0x10FFFF);
      return nfa.utf8Seqs(cp);
    }
    if (ch == '\\') {
      if (pos >= pat.size())
        return op->emitOpError("trailing regex backslash");
      char esc = pat[pos++];
      if (esc == 'b')
        return nfa.guardFrag(RegexGuard::WordB);
      if (esc == 'B')
        return nfa.guardFrag(RegexGuard::NonWordB);
      if (esc == 'w') {
        ByteClass bc;
        addAsciiWord(bc);
        return nfa.byteClassFrag(bc);
      }
      if (esc == 'W') {
        SmallVector<std::pair<uint32_t, uint32_t>> cp;
        ByteClass asciiW;
        addAsciiWord(asciiW);
        for (int c = 0; c < 128; ++c)
          if (!asciiW.test(uint8_t(c)))
            cp.emplace_back(uint32_t(c), uint32_t(c));
        cp.emplace_back(0x80, 0x10FFFF);
        return nfa.utf8Seqs(cp);
      }
      if (esc == 'd') {
        ByteClass bc;
        bc.setRange('0', '9');
        return nfa.byteClassFrag(bc);
      }
      if (esc == 'D') {
        SmallVector<std::pair<uint32_t, uint32_t>> cp{{0x00, '0' - 1}, {'9' + 1, 0x10FFFF}};
        return nfa.utf8Seqs(cp);
      }
      if (esc == 's') {
        ByteClass bc;
        addAsciiSpace(bc);
        return nfa.byteClassFrag(bc);
      }
      if (esc == 'S') {
        SmallVector<std::pair<uint32_t, uint32_t>> cp{{0x00, 0x08}, {0x0E, 0x1F}, {0x21, 0x10FFFF}};
        return nfa.utf8Seqs(cp);
      }
      if (esc == 'p') {
        if (pos < pat.size() && pat[pos] == '{') {
          ++pos;
          size_t end = pat.find('}', pos);
          if (end == StringRef::npos)
            return op->emitOpError("unterminated \\p{...} in regex");
          StringRef name = pat.slice(pos, end);
          pos = end + 1;
          auto res = compileNamedClass(name);
          if (failed(res))
            return op->emitOpError("unsupported regex Unicode class ") << name;
          return *res;
        }
      }
      uint8_t lit = esc == 'n' ? '\n' : esc == 'r' ? '\r' : esc == 't' ? '\t' : uint8_t(esc);
      ByteClass bc;
      bc.set(lit);
      return nfa.byteClassFrag(bc);
    }
    ByteClass bc;
    bc.set(uint8_t(ch));
    return nfa.byteClassFrag(bc);
  }

  FailureOr<RegexNFA::Frag> parseFactor(Operation *op) {
    auto f = parseAtom(op);
    if (failed(f) || f->start < 0)
      return op->emitOpError("regex exceeds NFA state budget or syntax");
    while (pos < pat.size()) {
      char q = pat[pos];
      if (q == '*' || q == '+' || q == '?') {
        ++pos;
        if (pos < pat.size() && pat[pos] == '?')
          ++pos;
        *f = nfa.repeat(*f, q == '+' ? 1 : 0, q == '?' ? 1 : -1);
      } else if (q == '{') {
        size_t close = pat.find('}', pos + 1);
        if (close == StringRef::npos)
          break;
        StringRef spec = pat.slice(pos + 1, close);
        auto parseUint = [](StringRef t, int &v) -> bool {
          return !t.empty() && !t.getAsInteger(10, v) && v >= 0;
        };
        int lo = 0, hi = -1;
        size_t comma = spec.find(',');
        if (comma == StringRef::npos) {
          if (!parseUint(spec, lo))
            break;
          hi = lo;
        } else {
          if (!parseUint(spec.take_front(comma), lo))
            break;
          StringRef hiStr = spec.drop_front(comma + 1);
          if (!hiStr.empty() && (!parseUint(hiStr, hi) || hi < lo))
            break;
        }
        pos = close + 1;
        if (pos < pat.size() && pat[pos] == '?')
          ++pos;
        *f = nfa.repeat(*f, lo, hi);
      } else {
        break;
      }
      if (f->start < 0)
        return op->emitOpError("regex exceeds Thompson NFA state limit");
    }
    return *f;
  }

  FailureOr<RegexNFA::Frag> parseSequence(Operation *op) {
    SmallVector<RegexNFA::Frag, 8> parts;
    while (pos < pat.size() && pat[pos] != '|' && pat[pos] != ')') {
      auto part = parseFactor(op);
      if (failed(part))
        return failure();
      parts.push_back(*part);
    }
    if (parts.empty()) {
      auto e = nfa.emptyFrag();
      if (e.start < 0)
        return op->emitOpError("regex exceeds NFA state limit");
      return e;
    }
    RegexNFA::Frag acc = parts.front();
    for (size_t i = 1; i < parts.size(); ++i) {
      acc = nfa.concat(acc, parts[i]);
      if (acc.start < 0)
        return op->emitOpError("regex exceeds NFA state limit");
    }
    return acc;
  }

  FailureOr<RegexNFA::Frag> parseAlternation(Operation *op) {
    SmallVector<RegexNFA::Frag, 4> branches;
    while (true) {
      auto seq = parseSequence(op);
      if (failed(seq))
        return failure();
      branches.push_back(*seq);
      if (pos < pat.size() && pat[pos] == '|') {
        ++pos;
        continue;
      }
      break;
    }
    auto res = nfa.alternateList(branches);
    if (res.start < 0)
      return op->emitOpError("regex exceeds NFA state limit");
    return res;
  }

  LogicalResult compile(Operation *op) {
    auto root = parseAlternation(op);
    if (failed(root) || pos != pat.size())
      return op->emitOpError("invalid or unsupported regex pattern");
    nfa.startState = root->start;
    nfa.acceptState = root->end;
    if (!nfa.compress())
      return op->emitOpError("compressed regex exceeds 128 significant states");
    return success();
  }
};

Value emitByteClassPred(BoolOps &bo, Value byteVec, const ByteClass &bc) {
  Value hit;
  auto addCond = [&](Value cond) { hit = hit ? bo.orP(hit, cond) : cond; };
  int v = 0;
  while (v < 256) {
    if (!bc.test(uint8_t(v))) {
      ++v;
      continue;
    }
    int end = v;
    while (end + 1 < 256 && bc.test(uint8_t(end + 1)))
      ++end;
    if (v == end) {
      addCond(bo.eq(byteVec, bo.words.constant(v)));
    } else if (v == 0 && end == 255) {
      return bo.one;
    } else if (v == 0) {
      addCond(bo.lt(byteVec, bo.words.constant(end + 1)));
    } else if (end == 255) {
      addCond(bo.lt(bo.words.constant(v - 1), byteVec));
    } else {
      addCond(bo.andP(bo.lt(bo.words.constant(v - 1), byteVec), bo.lt(byteVec, bo.words.constant(end + 1))));
    }
    v = end + 1;
  }
  return hit ? hit : bo.zero;
}

LogicalResult resolveStaticInputDims(DeviceEmitter &device, Operation *op, const DeviceTensor &inT,
                                     ArrayRef<int64_t> outDims, bool allowBroadcast,
                                     SmallVectorImpl<int64_t> &resolvedDims) {
  auto inType = dyn_cast<RankedTensorType>(inT.logical);
  if (!inType)
    return op->emitOpError("unresolved ranked operand shape");
  int64_t inRank = inType.getRank(), outRank = int64_t(outDims.size());
  if ((!allowBroadcast && inRank != outRank) || inRank > outRank)
    return op->emitOpError("incompatible operand rank");

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, device.lanes);
  Value one = words.constant(1);
  resolvedDims.clear();
  resolvedDims.reserve(inRank);
  for (int64_t a = 0; a < inRank; ++a) {
    int64_t targetDim = outDims[outRank - inRank + a];
    if (!inType.isDynamicDim(a)) {
      int64_t d = inType.getDimSize(a);
      if (d != targetDim && (!allowBroadcast || d != 1))
        return op->emitOpError("incompatible static operand extent");
      resolvedDims.push_back(d);
      continue;
    }
    if (a >= int64_t(inT.dimensions.size()) || !inT.dimensions[a].low || !inT.dimensions[a].high)
      return op->emitOpError("missing runtime shape descriptor on dynamic operand");
    Value ok = words.equal(inT.dimensions[a], words.integer(targetDim));
    Value bad = arith::SubIOp::create(b, loc, one, ok);
    device.status.include(b, loc, bad, 1, 2);
    resolvedDims.push_back(targetDim);
  }
  return success();
}

Lowered lowerAppendStrings(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, const DeviceTensor &yT,
                           DeviceShape outShape, int64_t stringCapacity) {
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!outType || !outType.hasStaticShape())
    return op->emitOpError("unresolved StringConcat output shape");
  int64_t N = outShape.capacity, Bx = xT.stringCapacity, By = yT.stringCapacity, outB = stringCapacity;
  if (Bx < 1 || By < 1 || outB < 1)
    return op->emitOpError("missing string capacity for StringConcat");

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords words(b, loc, lanes);
  BoolOps bo(b, loc, words);
  Value zero = bo.zero;

  auto outDims = outType.getShape();
  SmallVector<int64_t, 4> xDims, yDims;
  if (failed(resolveStaticInputDims(device, op, xT, outDims, /*allowBroadcast=*/true, xDims)) ||
      failed(resolveStaticInputDims(device, op, yT, outDims, /*allowBroadcast=*/true, yDims)))
    return failure();

  DeviceTensor out;
  out.logical = outType;
  out.capacity = N;
  out.stringCapacity = outB;
  if (N == 0)
    return DeviceResults{std::move(out)};
  if (xT.capacity == 0 || yT.capacity == 0) {
    out.low.assign((N * outB + lanes - 1) / lanes, zero);
    out.stringLengths.assign((N + lanes - 1) / lanes, zero);
    return DeviceResults{std::move(out)};
  }

  SmallVector<DeviceTensor, 0> byteCols(outB);
  for (int64_t k = 0; k < outB; ++k) {
    byteCols[k].logical = RankedTensorType::get({N}, b.getI32Type());
    byteCols[k].capacity = N;
  }

  for (int64_t first = 0; first < N; first += lanes) {
    int64_t live = std::min(lanes, N - first);
    SmallVector<int64_t> xOffs(live), yOffs(live);
    for (int64_t l = 0; l < live; ++l) {
      xOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, xDims), xT.capacity - 1);
      yOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, yDims), yT.capacity - 1);
    }
    Value lenX, lenY;
    SmallVector<Value> xBytes, yBytes;
    readStringBatch(device, loc, xT, xOffs, lenX, xBytes);
    readStringBatch(device, loc, yT, yOffs, lenY, yBytes);

    Value lenSum = arith::AddIOp::create(b, loc, lenX, lenY);
    Value overMask = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(outB)), lenSum);
    device.status.include(b, loc, words.predicate(overMask), live, 3);
    Value clamped = arith::SelectOp::create(b, loc, overMask, words.constant(int32_t(outB)), lenSum);
    out.stringLengths.push_back(clamped);

    SmallVector<Value> shifted(outB, zero);
    for (int64_t j = 0; j < std::min(outB, By); ++j) {
      Value inY = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(j)), lenY);
      shifted[j] = arith::SelectOp::create(b, loc, inY, yBytes[j], zero);
    }
    for (int64_t step = 1; step < outB; step *= 2) {
      Value bit = arith::AndIOp::create(b, loc, lenX, words.constant(int32_t(step)));
      Value hasBit = words.mask(bo.ne(bit, zero));
      for (int64_t k = outB - 1; k >= 0; --k) {
        Value from = k >= step ? shifted[k - step] : zero;
        shifted[k] = arith::SelectOp::create(b, loc, hasBit, from, shifted[k]);
      }
    }
    for (int64_t k = 0; k < outB; ++k) {
      Value kVec = words.constant(int32_t(k));
      Value inX = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, kVec, lenX);
      Value inOut = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, kVec, clamped);
      Value vx = k < Bx ? xBytes[k] : zero;
      Value cand = arith::SelectOp::create(b, loc, inX, vx, shifted[k]);
      byteCols[k].low.push_back(arith::SelectOp::create(b, loc, inOut, cand, zero));
    }
  }
  packStringBytes(device, loc, byteCols, N, outB, out);
  return DeviceResults{std::move(out)};
}

Lowered lowerNormalizeWords(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, DeviceShape outShape,
                            int64_t stringCapacity) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !xType.hasStaticShape() || !outType)
    return op->emitOpError("unresolved StringNormalizer shape");
  int64_t xRank = xType.getRank(), outRank = outType.getRank();
  if ((xRank != 1 && (xRank != 2 || xType.getDimSize(0) != 1)) || outRank != xRank ||
      (outRank == 2 && outType.getDimSize(0) != 1))
    return op->emitOpError("invalid StringNormalizer shape");
  int64_t N = xT.capacity, Bx = xT.stringCapacity, outB = stringCapacity;
  if (Bx < 1 || outB < 1)
    return op->emitOpError("missing string capacity for StringNormalizer");

  DeviceParameters p(op);
  StringRef action = p.text("case_change_action", "NONE");
  if (action != "NONE" && action != "LOWER" && action != "UPPER")
    return op->emitOpError("unknown StringNormalizer action ") << action;
  bool caseSens = p.integer("is_case_sensitive", 0) != 0;
  llvm::StringSet<> stops;
  if (auto prog = op->getAttrOfType<DictionaryAttr>("program"))
    if (auto params = prog.getAs<DictionaryAttr>("parameters"))
      if (auto list = params.getAs<ArrayAttr>("stopwords")) {
        for (Attribute a : list) {
          StringRef s = cast<StringAttr>(a).getValue();
          stops.insert(caseSens ? s.str() : asciiLowerStr(s));
        }
      }

  bool dynamicOut = !outType.hasStaticShape();
  int64_t outSlots = dynamicOut ? std::max<int64_t>(1, N) : outType.getDimSize(outRank - 1);
  if (outSlots < 1)
    return op->emitOpError("invalid StringNormalizer output slots");

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords words(b, loc, lanes);
  BoolOps bo(b, loc, words);
  Value zero = bo.zero, one = bo.one;

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outSlots;
  out.stringCapacity = outB;

  if (N == 0) {
    if (!dynamicOut) {
      Value bad = words.constant(outSlots == 1 ? 0 : 1);
      device.status.include(b, loc, bad, 1, 2);
    } else {
      if (outRank == 2)
        out.dimensions.push_back(words.integer(1));
      out.dimensions.push_back(words.integer(1));
    }
    int64_t totalBytes = outSlots * outB;
    for (int64_t s = 0; s < totalBytes; s += lanes)
      out.low.push_back(zero);
    for (int64_t s = 0; s < outSlots; s += lanes)
      out.stringLengths.push_back(zero);
    return DeviceResults{std::move(out)};
  }

  // Transform & filter all N strings into per-byte column tensors across lane chunks.
  SmallVector<DeviceTensor, 0> transCols(outB);
  for (int64_t j = 0; j < outB; ++j) {
    transCols[j].logical = RankedTensorType::get({N}, b.getI32Type());
    transCols[j].capacity = N;
  }
  DeviceTensor keepTable, lenTable;
  keepTable.logical = lenTable.logical = RankedTensorType::get({N}, b.getI32Type());
  keepTable.capacity = lenTable.capacity = N;

  for (int64_t first = 0; first < N; first += lanes) {
    int64_t live = std::min(lanes, N - first);
    SmallVector<int64_t> offs(live);
    for (int64_t l = 0; l < live; ++l)
      offs[l] = first + l;
    Value lenVec;
    SmallVector<Value> bytes;
    readStringBatch(device, loc, xT, offs, lenVec, bytes);

    SmallVector<Value> cmpBytes(Bx), actBytes(Bx);
    for (int64_t j = 0; j < Bx; ++j) {
      cmpBytes[j] = caseSens ? bytes[j] : asciiCase(bo, bytes[j], false);
      actBytes[j] = action == "NONE" ? bytes[j] : asciiCase(bo, bytes[j], action == "UPPER");
    }
    Value isStop = zero;
    for (const auto &entry : stops) {
      StringRef sw = entry.getKey();
      if (int64_t(sw.size()) > Bx)
        continue;
      Value hit = bo.eq(lenVec, words.constant(int32_t(sw.size())));
      for (int64_t j = 0; j < int64_t(sw.size()); ++j)
        hit = bo.andP(hit, bo.eq(cmpBytes[j], words.constant(int32_t(uint8_t(sw[j])))));
      isStop = bo.sel(hit, one, isStop);
    }
    Value keepVec = bo.notP(isStop);
    Value over = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(outB)), lenVec);
    Value badOver = bo.andP(words.predicate(over), keepVec);
    device.status.include(b, loc, badOver, live, 3);
    Value clampedLen = arith::SelectOp::create(b, loc, over, words.constant(int32_t(outB)), lenVec);
    keepTable.low.push_back(keepVec);
    lenTable.low.push_back(clampedLen);
    for (int64_t j = 0; j < outB; ++j) {
      Value inStr = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(j)), clampedLen);
      Value src = j < Bx ? actBytes[j] : zero;
      transCols[j].low.push_back(arith::SelectOp::create(b, loc, inStr, src, zero));
    }
  }

  // Pack each source item's bytes (0..outB-1) cleanly, then compact kept items across outSlots.
  int64_t vecsPerStr = outB / lanes + (outB % lanes != 0);
  SmallVector<SmallVector<Value, 2>> itemVecs(N, SmallVector<Value, 2>(vecsPerStr, zero));
  for (int64_t i = 0; i < N; ++i) {
    for (int64_t v = 0; v < vecsPerStr; ++v) {
      int64_t bBase = v * lanes, bLive = std::min(lanes, outB - bBase);
      SmallVector<std::pair<int64_t, int64_t>> refs(bLive);
      for (int64_t l = 0; l < bLive; ++l)
        refs[l] = {bBase + l, i};
      itemVecs[i][v] = device.assemble(loc, transCols, refs).low;
    }
  }

  SmallVector<DeviceTensor, 0> slotTensors(outSlots), slotLenTensors(outSlots);
  for (int64_t k = 0; k < outSlots; ++k) {
    slotTensors[k].capacity = outB;
    slotTensors[k].low.assign(vecsPerStr, zero);
    slotLenTensors[k].capacity = 1;
    slotLenTensors[k].low.assign(1, zero);
  }
  Value keptCount = zero;
  for (int64_t i = 0; i < N; ++i) {
    Value keepI = keepTable.read(device.moves, loc, SmallVector<int64_t>(lanes, i)).low;
    Value lenI = lenTable.read(device.moves, loc, SmallVector<int64_t>(lanes, i)).low;
    for (int64_t k = 0; k < outSlots; ++k) {
      Value hit = bo.andP(keepI, bo.eq(keptCount, words.constant(int32_t(k))));
      slotLenTensors[k].low[0] = bo.sel(hit, lenI, slotLenTensors[k].low[0]);
      for (int64_t v = 0; v < vecsPerStr; ++v)
        slotTensors[k].low[v] = bo.sel(hit, itemVecs[i][v], slotTensors[k].low[v]);
    }
    keptCount = arith::AddIOp::create(b, loc, keptCount, keepI);
  }

  Value zeroKept = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, keptCount, zero);
  Value outElems = arith::SelectOp::create(b, loc, zeroKept, one, keptCount);
  if (!dynamicOut) {
    Value notEq = bo.ne(outElems, words.constant(int32_t(outSlots)));
    device.status.include(b, loc, notEq, 1, 2);
  } else {
    Value overCap =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(outSlots)), outElems);
    device.status.include(b, loc, words.predicate(overCap), 1, 3);
    outElems = arith::SelectOp::create(b, loc, overCap, words.constant(int32_t(outSlots)), outElems);
    if (outRank == 2)
      out.dimensions.push_back(words.integer(1));
    out.dimensions.push_back({outElems, zero});
  }

  for (int64_t first = 0; first < outSlots; first += lanes) {
    int64_t live = std::min(lanes, outSlots - first);
    SmallVector<std::pair<int64_t, int64_t>> refs(live);
    for (int64_t l = 0; l < live; ++l)
      refs[l] = {first + l, 0};
    out.stringLengths.push_back(device.assemble(loc, slotLenTensors, refs).low);
  }
  int64_t totalBytes = outSlots * outB;
  for (int64_t first = 0; first < totalBytes; first += lanes) {
    int64_t live = std::min(lanes, totalBytes - first);
    SmallVector<std::pair<int64_t, int64_t>> refs(live);
    for (int64_t l = 0; l < live; ++l) {
      int64_t flat = first + l;
      refs[l] = {flat / outB, flat % outB};
    }
    out.low.push_back(device.assemble(loc, slotTensors, refs).low);
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerSplitFields(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, DeviceShape subShape,
                         DeviceShape lenShape, int64_t sequenceCapacity, int64_t stringCapacity) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto subType = dyn_cast<RankedTensorType>(subShape.type);
  auto lenType = dyn_cast<RankedTensorType>(lenShape.type);
  if (!xType || !xType.hasStaticShape() || !subType || !lenType || !lenType.hasStaticShape())
    return op->emitOpError("unresolved StringSplit shape");
  int64_t xRank = xType.getRank();
  if (subType.getRank() != xRank + 1 || lenType.getRank() != xRank ||
      !llvm::equal(xType.getShape(), subType.getShape().take_front(xRank)) ||
      !llvm::equal(xType.getShape(), lenType.getShape()) || !lenType.getElementType().isInteger(64))
    return op->emitOpError("invalid StringSplit result shape");

  int64_t N = xT.capacity, Bx = xT.stringCapacity, subB = stringCapacity;
  if (Bx < 1 || subB < 1)
    return op->emitOpError("missing string capacity for StringSplit");
  bool dynamicW = !subType.hasStaticShape();

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords words(b, loc, lanes);
  BoolOps bo(b, loc, words);
  Value zero = bo.zero, one = bo.one;

  if (N == 0) {
    DeviceTensor subOut;
    subOut.logical = subType;
    subOut.capacity = 0;
    subOut.stringCapacity = subB;
    if (dynamicW) {
      for (int64_t d : xType.getShape())
        subOut.dimensions.push_back(words.integer(d));
      subOut.dimensions.push_back(words.integer(0));
    }
    DeviceTensor lenOut;
    lenOut.logical = lenType;
    lenOut.capacity = 0;
    return DeviceResults{std::move(subOut), std::move(lenOut)};
  }

  int64_t W = !dynamicW ? subType.getDimSize(xRank)
                        : (sequenceCapacity >= 0
                               ? sequenceCapacity
                               : ((subShape.capacity >= 0 && subShape.capacity % N == 0) ? subShape.capacity / N : -1));
  if (W < 0 || (!dynamicW && subShape.capacity != N * W))
    return op->emitOpError("unresolved StringSplit output width capacity");

  DeviceParameters params(op);
  StringRef delim = params.text("delimiter", "");
  int64_t maxsplit = params.integer("maxsplit", -1);

  DeviceTensor lenOut;
  lenOut.logical = lenType;
  lenOut.capacity = N;

  SmallVector<DeviceTensor, 0> fieldLenTables(W), fieldByteCols(W * subB);
  for (int64_t w = 0; w < W; ++w) {
    fieldLenTables[w].logical = RankedTensorType::get({N}, b.getI32Type());
    fieldLenTables[w].capacity = N;
    for (int64_t j = 0; j < subB; ++j) {
      fieldByteCols[w * subB + j].logical = RankedTensorType::get({N}, b.getI32Type());
      fieldByteCols[w * subB + j].capacity = N;
    }
  }

  Value maxFieldsAcc = zero;
  for (int64_t first = 0; first < N; first += lanes) {
    int64_t live = std::min(lanes, N - first);
    SmallVector<int64_t> offs(live);
    for (int64_t l = 0; l < live; ++l)
      offs[l] = first + l;
    Value lenVec;
    SmallVector<Value> bytes;
    readStringBatch(device, loc, xT, offs, lenVec, bytes);

    SmallVector<Value> startW(W, zero), lenW(W, zero);
    Value curField = zero, fieldStart = zero, numFields = zero;

    if (!delim.empty()) {
      int64_t D = delim.size();
      Value cooldown = zero;
      for (int64_t p = 0; p < Bx; ++p) {
        Value pVec = words.constant(int32_t(p));
        Value activeP = bo.lt(pVec, lenVec);
        Value isMatch = zero;
        if (p + D <= Bx) {
          Value endOk = bo.le(words.constant(int32_t(p + D)), lenVec);
          Value cdZero = bo.eq(cooldown, zero);
          Value canSplit = maxsplit < 0 ? one : bo.lt(curField, words.constant(int32_t(maxsplit)));
          Value eqDelim = endOk;
          for (int64_t d = 0; d < D; ++d)
            eqDelim = bo.andP(eqDelim, bo.eq(bytes[p + d], words.constant(int32_t(uint8_t(delim[d])))));
          isMatch = bo.andP(bo.andP(cdZero, canSplit), eqDelim);
        }
        Value closedLen = arith::SubIOp::create(b, loc, pVec, fieldStart);
        for (int64_t w = 0; w < W; ++w) {
          Value hitW = bo.andP(isMatch, bo.eq(curField, words.constant(int32_t(w))));
          startW[w] = bo.sel(hitW, fieldStart, startW[w]);
          lenW[w] = bo.sel(hitW, closedLen, lenW[w]);
        }
        Value cdPos = bo.andP(activeP, bo.lt(zero, cooldown));
        Value decCd = bo.sel(cdPos, arith::SubIOp::create(b, loc, cooldown, one), zero);
        cooldown = bo.sel(isMatch, words.constant(int32_t(D - 1)), decCd);
        fieldStart = bo.sel(isMatch, words.constant(int32_t(p + D)), fieldStart);
        curField = bo.sel(isMatch, arith::AddIOp::create(b, loc, curField, one), curField);
      }
      Value tailLen = arith::SubIOp::create(b, loc, lenVec, fieldStart);
      for (int64_t w = 0; w < W; ++w) {
        Value atW = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, curField, words.constant(int32_t(w)));
        startW[w] = arith::SelectOp::create(b, loc, atW, fieldStart, startW[w]);
        lenW[w] = arith::SelectOp::create(b, loc, atW, tailLen, lenW[w]);
      }
      numFields = arith::AddIOp::create(b, loc, curField, one);
    } else {
      Value wsCooldown = zero, inWord = zero, frozen = zero;
      for (int64_t p = 0; p < Bx; ++p) {
        Value pVec = words.constant(int32_t(p));
        Value activeP = bo.lt(pVec, lenVec);
        auto eqB = [&](int64_t idx, int32_t val) { return bo.eq(bytes[idx], words.constant(val)); };
        auto rngB = [&](int64_t idx, int32_t lo, int32_t hi) {
          return bo.andP(bo.lt(words.constant(lo - 1), bytes[idx]), bo.lt(bytes[idx], words.constant(hi + 1)));
        };
        Value ws1 = bo.orP(bo.orP(rngB(p, 0x09, 0x0D), rngB(p, 0x1C, 0x1F)), eqB(p, 0x20));
        Value ws2 = zero;
        if (p + 2 <= Bx) {
          Value ok2 = bo.le(words.constant(int32_t(p + 2)), lenVec);
          Value c2 = bo.andP(eqB(p, 0xC2), bo.orP(eqB(p + 1, 0x85), eqB(p + 1, 0xA0)));
          ws2 = bo.andP(ok2, c2);
        }
        Value ws3 = zero;
        if (p + 3 <= Bx) {
          Value ok3 = bo.le(words.constant(int32_t(p + 3)), lenVec);
          Value bE1 = bo.andP(eqB(p, 0xE1), bo.andP(eqB(p + 1, 0x9A), eqB(p + 2, 0x80)));
          Value bE2_80 = bo.andP(eqB(p + 1, 0x80),
                                 bo.orP(bo.orP(rngB(p + 2, 0x80, 0x8A), rngB(p + 2, 0xA8, 0xA9)), eqB(p + 2, 0xAF)));
          Value bE2_81 = bo.andP(eqB(p + 1, 0x81), eqB(p + 2, 0x9F));
          Value bE2 = bo.andP(eqB(p, 0xE2), bo.orP(bE2_80, bE2_81));
          Value bE3 = bo.andP(eqB(p, 0xE3), bo.andP(eqB(p + 1, 0x80), eqB(p + 2, 0x80)));
          ws3 = bo.andP(ok3, bo.orP(bE1, bo.orP(bE2, bE3)));
        }
        Value isWs = bo.orP(ws1, bo.orP(ws2, ws3));
        Value wsSkip = bo.sel(ws3, words.constant(2), bo.sel(ws2, one, zero));
        Value stepActive = bo.andP(activeP, bo.notP(frozen));
        Value skipping = bo.lt(zero, wsCooldown);
        Value evalChar = bo.andP(stepActive, bo.notP(skipping));
        Value hitWs = bo.andP(evalChar, isWs);
        Value closeWord = bo.andP(hitWs, inWord);
        Value closedLen = arith::SubIOp::create(b, loc, pVec, fieldStart);
        for (int64_t w = 0; w < W; ++w) {
          Value hitW = bo.andP(closeWord, bo.eq(curField, words.constant(int32_t(w))));
          startW[w] = bo.sel(hitW, fieldStart, startW[w]);
          lenW[w] = bo.sel(hitW, closedLen, lenW[w]);
        }
        curField = bo.sel(closeWord, arith::AddIOp::create(b, loc, curField, one), curField);
        Value startWord = bo.andP(evalChar, bo.andP(bo.notP(isWs), bo.notP(inWord)));
        fieldStart = bo.sel(startWord, pVec, fieldStart);
        if (maxsplit >= 0) {
          Value atLimit = bo.ge(curField, words.constant(int32_t(maxsplit)));
          frozen = bo.orP(frozen, bo.andP(startWord, atLimit));
        }
        inWord = bo.sel(evalChar, bo.notP(isWs), inWord);
        Value decCd = bo.sel(bo.andP(stepActive, skipping), arith::SubIOp::create(b, loc, wsCooldown, one), wsCooldown);
        wsCooldown = bo.sel(hitWs, wsSkip, decCd);
      }
      Value tailLen = arith::SubIOp::create(b, loc, lenVec, fieldStart);
      for (int64_t w = 0; w < W; ++w) {
        Value hitW = bo.andP(inWord, bo.eq(curField, words.constant(int32_t(w))));
        startW[w] = bo.sel(hitW, fieldStart, startW[w]);
        lenW[w] = bo.sel(hitW, tailLen, lenW[w]);
      }
      numFields = bo.sel(inWord, arith::AddIOp::create(b, loc, curField, one), curField);
    }

    Value lenElem = live < lanes ? arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), numFields, zero).getResult()
                                 : numFields;
    lenOut.append({lenElem, zero});
    maxFieldsAcc = bo.maxI32(maxFieldsAcc, lenElem);

    Value overW = bo.lt(words.constant(int32_t(W)), numFields);
    device.status.include(b, loc, overW, live, 3);

    for (int64_t w = 0; w < W; ++w) {
      Value hasField = bo.lt(words.constant(int32_t(w)), numFields);
      Value overB = bo.andP(hasField, bo.lt(words.constant(int32_t(subB)), lenW[w]));
      device.status.include(b, loc, overB, live, 3);
      Value clampedLen = bo.sel(overB, words.constant(int32_t(subB)), lenW[w]);
      clampedLen = bo.sel(hasField, clampedLen, zero);
      fieldLenTables[w].low.push_back(clampedLen);

      SmallVector<Value> shifted(bytes.begin(), bytes.end());
      for (int64_t step = 1; step < Bx; step *= 2) {
        Value bit = arith::AndIOp::create(b, loc, startW[w], words.constant(int32_t(step)));
        Value hasBit = words.mask(bo.ne(bit, zero));
        for (int64_t k = 0; k < Bx; ++k) {
          Value from = k + step < Bx ? shifted[k + step] : zero;
          shifted[k] = arith::SelectOp::create(b, loc, hasBit, from, shifted[k]);
        }
      }
      for (int64_t k = 0; k < subB; ++k) {
        Value inField = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(k)), clampedLen);
        Value src = k < Bx ? shifted[k] : zero;
        fieldByteCols[w * subB + k].low.push_back(arith::SelectOp::create(b, loc, inField, src, zero));
      }
    }
  }

  // Horizontal max across lanes -> splat lane 0 across all lanes.
  Value maxSum = maxFieldsAcc;
  for (int64_t stride = 1; stride < lanes; stride *= 2) {
    Value right = tile::ShiftOp::create(b, loc, maxSum.getType(), maxSum, -stride);
    maxSum = bo.maxI32(maxSum, right);
  }
  Value maxFields = splatLane0(device, loc, maxSum);

  DeviceTensor subOut;
  subOut.logical = subType;
  subOut.capacity = N * W;
  subOut.stringCapacity = subB;

  if (!dynamicW) {
    // Only fault shape mismatch (status 2) when maxFields < W so W < maxFields preserves status 3.
    Value ltW = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, maxFields, words.constant(int32_t(W)));
    device.status.include(b, loc, words.predicate(ltW), 1, 2);
    for (int64_t first = 0; first < N * W; first += lanes) {
      int64_t live = std::min(lanes, N * W - first);
      SmallVector<std::pair<int64_t, int64_t>> refs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l;
        refs[l] = {flat % W, flat / W};
      }
      Value v = W ? device.assemble(loc, fieldLenTables, refs).low : zero;
      if (live < lanes)
        v = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), v, zero);
      subOut.stringLengths.push_back(v);
    }
    int64_t totalBytes = N * W * subB;
    for (int64_t first = 0; first < totalBytes; first += lanes) {
      int64_t live = std::min(lanes, totalBytes - first);
      SmallVector<std::pair<int64_t, int64_t>> refs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l, elem = flat / subB, j = flat % subB, r = elem / W, c = elem % W;
        refs[l] = {c * subB + j, r};
      }
      Value v = W ? device.assemble(loc, fieldByteCols, refs).low : zero;
      if (live < lanes)
        v = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), v, zero);
      subOut.low.push_back(v);
    }
    return DeviceResults{std::move(subOut), std::move(lenOut)};
  }

  Value overCap = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(W)), maxFields);
  Value outW = arith::SelectOp::create(b, loc, overCap, words.constant(int32_t(W)), maxFields);
  for (int64_t d : xType.getShape())
    subOut.dimensions.push_back(words.integer(d));
  subOut.dimensions.push_back({outW, zero});

  int64_t totalLens = N * W, totalBytes = N * W * subB;
  int64_t lenVecs = totalLens / lanes + (totalLens % lanes != 0);
  int64_t byteVecs = totalBytes / lanes + (totalBytes % lanes != 0);
  subOut.stringLengths.assign(lenVecs, zero);
  subOut.low.assign(byteVecs, zero);

  for (int64_t candW = 1; candW <= W; ++candW) {
    Value isCand = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, outW, words.constant(int32_t(candW)));
    int64_t candLens = N * candW;
    for (int64_t first = 0; first < candLens; first += lanes) {
      int64_t live = std::min(lanes, candLens - first);
      SmallVector<std::pair<int64_t, int64_t>> refs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l;
        refs[l] = {flat % candW, flat / candW};
      }
      Value v = device.assemble(loc, fieldLenTables, refs).low;
      if (live < lanes)
        v = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), v, zero);
      size_t idx = size_t(first / lanes);
      subOut.stringLengths[idx] = arith::SelectOp::create(b, loc, isCand, v, subOut.stringLengths[idx]);
    }
    int64_t candBytes = N * candW * subB;
    for (int64_t first = 0; first < candBytes; first += lanes) {
      int64_t live = std::min(lanes, candBytes - first);
      SmallVector<std::pair<int64_t, int64_t>> refs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l, elem = flat / subB, j = flat % subB, r = elem / candW, c = elem % candW;
        refs[l] = {c * subB + j, r};
      }
      Value v = device.assemble(loc, fieldByteCols, refs).low;
      if (live < lanes)
        v = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), v, zero);
      size_t idx = size_t(first / lanes);
      subOut.low[idx] = arith::SelectOp::create(b, loc, isCand, v, subOut.low[idx]);
    }
  }
  return DeviceResults{std::move(subOut), std::move(lenOut)};
}

Lowered lowerMatchWhole(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, DeviceShape outShape) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !xType.hasStaticShape() || !outType || !outType.hasStaticShape() || !outType.getElementType().isInteger(1) ||
      !llvm::equal(xType.getShape(), outType.getShape()))
    return op->emitOpError("unresolved or mismatched RegexFullMatch shape");
  int64_t N = xT.capacity, Bx = xT.stringCapacity;
  if (Bx < 1)
    return op->emitOpError("missing string capacity for RegexFullMatch");

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outShape.capacity;
  if (N == 0)
    return DeviceResults{std::move(out)};

  RegexParser parser{DeviceParameters(op).text("pattern", "")};
  if (failed(parser.compile(op)))
    return failure();
  const RegexNFA &nfa = parser.nfa;

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords words(b, loc, lanes);
  BoolOps bo(b, loc, words);
  Value zero = bo.zero, one = bo.one;

  ByteClass wordClass;
  RegexParser::addAsciiWord(wordClass);

  SmallVector<bool> predUsed(nfa.preds.size(), false);
  for (const auto &ct : nfa.charTrans)
    predUsed[ct.pred] = true;

  auto applyGuards = [&](SmallVector<Value, 4> &cur, Value isStart, Value isEnd, Value prevW, Value nextW, Value gate) {
    Value isWordB = bo.xorP(prevW, nextW);
    Value isNonWordB = bo.notP(isWordB);
    auto guardCond = [&](RegexGuard g) -> Value {
      switch (g) {
      case RegexGuard::Start: return isStart;
      case RegexGuard::End: return isEnd;
      case RegexGuard::WordB: return isWordB;
      case RegexGuard::NonWordB: return isNonWordB;
      }
      return isStart;
    };
    for (int round = 0; round < nfa.guardRounds; ++round) {
      SmallVector<Value, 4> next(cur.begin(), cur.end());
      for (const auto &gt : nfa.guardTrans) {
        Value srcHit = zero;
        for (int w = 0; w < nfa.numWords; ++w) {
          uint32_t m = gt.srcMask.word(w);
          if (!m)
            continue;
          Value masked = arith::AndIOp::create(b, loc, cur[w], words.constant(int32_t(m)));
          srcHit = bo.orP(srcHit, bo.ne(masked, zero));
        }
        Value fire = bo.andP(gate, bo.andP(guardCond(gt.guard), srcHit));
        for (int w = 0; w < nfa.numWords; ++w) {
          uint32_t dm = gt.dstMask.word(w);
          if (!dm)
            continue;
          Value orVal = bo.bitOr32(next[w], words.constant(int32_t(dm)));
          next[w] = bo.sel(fire, orVal, next[w]);
        }
      }
      cur = std::move(next);
    }
  };

  for (int64_t first = 0; first < N; first += lanes) {
    int64_t live = std::min(lanes, N - first);
    SmallVector<int64_t> offs(live);
    for (int64_t l = 0; l < live; ++l)
      offs[l] = first + l;
    Value lenVec;
    SmallVector<Value> bytes;
    readStringBatch(device, loc, xT, offs, lenVec, bytes);

    SmallVector<Value, 4> cur(nfa.numWords);
    for (int w = 0; w < nfa.numWords; ++w)
      cur[w] = words.constant(int32_t(nfa.initMask.word(w)));
    Value prevIsWord = zero;

    for (int64_t step = 0; step < Bx; ++step) {
      Value inStr = bo.lt(words.constant(int32_t(step)), lenVec);
      Value nextIsWord = prevIsWord;
      if (nfa.guardRounds > 0) {
        nextIsWord = emitByteClassPred(bo, bytes[step], wordClass);
        applyGuards(cur, step == 0 ? one : zero, zero, prevIsWord, nextIsWord, inStr);
      }

      SmallVector<Value> predOk(nfa.preds.size());
      for (size_t p = 0; p < nfa.preds.size(); ++p)
        if (predUsed[p])
          predOk[p] = emitByteClassPred(bo, bytes[step], nfa.preds[p]);

      SmallVector<Value, 4> next(nfa.numWords, zero);
      for (const auto &ct : nfa.charTrans) {
        Value srcHit = zero;
        for (int w = 0; w < nfa.numWords; ++w) {
          uint32_t m = ct.srcMask.word(w);
          if (!m)
            continue;
          Value masked = arith::AndIOp::create(b, loc, cur[w], words.constant(int32_t(m)));
          srcHit = bo.orP(srcHit, bo.ne(masked, zero));
        }
        Value fire = bo.andP(predOk[ct.pred], srcHit);
        for (int w = 0; w < nfa.numWords; ++w) {
          uint32_t dm = ct.dstMask.word(w);
          if (!dm)
            continue;
          Value orVal = bo.bitOr32(next[w], words.constant(int32_t(dm)));
          next[w] = bo.sel(fire, orVal, next[w]);
        }
      }
      for (int w = 0; w < nfa.numWords; ++w)
        cur[w] = bo.sel(inStr, next[w], cur[w]);
      if (nfa.guardRounds > 0)
        prevIsWord = bo.sel(inStr, nextIsWord, prevIsWord);
    }

    if (nfa.guardRounds > 0) {
      Value isStart = bo.eq(lenVec, zero);
      applyGuards(cur, isStart, one, prevIsWord, zero, one);
    }

    int accW = nfa.acceptSig / 32, accB = nfa.acceptSig % 32;
    Value accBit = arith::AndIOp::create(b, loc, cur[accW], words.constant(int32_t(1U << accB)));
    Value matched = bo.ne(accBit, zero);
    if (live < lanes)
      matched = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), matched, zero);
    out.append(matched);
  }
  return DeviceResults{std::move(out)};
}
} // namespace

Lowered DeviceBlock::stringLiteral(Operation *op, DeviceShape result) {
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!outType || !outType.hasStaticShape() || !isa<source::StringType>(outType.getElementType()))
    return op->emitOpError("unresolved string literal shape");
  if (stringCapacity < 1)
    return op->emitOpError("missing string capacity for string literal");

  SmallVector<std::string> vals;
  if (auto lit = dyn_cast<kernel::LiteralOp>(op)) {
    if (lit.getSparse())
      return op->emitOpError("unsupported sparse string literal");
    auto decoded = source::literalStrings(lit.getPayload(), outType);
    if (failed(decoded))
      return op->emitOpError("invalid embedded string literal");
    vals = std::move(*decoded);
  } else if (auto gen = dyn_cast<kernel::GenerateOp>(op); gen && singleStep(gen) == "literal") {
    auto params = gen.getProgram().getAs<DictionaryAttr>("parameters");
    if (auto attr = params.getAs<DictionaryAttr>("value")) {
      auto payload = attr.getAs<StringAttr>("payload");
      if (!payload)
        return op->emitOpError("missing string literal payload");
      auto decoded = source::literalStrings(payload.getValue(), outType);
      if (failed(decoded))
        return op->emitOpError("invalid embedded string literal");
      vals = std::move(*decoded);
    } else if (auto s = params.getAs<StringAttr>("value_string")) {
      vals.push_back(s.getValue().str());
    } else if (auto arr = params.getAs<ArrayAttr>("value_strings")) {
      for (Attribute a : arr)
        vals.push_back(cast<StringAttr>(a).getValue().str());
    } else {
      return op->emitOpError("missing string literal parameter");
    }
  } else {
    return op->emitOpError("unsupported string literal operation");
  }

  if (int64_t(vals.size()) != result.capacity)
    return op->emitOpError("string literal cardinality mismatch");

  int64_t N = result.capacity, outB = stringCapacity;
  for (const auto &s : vals)
    if (int64_t(s.size()) > outB)
      return op->emitOpError("literal string exceeds string capacity");

  DeviceTensor out;
  out.logical = outType;
  out.capacity = N;
  out.stringCapacity = outB;
  if (N == 0)
    return DeviceResults{std::move(out)};

  Location loc = op->getLoc();
  SmallVector<int32_t> flatBytes(N * outB, 0), flatLens(N, 0);
  for (int64_t i = 0; i < N; ++i) {
    flatLens[i] = int32_t(vals[i].size());
    for (size_t j = 0; j < vals[i].size(); ++j)
      flatBytes[i * outB + int64_t(j)] = uint8_t(vals[i][j]);
  }
  for (int64_t first = 0; first < N; first += lanes) {
    SmallVector<int32_t> chunk(lanes, 0);
    for (int64_t l = 0; l < std::min(lanes, N - first); ++l)
      chunk[l] = flatLens[first + l];
    out.stringLengths.push_back(constI32Vec(b, loc, lanes, chunk));
  }
  int64_t totalBytes = N * outB;
  for (int64_t first = 0; first < totalBytes; first += lanes) {
    SmallVector<int32_t> chunk(lanes, 0);
    for (int64_t l = 0; l < std::min(lanes, totalBytes - first); ++l)
      chunk[l] = flatBytes[first + l];
    out.low.push_back(constI32Vec(b, loc, lanes, chunk));
  }
  return DeviceResults{std::move(out)};
}

Lowered DeviceBlock::stringMap(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result) {
  auto code = singleStep(op);
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!outType || !outType.hasStaticShape())
    return op->emitOpError("unresolved string map shape");

  if (code == "copy") {
    if (inputs.size() != 1)
      return op->emitOpError("invalid string copy arity");
    DeviceTensor out = inputs.front();
    out.logical = outType;
    return DeviceResults{std::move(out)};
  }

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  Value zero = words.constant(0);
  int64_t N = result.capacity;
  auto outDims = outType.getShape();

  if (code == "eq") {
    if (inputs.size() != 2 || !outType.getElementType().isInteger(1))
      return op->emitOpError("invalid string Equal signature");
    const DeviceTensor &xT = inputs[0], &yT = inputs[1];
    int64_t Bx = xT.stringCapacity, By = yT.stringCapacity, Bmin = std::min(Bx, By);
    if (Bx < 1 || By < 1)
      return op->emitOpError("missing string capacity for string Equal");

    SmallVector<int64_t, 4> xDims, yDims;
    if (failed(resolveStaticInputDims(device, op, xT, outDims, /*allowBroadcast=*/true, xDims)) ||
        failed(resolveStaticInputDims(device, op, yT, outDims, /*allowBroadcast=*/true, yDims)))
      return failure();

    DeviceTensor out;
    out.logical = outType;
    out.capacity = N;
    if (N == 0)
      return DeviceResults{std::move(out)};
    if (xT.capacity == 0 || yT.capacity == 0) {
      out.low.assign((N + lanes - 1) / lanes, zero);
      return DeviceResults{std::move(out)};
    }

    for (int64_t first = 0; first < N; first += lanes) {
      int64_t live = std::min(lanes, N - first);
      SmallVector<int64_t> xOffs(live), yOffs(live);
      for (int64_t l = 0; l < live; ++l) {
        xOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, xDims), xT.capacity - 1);
        yOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, yDims), yT.capacity - 1);
      }
      Value lenX, lenY;
      SmallVector<Value> xBytes, yBytes;
      readStringBatch(device, loc, xT, xOffs, lenX, xBytes);
      readStringBatch(device, loc, yT, yOffs, lenY, yBytes);

      BoolOps bo(b, loc, words);
      Value eq = bo.eq(lenX, lenY);
      for (int64_t j = 0; j < Bmin; ++j) {
        Value past = bo.ge(words.constant(int32_t(j)), lenX);
        Value bEq = bo.eq(xBytes[j], yBytes[j]);
        eq = bo.andP(eq, bo.orP(past, bEq));
      }
      Value pred = eq;
      if (live < lanes)
        pred = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), pred, zero);
      out.append(pred);
    }
    return DeviceResults{std::move(out)};
  }

  if (code == "select") {
    if (inputs.size() != 3 || !isa<source::StringType>(outType.getElementType()) || stringCapacity < 1)
      return op->emitOpError("invalid string Where signature");
    const DeviceTensor &cT = inputs[0], &xT = inputs[1], &yT = inputs[2];
    int64_t Bx = xT.stringCapacity, By = yT.stringCapacity, outB = stringCapacity;
    if (Bx < 1 || By < 1)
      return op->emitOpError("missing string capacity for string Where");

    SmallVector<int64_t, 4> cDims, xDims, yDims;
    if (failed(resolveStaticInputDims(device, op, cT, outDims, /*allowBroadcast=*/true, cDims)) ||
        failed(resolveStaticInputDims(device, op, xT, outDims, /*allowBroadcast=*/true, xDims)) ||
        failed(resolveStaticInputDims(device, op, yT, outDims, /*allowBroadcast=*/true, yDims)))
      return failure();

    DeviceTensor out;
    out.logical = outType;
    out.capacity = N;
    out.stringCapacity = outB;
    if (N == 0)
      return DeviceResults{std::move(out)};
    if (cT.capacity == 0 || xT.capacity == 0 || yT.capacity == 0) {
      out.low.assign((N * outB + lanes - 1) / lanes, zero);
      out.stringLengths.assign((N + lanes - 1) / lanes, zero);
      return DeviceResults{std::move(out)};
    }

    SmallVector<DeviceTensor, 0> byteCols(outB);
    for (int64_t j = 0; j < outB; ++j) {
      byteCols[j].logical = RankedTensorType::get({N}, b.getI32Type());
      byteCols[j].capacity = N;
    }

    for (int64_t first = 0; first < N; first += lanes) {
      int64_t live = std::min(lanes, N - first);
      SmallVector<int64_t> cOffs(lanes, std::min<int64_t>(broadcastElementOffset(first, outDims, cDims), cT.capacity - 1));
      SmallVector<int64_t> xOffs(live), yOffs(live);
      for (int64_t l = 0; l < live; ++l) {
        cOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, cDims), cT.capacity - 1);
        xOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, xDims), xT.capacity - 1);
        yOffs[l] = std::min<int64_t>(broadcastElementOffset(first + l, outDims, yDims), yT.capacity - 1);
      }
      Value condMask = words.mask(cT.read(device.moves, loc, cOffs).low);
      Value lenX, lenY;
      SmallVector<Value> xBytes, yBytes;
      readStringBatch(device, loc, xT, xOffs, lenX, xBytes);
      readStringBatch(device, loc, yT, yOffs, lenY, yBytes);

      Value lenSel = arith::SelectOp::create(b, loc, condMask, lenX, lenY);
      Value over = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(outB)), lenSel);
      device.status.include(b, loc, words.predicate(over), live, 3);
      Value clamped = arith::SelectOp::create(b, loc, over, words.constant(int32_t(outB)), lenSel);
      out.stringLengths.push_back(clamped);
      for (int64_t j = 0; j < outB; ++j) {
        Value vx = j < Bx ? xBytes[j] : zero;
        Value vy = j < By ? yBytes[j] : zero;
        Value cand = arith::SelectOp::create(b, loc, condMask, vx, vy);
        Value inOut = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(j)), clamped);
        byteCols[j].low.push_back(arith::SelectOp::create(b, loc, inOut, cand, zero));
      }
    }
    packStringBytes(device, loc, byteCols, N, outB, out);
    return DeviceResults{std::move(out)};
  }

  return op->emitOpError("unsupported string map operation ") << code;
}

/// Lower string text operators and bag-of-ngrams frequency and TF/IDF/TFIDF vectorization.
Lowered DeviceBlock::text(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto code = singleStep(op);
  if (code == "append_strings") {
    if (inputs.size() != 2 || op->getNumResults() != 1)
      return op->emitOpError("invalid StringConcat signature");
    return lowerAppendStrings(device, op, inputs[0], inputs[1], shapes[index.ids.at(op->getResult(0))], stringCapacity);
  }
  if (code == "normalize_words") {
    if (inputs.size() != 1 || op->getNumResults() != 1)
      return op->emitOpError("invalid StringNormalizer signature");
    return lowerNormalizeWords(device, op, inputs[0], shapes[index.ids.at(op->getResult(0))], stringCapacity);
  }
  if (code == "split_fields") {
    if (inputs.size() != 1 || op->getNumResults() != 2)
      return op->emitOpError("invalid StringSplit signature");
    return lowerSplitFields(device, op, inputs[0], shapes[index.ids.at(op->getResult(0))],
                            shapes[index.ids.at(op->getResult(1))], sequenceCapacity, stringCapacity);
  }
  if (code == "match_whole") {
    if (inputs.size() != 1 || op->getNumResults() != 1)
      return op->emitOpError("invalid RegexFullMatch signature");
    return lowerMatchWhole(device, op, inputs[0], shapes[index.ids.at(op->getResult(0))]);
  }
  if (code == "decode_pixels") {
    if (inputs.size() != 1 || op->getNumResults() != 1)
      return op->emitOpError("invalid ImageDecoder signature");
    return decodePixels(op, inputs.front(), shapes[index.ids.at(op->getResult(0))]);
  }
  if (code != "count_ngrams")
    return op->emitOpError("missing text strategy for ") << code;
  if (inputs.size() != 1 || op->getNumResults() != 1)
    return op->emitOpError("invalid TfIdfVectorizer signature");

  const DeviceTensor &xT = inputs.front();
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outShape = shapes[index.ids.at(op->getResult(0))];
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !xType.hasStaticShape() || !outType || !outType.hasStaticShape())
    return op->emitOpError("unresolved TfIdfVectorizer shape");

  Type xElem = xType.getElementType();
  int64_t xRank = xType.getRank();
  if ((xRank != 1 && xRank != 2) || (!xElem.isInteger(32) && !xElem.isInteger(64)) || !outType.getElementType().isF32())
    return op->emitOpError("unsupported TfIdfVectorizer operand or output type");

  DeviceParameters p(op);
  auto offsetsAttr = p.list("ngram_counts");
  auto columnsAttr = p.list("ngram_indexes");
  auto poolAttr = p.list("pool_int64s");
  auto weightsAttr =
      op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters").getAs<DenseF32ArrayAttr>("weights");
  StringRef mode = p.text("mode", "");
  int64_t minLen = p.integer("min_gram_length", 1);
  int64_t maxLen = p.integer("max_gram_length", 1);
  int64_t skip = p.integer("max_skip_count", 0);

  if (!offsetsAttr || !columnsAttr || !poolAttr || columnsAttr.empty() || offsetsAttr.empty() ||
      (mode != "TF" && mode != "IDF" && mode != "TFIDF") || minLen < 1 || maxLen < minLen || skip < 0 ||
      (weightsAttr && weightsAttr.size() != int64_t(columnsAttr.size())))
    return op->emitOpError("invalid TfIdfVectorizer parameters");

  auto columns = columnsAttr.asArrayRef();
  auto pool = poolAttr.asArrayRef();
  int64_t last = *std::max_element(columns.begin(), columns.end());
  if (last < 0 || last == INT64_MAX)
    return op->emitOpError("invalid TfIdfVectorizer vocabulary column");
  int64_t cols = last + 1;
  int64_t rows = xRank == 2 ? xType.getDimSize(0) : 1;
  int64_t tokens = xType.getDimSize(xRank - 1);

  if (outType.getRank() != xRank || (xRank == 2 && outType.getDimSize(0) != rows) ||
      outType.getDimSize(xRank - 1) != cols)
    return op->emitOpError("inconsistent TfIdfVectorizer output shape");

  SmallVector<int64_t> offsets(offsetsAttr.asArrayRef().begin(), offsetsAttr.asArrayRef().end());
  offsets.push_back(int64_t(pool.size()));
  SmallVector<TermSpec> activeTerms;
  size_t term = 0;
  for (int64_t size = 1; size < int64_t(offsets.size()); ++size) {
    if (offsets[size - 1] < 0 || offsets[size] < offsets[size - 1] || offsets[size] > int64_t(pool.size()) ||
        (offsets[size] - offsets[size - 1]) % size != 0)
      return op->emitOpError("inconsistent TfIdfVectorizer ngram offsets");
    for (int64_t a = offsets[size - 1]; a < offsets[size]; a += size, ++term) {
      if (term >= columns.size() || columns[term] < 0)
        return op->emitOpError("missing TfIdfVectorizer ngram column");
      if (size < minLen || size > maxLen || size > tokens)
        continue;
      float weight = (!weightsAttr || mode == "TF") ? 1.0f : weightsAttr[term];
      activeTerms.push_back({size, a, columns[term], weight});
    }
  }
  if (term != columns.size())
    return op->emitOpError("extra TfIdfVectorizer ngram column");

  if (outShape.capacity == 0)
    return DeviceResults{DeviceTensor{outType, 0}};

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  auto fpVec = VectorType::get({lanes}, b.getF32Type());

  SmallVector<DeviceTensor, 0> colTensors(cols);
  for (int64_t c = 0; c < cols; ++c) {
    colTensors[c].logical = RankedTensorType::get({rows}, b.getF32Type());
    colTensors[c].capacity = rows;
  }

  for (int64_t rBase = 0; rBase < rows; rBase += lanes) {
    int64_t live = std::min(lanes, rows - rBase);
    // Load each token slot across this row chunk once before scanning n-grams.
    SmallVector<DeviceValue> rowTokens;
    rowTokens.reserve(tokens);
    for (int64_t t = 0; t < tokens; ++t) {
      SmallVector<int64_t> offs(live);
      for (int64_t l = 0; l < live; ++l)
        offs[l] = (rBase + l) * tokens + t;
      rowTokens.push_back(xT.read(device.moves, loc, offs));
    }

    SmallVector<Value> colAcc(cols, fp.constant(0.0f));
    for (const auto &spec : activeTerms) {
      int64_t maxSkip = spec.size == 1 ? 0 : std::min(skip, (tokens - spec.size) / (spec.size - 1));
      Value count = words.constant(0);
      for (int64_t step = 1; step <= maxSkip + 1; ++step) {
        for (int64_t start = 0; start < tokens - (spec.size - 1) * step; ++start) {
          Value match = words.constant(1);
          bool impossible = false;
          for (int64_t j = 0; j < spec.size; ++j) {
            int64_t target = pool[spec.offset + j];
            const DeviceValue &tok = rowTokens[start + j * step];
            Value eq;
            if (xElem.isInteger(64)) {
              eq = words.equal(tok, words.integer(target));
            } else {
              if (target < std::numeric_limits<int32_t>::min() || target > std::numeric_limits<int32_t>::max()) {
                impossible = true;
                break;
              }
              eq = words.predicate(
                  arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, tok.low, words.constant(int32_t(target))));
            }
            match = arith::AndIOp::create(b, loc, match, eq);
          }
          if (!impossible)
            count = arith::AddIOp::create(b, loc, count, match);
        }
      }
      if (mode == "IDF")
        count = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(0), count));
      Value fCount = arith::SIToFPOp::create(b, loc, fpVec, count);
      Value contrib = spec.weight == 1.0f ? fCount : Value(arith::MulFOp::create(b, loc, fCount, fp.constant(spec.weight)));
      colAcc[spec.col] = arith::AddFOp::create(b, loc, colAcc[spec.col], contrib);
    }

    for (int64_t c = 0; c < cols; ++c)
      colTensors[c].append(colAcc[c]);
  }

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outShape.capacity;
  for (int64_t first = 0; first < out.capacity; first += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    int64_t end = std::min(first + lanes, out.capacity);
    refs.reserve(end - first);
    for (int64_t flat = first; flat < end; ++flat)
      refs.emplace_back(flat % cols, flat / cols);
    out.append(device.assemble(loc, colTensors, refs));
  }
  return DeviceResults{std::move(out)};
}
} // namespace tspc::ir

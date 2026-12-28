#include "analysis/types.h"

#include <algorithm>
#include <numeric>
#include <stack>

namespace dxbc2hlsl::analysis {

namespace {

uint64_t DefKey(uint32_t instIdx, uint32_t dstSlot, uint8_t lane) {
  return (static_cast<uint64_t>(instIdx) << 3) |
         (static_cast<uint64_t>(dstSlot & 1u) << 2) |
         static_cast<uint64_t>(lane & 3u);
}

uint64_t UseKey(uint32_t instIdx, uint32_t opIdx, uint8_t lane) {
  return (static_cast<uint64_t>(instIdx) << 6) |
         (static_cast<uint64_t>(opIdx & 0xFu) << 2) |
         static_cast<uint64_t>(lane & 3u);
}

uint64_t RelUseKey(uint32_t instIdx, uint32_t opIdx, uint32_t dim, uint8_t lane) {
  return (static_cast<uint64_t>(instIdx) << 10) |
         (static_cast<uint64_t>(opIdx & 0xFu) << 6) |
         (static_cast<uint64_t>(dim & 3u) << 2) |
         static_cast<uint64_t>(lane & 3u);
}

bool IsTiledStatusOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::Gather4S:
    case Op::Gather4CS:
    case Op::Gather4PoS:
    case Op::Gather4PoCS:
    case Op::LdS:
    case Op::LdMsS:
    case Op::LdUavTypedS:
    case Op::LdRawS:
    case Op::LdStructuredS:
    case Op::SampleLS:
    case Op::SampleCLzS:
    case Op::SampleClS:
    case Op::SampleBClS:
    case Op::SampleDClS:
    case Op::SampleCClS:
      return true;
    default:
      return false;
  }
}

bool IsTwoDestOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::SinCos:
    case Op::UDiv:
    case Op::UMul:
    case Op::IMul:
    case Op::UAddC:
    case Op::USubB:
    case Op::SwapC:
      return true;
    default:
      return IsTiledStatusOpcode(op);
  }
}

uint32_t NumDestOperands(const dxbc::Instruction& inst) {
  if (inst.numOperands == 0) return 0;
  using Op = dxbc::Opcode;
  switch (inst.opcode) {
    case Op::If:
    case Op::Break:
    case Op::BreakC:
    case Op::Continue:
    case Op::ContinueC:
    case Op::Else:
    case Op::EndIf:
    case Op::Loop:
    case Op::EndLoop:
    case Op::Switch:
    case Op::Case:
    case Op::Default:
    case Op::EndSwitch:
    case Op::Discard:
    case Op::Ret:
    case Op::RetC:
    case Op::Call:
    case Op::CallC:
    case Op::Label:
    case Op::InterfaceCall:
    case Op::Nop:
    case Op::Abort:
    case Op::DebugBreak:
    case Op::Sync:
    case Op::Emit:
    case Op::Cut:
    case Op::EmitThenCut:
    case Op::EmitStream:
    case Op::CutStream:
    case Op::EmitThenCutStream:
    case Op::StoreRaw:
    case Op::StoreStructured:
    case Op::StoreUavTyped:
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
    case Op::AtomicCmpStore:
    case Op::AtomicIAdd:
    case Op::AtomicIMax:
    case Op::AtomicIMin:
    case Op::AtomicUMax:
    case Op::AtomicUMin:
      return 0;
    default:
      break;
  }
  if (IsTwoDestOpcode(inst.opcode) && inst.numOperands >= 2) return 2;
  return 1;
}

uint8_t MaskForOperandWrite(const dxbc::Operand& op) {
  if (op.type != dxbc::OperandType::Temp) return 0;
  if (op.numComponents == 1) return 1;
  if (op.selMode == dxbc::OperandSelectionMode::Mask) return op.writeMask & 0xFu;
  if (op.selMode == dxbc::OperandSelectionMode::Select1) {
    return static_cast<uint8_t>(1u << (op.swizzle[0] & 3u));
  }
  return 0xFu;
}

uint8_t ReadLaneMaskForOperand(const dxbc::Operand& op, uint8_t dstMask,
                               bool scalarOp) {
  if (op.type != dxbc::OperandType::Temp) return 0;
  if (op.numComponents == 1) return 1;
  if (scalarOp || op.selMode == dxbc::OperandSelectionMode::Select1) {
    return static_cast<uint8_t>(1u << (op.swizzle[0] & 3u));
  }
  uint8_t mask = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dstMask & (1u << c)) != 0) {
      mask |= static_cast<uint8_t>(1u << (op.SourceLane(c) & 3u));
    }
  }
  return mask;
}

// Per-opcode classification of def & use value types.
struct OpTypeHints {
  uint8_t defFlags = 0;  // bitmask: 1=float, 2=uint/raw, 4=sint, 8=bool
  uint8_t useFlags = 0;  // for normal source operands
  bool isCopy = false;   // mov / movc data lanes propagate carrier bits
  bool isBoolCondOp = false;  // if / breakc / continuec / retc / discard
  bool isMovC = false;
  bool isCmp = false;
};

constexpr uint8_t kF = 1;
constexpr uint8_t kU = 2;
constexpr uint8_t kS = 4;
constexpr uint8_t kB = 8;
constexpr uint8_t kMF = 16;
constexpr uint8_t kMI = 32;
constexpr uint8_t kMU = 64;

uint8_t MinPrecToFlag(dxbc::MinPrecision mp) {
  switch (mp) {
    case dxbc::MinPrecision::Float16:
    case dxbc::MinPrecision::Float2_8:
      return kMF;
    case dxbc::MinPrecision::Sint16:
      return kMI;
    case dxbc::MinPrecision::Uint16:
      return kMU;
    default:
      return 0;
  }
}

OpTypeHints ClassifyOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  OpTypeHints h;
  switch (op) {
    case Op::Add:
    case Op::Mul:
    case Op::Mad:
    case Op::Div:
    case Op::Dp2:
    case Op::Dp3:
    case Op::Dp4:
    case Op::Min:
    case Op::Max:
    case Op::Rcp:
    case Op::Rsq:
    case Op::Sqrt:
    case Op::Exp:
    case Op::Log:
    case Op::Frc:
    case Op::RoundNe:
    case Op::RoundNi:
    case Op::RoundPi:
    case Op::RoundZ:
    case Op::SinCos:
    case Op::DerivRtx:
    case Op::DerivRty:
    case Op::DerivRtxCoarse:
    case Op::DerivRtxFine:
    case Op::DerivRtyCoarse:
    case Op::DerivRtyFine:
    case Op::F16toF32:
      h.defFlags = kF;
      h.useFlags = (op == Op::F16toF32) ? kU : kF;
      break;
    case Op::ItoF:
      h.defFlags = kF;
      h.useFlags = kS;
      break;
    case Op::UtoF:
      h.defFlags = kF;
      h.useFlags = kU;
      break;
    case Op::FtoI:
      h.defFlags = kS;
      h.useFlags = kF;
      break;
    case Op::FtoU:
    case Op::F32toF16:
      h.defFlags = kU;
      h.useFlags = kF;
      break;
    case Op::Eq:
    case Op::Ne:
    case Op::Ge:
    case Op::Lt:
      h.defFlags = kB;
      h.useFlags = kF;
      h.isCmp = true;
      break;
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
      h.defFlags = kB;
      h.useFlags = kS;
      h.isCmp = true;
      break;
    case Op::UGe:
    case Op::ULt:
      h.defFlags = kB;
      h.useFlags = kU;
      h.isCmp = true;
      break;
    case Op::IAdd:
    case Op::IMad:
    case Op::IMax:
    case Op::IMin:
    case Op::IMul:
    case Op::INeg:
    case Op::IShr:
    case Op::IBfe:
    case Op::FirstBitSHi:
      h.defFlags = kS;
      h.useFlags = kS;
      break;
    case Op::IShl:
    case Op::UAddC:
    case Op::USubB:
    case Op::UDiv:
    case Op::UMul:
    case Op::UMad:
    case Op::UMax:
    case Op::UMin:
    case Op::UShr:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::CountBits:
    case Op::BfRev:
    case Op::FirstBitHi:
    case Op::FirstBitLo:
    case Op::UBfe:
    case Op::Bfi:
    case Op::Msad:
    case Op::BufInfo:
    case Op::SampleInfo:
      h.defFlags = kU;
      h.useFlags = kU;
      break;
    case Op::CheckAccessFullyMapped:
      h.defFlags = kB;
      h.useFlags = kU;
      h.isCmp = true;
      break;
    case Op::DAdd:
    case Op::DMul:
    case Op::DMin:
    case Op::DMax:
    case Op::DDiv:
    case Op::DRcp:
    case Op::DFma:
    case Op::DMov:
    case Op::UtoD:
      h.defFlags = kU;
      h.useFlags = kU;
      break;
    case Op::FtoD:
      h.defFlags = kU;
      h.useFlags = kF;
      break;
    case Op::ItoD:
      h.defFlags = kU;
      h.useFlags = kS;
      break;
    case Op::DtoI:
      h.defFlags = kS;
      h.useFlags = kU;
      break;
    case Op::DtoU:
      h.defFlags = kU;
      h.useFlags = kU;
      break;
    case Op::DMovC:
      h.defFlags = kU;
      h.useFlags = kU;
      h.isMovC = true;
      break;
    case Op::DEq:
    case Op::DGe:
    case Op::DLt:
    case Op::DNe:
      h.defFlags = kB;
      h.useFlags = kU;
      h.isCmp = true;
      break;
    case Op::Mov:
      h.isCopy = true;
      break;
    case Op::MovC:
      h.isCopy = true;
      h.isMovC = true;
      break;
    case Op::SwapC:
      h.isCopy = true;
      h.isMovC = true;
      break;
    case Op::If:
    case Op::BreakC:
    case Op::ContinueC:
    case Op::RetC:
    case Op::Discard:
    case Op::CallC:
      h.isBoolCondOp = true;
      h.useFlags = kB;
      break;
    case Op::Switch:
      h.useFlags = kU;
      break;
    case Op::LdRaw:
    case Op::LdRawS:
    case Op::StoreRaw:
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
    case Op::AtomicCmpStore:
    case Op::AtomicIAdd:
    case Op::AtomicIMax:
    case Op::AtomicIMin:
    case Op::AtomicUMax:
    case Op::AtomicUMin:
    case Op::ImmAtomicAlloc:
    case Op::ImmAtomicConsume:
    case Op::ImmAtomicIAdd:
    case Op::ImmAtomicAnd:
    case Op::ImmAtomicOr:
    case Op::ImmAtomicXor:
    case Op::ImmAtomicExch:
    case Op::ImmAtomicCmpExch:
    case Op::ImmAtomicIMax:
    case Op::ImmAtomicIMin:
    case Op::ImmAtomicUMax:
    case Op::ImmAtomicUMin:
      h.defFlags = kU;
      h.useFlags = kU;
      break;
    case Op::Sample:
    case Op::SampleB:
    case Op::SampleC:
    case Op::SampleCLz:
    case Op::SampleD:
    case Op::SampleL:
    case Op::SampleLS:
    case Op::SampleCLzS:
    case Op::SampleClS:
    case Op::SampleBClS:
    case Op::SampleDClS:
    case Op::SampleCClS:
    case Op::Gather4:
    case Op::Gather4C:
    case Op::Gather4Po:
    case Op::Gather4PoC:
    case Op::Gather4S:
    case Op::Gather4CS:
    case Op::Gather4PoS:
    case Op::Gather4PoCS:
    case Op::Lod:
    case Op::SamplePos:
    case Op::EvalCentroid:
    case Op::EvalSampleIndex:
    case Op::EvalSnapped:
      h.defFlags = kF;
      h.useFlags = kF;
      break;
    case Op::Ld:
    case Op::LdMs:
    case Op::LdS:
    case Op::LdMsS:
    case Op::LdUavTyped:
    case Op::LdUavTypedS:
      h.defFlags = kF;
      h.useFlags = kS;
      break;
    case Op::StoreUavTyped:
      h.useFlags = kF;
      break;
    case Op::DtoF:
      h.defFlags = kF;
      h.useFlags = kU;
      break;
    case Op::LdStructured:
    case Op::LdStructuredS:
      h.useFlags = kU;
      break;
    case Op::StoreStructured:
      h.useFlags = kU;
      break;
    case Op::ResInfo:
      h.useFlags = kU;
      break;
    default:
      break;
  }
  return h;
}

struct UnionFind {
  std::vector<uint32_t> parent;
  explicit UnionFind(size_t n) : parent(n) {
    std::iota(parent.begin(), parent.end(), 0u);
  }
  uint32_t Find(uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void Union(uint32_t a, uint32_t b) {
    a = Find(a);
    b = Find(b);
    if (a != b) parent[b] = a;
  }
};

struct BasicBlock {
  uint32_t start = 0;  // inclusive instIdx
  uint32_t end = 0;    // exclusive instIdx
  std::vector<uint32_t> succ;
  std::vector<uint32_t> pred;
};

std::vector<BasicBlock> BuildCfg(const std::vector<dxbc::Instruction>& insts) {
  const uint32_t n = static_cast<uint32_t>(insts.size());
  if (n == 0) return {};

  std::vector<bool> isLeader(n, false);
  isLeader[0] = true;
  auto markLeader = [&](uint32_t idx) {
    if (idx < n) isLeader[idx] = true;
  };
  for (uint32_t i = 0; i < n; ++i) {
    const auto op = insts[i].opcode;
    switch (op) {
      case dxbc::Opcode::If:
      case dxbc::Opcode::Else:
      case dxbc::Opcode::EndIf:
      case dxbc::Opcode::Loop:
      case dxbc::Opcode::EndLoop:
      case dxbc::Opcode::Switch:
      case dxbc::Opcode::Case:
      case dxbc::Opcode::Default:
      case dxbc::Opcode::EndSwitch:
      case dxbc::Opcode::Label:
        markLeader(i);
        markLeader(i + 1);
        break;
      case dxbc::Opcode::Break:
      case dxbc::Opcode::BreakC:
      case dxbc::Opcode::Continue:
      case dxbc::Opcode::ContinueC:
      case dxbc::Opcode::Ret:
      case dxbc::Opcode::RetC:
        markLeader(i + 1);
        break;
      default:
        break;
    }
  }

  std::vector<uint32_t> instToBlock(n, 0);
  std::vector<BasicBlock> blocks;
  for (uint32_t i = 0; i < n; ++i) {
    if (isLeader[i]) {
      if (!blocks.empty()) blocks.back().end = i;
      blocks.push_back({i, n, {}, {}});
    }
    instToBlock[i] = static_cast<uint32_t>(blocks.size() - 1);
  }

  auto addEdge = [&](uint32_t from, uint32_t to) {
    if (from >= blocks.size() || to >= blocks.size()) return;
    auto& s = blocks[from].succ;
    if (std::find(s.begin(), s.end(), to) == s.end()) {
      s.push_back(to);
      blocks[to].pred.push_back(from);
    }
  };

  // Match structured control flow pairs.
  std::vector<uint32_t> matchElse(n, n), matchEnd(n, n), matchStart(n, n);
  std::vector<uint32_t> stack;
  struct SwitchInfo {
    uint32_t start = 0;
    std::vector<uint32_t> cases;
    uint32_t def = 0;
    bool hasDef = false;
  };
  std::vector<SwitchInfo> swStack;
  for (uint32_t i = 0; i < n; ++i) {
    switch (insts[i].opcode) {
      case dxbc::Opcode::If:
      case dxbc::Opcode::Loop:
        stack.push_back(i);
        break;
      case dxbc::Opcode::Else:
        if (!stack.empty()) matchElse[stack.back()] = i;
        break;
      case dxbc::Opcode::EndIf:
      case dxbc::Opcode::EndLoop:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          matchEnd[s] = i;
          matchStart[i] = s;
        }
        break;
      case dxbc::Opcode::Switch:
        stack.push_back(i);
        swStack.push_back({i, {}, 0, false});
        break;
      case dxbc::Opcode::Case:
        if (!swStack.empty()) swStack.back().cases.push_back(i);
        break;
      case dxbc::Opcode::Default:
        if (!swStack.empty()) {
          swStack.back().def = i;
          swStack.back().hasDef = true;
        }
        break;
      case dxbc::Opcode::EndSwitch:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          matchEnd[s] = i;
          matchStart[i] = s;
        }
        if (!swStack.empty()) swStack.pop_back();
        break;
      default:
        break;
    }
  }

  // Track enclosing loop/switch for break/continue targets.
  struct CtrlFrame {
    dxbc::Opcode op;
    uint32_t start;
    uint32_t end;
  };
  std::vector<CtrlFrame> ctrl;
  std::vector<SwitchInfo> swLive;
  // Precompute switch case lists
  std::unordered_map<uint32_t, std::vector<uint32_t>> switchTargets;
  {
    std::vector<uint32_t> sws;
    for (uint32_t i = 0; i < n; ++i) {
      if (insts[i].opcode == dxbc::Opcode::Switch) {
        sws.push_back(i);
        switchTargets[i] = {};
      } else if ((insts[i].opcode == dxbc::Opcode::Case ||
                  insts[i].opcode == dxbc::Opcode::Default) &&
                 !sws.empty()) {
        switchTargets[sws.back()].push_back(i);
      } else if (insts[i].opcode == dxbc::Opcode::EndSwitch && !sws.empty()) {
        sws.pop_back();
      }
    }
  }

  for (uint32_t b = 0; b < blocks.size(); ++b) {
    const uint32_t last = blocks[b].end - 1;
    const auto op = insts[last].opcode;
    const bool hasNext = (b + 1 < blocks.size());

    if (op == dxbc::Opcode::If) {
      if (hasNext) addEdge(b, b + 1);
      if (matchElse[last] < n) {
        addEdge(b, instToBlock[matchElse[last]]);
      } else if (matchEnd[last] < n) {
        addEdge(b, instToBlock[matchEnd[last]]);
      }
      ctrl.push_back({op, last, matchEnd[last]});
    } else if (op == dxbc::Opcode::Else) {
      // Fallthrough from then-branch ends at else -> jump to endif.
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::If &&
          ctrl.back().end < n) {
        addEdge(b, instToBlock[ctrl.back().end]);
      }
      // Wait: the block AFTER else is entered from `If`, NOT from then-branch!
      // Because `Else` is its own 1-inst leader, remove edge from `If` to `Else`?
      // Actually `If` points to `Else` block which falls through to `b+1` — so
      // add edge to b+1 too would mix then-branch defs into else-branch!
      // Fix: clear predecessors of `b+1`? No, instead handle `Else` as target:
      // Let's do that cleanly right below by not falling through into `Else`.
    } else if (op == dxbc::Opcode::Loop) {
      if (hasNext) addEdge(b, b + 1);
      ctrl.push_back({op, last, matchEnd[last]});
    } else if (op == dxbc::Opcode::Switch) {
      auto it = switchTargets.find(last);
      if (it != switchTargets.end()) {
        for (uint32_t t : it->second) addEdge(b, instToBlock[t]);
      }
      if (matchEnd[last] < n) addEdge(b, instToBlock[matchEnd[last]]);
      ctrl.push_back({op, last, matchEnd[last]});
    } else if (op == dxbc::Opcode::EndLoop) {
      if (matchStart[last] < n) addEdge(b, instToBlock[matchStart[last]]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::Loop) ctrl.pop_back();
    } else if (op == dxbc::Opcode::EndIf) {
      if (hasNext) addEdge(b, b + 1);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::If) ctrl.pop_back();
    } else if (op == dxbc::Opcode::EndSwitch) {
      if (hasNext) addEdge(b, b + 1);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::Switch) {
        ctrl.pop_back();
      }
    } else if (op == dxbc::Opcode::Break || op == dxbc::Opcode::BreakC) {
      for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
        if (it->op == dxbc::Opcode::Loop || it->op == dxbc::Opcode::Switch) {
          if (it->end + 1 < n) {
            addEdge(b, instToBlock[it->end + 1]);
          } else if (it->end < n) {
            addEdge(b, instToBlock[it->end]);
          }
          break;
        }
      }
      if (op == dxbc::Opcode::BreakC && hasNext) addEdge(b, b + 1);
    } else if (op == dxbc::Opcode::Continue || op == dxbc::Opcode::ContinueC) {
      for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
        if (it->op == dxbc::Opcode::Loop) {
          addEdge(b, instToBlock[it->start]);
          break;
        }
      }
      if (op == dxbc::Opcode::ContinueC && hasNext) addEdge(b, b + 1);
    } else if (op == dxbc::Opcode::Ret) {
      // Terminates path
    } else if (op == dxbc::Opcode::RetC) {
      if (hasNext) addEdge(b, b + 1);
    } else {
      if (hasNext) {
        // Don't fall through from end of then-branch directly into else-body
        if (insts[blocks[b + 1].start].opcode == dxbc::Opcode::Else) {
          for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
            if (it->op == dxbc::Opcode::If) {
              if (it->end < n) addEdge(b, instToBlock[it->end]);
              break;
            }
          }
        } else {
          addEdge(b, b + 1);
        }
      }
    }
  }

  // Re-wire Else blocks cleanly: Else itself leads directly to b+1 (the else body).
  for (uint32_t b = 0; b < blocks.size(); ++b) {
    const uint32_t last = blocks[b].end - 1;
    if (insts[last].opcode == dxbc::Opcode::Else && b + 1 < blocks.size()) {
      // Replace any wrong edge to EndIf with edge to b+1 (start of else body).
      for (uint32_t s : blocks[b].succ) {
        auto& p = blocks[s].pred;
        p.erase(std::remove(p.begin(), p.end(), b), p.end());
      }
      blocks[b].succ.clear();
      addEdge(b, b + 1);
    }
  }

  return blocks;
}

ValueType ExpectedInputOrOutputType(const dxbc::Operand& op,
                                    const ShaderLayout& layout,
                                    const SignatureLayout& sigs) {
  switch (op.type) {
    case dxbc::OperandType::Input: {
      const uint8_t lane =
          op.numComponents == 1 ? 0 : (op.selMode == dxbc::OperandSelectionMode::Select1
                                           ? op.swizzle[0]
                                           : op.SourceLane(0));
      if (const auto* f = sigs.FindInput(op.Reg(), lane)) return f->type;
      return ValueType::Float32;
    }
    case dxbc::OperandType::Output: {
      const uint8_t lane =
          op.numComponents == 1 ? 0 : (op.selMode == dxbc::OperandSelectionMode::Mask
                                           ? (op.writeMask & 1 ? 0 : op.writeMask & 2 ? 1 : op.writeMask & 4 ? 2 : 3)
                                           : op.SourceLane(0));
      if (const auto* f = sigs.FindOutput(op.Reg(), lane)) return f->type;
      return ValueType::Float32;
    }
    case dxbc::OperandType::InputThreadId:
    case dxbc::OperandType::InputThreadGroupId:
    case dxbc::OperandType::InputThreadIdInGroup:
    case dxbc::OperandType::InputThreadIdInGroupFlattened:
    case dxbc::OperandType::InputCoverageMask:
    case dxbc::OperandType::InputPrimitiveId:
    case dxbc::OperandType::InputGsInstanceId:
    case dxbc::OperandType::OutputControlPointId:
    case dxbc::OperandType::InputForkInstanceId:
    case dxbc::OperandType::InputJoinInstanceId:
    case dxbc::OperandType::InnerCoverage:
    case dxbc::OperandType::ThisPointer:
    case dxbc::OperandType::OutputCoverageMask:
    case dxbc::OperandType::OutputStencilRef:
      return ValueType::Uint32;
    case dxbc::OperandType::IndexableTemp:
      if (const auto* x = layout.FindIndexableTemp(op.Reg())) {
        return x->storageType;
      }
      return ValueType::Float32;
    case dxbc::OperandType::ImmediateConstantBuffer:
      return layout.icbStorageType;
    case dxbc::OperandType::OutputDepth:
    case dxbc::OperandType::OutputDepthGreaterEqual:
    case dxbc::OperandType::OutputDepthLessEqual:
      return ValueType::Float32;
    default:
      return ValueType::Unknown;
  }
}

bool InstructionReadsFrom(const dxbc::Instruction& inst, uint32_t reg,
                          uint8_t lane) {
  const uint32_t numDst = NumDestOperands(inst);
  for (uint32_t i = numDst; i < inst.numOperands; ++i) {
    const auto& op = inst.operands[i];
    if (op.type != dxbc::OperandType::Temp || op.Reg() != reg) continue;
    if (op.numComponents == 1 && lane == 0) return true;
    if (op.selMode == dxbc::OperandSelectionMode::Select1 &&
        op.swizzle[0] == lane) {
      return true;
    }
    for (int c = 0; c < 4; ++c) {
      if (op.SourceLane(static_cast<uint8_t>(c)) == lane) return true;
    }
  }
  return false;
}

bool InstructionWritesTo(const dxbc::Instruction& inst, uint32_t reg,
                         uint8_t lane) {
  const uint32_t numDst = NumDestOperands(inst);
  for (uint32_t d = 0; d < numDst; ++d) {
    const auto& op = inst.operands[d];
    if (op.type == dxbc::OperandType::Temp && op.Reg() == reg) {
      if ((MaskForOperandWrite(op) & (1u << lane)) != 0) return true;
    }
  }
  return false;
}

PhaseTypeInfo AnalyzePhase(const dxbc::DecodedShader& shader,
                           const dxbc::Phase& phase,
                           const ShaderLayout& layout,
                           const SignatureLayout& sigs,
                           uint32_t maxTemps) {
  PhaseTypeInfo info;
  const uint32_t tempCount = std::max(phase.tempCount, maxTemps);
  info.tempBankUsed.assign(tempCount, 0);
  info.tempBankPrecise.assign(tempCount, 0);
  info.fusedDefSkip.assign(phase.insts.size(), false);

  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  if (n == 0 || tempCount == 0) return info;

  for (const auto& decl : phase.decls) {
    if (decl.opcode == dxbc::Opcode::DclInterface ||
        decl.opcode == dxbc::Opcode::DclFunctionBody) {
      info.hasSubroutines = true;
      break;
    }
  }
  if (!info.hasSubroutines) {
    for (const auto& inst : phase.insts) {
      if (inst.opcode == dxbc::Opcode::Label ||
          inst.opcode == dxbc::Opcode::InterfaceCall) {
        info.hasSubroutines = true;
        break;
      }
    }
  }

  const uint32_t numLanes = tempCount * 4u;

  struct DefRec {
    uint32_t instIdx = 0;
    uint32_t dstSlot = 0;
    uint32_t reg = 0;
    uint8_t lane = 0;
    uint8_t flags = 0;
    bool hasRawBits = false;
    bool isPrecise = false;
    bool isCmp = false;
    uint32_t useCount = 0;
  };

  struct UseRec {
    uint32_t instIdx = 0;
    uint32_t opIdx = 0;
    uint32_t reg = 0;
    uint8_t lane = 0;
    uint8_t flags = 0;
    bool wantsRawBits = false;
    bool boolOnlyUse = false;
    bool isRelIndex = false;
    uint32_t relDim = 0;
    std::vector<uint32_t> reachingDefs;
  };

  std::vector<DefRec> defs;
  defs.reserve(n * 2);
  std::vector<std::vector<uint32_t>> laneDefs(numLanes);
  std::unordered_map<uint64_t, uint32_t> defKeyToId;

  // Step 1: Collect all temp defs.
  for (uint32_t i = 0; i < n; ++i) {
    const auto& inst = phase.insts[i];
    const uint32_t numDst = NumDestOperands(inst);
    const auto hints = ClassifyOpcode(inst.opcode);
    for (uint32_t d = 0; d < numDst; ++d) {
      const auto& dst = inst.operands[d];
      const uint8_t mask = MaskForOperandWrite(dst);
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        DefRec dr;
        dr.instIdx = i;
        dr.dstSlot = d;
        dr.reg = dst.Reg();
        dr.lane = c;
        dr.flags = hints.defFlags;
        if (d == 0 && dst.minPrecision != dxbc::MinPrecision::Default) {
          dr.flags = MinPrecToFlag(dst.minPrecision);
        }
        dr.isPrecise = (inst.preciseMask & (1u << c)) != 0;
        dr.isCmp = hints.isCmp;

        // Tiled status feedback opcodes: dst1 is ALWAYS Uint32 status!
        if (d == 1 && IsTiledStatusOpcode(inst.opcode)) {
          dr.flags = kU;
          dr.hasRawBits = true;
          dr.isCmp = false;
        } else if (inst.opcode == dxbc::Opcode::Mov && inst.numOperands >= 2) {
          const auto& src = inst.operands[1];
          if (src.type == dxbc::OperandType::Immediate32) {
            const uint32_t bits = src.imm32[src.SourceLane(c)];
            if (IsSubnormalOrRawIntBits(bits)) {
              dr.flags |= kU;
              dr.hasRawBits = true;
            } else {
              dr.flags |= kF;
            }
          } else {
            const auto st = ExpectedInputOrOutputType(src, layout, sigs);
            if (st == ValueType::Uint32 || st == ValueType::Min16Uint) {
              dr.flags |= kU;
              dr.hasRawBits = true;
            } else if (st == ValueType::Sint32 || st == ValueType::Min16Int) {
              dr.flags |= kS;
              dr.hasRawBits = true;
            } else if (st == ValueType::Float32 || st == ValueType::Min16Float) {
              dr.flags |= kF;
            }
          }
        } else if (inst.opcode == dxbc::Opcode::MovC && inst.numOperands >= 4) {
          for (uint32_t si = 2; si <= 3; ++si) {
            const auto& src = inst.operands[si];
            if (src.type == dxbc::OperandType::Immediate32) {
              const uint32_t bits = src.imm32[src.SourceLane(c)];
              if (IsSubnormalOrRawIntBits(bits)) {
                dr.flags |= kU;
                dr.hasRawBits = true;
              } else {
                dr.flags |= kF;
              }
            }
          }
        } else if (inst.opcode == dxbc::Opcode::ResInfo) {
          if (inst.resInfoReturn == dxbc::ResInfoReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::SampleInfo) {
          if ((inst.rawToken & 0x800u) != 0) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::Ld ||
                   inst.opcode == dxbc::Opcode::LdMs ||
                   inst.opcode == dxbc::Opcode::LdS ||
                   inst.opcode == dxbc::Opcode::LdMsS) {
          dxbc::ReturnType rt = dxbc::ReturnType::Float;
          for (uint32_t oi = 1; oi < inst.numOperands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::Resource) {
              if (const auto* srv = layout.FindSrv(inst.operands[oi].Reg())) {
                rt = srv->returnType;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else if (rt == dxbc::ReturnType::Sint) {
            dr.flags = kS;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::LdUavTyped ||
                   inst.opcode == dxbc::Opcode::LdUavTypedS) {
          dxbc::ReturnType rt = dxbc::ReturnType::Float;
          for (uint32_t oi = 1; oi < inst.numOperands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::UnorderedAccessView) {
              if (const auto* uav = layout.FindUav(inst.operands[oi].Reg())) {
                rt = uav->returnType;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else if (rt == dxbc::ReturnType::Sint) {
            dr.flags = kS;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::LdStructured ||
                   inst.opcode == dxbc::Opcode::LdStructuredS) {
          // Check reflected or stripped structured buffer element type
          bool isIntElem = true;
          if (inst.numOperands >= 4 &&
              inst.operands[3].type == dxbc::OperandType::Resource) {
            if (const auto* srv = layout.FindSrv(inst.operands[3].Reg())) {
              if (srv->rdefStruct && !srv->rdefStruct->vars.empty()) {
                CBufferMemberRef ref;
                const uint32_t off = inst.operands[2].type == dxbc::OperandType::Immediate32
                                         ? inst.operands[2].imm32[0] + c * 4u
                                         : 0u;
                if (ResolveCBufferMemberAtByteOffset(*srv->rdefStruct, off, ref)) {
                  isIntElem = (ref.baseType == ValueType::Uint32 ||
                               ref.baseType == ValueType::Sint32);
                }
              }
            }
          }
          dr.flags = isIntElem ? kU : kF;
          dr.hasRawBits = isIntElem;
        } else if (inst.opcode == dxbc::Opcode::LdRaw ||
                   inst.opcode == dxbc::Opcode::LdRawS ||
                   inst.opcode == dxbc::Opcode::F32toF16) {
          dr.hasRawBits = true;
        } else if (inst.opcode == dxbc::Opcode::DAdd ||
                   inst.opcode == dxbc::Opcode::DMul ||
                   inst.opcode == dxbc::Opcode::DMin ||
                   inst.opcode == dxbc::Opcode::DMax ||
                   inst.opcode == dxbc::Opcode::DDiv ||
                   inst.opcode == dxbc::Opcode::DRcp ||
                   inst.opcode == dxbc::Opcode::DFma ||
                   inst.opcode == dxbc::Opcode::DMov ||
                   inst.opcode == dxbc::Opcode::DMovC ||
                   inst.opcode == dxbc::Opcode::FtoD ||
                   inst.opcode == dxbc::Opcode::ItoD ||
                   inst.opcode == dxbc::Opcode::UtoD) {
          dr.hasRawBits = true;
        } else if (hints.defFlags == kU || hints.defFlags == kS) {
          dr.hasRawBits = true;
        }

        const uint32_t id = static_cast<uint32_t>(defs.size());
        defs.push_back(dr);
        if (dr.reg * 4u + dr.lane < numLanes) {
          laneDefs[dr.reg * 4u + dr.lane].push_back(id);
        }
        defKeyToId[DefKey(i, d, c)] = id;
      }
    }
  }

  // Step 2: Build CFG & compute reaching definitions per lane (lightweight dataflow).
  const auto blocks = BuildCfg(phase.insts);
  const uint32_t numBlocks = static_cast<uint32_t>(blocks.size());

  // Gen/Kill per block: killMask[b][lane] = true if block b defines lane;
  // genDef[b][lane] = last def id in block b for lane (or UINT32_MAX).
  std::vector<std::unordered_map<uint32_t, uint32_t>> blockGen(numBlocks);
  for (uint32_t b = 0; b < numBlocks; ++b) {
    for (uint32_t i = blocks[b].start; i < blocks[b].end; ++i) {
      const auto& inst = phase.insts[i];
      const uint32_t numDst = NumDestOperands(inst);
      for (uint32_t d = 0; d < numDst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const auto it = defKeyToId.find(DefKey(i, d, c));
          if (it != defKeyToId.end()) {
            blockGen[b][dst.Reg() * 4u + c] = it->second;
          }
        }
      }
    }
  }

  // Run per-lane sparse reaching definitions ONLY on lanes that have >= 1 def.
  // For each block b and lane L, inSets[L][b] holds sorted def IDs reaching entry of b.
  std::vector<std::vector<std::vector<uint32_t>>> inSets(numLanes);
  std::vector<std::vector<std::vector<uint32_t>>> outSets(numLanes);
  for (uint32_t l = 0; l < numLanes; ++l) {
    if (laneDefs[l].empty()) continue;
    if (laneDefs[l].size() == 1) continue;  // single def — trivial!
    inSets[l].resize(numBlocks);
    outSets[l].resize(numBlocks);
    bool changed = true;
    int iter = 0;
    while (changed && iter < 32) {
      changed = false;
      ++iter;
      for (uint32_t b = 0; b < numBlocks; ++b) {
        std::vector<uint32_t> newIn;
        for (uint32_t p : blocks[b].pred) {
          for (uint32_t did : outSets[l][p]) {
            if (std::find(newIn.begin(), newIn.end(), did) == newIn.end()) {
              newIn.push_back(did);
            }
          }
        }
        std::sort(newIn.begin(), newIn.end());
        if (newIn != inSets[l][b]) {
          inSets[l][b] = newIn;
          changed = true;
        }
        auto genIt = blockGen[b].find(l);
        std::vector<uint32_t> newOut;
        if (genIt != blockGen[b].end()) {
          newOut.push_back(genIt->second);
        } else {
          newOut = inSets[l][b];
        }
        if (newOut != outSets[l][b]) {
          outSets[l][b] = std::move(newOut);
          changed = true;
        }
      }
    }
  }

  // Step 3: Collect all temp uses and record their reaching defs.
  std::vector<UseRec> uses;
  uses.reserve(n * 3);
  for (uint32_t b = 0; b < numBlocks; ++b) {
    std::unordered_map<uint32_t, uint32_t> curDef;
    for (uint32_t i = blocks[b].start; i < blocks[b].end; ++i) {
      const auto& inst = phase.insts[i];
      const uint32_t numDst = NumDestOperands(inst);
      const uint8_t dstMask = [&]() -> uint8_t {
        if (numDst == 0) return 0xFu;
        uint8_t m = MaskForOperandWrite(inst.operands[0]);
        if (numDst > 1) m |= MaskForOperandWrite(inst.operands[1]);
        return m;
      }();
      const auto hints = ClassifyOpcode(inst.opcode);
      const bool scalarOp =
          hints.isBoolCondOp || inst.opcode == dxbc::Opcode::Switch;

      // Record uses (sources, plus relative index operands in dst/src!)
      auto recordTempUse = [&](uint32_t opIdx, const dxbc::Operand& op,
                               uint8_t readMask, uint8_t useFlags,
                               bool boolOnly, bool rawBits,
                               bool isRel = false, uint32_t relDim = 0) {
        if (op.type != dxbc::OperandType::Temp) return;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((readMask & (1u << c)) == 0) continue;
          const uint32_t l = op.Reg() * 4u + c;
          if (l >= numLanes) continue;
          UseRec ur;
          ur.instIdx = i;
          ur.opIdx = opIdx;
          ur.reg = op.Reg();
          ur.lane = c;
          ur.flags = useFlags;
          ur.boolOnlyUse = boolOnly;
          ur.wantsRawBits = rawBits;
          ur.isRelIndex = isRel;
          ur.relDim = relDim;
          auto curIt = curDef.find(l);
          if (curIt != curDef.end()) {
            ur.reachingDefs.push_back(curIt->second);
          } else if (laneDefs[l].size() == 1 ||
                     (info.hasSubroutines && !laneDefs[l].empty())) {
            ur.reachingDefs.push_back(laneDefs[l][0]);
          } else if (!inSets[l].empty()) {
            ur.reachingDefs = inSets[l][b];
          }
          for (uint32_t did : ur.reachingDefs) {
            defs[did].useCount++;
          }
          uses.push_back(std::move(ur));
        }
      };

      const bool isMultiLaneOp = [&]() {
        using Op = dxbc::Opcode;
        switch (inst.opcode) {
          case Op::Dp2: case Op::Dp3: case Op::Dp4: case Op::Msad:
          case Op::Sample: case Op::SampleB: case Op::SampleC: case Op::SampleCLz:
          case Op::SampleD: case Op::SampleL: case Op::SampleLS: case Op::SampleCLzS:
          case Op::SampleClS: case Op::SampleBClS: case Op::SampleDClS: case Op::SampleCClS:
          case Op::Gather4: case Op::Gather4C: case Op::Gather4Po: case Op::Gather4PoC:
          case Op::Gather4S: case Op::Gather4CS: case Op::Gather4PoS: case Op::Gather4PoCS:
          case Op::Ld: case Op::LdMs: case Op::LdS: case Op::LdMsS:
          case Op::LdUavTyped: case Op::LdUavTypedS:
          case Op::LdRaw: case Op::LdRawS: case Op::LdStructured: case Op::LdStructuredS:
          case Op::StoreRaw: case Op::StoreStructured: case Op::StoreUavTyped:
          case Op::AtomicAnd: case Op::AtomicOr: case Op::AtomicXor:
          case Op::AtomicCmpStore: case Op::AtomicIAdd: case Op::AtomicIMax:
          case Op::AtomicIMin: case Op::AtomicUMax: case Op::AtomicUMin:
          case Op::ImmAtomicAlloc: case Op::ImmAtomicConsume:
          case Op::ImmAtomicIAdd: case Op::ImmAtomicAnd: case Op::ImmAtomicOr:
          case Op::ImmAtomicXor: case Op::ImmAtomicExch: case Op::ImmAtomicCmpExch:
          case Op::ImmAtomicIMax: case Op::ImmAtomicIMin:
          case Op::ImmAtomicUMax: case Op::ImmAtomicUMin:
          case Op::ResInfo: case Op::BufInfo: case Op::Lod:
          case Op::SamplePos: case Op::SampleInfo:
          case Op::EvalCentroid: case Op::EvalSampleIndex: case Op::EvalSnapped:
          case Op::DtoF: case Op::DMov:
          case Op::DAdd: case Op::DMul: case Op::DMin: case Op::DMax:
          case Op::DDiv: case Op::DRcp: case Op::DFma:
          case Op::DEq: case Op::DGe: case Op::DLt: case Op::DNe:
          case Op::DMovC: case Op::DtoI: case Op::DtoU:
          case Op::FtoD: case Op::ItoD: case Op::UtoD:
            return true;
          default:
            return false;
        }
      }();

      for (uint32_t opIdx = numDst; opIdx < inst.numOperands; ++opIdx) {
        const auto& src = inst.operands[opIdx];
        uint8_t readMask = ReadLaneMaskForOperand(
            src, isMultiLaneOp ? 0xFu : (dstMask == 0 ? 0xFu : dstMask),
            scalarOp || (hints.isMovC && opIdx == 1 && dstMask != 0xFu &&
                         src.selMode == dxbc::OperandSelectionMode::Select1));
        if (inst.opcode == dxbc::Opcode::StoreRaw ||
            inst.opcode == dxbc::Opcode::StoreStructured ||
            inst.opcode == dxbc::Opcode::StoreUavTyped) {
          readMask = ReadLaneMaskForOperand(src, 0xFu, false);
        }
        uint8_t uFlags = hints.useFlags;
        bool boolOnly = hints.isBoolCondOp;
        bool rawBits = (hints.useFlags == kU || hints.useFlags == kS);

        if (hints.isMovC && opIdx == 1) {
          uFlags = kB;
          boolOnly = true;
          rawBits = false;
        } else if (inst.opcode == dxbc::Opcode::Mov && numDst > 0) {
          const auto dt = ExpectedInputOrOutputType(inst.operands[0], layout, sigs);
          if (dt == ValueType::Uint32 || dt == ValueType::Min16Uint) {
            uFlags = kU;
            rawBits = true;
          } else if (dt == ValueType::Sint32 || dt == ValueType::Min16Int) {
            uFlags = kS;
            rawBits = true;
          } else if (dt == ValueType::Float32 || dt == ValueType::Min16Float) {
            uFlags = kF;
          }
        }
        if (src.minPrecision != dxbc::MinPrecision::Default) {
          uFlags = MinPrecToFlag(src.minPrecision);
          rawBits = false;
        }
        if (inst.opcode == dxbc::Opcode::StoreRaw ||
            inst.opcode == dxbc::Opcode::StoreStructured) {
          uFlags = kU;
          rawBits = true;
        }
        if (inst.opcode == dxbc::Opcode::Switch) {
          uFlags = kU;
          rawBits = true;
        }
        recordTempUse(opIdx, src, readMask, uFlags, boolOnly, rawBits);

        // Also record relative index operands inside cb/x/t/u/s as Uint32 reads.
        for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
          const int32_t ridx = src.indices[d].relOperandIdx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
            const auto& relOp = shader.relativeOperands[ridx];
            if (relOp.type == dxbc::OperandType::Temp) {
              const uint8_t rm = ReadLaneMaskForOperand(relOp, 1u, true);
              recordTempUse(opIdx, relOp, rm, kU, false, true, true, d);
            }
          }
        }
      }
      // Also record relative index operands on destination operands!
      for (uint32_t di = 0; di < numDst; ++di) {
        const auto& dst = inst.operands[di];
        for (uint32_t d = 0; d < dst.indexDims && d < 3; ++d) {
          const int32_t ridx = dst.indices[d].relOperandIdx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
            const auto& relOp = shader.relativeOperands[ridx];
            if (relOp.type == dxbc::OperandType::Temp) {
              const uint8_t rm = ReadLaneMaskForOperand(relOp, 1u, true);
              recordTempUse(di, relOp, rm, kU, false, true, true, d);
            }
          }
        }
      }

      // Advance curDef with defs of this instruction.
      for (uint32_t d = 0; d < numDst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const auto it = defKeyToId.find(DefKey(i, d, c));
          if (it != defKeyToId.end()) {
            curDef[dst.Reg() * 4u + c] = it->second;
          }
        }
      }
    }
  }

  // Step 4: Union reaching defs per use into live-range Webs!
  UnionFind uf(defs.size());
  if (info.hasSubroutines) {
    // Subroutines share global registers across calls: unify all defs per (reg, lane).
    for (uint32_t l = 0; l < numLanes; ++l) {
      for (size_t k = 1; k < laneDefs[l].size(); ++k) {
        uf.Union(laneDefs[l][0], laneDefs[l][k]);
      }
    }
  } else {
    for (const auto& u : uses) {
      for (size_t k = 1; k < u.reachingDefs.size(); ++k) {
        uf.Union(u.reachingDefs[0], u.reachingDefs[k]);
      }
    }
  }

  // Aggregate flags per Web root.
  struct WebInfo {
    uint8_t defFlags = 0;
    uint8_t useFlags = 0;
    bool hasRawBits = false;
    bool anyNonBoolUse = false;
    bool allDefsCmp = true;
    bool hasAnyDef = false;
    bool hasAnyUse = false;
    bool isPrecise = false;
  };
  std::vector<WebInfo> webs(defs.size());
  for (uint32_t d = 0; d < defs.size(); ++d) {
    auto& w = webs[uf.Find(d)];
    w.hasAnyDef = true;
    w.defFlags |= defs[d].flags;
    w.hasRawBits |= defs[d].hasRawBits;
    w.isPrecise |= defs[d].isPrecise;
    if (!defs[d].isCmp) w.allDefsCmp = false;
  }
  for (const auto& u : uses) {
    if (u.reachingDefs.empty()) continue;
    auto& w = webs[uf.Find(u.reachingDefs[0])];
    w.hasAnyUse = true;
    w.useFlags |= u.flags;
    if (!u.boolOnlyUse) w.anyNonBoolUse = true;
    if (u.wantsRawBits) w.hasRawBits = true;
  }

  // Also propagate raw/integer carrier hints across mov/movc until fixed point
  // so `mov r0.x, vThreadID.x; mov r0.y, r0.x` keeps r0.y in Uint32!
  bool propChanged = true;
  int propIter = 0;
  while (propChanged && propIter < 16) {
    propChanged = false;
    ++propIter;
    for (const auto& u : uses) {
      if (u.reachingDefs.empty()) continue;
      const auto& inst = phase.insts[u.instIdx];
      const auto hints = ClassifyOpcode(inst.opcode);
      if (!hints.isCopy) continue;
      if (hints.isMovC && u.opIdx == 1) continue;
      const auto& srcW = webs[uf.Find(u.reachingDefs[0])];
      if (!srcW.hasRawBits && !(srcW.defFlags & (kU | kS))) continue;

      const uint32_t numDst = NumDestOperands(inst);
      for (uint32_t d = 0; d < numDst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const auto it = defKeyToId.find(DefKey(u.instIdx, d, c));
          if (it == defKeyToId.end()) continue;
          auto& dw = webs[uf.Find(it->second)];
          if (!dw.hasRawBits) {
            dw.hasRawBits = true;
            dw.defFlags |= (srcW.defFlags & (kU | kS)) ? (srcW.defFlags & (kU | kS)) : kU;
            propChanged = true;
          }
        }
      }
    }
  }

  // Assign final StorageBank per Web root.
  std::vector<StorageBank> webBank(defs.size(), StorageBank::Float32);
  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (uf.Find(d) != d) continue;
    const auto& w = webs[d];
    const uint8_t allFlags = w.defFlags | w.useFlags;

    if (w.allDefsCmp && w.hasAnyDef && w.hasAnyUse && !w.anyNonBoolUse &&
        !w.hasRawBits) {
      webBank[d] = StorageBank::Bool;
    } else if (w.allDefsCmp && w.hasAnyDef && w.anyNonBoolUse) {
      // Comparison result reused as integer/float bit mask -> Uint32
      webBank[d] = StorageBank::Uint32;
    } else if (!w.hasRawBits && w.defFlags == kMF &&
               (w.useFlags == 0 || w.useFlags == kMF)) {
      webBank[d] = StorageBank::Min16Float;
    } else if (!w.hasRawBits && w.defFlags == kMI &&
               (w.useFlags == 0 || w.useFlags == kMI)) {
      webBank[d] = StorageBank::Min16Int;
    } else if (!w.hasRawBits && w.defFlags == kMU &&
               (w.useFlags == 0 || w.useFlags == kMU)) {
      webBank[d] = StorageBank::Min16Uint;
    } else if (w.hasRawBits || (allFlags & kU) != 0) {
      // Purely signed int with no unsigned/float/raw-bit conflict -> Sint32
      if ((allFlags & kS) != 0 && (allFlags & kU) == 0 && (allFlags & kF) == 0 &&
          !w.hasAnyUse) {
        webBank[d] = StorageBank::Sint32;
      } else if ((w.defFlags & kS) != 0 && (w.defFlags & (kU | kF)) == 0 &&
                 (w.useFlags & (kU | kF)) == 0) {
        webBank[d] = StorageBank::Sint32;
      } else {
        webBank[d] = StorageBank::Uint32;
      }
    } else if ((allFlags & kS) != 0 && (allFlags & kF) == 0) {
      webBank[d] = StorageBank::Sint32;
    } else {
      webBank[d] = StorageBank::Float32;
    }
  }

  // Populate PhaseTypeInfo maps (defer tempBankUsed until after fusion).
  for (uint32_t d = 0; d < defs.size(); ++d) {
    const StorageBank bank = webBank[uf.Find(d)];
    info.defBank[DefKey(defs[d].instIdx, defs[d].dstSlot, defs[d].lane)] = bank;
    if (defs[d].reg < tempCount && defs[d].isPrecise) {
      info.tempBankPrecise[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    StorageBank bank = StorageBank::Float32;
    if (!u.reachingDefs.empty()) {
      bank = webBank[uf.Find(u.reachingDefs[0])];
    }
    if (u.isRelIndex) {
      info.relUseBank[RelUseKey(u.instIdx, u.opIdx, u.relDim, u.lane)] = bank;
    } else {
      info.useBank[UseKey(u.instIdx, u.opIdx, u.lane)] = bank;
    }
  }

  // Step 5: Detect single-use comparison fusion (within the same basic block,
  // with no intervening write to any source lane of the comparison).
  if (!info.hasSubroutines)
  for (uint32_t b = 0; b < numBlocks; ++b) {
    for (const auto& u : uses) {
      if (u.instIdx < blocks[b].start || u.instIdx >= blocks[b].end) continue;
      if (!u.boolOnlyUse || u.reachingDefs.size() != 1) continue;
      const uint32_t did = u.reachingDefs[0];
      const auto& dr = defs[did];
      if (!dr.isCmp || dr.useCount != 1 ||
          !IsComparisonOpcode(phase.insts[dr.instIdx].opcode)) continue;
      if (webBank[uf.Find(did)] != StorageBank::Bool) continue;
      if (dr.instIdx < blocks[b].start || dr.instIdx >= u.instIdx) continue;
      // Only fuse single-lane comparison defs so we don't drop other lanes.
      const auto& defInst = phase.insts[dr.instIdx];
      if (MaskForOperandWrite(defInst.operands[0]) != (1u << dr.lane)) continue;
      // Verify no instruction between defInst and useInst writes to any temp read by defInst.
      bool safe = true;
      for (uint32_t k = dr.instIdx + 1; k < u.instIdx && safe; ++k) {
        const auto& mid = phase.insts[k];
        if (mid.opcode == dxbc::Opcode::Discard) {
          safe = false;
          break;
        }
        const uint32_t midDst = NumDestOperands(mid);
        for (uint32_t md = 0; md < midDst; ++md) {
          const auto& dstOp = mid.operands[md];
          if (dstOp.type != dxbc::OperandType::Temp) continue;
          const uint8_t mMask = MaskForOperandWrite(dstOp);
          for (uint8_t mc = 0; mc < 4; ++mc) {
            if ((mMask & (1u << mc)) == 0) continue;
            if (InstructionReadsFrom(defInst, dstOp.Reg(), mc)) {
              safe = false;
              break;
            }
          }
        }
      }
      if (!safe) continue;
      // Also make sure the def's source operands are not themselves skipped fused defs.
      bool srcFused = false;
      for (uint32_t si = 1; si < defInst.numOperands && !srcFused; ++si) {
        if (defInst.operands[si].type == dxbc::OperandType::Temp) {
          for (uint32_t k = blocks[b].start; k < dr.instIdx; ++k) {
            if (!info.fusedDefSkip[k]) continue;
            const auto& prevDst = phase.insts[k].operands[0];
            if (prevDst.type == dxbc::OperandType::Temp) {
              const uint8_t pm = MaskForOperandWrite(prevDst);
              for (uint8_t pc = 0; pc < 4; ++pc) {
                if ((pm & (1u << pc)) != 0 &&
                    InstructionReadsFrom(defInst, prevDst.Reg(), pc)) {
                  srcFused = true;
                }
              }
            }
          }
        }
      }
      if (srcFused) continue;

      info.fusedDefSkip[dr.instIdx] = true;
      info.fusedUseToDef[UseKey(u.instIdx, u.opIdx, u.lane)] = dr.instIdx;
    }
  }

  // Mark declared temp banks strictly from non-fused defs and non-fused uses!
  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (info.fusedDefSkip[defs[d].instIdx]) continue;
    const StorageBank bank = webBank[uf.Find(d)];
    if (defs[d].reg < tempCount) {
      info.tempBankUsed[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    if (!u.isRelIndex && info.GetFusedDefInst(u.instIdx, u.opIdx, u.lane) >= 0) continue;
    StorageBank bank = StorageBank::Float32;
    if (!u.reachingDefs.empty()) bank = webBank[uf.Find(u.reachingDefs[0])];
    if (u.reg < tempCount) {
      info.tempBankUsed[u.reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }

  return info;
}

}  // namespace

bool IsSubnormalOrRawIntBits(uint32_t bits) {
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0 && mant != 0) return true;
  if (bits == 0xFFFFFFFFu) return true;
  if (exp == 0x7F800000u && mant != 0) return true;
  return false;
}

bool IsComparisonOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::Eq:
    case Op::Ne:
    case Op::Ge:
    case Op::Lt:
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
    case Op::UGe:
    case Op::ULt:
    case Op::CheckAccessFullyMapped:
      return true;
    default:
      return false;
  }
}

StorageBank PhaseTypeInfo::GetDefBank(uint32_t instIdx, uint32_t dstSlot,
                                      uint8_t lane) const {
  auto it = defBank.find(DefKey(instIdx, dstSlot, lane));
  return it != defBank.end() ? it->second : StorageBank::Float32;
}

StorageBank PhaseTypeInfo::GetUseBank(uint32_t instIdx, uint32_t opIdx,
                                      uint8_t lane) const {
  auto it = useBank.find(UseKey(instIdx, opIdx, lane));
  return it != useBank.end() ? it->second : StorageBank::Float32;
}

StorageBank PhaseTypeInfo::GetRelUseBank(uint32_t instIdx, uint32_t opIdx,
                                         uint32_t dim, uint8_t lane) const {
  auto it = relUseBank.find(RelUseKey(instIdx, opIdx, dim, lane));
  return it != relUseBank.end() ? it->second : StorageBank::Float32;
}

bool PhaseTypeInfo::IsDefSkipped(uint32_t instIdx) const {
  return instIdx < fusedDefSkip.size() && fusedDefSkip[instIdx];
}

int32_t PhaseTypeInfo::GetFusedDefInst(uint32_t instIdx, uint32_t opIdx,
                                       uint8_t lane) const {
  auto it = fusedUseToDef.find(UseKey(instIdx, opIdx, lane));
  return it != fusedUseToDef.end() ? static_cast<int32_t>(it->second) : -1;
}

bool PhaseTypeInfo::IsTempBankUsed(uint32_t reg, StorageBank bank) const {
  if (reg >= tempBankUsed.size()) return false;
  return (tempBankUsed[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

bool PhaseTypeInfo::IsTempBankPrecise(uint32_t reg, StorageBank bank) const {
  if (reg >= tempBankPrecise.size()) return false;
  return (tempBankPrecise[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs) {
  ShaderTypeAnalysis result;
  result.phases.reserve(shader.phases.size());
  for (const auto& phase : shader.phases) {
    result.phases.push_back(AnalyzePhase(shader, phase, layout, sigs, shader.tempCount));
  }
  return result;
}

}  // namespace dxbc2hlsl::analysis

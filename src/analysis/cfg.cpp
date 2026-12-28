// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/cfg.h"

#include <algorithm>
#include <unordered_map>

namespace dxbc2hlsl::analysis {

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

bool IsMultiLaneReadOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::Dp2:
    case Op::Dp3:
    case Op::Dp4:
    case Op::Msad:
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
    case Op::Ld:
    case Op::LdMs:
    case Op::LdS:
    case Op::LdMsS:
    case Op::LdUavTyped:
    case Op::LdUavTypedS:
    case Op::LdRaw:
    case Op::LdRawS:
    case Op::LdStructured:
    case Op::LdStructuredS:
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
    case Op::ResInfo:
    case Op::BufInfo:
    case Op::Lod:
    case Op::SamplePos:
    case Op::SampleInfo:
    case Op::EvalCentroid:
    case Op::EvalSampleIndex:
    case Op::EvalSnapped:
    case Op::DtoF:
    case Op::DMov:
    case Op::DAdd:
    case Op::DMul:
    case Op::DMin:
    case Op::DMax:
    case Op::DDiv:
    case Op::DRcp:
    case Op::DFma:
    case Op::DEq:
    case Op::DGe:
    case Op::DLt:
    case Op::DNe:
    case Op::DMovC:
    case Op::DtoI:
    case Op::DtoU:
    case Op::FtoD:
    case Op::ItoD:
    case Op::UtoD:
      return true;
    default:
      return false;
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

uint8_t ReadLaneMaskForOperand(const dxbc::Operand& op, uint8_t dst_mask,
                               bool scalar_op) {
  if (op.type != dxbc::OperandType::Temp) return 0;
  if (op.numComponents == 1) return 1;
  if (scalar_op || op.selMode == dxbc::OperandSelectionMode::Select1) {
    return static_cast<uint8_t>(1u << (op.swizzle[0] & 3u));
  }
  uint8_t mask = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dst_mask & (1u << c)) != 0) {
      mask |= static_cast<uint8_t>(1u << (op.SourceLane(c) & 3u));
    }
  }
  return mask;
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
      h.defFlags = (op == Op::Switch) ? 0 : kU;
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
    case Op::StoreStructured:
    case Op::ResInfo:
      h.useFlags = kU;
      break;
    default:
      break;
  }
  return h;
}

bool InstructionReadsFrom(const dxbc::Instruction& inst, uint32_t reg,
                          uint8_t lane) {
  const uint32_t num_dst = NumDestOperands(inst);
  for (uint32_t i = num_dst; i < inst.numOperands; ++i) {
    const auto& op = inst.operands[i];
    if (op.type != dxbc::OperandType::Temp || op.Reg() != reg) continue;
    if (op.numComponents == 1 && lane == 0) return true;
    if (op.selMode == dxbc::OperandSelectionMode::Select1 && op.swizzle[0] == lane) {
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
  const uint32_t num_dst = NumDestOperands(inst);
  for (uint32_t d = 0; d < num_dst; ++d) {
    const auto& op = inst.operands[d];
    if (op.type == dxbc::OperandType::Temp && op.Reg() == reg) {
      if ((MaskForOperandWrite(op) & (1u << lane)) != 0) return true;
    }
  }
  return false;
}

Cfg BuildCfg(const std::vector<dxbc::Instruction>& insts) {
  Cfg cfg;
  const uint32_t n = static_cast<uint32_t>(insts.size());
  if (n == 0) return cfg;

  std::vector<bool> is_leader(n, false);
  is_leader[0] = true;
  auto mark_leader = [&](uint32_t idx) {
    if (idx < n) is_leader[idx] = true;
  };
  for (uint32_t i = 0; i < n; ++i) {
    switch (insts[i].opcode) {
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
        mark_leader(i);
        mark_leader(i + 1);
        break;
      case dxbc::Opcode::Break:
      case dxbc::Opcode::BreakC:
      case dxbc::Opcode::Continue:
      case dxbc::Opcode::ContinueC:
      case dxbc::Opcode::Ret:
      case dxbc::Opcode::RetC:
        mark_leader(i + 1);
        break;
      default:
        break;
    }
  }

  cfg.instToBlock.assign(n, 0);
  auto& blocks = cfg.blocks;
  for (uint32_t i = 0; i < n; ++i) {
    if (is_leader[i]) {
      if (!blocks.empty()) blocks.back().end = i;
      blocks.push_back({i, n, {}, {}});
    }
    cfg.instToBlock[i] = static_cast<uint32_t>(blocks.size() - 1);
  }

  auto add_edge = [&](uint32_t from, uint32_t to) {
    if (from >= blocks.size() || to >= blocks.size()) return;
    auto& s = blocks[from].succ;
    if (std::find(s.begin(), s.end(), to) == s.end()) {
      s.push_back(to);
      blocks[to].pred.push_back(from);
    }
  };

  std::vector<uint32_t> match_else(n, n), match_end(n, n), match_start(n, n);
  std::vector<uint32_t> match_end_of_else(n, n);
  std::vector<uint32_t> stack;
  std::unordered_map<uint32_t, std::vector<uint32_t>> switch_targets;
  std::vector<uint32_t> sws;
  for (uint32_t i = 0; i < n; ++i) {
    switch (insts[i].opcode) {
      case dxbc::Opcode::If:
      case dxbc::Opcode::Loop:
        stack.push_back(i);
        break;
      case dxbc::Opcode::Else:
        if (!stack.empty()) match_else[stack.back()] = i;
        break;
      case dxbc::Opcode::EndIf:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          match_end[s] = i;
          match_start[i] = s;
          if (match_else[s] < n) {
            match_end_of_else[match_else[s]] = i;
          }
        }
        break;
      case dxbc::Opcode::EndLoop:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          match_end[s] = i;
          match_start[i] = s;
        }
        break;
      case dxbc::Opcode::Switch:
        stack.push_back(i);
        sws.push_back(i);
        switch_targets[i] = {};
        break;
      case dxbc::Opcode::Case:
      case dxbc::Opcode::Default:
        if (!sws.empty()) switch_targets[sws.back()].push_back(i);
        break;
      case dxbc::Opcode::EndSwitch:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          match_end[s] = i;
          match_start[i] = s;
        }
        if (!sws.empty()) sws.pop_back();
        break;
      default:
        break;
    }
  }

  auto resolve_non_else_target = [&](uint32_t inst_idx) -> uint32_t {
    while (inst_idx < n && insts[inst_idx].opcode == dxbc::Opcode::Else) {
      inst_idx = match_end_of_else[inst_idx];
    }
    return inst_idx;
  };

  struct CtrlFrame {
    dxbc::Opcode op;
    uint32_t start;
    uint32_t end;
  };
  std::vector<CtrlFrame> ctrl;

  for (uint32_t b = 0; b < blocks.size(); ++b) {
    const uint32_t last = blocks[b].end - 1;
    const auto op = insts[last].opcode;
    const bool has_next = (b + 1 < blocks.size());

    if (op == dxbc::Opcode::If) {
      const uint32_t true_target = resolve_non_else_target(blocks[b].end);
      if (true_target < n) add_edge(b, cfg.instToBlock[true_target]);
      if (match_else[last] < n) {
        add_edge(b, cfg.instToBlock[match_else[last]]);
      } else if (match_end[last] < n) {
        add_edge(b, cfg.instToBlock[match_end[last]]);
      }
      ctrl.push_back({op, last, match_end[last]});
    } else if (op == dxbc::Opcode::Else) {
      // Redirected cleanly below to b + 1 (else body).
    } else if (op == dxbc::Opcode::Loop) {
      if (has_next) add_edge(b, b + 1);
      ctrl.push_back({op, last, match_end[last]});
    } else if (op == dxbc::Opcode::Switch) {
      auto it = switch_targets.find(last);
      if (it != switch_targets.end()) {
        for (uint32_t t : it->second) add_edge(b, cfg.instToBlock[t]);
      }
      if (match_end[last] < n) add_edge(b, cfg.instToBlock[match_end[last]]);
      ctrl.push_back({op, last, match_end[last]});
    } else if (op == dxbc::Opcode::EndLoop) {
      if (match_start[last] < n) add_edge(b, cfg.instToBlock[match_start[last]]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::Loop) ctrl.pop_back();
    } else if (op == dxbc::Opcode::EndIf) {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.instToBlock[ft]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::If) ctrl.pop_back();
    } else if (op == dxbc::Opcode::EndSwitch) {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.instToBlock[ft]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::Switch) {
        ctrl.pop_back();
      }
    } else if (op == dxbc::Opcode::Break || op == dxbc::Opcode::BreakC) {
      for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
        if (it->op == dxbc::Opcode::Loop || it->op == dxbc::Opcode::Switch) {
          const uint32_t target = resolve_non_else_target(it->end + 1);
          if (target < n) add_edge(b, cfg.instToBlock[target]);
          break;
        }
      }
      if (op == dxbc::Opcode::BreakC) {
        const uint32_t ft = resolve_non_else_target(blocks[b].end);
        if (ft < n) add_edge(b, cfg.instToBlock[ft]);
      }
    } else if (op == dxbc::Opcode::Continue || op == dxbc::Opcode::ContinueC) {
      for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
        if (it->op == dxbc::Opcode::Loop) {
          add_edge(b, cfg.instToBlock[it->start]);
          break;
        }
      }
      if (op == dxbc::Opcode::ContinueC) {
        const uint32_t ft = resolve_non_else_target(blocks[b].end);
        if (ft < n) add_edge(b, cfg.instToBlock[ft]);
      }
    } else if (op == dxbc::Opcode::Ret) {
      // Terminates path
    } else if (op == dxbc::Opcode::RetC) {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.instToBlock[ft]);
    } else {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.instToBlock[ft]);
    }
  }

  for (uint32_t b = 0; b < blocks.size(); ++b) {
    const uint32_t last = blocks[b].end - 1;
    if (insts[last].opcode == dxbc::Opcode::Else && b + 1 < blocks.size()) {
      for (uint32_t s : blocks[b].succ) {
        auto& p = blocks[s].pred;
        p.erase(std::remove(p.begin(), p.end(), b), p.end());
      }
      blocks[b].succ.clear();
      add_edge(b, b + 1);
    }
  }

  return cfg;
}

}  // namespace dxbc2hlsl::analysis

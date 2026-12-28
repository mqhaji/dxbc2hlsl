// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/resources.h"
#include "analysis/types.h"

#include <algorithm>
#include <unordered_map>

namespace dxbc2hlsl::analysis {

namespace {

bool IsIntegerOpcodeUse(dxbc::Opcode op, uint32_t operand_idx) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::IAdd:
    case Op::IMad:
    case Op::IMax:
    case Op::IMin:
    case Op::IMul:
    case Op::INeg:
    case Op::IShl:
    case Op::IShr:
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
    case Op::ItoF:
    case Op::UAddC:
    case Op::USubB:
    case Op::UDiv:
    case Op::UMul:
    case Op::UMad:
    case Op::UMax:
    case Op::UMin:
    case Op::UShr:
    case Op::ULt:
    case Op::UGe:
    case Op::UtoF:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::CountBits:
    case Op::BfRev:
    case Op::FirstBitHi:
    case Op::FirstBitLo:
    case Op::FirstBitSHi:
    case Op::UBfe:
    case Op::IBfe:
    case Op::Bfi:
    case Op::Msad:
    case Op::F16toF32:
      return operand_idx >= 1;
    case Op::LdRaw:
    case Op::StoreRaw:
    case Op::LdStructured:
    case Op::StoreStructured:
    case Op::LdUavTyped:
    case Op::StoreUavTyped:
      return operand_idx >= 1;
    default:
      return false;
  }
}

bool IsIntegerOpcodeDef(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::IAdd:
    case Op::IMad:
    case Op::IMax:
    case Op::IMin:
    case Op::IMul:
    case Op::INeg:
    case Op::IShl:
    case Op::IShr:
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
    case Op::FtoI:
    case Op::FtoU:
    case Op::F32toF16:
    case Op::UAddC:
    case Op::USubB:
    case Op::UDiv:
    case Op::UMul:
    case Op::UMad:
    case Op::UMax:
    case Op::UMin:
    case Op::UShr:
    case Op::ULt:
    case Op::UGe:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::CountBits:
    case Op::BfRev:
    case Op::FirstBitHi:
    case Op::FirstBitLo:
    case Op::FirstBitSHi:
    case Op::UBfe:
    case Op::IBfe:
    case Op::Bfi:
    case Op::Msad:
    case Op::Eq:
    case Op::Ne:
    case Op::Ge:
    case Op::Lt:
    case Op::LdRaw:
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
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
    case Op::BufInfo:
    case Op::SampleInfo:
      return true;
    default:
      return false;
  }
}

bool IsAnyAtomicOpcode(dxbc::Opcode op, bool& is_imm, bool& is_signed_min_max,
                       bool& is_unsigned_min_max) {
  using Op = dxbc::Opcode;
  is_imm = false;
  is_signed_min_max = false;
  is_unsigned_min_max = false;
  switch (op) {
    case Op::AtomicIMin:
    case Op::AtomicIMax:
      is_signed_min_max = true;
      return true;
    case Op::AtomicUMin:
    case Op::AtomicUMax:
      is_unsigned_min_max = true;
      return true;
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
    case Op::AtomicIAdd:
    case Op::AtomicCmpStore:
      return true;
    case Op::ImmAtomicIMin:
    case Op::ImmAtomicIMax:
      is_imm = true;
      is_signed_min_max = true;
      return true;
    case Op::ImmAtomicUMin:
    case Op::ImmAtomicUMax:
      is_imm = true;
      is_unsigned_min_max = true;
      return true;
    case Op::ImmAtomicIAdd:
    case Op::ImmAtomicAnd:
    case Op::ImmAtomicOr:
    case Op::ImmAtomicXor:
    case Op::ImmAtomicExch:
    case Op::ImmAtomicCmpExch:
    case Op::ImmAtomicAlloc:
    case Op::ImmAtomicConsume:
      is_imm = true;
      return true;
    default:
      return false;
  }
}

}  // namespace

void AnalyzeIcbAndIndexableTemps(const dxbc::DecodedShader& shader,
                                 ShaderLayout& layout) {
  for (const auto& v : shader.icb) {
    for (uint32_t w : v) {
      if (IsSubnormalOrRawIntBits(w)) {
        layout.icbStorageType = ValueType::Uint32;
        break;
      }
    }
  }

  for (size_t p_idx = 0; p_idx < shader.phases.size(); ++p_idx) {
    const auto& phase = shader.phases[p_idx];
    for (const auto& inst : phase.insts) {
      for (uint32_t i = 0; i < inst.numOperands; ++i) {
        const auto& op = inst.operands[i];
        if (op.type == dxbc::OperandType::ImmediateConstantBuffer) {
          if (IsIntegerOpcodeUse(inst.opcode, i)) {
            layout.icbStorageType = ValueType::Uint32;
          }
        }
        if (op.type == dxbc::OperandType::IndexableTemp) {
          const uint32_t reg = op.Reg();
          for (auto& xt : layout.indexableTemps) {
            if (xt.reg != reg || xt.phaseIdx != p_idx) continue;
            if (i == 0 && IsIntegerOpcodeDef(inst.opcode)) {
              xt.storageType = ValueType::Uint32;
            } else if (i == 0 && inst.opcode == dxbc::Opcode::Mov && inst.numOperands >= 2) {
              const auto& src = inst.operands[1];
              if (src.type == dxbc::OperandType::Immediate32) {
                for (int c = 0; c < 4; ++c) {
                  if (IsSubnormalOrRawIntBits(src.imm32[c])) {
                    xt.storageType = ValueType::Uint32;
                  }
                }
              }
            } else if (IsIntegerOpcodeUse(inst.opcode, i)) {
              xt.storageType = ValueType::Uint32;
            }
          }
        }
      }
    }
  }
}

void MarkShadowSamplers(const dxbc::DecodedShader& shader,
                        ShaderLayout& layout) {
  for (const auto& phase : shader.phases) {
    for (const auto& inst : phase.insts) {
      if (inst.opcode == dxbc::Opcode::SampleC || inst.opcode == dxbc::Opcode::SampleCLz || inst.opcode == dxbc::Opcode::SampleCLzS || inst.opcode == dxbc::Opcode::SampleCClS || inst.opcode == dxbc::Opcode::Gather4C || inst.opcode == dxbc::Opcode::Gather4CS || inst.opcode == dxbc::Opcode::Gather4PoC || inst.opcode == dxbc::Opcode::Gather4PoCS) {
        for (uint32_t i = 0; i < inst.numOperands; ++i) {
          if (inst.operands[i].type == dxbc::OperandType::Resource) {
            const uint32_t rid = inst.operands[i].Reg();
            for (auto& srv : layout.srvs) {
              if (srv.rangeId == rid) srv.isShadow = true;
            }
          }
        }
      }
    }
  }
}

void AnalyzeUavAndTgsmAtomics(const dxbc::DecodedShader& shader,
                              ShaderLayout& layout) {
  for (auto& u : layout.uavs) {
    if (u.isStructured) {
      const uint32_t dwords = std::max(1u, (u.stride + 3u) / 4u);
      u.signedDwordSlots.assign(dwords, false);
    }
  }
  for (auto& g : layout.tgsm) {
    const uint32_t dwords = g.isStructured
                                ? std::max(1u, (g.stride + 3u) / 4u)
                                : std::max(1u, (g.stride * g.count + 3u) / 4u);
    g.signedDwordSlots.assign(dwords, false);
  }

  auto make_key = [](size_t p_idx, uint32_t i_idx, uint32_t op_idx, uint8_t lane) {
    return (static_cast<uint64_t>(p_idx) << 32) | (static_cast<uint64_t>(i_idx) << 8) | (static_cast<uint64_t>(op_idx & 0xFu) << 2) | static_cast<uint64_t>(lane & 3u);
  };

  for (size_t p_idx = 0; p_idx < shader.phases.size(); ++p_idx) {
    const auto& phase = shader.phases[p_idx];
    std::unordered_map<uint64_t, uint32_t> temp_const;

    auto resolve_const = [&](const dxbc::Operand& addr_op, uint8_t lane,
                             uint32_t& out_byte_off) -> bool {
      if (addr_op.type == dxbc::OperandType::Immediate32) {
        out_byte_off = addr_op.imm32[addr_op.SourceLane(lane)];
        return true;
      }
      if (addr_op.type == dxbc::OperandType::Temp) {
        const uint64_t tk =
            (static_cast<uint64_t>(addr_op.Reg()) << 2) | static_cast<uint64_t>(addr_op.SourceLane(lane) & 3u);
        const auto it = temp_const.find(tk);
        if (it != temp_const.end()) {
          out_byte_off = it->second;
          return true;
        }
      }
      return false;
    };

    for (uint32_t i_idx = 0; i_idx < phase.insts.size(); ++i_idx) {
      const auto& inst = phase.insts[i_idx];

      switch (inst.opcode) {
        case dxbc::Opcode::Else:
        case dxbc::Opcode::EndIf:
        case dxbc::Opcode::Loop:
        case dxbc::Opcode::EndLoop:
        case dxbc::Opcode::Switch:
        case dxbc::Opcode::Case:
        case dxbc::Opcode::Default:
        case dxbc::Opcode::EndSwitch:
        case dxbc::Opcode::Label:
          temp_const.clear();
          break;
        default:
          break;
      }

      bool is_imm = false, is_signed = false, is_unsigned = false;
      if (IsAnyAtomicOpcode(inst.opcode, is_imm, is_signed, is_unsigned)) {
        const uint32_t res_idx = is_imm ? 1u : 0u;
        if (res_idx < inst.numOperands) {
          const auto& target_op = inst.operands[res_idx];
          if (inst.opcode == dxbc::Opcode::ImmAtomicAlloc || inst.opcode == dxbc::Opcode::ImmAtomicConsume) {
            if (target_op.type == dxbc::OperandType::UnorderedAccessView) {
              for (auto& u : layout.uavs) {
                if (u.rangeId == target_op.Reg()) u.hasCounter = true;
              }
            }
          } else {
            const uint32_t addr_idx = res_idx + 1u;
            if (target_op.type == dxbc::OperandType::UnorderedAccessView) {
              for (auto& u : layout.uavs) {
                if (u.rangeId != target_op.Reg()) continue;
                if (!u.isRaw && !u.isStructured) u.isScalar = true;
                if (u.isStructured && addr_idx < inst.numOperands) {
                  uint32_t byte_off = 0;
                  if (resolve_const(inst.operands[addr_idx], 1, byte_off)) {
                    layout.constAddrOffsets[make_key(p_idx, i_idx, addr_idx, 1)] = byte_off;
                    if (is_signed) {
                      u.hasSignedAtomic = true;
                      const uint32_t slot = byte_off / 4u;
                      if (slot < u.signedDwordSlots.size()) {
                        u.signedDwordSlots[slot] = true;
                      }
                    }
                  } else if (is_signed) {
                    u.hasSignedAtomic = true;
                  }
                } else if (is_signed) {
                  u.hasSignedAtomic = true;
                }
              }
            } else if (target_op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
              for (auto& g : layout.tgsm) {
                if (g.reg != target_op.Reg()) continue;
                if (addr_idx < inst.numOperands) {
                  uint32_t byte_off = 0;
                  const uint8_t lane = g.isStructured ? 1 : 0;
                  if (resolve_const(inst.operands[addr_idx], lane, byte_off)) {
                    layout.constAddrOffsets[make_key(p_idx, i_idx, addr_idx, lane)] = byte_off;
                    if (is_signed) {
                      g.hasSignedAtomic = true;
                      const uint32_t slot = byte_off / 4u;
                      if (slot < g.signedDwordSlots.size()) {
                        g.signedDwordSlots[slot] = true;
                      }
                    }
                  } else if (is_signed) {
                    g.hasSignedAtomic = true;
                  }
                } else if (is_signed) {
                  g.hasSignedAtomic = true;
                }
                if (is_unsigned) g.hasUnsignedMinMax = true;
              }
            }
          }
        }
      }

      if (inst.numOperands > 0 && inst.operands[0].type == dxbc::OperandType::Temp) {
        const auto& dst = inst.operands[0];
        const uint8_t mask = dst.writeMask & 0xFu;
        if (inst.opcode == dxbc::Opcode::Mov && inst.numOperands >= 2 && inst.operands[1].type == dxbc::OperandType::Immediate32) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const uint64_t tk =
                (static_cast<uint64_t>(dst.Reg()) << 2) | c;
            temp_const[tk] = inst.operands[1].imm32[inst.operands[1].SourceLane(c)];
          }
        } else {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const uint64_t tk =
                (static_cast<uint64_t>(dst.Reg()) << 2) | c;
            temp_const.erase(tk);
          }
        }
      }
      if (inst.numOperands > 1 && inst.operands[1].type == dxbc::OperandType::Temp && (inst.opcode == dxbc::Opcode::SinCos || inst.opcode == dxbc::Opcode::UDiv || inst.opcode == dxbc::Opcode::UMul || inst.opcode == dxbc::Opcode::IMul || inst.opcode == dxbc::Opcode::UAddC || inst.opcode == dxbc::Opcode::USubB || inst.opcode == dxbc::Opcode::SwapC)) {
        const auto& dst = inst.operands[1];
        const uint8_t mask = dst.writeMask & 0xFu;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          temp_const.erase((static_cast<uint64_t>(dst.Reg()) << 2) | c);
        }
      }
    }
  }

  for (auto& g : layout.tgsm) {
    if (g.isStructured) {
      g.mode = g.hasSignedAtomic ? TgsmMode::StructTypedFields
                                 : TgsmMode::StructUintArray;
    } else if (g.hasSignedAtomic && g.hasUnsignedMinMax) {
      g.mode = TgsmMode::RawMixedStruct;
    } else if (g.hasSignedAtomic) {
      g.mode = TgsmMode::RawSintArray;
    } else {
      g.mode = TgsmMode::RawUintArray;
    }
  }

  for (auto& u : layout.uavs) {
    if (u.isStructured && u.hasSignedAtomic) {
      bool any_marked = false;
      for (bool b : u.signedDwordSlots) any_marked |= b;
      if (!any_marked && u.rdefStruct) {
        for (const auto& v : u.rdefStruct->vars) {
          if (v.type.varType == dxbc::ShaderVarType::Int) {
            const uint32_t slot = v.startOffset / 4u;
            if (slot < u.signedDwordSlots.size()) u.signedDwordSlots[slot] = true;
          }
        }
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis

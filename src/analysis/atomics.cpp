#include "analysis/resources.h"

#include <algorithm>
#include <unordered_map>

namespace dxbc2hlsl::analysis {

namespace {

bool IsSubnormalOrRawIntBits(uint32_t bits) {
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0 && mant != 0) return true;  // subnormal!
  if (bits == 0xFFFFFFFFu) return true;
  if (exp == 0x7F800000u && mant != 0) return true;  // NaN payload
  return false;
}

bool IsIntegerOpcodeUse(dxbc::Opcode op, uint32_t operandIdx) {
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
      return operandIdx >= 1;
    case Op::LdRaw:
    case Op::StoreRaw:
    case Op::LdStructured:
    case Op::StoreStructured:
    case Op::LdUavTyped:
    case Op::StoreUavTyped:
      return operandIdx >= 1;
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

bool IsAnyAtomicOpcode(dxbc::Opcode op, bool& isImm, bool& isSignedMinMax,
                       bool& isUnsignedMinMax) {
  using Op = dxbc::Opcode;
  isImm = false;
  isSignedMinMax = false;
  isUnsignedMinMax = false;
  switch (op) {
    case Op::AtomicIMin:
    case Op::AtomicIMax:
      isSignedMinMax = true;
      return true;
    case Op::AtomicUMin:
    case Op::AtomicUMax:
      isUnsignedMinMax = true;
      return true;
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
    case Op::AtomicIAdd:
    case Op::AtomicCmpStore:
      return true;
    case Op::ImmAtomicIMin:
    case Op::ImmAtomicIMax:
      isImm = true;
      isSignedMinMax = true;
      return true;
    case Op::ImmAtomicUMin:
    case Op::ImmAtomicUMax:
      isImm = true;
      isUnsignedMinMax = true;
      return true;
    case Op::ImmAtomicIAdd:
    case Op::ImmAtomicAnd:
    case Op::ImmAtomicOr:
    case Op::ImmAtomicXor:
    case Op::ImmAtomicExch:
    case Op::ImmAtomicCmpExch:
    case Op::ImmAtomicAlloc:
    case Op::ImmAtomicConsume:
      isImm = true;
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

  for (size_t pIdx = 0; pIdx < shader.phases.size(); ++pIdx) {
    const auto& phase = shader.phases[pIdx];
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
            if (xt.reg != reg || xt.phaseIdx != pIdx) continue;
            if (i == 0 && IsIntegerOpcodeDef(inst.opcode)) {
              xt.storageType = ValueType::Uint32;
            } else if (i == 0 && inst.opcode == dxbc::Opcode::Mov &&
                       inst.numOperands >= 2) {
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
      if (inst.opcode == dxbc::Opcode::SampleC ||
          inst.opcode == dxbc::Opcode::SampleCLz ||
          inst.opcode == dxbc::Opcode::SampleCLzS ||
          inst.opcode == dxbc::Opcode::SampleCClS ||
          inst.opcode == dxbc::Opcode::Gather4C ||
          inst.opcode == dxbc::Opcode::Gather4CS ||
          inst.opcode == dxbc::Opcode::Gather4PoC ||
          inst.opcode == dxbc::Opcode::Gather4PoCS) {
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

  auto makeKey = [](size_t pIdx, uint32_t iIdx, uint32_t opIdx, uint8_t lane) {
    return (static_cast<uint64_t>(pIdx) << 32) |
           (static_cast<uint64_t>(iIdx) << 8) |
           (static_cast<uint64_t>(opIdx & 0xFu) << 2) |
           static_cast<uint64_t>(lane & 3u);
  };

  for (size_t pIdx = 0; pIdx < shader.phases.size(); ++pIdx) {
    const auto& phase = shader.phases[pIdx];
    std::unordered_map<uint64_t, uint32_t> tempConst;

    auto resolveConst = [&](const dxbc::Operand& addrOp, uint8_t lane,
                            uint32_t& outByteOff) -> bool {
      if (addrOp.type == dxbc::OperandType::Immediate32) {
        outByteOff = addrOp.imm32[addrOp.SourceLane(lane)];
        return true;
      }
      if (addrOp.type == dxbc::OperandType::Temp) {
        const uint64_t tk =
            (static_cast<uint64_t>(addrOp.Reg()) << 2) |
            static_cast<uint64_t>(addrOp.SourceLane(lane) & 3u);
        const auto it = tempConst.find(tk);
        if (it != tempConst.end()) {
          outByteOff = it->second;
          return true;
        }
      }
      return false;
    };

    for (uint32_t iIdx = 0; iIdx < phase.insts.size(); ++iIdx) {
      const auto& inst = phase.insts[iIdx];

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
          tempConst.clear();
          break;
        default:
          break;
      }

      bool isImm = false, isSigned = false, isUnsigned = false;
      if (IsAnyAtomicOpcode(inst.opcode, isImm, isSigned, isUnsigned)) {
        const uint32_t resIdx = isImm ? 1u : 0u;
        if (resIdx < inst.numOperands) {
          const auto& targetOp = inst.operands[resIdx];
          if (inst.opcode == dxbc::Opcode::ImmAtomicAlloc ||
              inst.opcode == dxbc::Opcode::ImmAtomicConsume) {
            if (targetOp.type == dxbc::OperandType::UnorderedAccessView) {
              for (auto& u : layout.uavs) {
                if (u.rangeId == targetOp.Reg()) u.hasCounter = true;
              }
            }
          } else {
            const uint32_t addrIdx = resIdx + 1u;
            if (targetOp.type == dxbc::OperandType::UnorderedAccessView) {
              for (auto& u : layout.uavs) {
                if (u.rangeId != targetOp.Reg()) continue;
                if (!u.isRaw && !u.isStructured) u.isScalar = true;
                if (u.isStructured && addrIdx < inst.numOperands) {
                  uint32_t byteOff = 0;
                  if (resolveConst(inst.operands[addrIdx], 1, byteOff)) {
                    layout.constAddrOffsets[makeKey(pIdx, iIdx, addrIdx, 1)] = byteOff;
                    if (isSigned) {
                      u.hasSignedAtomic = true;
                      const uint32_t slot = byteOff / 4u;
                      if (slot < u.signedDwordSlots.size()) {
                        u.signedDwordSlots[slot] = true;
                      }
                    }
                  } else if (isSigned) {
                    u.hasSignedAtomic = true;
                  }
                } else if (isSigned) {
                  u.hasSignedAtomic = true;
                }
              }
            } else if (targetOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
              for (auto& g : layout.tgsm) {
                if (g.reg != targetOp.Reg()) continue;
                if (addrIdx < inst.numOperands) {
                  uint32_t byteOff = 0;
                  const uint8_t lane = g.isStructured ? 1 : 0;
                  if (resolveConst(inst.operands[addrIdx], lane, byteOff)) {
                    layout.constAddrOffsets[makeKey(pIdx, iIdx, addrIdx, lane)] = byteOff;
                    if (isSigned) {
                      g.hasSignedAtomic = true;
                      const uint32_t slot = byteOff / 4u;
                      if (slot < g.signedDwordSlots.size()) {
                        g.signedDwordSlots[slot] = true;
                      }
                    }
                  } else if (isSigned) {
                    g.hasSignedAtomic = true;
                  }
                } else if (isSigned) {
                  g.hasSignedAtomic = true;
                }
                if (isUnsigned) g.hasUnsignedMinMax = true;
              }
            }
          }
        }
      }

      if (inst.numOperands > 0 &&
          inst.operands[0].type == dxbc::OperandType::Temp) {
        const auto& dst = inst.operands[0];
        const uint8_t mask = dst.writeMask & 0xFu;
        if (inst.opcode == dxbc::Opcode::Mov && inst.numOperands >= 2 &&
            inst.operands[1].type == dxbc::OperandType::Immediate32) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const uint64_t tk =
                (static_cast<uint64_t>(dst.Reg()) << 2) | c;
            tempConst[tk] = inst.operands[1].imm32[inst.operands[1].SourceLane(c)];
          }
        } else {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const uint64_t tk =
                (static_cast<uint64_t>(dst.Reg()) << 2) | c;
            tempConst.erase(tk);
          }
        }
      }
      if (inst.numOperands > 1 &&
          inst.operands[1].type == dxbc::OperandType::Temp &&
          (inst.opcode == dxbc::Opcode::SinCos ||
           inst.opcode == dxbc::Opcode::UDiv ||
           inst.opcode == dxbc::Opcode::UMul ||
           inst.opcode == dxbc::Opcode::IMul ||
           inst.opcode == dxbc::Opcode::UAddC ||
           inst.opcode == dxbc::Opcode::USubB ||
           inst.opcode == dxbc::Opcode::SwapC)) {
        const auto& dst = inst.operands[1];
        const uint8_t mask = dst.writeMask & 0xFu;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          tempConst.erase((static_cast<uint64_t>(dst.Reg()) << 2) | c);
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
      bool anyMarked = false;
      for (bool b : u.signedDwordSlots) anyMarked |= b;
      if (!anyMarked && u.rdefStruct) {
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

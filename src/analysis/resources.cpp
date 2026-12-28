#include "analysis/resources.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace dxbc2hlsl::analysis {

namespace {

const dxbc::ReflectionResource* FindRdefResource(
    const dxbc::ReflectionInfo& rdef, bool isSm51, dxbc::ShaderInputType group,
    uint32_t rangeOrSlot, uint32_t space) {
  if (!rdef.valid) return nullptr;
  auto matchesGroup = [group](dxbc::ShaderInputType t) {
    switch (group) {
      case dxbc::ShaderInputType::CBuffer:
        return t == dxbc::ShaderInputType::CBuffer;
      case dxbc::ShaderInputType::Sampler:
        return t == dxbc::ShaderInputType::Sampler;
      case dxbc::ShaderInputType::Texture:
        return t == dxbc::ShaderInputType::TBuffer ||
               t == dxbc::ShaderInputType::Texture ||
               t == dxbc::ShaderInputType::Structured ||
               t == dxbc::ShaderInputType::ByteAddress;
      case dxbc::ShaderInputType::UavRWTyped:
        return t == dxbc::ShaderInputType::UavRWTyped ||
               t == dxbc::ShaderInputType::UavRWStructured ||
               t == dxbc::ShaderInputType::UavRWByteAddress ||
               t == dxbc::ShaderInputType::UavAppendStructured ||
               t == dxbc::ShaderInputType::UavConsumeStructured ||
               t == dxbc::ShaderInputType::UavRWStructuredWithCounter;
      default:
        return false;
    }
  };
  for (const auto& r : rdef.resources) {
    if (!matchesGroup(r.type)) continue;
    if (isSm51) {
      if (r.rangeId == rangeOrSlot) return &r;
    } else {
      if (r.bindPoint == rangeOrSlot && r.space == space) return &r;
    }
  }
  return nullptr;
}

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

void AnalyzeIcbAndIndexableTemps(const dxbc::DecodedShader& shader,
                                 ShaderLayout& layout) {
  // Default ICB to uint4 if any element looks like subnormal/raw bits.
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

void AnalyzeUavAndTgsmAtomics(const dxbc::DecodedShader& shader,
                              ShaderLayout& layout) {
  // Size per-dword slot vectors first.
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
    std::unordered_map<uint64_t, uint32_t> tempConst;  // (reg << 2 | lane) -> val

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

      // Clear constant tracking across control-flow merge boundaries.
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

      // Track Mov of Immediate32 into Temp; invalidate all other Temp writes.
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
      // Also invalidate dst1 for two-dest ops.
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

  // Finalize TGSM modes.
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

  // Also infer per-slot signedness for structured UAVs/TGSM from RDEF if available.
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

void FindBoolOffsetsRecursive(const dxbc::ReflectionVarType& t,
                              uint32_t baseOff,
                              std::vector<uint32_t>& out) {
  if (!t.members.empty()) {
    const uint32_t count = t.elements > 0 ? t.elements : 1u;
    const uint32_t single = dxbc::ComputeVarTypeByteSize(t);
    const uint32_t stride =
        count > 1 ? ((single / count + 15u) & ~15u) : 0u;
    for (uint32_t e = 0; e < count; ++e) {
      for (const auto& m : t.members) {
        FindBoolOffsetsRecursive(m, baseOff + e * stride + m.offset, out);
      }
    }
    return;
  }
  if (t.varType == dxbc::ShaderVarType::Bool) {
    out.push_back(baseOff);
  }
}

bool MatchTypeAtOffset(const dxbc::ReflectionVarType& t,
                       const dxbc::ReflectionVar* rootVar,
                       const std::string& path, uint32_t baseByteOffset,
                       uint32_t targetByteOffset, CBufferMemberRef& out) {
  if (t.elements > 0) {
    dxbc::ReflectionVarType singleType = t;
    singleType.elements = 0;
    const uint32_t singleSize = dxbc::ComputeVarTypeByteSize(singleType);
    const uint32_t elemStride = (singleSize + 15u) & ~15u;
    if (targetByteOffset < baseByteOffset) return false;
    const uint32_t rel = targetByteOffset - baseByteOffset;
    const uint32_t idx = elemStride ? (rel / elemStride) : 0u;
    if (idx < t.elements) {
      const std::string elemPath = path + "[" + std::to_string(idx) + "]";
      if (MatchTypeAtOffset(singleType, rootVar, elemPath,
                            baseByteOffset + idx * elemStride,
                            targetByteOffset, out)) {
        return true;
      }
    }
    return false;
  }

  if (!t.members.empty()) {
    for (const auto& m : t.members) {
      const std::string mPath = path + "." + m.name;
      if (MatchTypeAtOffset(m, rootVar, mPath, baseByteOffset + m.offset,
                            targetByteOffset, out)) {
        return true;
      }
    }
    return false;
  }

  const uint32_t size = dxbc::ComputeVarTypeByteSize(t);
  if (targetByteOffset >= baseByteOffset &&
      targetByteOffset < baseByteOffset + size) {
    out.var = rootVar;
    out.type = &t;
    out.expr = path;
    out.byteOffset = baseByteOffset;
    out.baseType = ReflectionScalarToValueType(t.varType);
    out.rows = t.rows ? t.rows : 1u;
    out.cols = t.cols ? t.cols : 1u;
    out.elements = t.elements;
    out.isBool = (t.varType == dxbc::ShaderVarType::Bool);
    out.isRowMajor = (t.varClass == dxbc::ShaderVarClass::MatrixRows);
    out.isColMajor = (t.varClass == dxbc::ShaderVarClass::MatrixColumns);
    out.isMatrix = out.isRowMajor || out.isColMajor;
    return true;
  }
  return false;
}

}  // namespace

std::string StructTypeNameForResource(bool isUav, uint32_t rangeId) {
  return (isUav ? "u" : "t") + std::to_string(rangeId) + "_t";
}

ValueType ReflectionScalarToValueType(dxbc::ShaderVarType t) {
  switch (t) {
    case dxbc::ShaderVarType::Bool:
      return ValueType::Uint32;
    case dxbc::ShaderVarType::Int:
    case dxbc::ShaderVarType::Min12Int:
    case dxbc::ShaderVarType::Min16Int:
      return ValueType::Sint32;
    case dxbc::ShaderVarType::Uint:
    case dxbc::ShaderVarType::Uint8:
    case dxbc::ShaderVarType::Min16Uint:
      return ValueType::Uint32;
    case dxbc::ShaderVarType::Double:
      return ValueType::Double64;
    case dxbc::ShaderVarType::Min8Float:
    case dxbc::ShaderVarType::Min10Float:
    case dxbc::ShaderVarType::Min16Float:
    case dxbc::ShaderVarType::Float:
    default:
      return ValueType::Float32;
  }
}

bool IsValidHlslIdentifier(const std::string& name) {
  if (name.empty()) return false;
  if (!(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_')) {
    return false;
  }
  for (char c : name) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
      return false;
    }
  }
  // Avoid colliding with common HLSL keywords or register names like r0/cb0.
  static const char* const kKeywords[] = {
      "sample", "point", "line", "triangle", "linear", "centroid",
      "min",    "max",   "abs",  "bool",     "int",    "uint",
      "float",  "double","void", "struct",   "return", "if",
      "else",   "for",   "while","switch",   "case",   "default",
      "break",  "continue","discard","register","cbuffer","out",
      "in",     "inout", "static","const",   "uniform","main",
  };
  for (const char* kw : kKeywords) {
    if (name == kw) return false;
  }
  return true;
}

bool ResolveCBufferMemberAtByteOffset(const dxbc::ReflectionCBuffer& cb,
                                      uint32_t byteOffset,
                                      CBufferMemberRef& out) {
  for (const auto& v : cb.vars) {
    if (byteOffset < v.startOffset || byteOffset >= v.startOffset + v.size) {
      continue;
    }
    if (MatchTypeAtOffset(v.type, &v, v.name, v.startOffset, byteOffset, out)) {
      return true;
    }
  }
  return false;
}

const CBufferLayout* ShaderLayout::FindCBuffer(uint32_t rangeId) const {
  for (const auto& c : cbuffers) {
    if (c.rangeId == rangeId) return &c;
  }
  return nullptr;
}
const SrvLayout* ShaderLayout::FindSrv(uint32_t rangeId) const {
  for (const auto& s : srvs) {
    if (s.rangeId == rangeId) return &s;
  }
  return nullptr;
}
const UavLayout* ShaderLayout::FindUav(uint32_t rangeId) const {
  for (const auto& u : uavs) {
    if (u.rangeId == rangeId) return &u;
  }
  return nullptr;
}
const SamplerLayout* ShaderLayout::FindSampler(uint32_t rangeId) const {
  for (const auto& s : samplers) {
    if (s.rangeId == rangeId) return &s;
  }
  return nullptr;
}
const TgsmLayout* ShaderLayout::FindTgsm(uint32_t reg) const {
  for (const auto& g : tgsm) {
    if (g.reg == reg) return &g;
  }
  return nullptr;
}
const IndexableTempLayout* ShaderLayout::FindIndexableTemp(
    uint32_t reg, size_t phaseIdx) const {
  for (const auto& x : indexableTemps) {
    if (x.reg == reg && x.phaseIdx == phaseIdx) return &x;
  }
  for (const auto& x : indexableTemps) {
    if (x.reg == reg) return &x;
  }
  return nullptr;
}

bool ShaderLayout::TryGetConstAddrOffset(size_t phaseIdx, uint32_t instIdx,
                                         uint32_t opIdx, uint8_t lane,
                                         uint32_t& outByteOff) const {
  const uint64_t key = (static_cast<uint64_t>(phaseIdx) << 32) |
                       (static_cast<uint64_t>(instIdx) << 8) |
                       (static_cast<uint64_t>(opIdx & 0xFu) << 2) |
                       static_cast<uint64_t>(lane & 3u);
  const auto it = constAddrOffsets.find(key);
  if (it == constAddrOffsets.end()) return false;
  outByteOff = it->second;
  return true;
}

ShaderLayout BuildShaderLayout(const dxbc::DecodedShader& shader,
                               const dxbc::ReflectionInfo& rdef) {
  ShaderLayout layout;
  const bool isSm51 = shader.IsSm51();

  for (size_t pIdx = 0; pIdx < shader.phases.size(); ++pIdx) {
    const auto& phase = shader.phases[pIdx];
    for (const auto& decl : phase.decls) {
      switch (decl.opcode) {
        case dxbc::Opcode::DclConstantBuffer: {
          CBufferLayout cb;
          const auto& op = decl.operands[0];
          cb.rangeId = op.Reg();
          cb.space = decl.space;
          if (isSm51) {
            cb.lowerBound = static_cast<uint32_t>(op.indices[1].imm);
            cb.upperBound = decl.upperBound;
            cb.bindSlot = cb.lowerBound;
            cb.vec4Size = decl.cbVec4Size;
          } else {
            cb.bindSlot = cb.rangeId;
            cb.lowerBound = cb.rangeId;
            cb.upperBound = cb.rangeId;
            cb.vec4Size = decl.cbVec4Size;
          }
          cb.name = "cb" + std::to_string(cb.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::CBuffer, cb.rangeId, cb.space);
          if (rr && rr->cbufferIndex >= 0 &&
              static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
            cb.rdef = &rdef.cbuffers[rr->cbufferIndex];
            if (IsValidHlslIdentifier(rr->name)) cb.name = rr->name;
            if (cb.vec4Size == 0) {
              cb.vec4Size = (cb.rdef->sizeInBytes + 15u) / 16u;
            }
            for (const auto& v : cb.rdef->vars) {
              FindBoolOffsetsRecursive(v.type, v.startOffset, cb.boolOffsets);
            }
          }
          // Always declare raw float4 cbN[size] for exact byte/vec4 addressing!
          // (Avoids bool/matrix-majorness packing pitfalls and keeps 1:1 offset fidelity.)
          cb.useRawArray = true;
          if (cb.vec4Size == 0) cb.vec4Size = 1;
          layout.cbuffers.push_back(std::move(cb));
          break;
        }
        case dxbc::Opcode::DclResource:
        case dxbc::Opcode::DclResourceRaw:
        case dxbc::Opcode::DclResourceStructured: {
          SrvLayout srv;
          const auto& op = decl.operands[0];
          srv.rangeId = op.Reg();
          srv.space = decl.space;
          srv.bindSlot = isSm51 ? static_cast<uint32_t>(op.indices[1].imm) : srv.rangeId;
          srv.upperBound = isSm51 ? decl.upperBound : srv.bindSlot;
          srv.isRaw = (decl.opcode == dxbc::Opcode::DclResourceRaw);
          srv.isStructured = (decl.opcode == dxbc::Opcode::DclResourceStructured);
          srv.stride = decl.stride;
          srv.dim = srv.isRaw ? dxbc::ResourceDim::RawBuffer
                    : srv.isStructured ? dxbc::ResourceDim::StructuredBuffer
                                       : decl.resourceDim;
          srv.returnType = decl.returnType[0];
          srv.sampleCount = decl.sampleCount;
          srv.name = "t" + std::to_string(srv.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::Texture, srv.rangeId, srv.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) srv.name = rr->name;
            if (srv.sampleCount == 0 && rr->numSamples > 0) {
              srv.sampleCount = rr->numSamples;
            }
            if (srv.isStructured && rr->cbufferIndex >= 0 &&
                static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
              srv.rdefStruct = &rdef.cbuffers[rr->cbufferIndex];
            }
          }
          if (srv.isStructured) {
            srv.elemTypeName = StructTypeNameForResource(false, srv.rangeId);
          }
          layout.srvs.push_back(std::move(srv));
          break;
        }
        case dxbc::Opcode::DclUavTyped:
        case dxbc::Opcode::DclUavRaw:
        case dxbc::Opcode::DclUavStructured: {
          UavLayout uav;
          const auto& op = decl.operands[0];
          uav.rangeId = op.Reg();
          uav.space = decl.space;
          uav.bindSlot = isSm51 ? static_cast<uint32_t>(op.indices[1].imm) : uav.rangeId;
          uav.upperBound = isSm51 ? decl.upperBound : uav.bindSlot;
          uav.isRaw = (decl.opcode == dxbc::Opcode::DclUavRaw);
          uav.isStructured = (decl.opcode == dxbc::Opcode::DclUavStructured);
          uav.stride = decl.stride;
          uav.hasCounter = decl.uavHasCounter;
          uav.globallyCoherent = decl.uavGloballyCoherent;
          uav.isRov = decl.uavRov;
          uav.dim = uav.isRaw ? dxbc::ResourceDim::RawBuffer
                    : uav.isStructured ? dxbc::ResourceDim::StructuredBuffer
                                       : decl.resourceDim;
          uav.returnType = decl.returnType[0];
          uav.name = "u" + std::to_string(uav.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::UavRWTyped, uav.rangeId, uav.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) uav.name = rr->name;
            if (rr->type == dxbc::ShaderInputType::UavAppendStructured) {
              uav.isAppend = true;
              uav.hasCounter = true;
            } else if (rr->type == dxbc::ShaderInputType::UavConsumeStructured) {
              uav.isConsume = true;
              uav.hasCounter = true;
            } else if (rr->type == dxbc::ShaderInputType::UavRWStructuredWithCounter) {
              uav.hasCounter = true;
            }
            if (uav.isStructured && rr->cbufferIndex >= 0 &&
                static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
              uav.rdefStruct = &rdef.cbuffers[rr->cbufferIndex];
            }
          }
          if (uav.isStructured) {
            uav.elemTypeName = StructTypeNameForResource(true, uav.rangeId);
          }
          layout.uavs.push_back(std::move(uav));
          break;
        }
        case dxbc::Opcode::DclSampler: {
          SamplerLayout s;
          const auto& op = decl.operands[0];
          s.rangeId = op.Reg();
          s.space = decl.space;
          s.bindSlot = isSm51 ? static_cast<uint32_t>(op.indices[1].imm) : s.rangeId;
          s.upperBound = isSm51 ? decl.upperBound : s.bindSlot;
          s.mode = decl.samplerMode;
          s.name = "s" + std::to_string(s.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::Sampler, s.rangeId, s.space);
          if (rr && IsValidHlslIdentifier(rr->name)) s.name = rr->name;
          layout.samplers.push_back(std::move(s));
          break;
        }
        case dxbc::Opcode::DclTgsmRaw:
        case dxbc::Opcode::DclTgsmStructured: {
          TgsmLayout g;
          g.reg = decl.operands[0].Reg();
          g.name = "g" + std::to_string(g.reg);
          g.isStructured = (decl.opcode == dxbc::Opcode::DclTgsmStructured);
          g.stride = decl.stride ? decl.stride : 4u;
          g.count = decl.elemCount ? decl.elemCount : 1u;
          layout.tgsm.push_back(std::move(g));
          break;
        }
        case dxbc::Opcode::DclIndexableTemp: {
          IndexableTempLayout x;
          x.phaseIdx = pIdx;
          x.reg = decl.indexableTempReg;
          x.count = decl.indexableTempCount;
          x.components = decl.indexableTempComponents ? decl.indexableTempComponents : 4u;
          x.storageType = ValueType::Float32;
          layout.indexableTemps.push_back(std::move(x));
          break;
        }
        default:
          break;
      }
    }
  }

  // Deduplicate by rangeId (in case of multiple HS phases declaring same resource)
  auto dedupByRange = [](auto& vec) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = i + 1; j < vec.size();) {
        if (vec[j].rangeId == vec[i].rangeId) {
          vec.erase(vec.begin() + static_cast<ptrdiff_t>(j));
        } else {
          ++j;
        }
      }
    }
  };
  dedupByRange(layout.cbuffers);
  dedupByRange(layout.srvs);
  dedupByRange(layout.uavs);
  dedupByRange(layout.samplers);

  // Deduplicate identical resource names (FXC forbids colliding identifiers).
  auto uniquifyNames = [](auto& vec, const char* prefix) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (vec[j].name == vec[i].name) {
          vec[i].name = std::string(prefix) + std::to_string(vec[i].rangeId);
          break;
        }
      }
    }
  };
  uniquifyNames(layout.cbuffers, "cb");
  uniquifyNames(layout.srvs, "t");
  uniquifyNames(layout.uavs, "u");
  uniquifyNames(layout.samplers, "s");

  // Also ensure no cbuffer/srv/uav/sampler name collides across groups.
  std::vector<std::string> usedNames;
  auto ensureUniqueAcross = [&](auto& vec, const char* prefix) {
    for (auto& item : vec) {
      if (std::find(usedNames.begin(), usedNames.end(), item.name) != usedNames.end()) {
        item.name = std::string(prefix) + std::to_string(item.rangeId);
      }
      if (std::find(usedNames.begin(), usedNames.end(), item.name) != usedNames.end()) {
        item.name += "_res";
      }
      usedNames.push_back(item.name);
    }
  };
  ensureUniqueAcross(layout.cbuffers, "cb");
  ensureUniqueAcross(layout.srvs, "t");
  ensureUniqueAcross(layout.uavs, "u");
  ensureUniqueAcross(layout.samplers, "s");

  MarkShadowSamplers(shader, layout);
  AnalyzeUavAndTgsmAtomics(shader, layout);
  AnalyzeIcbAndIndexableTemps(shader, layout);
  return layout;
}

}  // namespace dxbc2hlsl::analysis

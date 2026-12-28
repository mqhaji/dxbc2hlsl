// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <charconv>
#include <cstring>
#include <string_view>

namespace dxbc2hlsl::emit {

namespace {

std::string TempLaneExpr(uint32_t reg, StorageBank bank, uint8_t lane) {
  char buf[32];
  buf[0] = 'r';
  auto [ptr, ec] = std::to_chars(buf + 1, buf + sizeof(buf) - 8, reg);
  if (ec != std::errc{}) return "r0.x";
  const char* suffix = "";
  size_t slen = 0;
  switch (bank) {
    case StorageBank::Uint32: suffix = "_u"; slen = 2; break;
    case StorageBank::Sint32: suffix = "_i"; slen = 2; break;
    case StorageBank::Bool: suffix = "_b"; slen = 2; break;
    case StorageBank::Min16Float: suffix = "_f16"; slen = 4; break;
    case StorageBank::Min16Int: suffix = "_i16"; slen = 4; break;
    case StorageBank::Min16Uint: suffix = "_u16"; slen = 4; break;
    case StorageBank::Float32:
    default: break;
  }
  if (slen > 0) {
    std::memcpy(ptr, suffix, slen);
    ptr += slen;
  }
  *ptr++ = '.';
  *ptr++ = LaneChar(lane);
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

std::string ReadSysValExpr(dxbc::OperandType type) {
  switch (type) {
    case dxbc::OperandType::InputThreadId:
      return "vThreadID";
    case dxbc::OperandType::InputThreadGroupId:
      return "vThreadGroupID";
    case dxbc::OperandType::InputThreadIdInGroup:
      return "vThreadIDInGroup";
    case dxbc::OperandType::InputThreadIdInGroupFlattened:
      return "vThreadIDInGroupFlattened";
    case dxbc::OperandType::InputCoverageMask:
      return "vCoverage";
    case dxbc::OperandType::InputPrimitiveId:
      return "vPrim";
    case dxbc::OperandType::InputGsInstanceId:
      return "vGSInstanceID";
    case dxbc::OperandType::OutputControlPointId:
      return "vOutputControlPointID";
    case dxbc::OperandType::InputForkInstanceId:
      return "vForkInstanceID";
    case dxbc::OperandType::InputJoinInstanceId:
      return "vJoinInstanceID";
    case dxbc::OperandType::InnerCoverage:
      return "vInnerCoverage";
    default:
      return "0u";
  }
}

bool IsScalarSysValOperand(dxbc::OperandType type) {
  switch (type) {
    case dxbc::OperandType::InputThreadIdInGroupFlattened:
    case dxbc::OperandType::InputCoverageMask:
    case dxbc::OperandType::InputPrimitiveId:
    case dxbc::OperandType::InputGsInstanceId:
    case dxbc::OperandType::OutputControlPointId:
    case dxbc::OperandType::InputForkInstanceId:
    case dxbc::OperandType::InputJoinInstanceId:
    case dxbc::OperandType::InnerCoverage:
    case dxbc::OperandType::OutputDepth:
    case dxbc::OperandType::OutputDepthGreaterEqual:
    case dxbc::OperandType::OutputDepthLessEqual:
    case dxbc::OperandType::OutputCoverageMask:
    case dxbc::OperandType::OutputStencilRef:
      return true;
    default:
      return false;
  }
}

std::string IdentitySwizzle(uint8_t laneCount) {
  static constexpr const char* kIds[5] = {"", "x", "xy", "xyz", "xyzw"};
  return laneCount <= 4 ? kIds[laneCount] : "xyzw";
}

std::string ReadSigFieldLane(const analysis::SigField& f, uint8_t lane,
                             bool isOutput) {
  std::string base = isOutput ? ("o." + f.fieldName) : f.fieldName;
  if (f.isArray1) base += "[0]";
  if (f.isScalarSysVal || f.laneCount == 1) return base;
  const uint8_t local = static_cast<uint8_t>((lane - f.firstLane) & 3u);
  base.push_back('.');
  base.push_back(LaneChar(local));
  return base;
}

}  // namespace

std::string ReadCBufferRelOnlyIndex(const dxbc::Operand& op, uint32_t dim,
                                    uint32_t instIdx, uint32_t opIdx,
                                    EmitContext& ctx) {
  const auto& idx = op.indices[dim];
  if (idx.relOperandIdx < 0 ||
      static_cast<size_t>(idx.relOperandIdx) >= ctx.shader.relativeOperands.size()) {
    return "0u";
  }
  const auto& rel = ctx.shader.relativeOperands[idx.relOperandIdx];
  if (rel.type == dxbc::OperandType::Temp) {
    const uint8_t lane = rel.SourceLane(0);
    const StorageBank bank =
        ctx.PhaseTypes().GetRelUseBank(instIdx, opIdx, dim, lane);
    TypedExpr te{TempLaneExpr(rel.Reg(), bank, lane), BankToValueType(bank), 1,
                 true, false, {}, false};
    return Coerce(te, ValueType::Uint32, ctx).code;
  }
  return ReadOperandLane(rel, 0, ValueType::Uint32, instIdx, opIdx, ctx).code;
}

std::string ReadCBufferIndex(const dxbc::Operand& op, uint32_t dim,
                             uint32_t instIdx, uint32_t opIdx,
                             EmitContext& ctx) {
  const auto& idx = op.indices[dim];
  if (idx.rep == dxbc::IndexRep::Imm32 || idx.rep == dxbc::IndexRep::Imm64) {
    return std::to_string(idx.imm);
  }
  const std::string relCode = ReadCBufferRelOnlyIndex(op, dim, instIdx, opIdx, ctx);
  if (idx.rep == dxbc::IndexRep::Relative || idx.imm == 0) {
    return relCode;
  }
  return relCode + " + " + std::to_string(idx.imm) + "u";
}

std::string FormatResourceAccess(const std::string& baseName,
                                 const dxbc::Operand& op, uint32_t lowerBound,
                                 uint32_t upperBound, uint32_t instIdx,
                                 uint32_t opIdx, EmitContext& ctx) {
  if (!ctx.shader.IsSm51() || upperBound == lowerBound || op.indexDims < 2) {
    return baseName;
  }
  const auto& idx = op.indices[1];
  std::string idxCode;
  if (idx.rep == dxbc::IndexRep::Imm32 || idx.rep == dxbc::IndexRep::Imm64) {
    const uint64_t adj = idx.imm >= lowerBound ? (idx.imm - lowerBound) : 0u;
    idxCode = std::to_string(adj) + "u";
  } else if (idx.relOperandIdx < 0 ||
             static_cast<size_t>(idx.relOperandIdx) >= ctx.shader.relativeOperands.size()) {
    idxCode = "0u";
  } else {
    const auto& rel = ctx.shader.relativeOperands[idx.relOperandIdx];
    std::string relCode;
    if (rel.type == dxbc::OperandType::Temp) {
      const uint8_t lane = rel.SourceLane(0);
      const StorageBank bank =
          ctx.PhaseTypes().GetRelUseBank(instIdx, opIdx, 1, lane);
      TypedExpr te{TempLaneExpr(rel.Reg(), bank, lane), BankToValueType(bank),
                   1, true, false, {}, false};
      relCode = Coerce(te, ValueType::Uint32, ctx).code;
    } else {
      relCode =
          ReadOperandLane(rel, 0, ValueType::Uint32, instIdx, opIdx, ctx).code;
    }
    if (idx.rep == dxbc::IndexRep::Relative) {
      idxCode = lowerBound == 0
                    ? relCode
                    : (relCode + " - " + std::to_string(lowerBound) + "u");
    } else {
      const uint64_t adj = idx.imm >= lowerBound ? (idx.imm - lowerBound) : 0u;
      idxCode = adj == 0
                    ? relCode
                    : (relCode + " + " + std::to_string(adj) + "u");
    }
  }
  if (op.nonUniform) {
    idxCode = "NonUniformResourceIndex(" + idxCode + ")";
  }
  return baseName + "[" + idxCode + "]";
}

TypedExpr ReadOperandLane(const dxbc::Operand& op, uint8_t dstLane,
                          ValueType expected, uint32_t instIdx, uint32_t opIdx,
                          EmitContext& ctx) {
  const uint8_t srcLane = op.SourceLane(dstLane);
  TypedExpr res;
  res.lanes = 1;
  res.isAtomic = true;

  switch (op.type) {
    case dxbc::OperandType::Immediate32: {
      res.isImmediate = true;
      res.immBits[0] = op.imm32[srcLane];
      res.type = (expected == ValueType::Unknown)
                     ? (analysis::IsSubnormalOrRawIntBits(res.immBits[0])
                            ? ValueType::Uint32
                            : ValueType::Float32)
                     : expected;
      res.code = FormatImmediateVec(res.immBits, 1, res.type, ctx);
      res.isAtomic = (res.code.empty() || res.code[0] != '-');
      return res;
    }
    case dxbc::OperandType::Temp: {
      const auto& pt = ctx.PhaseTypes();
      const int32_t fusedDef = pt.GetFusedDefInst(instIdx, opIdx, srcLane);
      if (fusedDef >= 0) {
        res = FormatFusedExpr(static_cast<uint32_t>(fusedDef), ctx);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::None) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
          res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
        }
        return res;
      }
      const StorageBank bank = pt.GetUseBank(instIdx, opIdx, srcLane);
      res.type = BankToValueType(bank);
      res.code = TempLaneExpr(op.Reg(), bank, srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::Input: {
      if (ctx.useRawRegArrays && op.indexDims == 2) {
        const std::string i0 = ReadCBufferIndex(op, 0u, instIdx, opIdx, ctx);
        const std::string i1 = ReadCBufferIndex(op, 1u, instIdx, opIdx, ctx);
        const uint32_t regImm =
            op.indices[1].rep == dxbc::IndexRep::Imm32
                ? static_cast<uint32_t>(op.indices[1].imm)
                : 0u;
        res.type = regImm < ctx.inputRegTypes.size() ? ctx.inputRegTypes[regImm]
                                                     : ValueType::Float32;
        res.code = "vicp[" + i0 + "][" + i1 + "]." + LaneChar(srcLane);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::None) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
          res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
        }
        return res;
      }
      if (const auto* f = ctx.sigs.FindInput(op.Reg(), srcLane)) {
        res.type = f->type;
        res.code = ReadSigFieldLane(*f, srcLane, false);
        if (f->sysVal == dxbc::SystemValue::IsFrontFace) {
          res.type = ValueType::Bool;
          res.isAtomic = true;
          return Coerce(
              res, expected == ValueType::Unknown ? ValueType::Uint32 : expected,
              ctx);
        }
      } else {
        res.type = ValueType::Float32;
        res.code = "0.0";
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::InputControlPoint: {
      const std::string i0 = ReadCBufferIndex(op, 0u, instIdx, opIdx, ctx);
      const std::string i1 = ReadCBufferIndex(op, 1u, instIdx, opIdx, ctx);
      const uint32_t regImm =
          op.indices[1].rep == dxbc::IndexRep::Imm32
              ? static_cast<uint32_t>(op.indices[1].imm)
              : 0u;
      res.type = regImm < ctx.inputRegTypes.size() ? ctx.inputRegTypes[regImm]
                                                   : ValueType::Float32;
      res.code = "vicp[" + i0 + "][" + i1 + "]." + LaneChar(srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::OutputControlPoint: {
      const std::string i0 = ReadCBufferIndex(op, 0u, instIdx, opIdx, ctx);
      const std::string i1 = ReadCBufferIndex(op, 1u, instIdx, opIdx, ctx);
      const uint32_t regImm =
          op.indices[1].rep == dxbc::IndexRep::Imm32
              ? static_cast<uint32_t>(op.indices[1].imm)
              : 0u;
      res.type = regImm < ctx.outputRegTypes.size() ? ctx.outputRegTypes[regImm]
                                                    : ValueType::Float32;
      res.code = "vocp[" + i0 + "][" + i1 + "]." + LaneChar(srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::InputPatchConstant: {
      const std::string i0 = ReadCBufferIndex(op, 0u, instIdx, opIdx, ctx);
      const uint32_t regImm =
          op.indices[0].rep == dxbc::IndexRep::Imm32
              ? static_cast<uint32_t>(op.indices[0].imm)
              : 0u;
      res.type = regImm < ctx.patchRegTypes.size() ? ctx.patchRegTypes[regImm]
                                                   : ValueType::Float32;
      const char* arrName = ctx.inHullPatchFunc ? "oPC" : "vpc";
      res.code = std::string(arrName) + "[" + i0 + "]." + LaneChar(srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::InputDomainPoint: {
      res.type = ValueType::Float32;
      res.code = std::string("vDomain.") + LaneChar(srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::ThisPointer: {
      res.type = ValueType::Uint32;
      res.code = "0u";
      return Coerce(res, expected, ctx);
    }
    case dxbc::OperandType::Output: {
      if (ctx.useRawRegArrays) {
        const uint32_t reg = op.Reg();
        const char* arrName = ctx.inHullPatchFunc ? "oPC" : "oRaw";
        const auto& tbl =
            ctx.inHullPatchFunc ? ctx.patchRegTypes : ctx.outputRegTypes;
        res.type = reg < tbl.size() ? tbl[reg] : ValueType::Float32;
        res.code = std::string(arrName) + "[" + std::to_string(reg) + "]." +
                   LaneChar(srcLane);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::None) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
          res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
        }
        return res;
      }
      if (const auto* f = ctx.sigs.FindOutput(op.Reg(), srcLane)) {
        res.type = f->type;
        res.code = ReadSigFieldLane(*f, srcLane, ctx.returnsStruct);
      } else {
        res.type = ValueType::Float32;
        res.code = "0.0";
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::ConstantBuffer: {
      const uint32_t rangeId = op.Reg();
      const auto* cb = ctx.layout.FindCBuffer(rangeId);
      const std::string cbName = cb ? cb->name : ("cb" + std::to_string(rangeId));
      const uint32_t idxDim = ctx.shader.IsSm51() ? 2u : 1u;
      if (ctx.mode == Mode::Readable && cb && cb->canUseNamedMembers &&
          op.indexDims > idxDim) {
        const auto& rIdx = op.indices[idxDim];
        if (rIdx.rep == dxbc::IndexRep::Imm32 ||
            rIdx.rep == dxbc::IndexRep::Imm64) {
          const uint32_t byteOff =
              static_cast<uint32_t>(rIdx.imm) * 16u +
              static_cast<uint32_t>(srcLane) * 4u;
          uint32_t elemIdx = 0;
          uint8_t localLane = 0;
          if (const auto* nv = cb->FindNamedVarAt(byteOff, elemIdx, localLane)) {
            res.type = nv->type;
            res.code = nv->arrayLen > 0
                           ? (nv->name + "[" + std::to_string(elemIdx) + "]")
                           : nv->name;
            if (nv->cols > 1) {
              res.code.push_back('.');
              res.code.push_back(LaneChar(localLane));
            }
            res = Coerce(res, expected, ctx);
            if (op.modifier != dxbc::OperandModifier::None) {
              res.code =
                  ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
              res.isAtomic = false;
            }
            return res;
          }
        } else {
          const uint32_t baseRow =
              (rIdx.rep == dxbc::IndexRep::Relative)
                  ? 0u
                  : static_cast<uint32_t>(rIdx.imm);
          uint32_t elemIdx = 0;
          uint8_t localLane = 0;
          const auto* nv =
              cb->FindNamedVarAt(baseRow * 16u, elemIdx, localLane);
          if (nv && nv->arrayLen > 0 && nv->startOffset == baseRow * 16u &&
              srcLane < nv->cols) {
            const std::string relCode =
                ReadCBufferRelOnlyIndex(op, idxDim, instIdx, opIdx, ctx);
            res.type = nv->type;
            res.code = nv->name + "[" + relCode + "]";
            if (nv->cols > 1) {
              res.code.push_back('.');
              res.code.push_back(LaneChar(srcLane));
            }
            res = Coerce(res, expected, ctx);
            if (op.modifier != dxbc::OperandModifier::None) {
              res.code =
                  ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
              res.isAtomic = false;
            }
            return res;
          }
        }
      }
      const std::string rowIdx = ReadCBufferIndex(op, idxDim, instIdx, opIdx, ctx);
      res.type = ValueType::Float32;
      if (ctx.inInterfaceBody && op.indexDims >= 2 &&
          op.indices[0].rep != dxbc::IndexRep::Imm32) {
        res.code = "_this_cb[" + rowIdx + "]." + LaneChar(srcLane);
      } else if (ctx.shader.IsSm51() && cb && cb->upperBound != cb->lowerBound) {
        res.code = FormatResourceAccess(cbName, op, cb->lowerBound, cb->upperBound,
                                        instIdx, opIdx, ctx) +
                   ".d[" + rowIdx + "]." + LaneChar(srcLane);
      } else {
        res.code = cbName + "[" + rowIdx + "]." + LaneChar(srcLane);
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::ImmediateConstantBuffer: {
      const std::string rowIdx = ReadCBufferIndex(op, 0u, instIdx, opIdx, ctx);
      res.type = ctx.layout.icbStorageType;
      res.code = "icb[" + rowIdx + "]." + LaneChar(srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    case dxbc::OperandType::IndexableTemp: {
      const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phaseIdx);
      const std::string rowIdx = ReadCBufferIndex(op, 1u, instIdx, opIdx, ctx);
      res.type = xt ? xt->storageType : ValueType::Float32;
      res.code = "x" + std::to_string(op.Reg()) + "[" + rowIdx + "]";
      if (!xt || xt->components > 1) {
        res.code.push_back('.');
        res.code.push_back(LaneChar(srcLane));
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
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
    case dxbc::OperandType::InnerCoverage: {
      res.type = ValueType::Uint32;
      res.code = ReadSysValExpr(op.type);
      if (!IsScalarSysValOperand(op.type)) {
        res.code.push_back('.');
        res.code.push_back(LaneChar(srcLane));
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
    default: {
      res.type = ValueType::Float32;
      res.code = "0.0";
      return Coerce(res, expected, ctx);
    }
  }
}

TypedExpr ReadOperand(const dxbc::Operand& op, uint8_t dstMask,
                      ValueType expected, uint32_t instIdx, uint32_t opIdx,
                      EmitContext& ctx, bool isScalarRead) {
  if (isScalarRead || op.numComponents == 1 ||
      op.selMode == dxbc::OperandSelectionMode::Select1) {
    return ReadOperandLane(op, 0, expected, instIdx, opIdx, ctx);
  }
  const uint8_t count = MaskLaneCount(dstMask);
  if (count == 1) {
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) != 0) {
        return ReadOperandLane(op, c, expected, instIdx, opIdx, ctx);
      }
    }
  }

  // Immediate vector literals.
  if (op.type == dxbc::OperandType::Immediate32) {
    TypedExpr res;
    res.isImmediate = true;
    res.lanes = count;
    uint8_t outIdx = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) != 0) {
        res.immBits[outIdx++] = op.imm32[op.SourceLane(c)];
      }
    }
    res.type = (expected == ValueType::Unknown) ? ValueType::Float32 : expected;
    res.code = FormatImmediateVec(res.immBits, count, res.type, ctx);
    res.isAtomic = (res.code.empty() || res.code[0] != '-');
    return res;
  }

  // Temp fast path (including broadcast fused comparison scalarization!).
  if (op.type == dxbc::OperandType::Temp) {
    const auto& pt = ctx.PhaseTypes();
    if (expected == ValueType::Bool) {
      bool allSameLane = true;
      uint8_t firstLane = 0;
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dstMask & (1u << c)) == 0) continue;
        const uint8_t sl = op.SourceLane(c);
        if (first) {
          firstLane = sl;
          first = false;
        } else if (sl != firstLane) {
          allSameLane = false;
        }
      }
      if (!first && allSameLane) {
        const int32_t fusedDef = pt.GetFusedDefInst(instIdx, opIdx, firstLane);
        if (fusedDef >= 0) {
          TypedExpr res = FormatFusedExpr(static_cast<uint32_t>(fusedDef), ctx);
          res = Coerce(res, expected, ctx);
          if (op.modifier != dxbc::OperandModifier::None) {
            res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
            res.isAtomic = false;
          }
          return res;
        }
      }
    }

    bool sameBank = true;
    bool anyFused = false;
    StorageBank firstBank = StorageBank::Float32;
    bool first = true;
    char swizBuf[5] = {};
    uint8_t swizLen = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) == 0) continue;
      const uint8_t sl = op.SourceLane(c);
      if (pt.GetFusedDefInst(instIdx, opIdx, sl) >= 0) anyFused = true;
      const StorageBank b = pt.GetUseBank(instIdx, opIdx, sl);
      if (first) {
        firstBank = b;
        first = false;
      } else if (b != firstBank) {
        sameBank = false;
      }
      swizBuf[swizLen++] = LaneChar(sl);
    }
    if (sameBank && !anyFused) {
      const std::string_view swiz(swizBuf, swizLen);
      TypedExpr res;
      res.type = BankToValueType(firstBank);
      res.lanes = count;
      res.isAtomic = true;
      res.code = TempName(op.Reg(), firstBank);
      if (!(ctx.mode == Mode::Readable && swiz == "xyzw")) {
        res.code.push_back('.');
        res.code.append(swiz);
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
  }

  // Vector swizzle fast path for regular Input signature fields.
  if (op.type == dxbc::OperandType::Input && !ctx.useRawRegArrays) {
    const analysis::SigField* singleField = nullptr;
    bool sameField = true;
    char swizBuf[5] = {};
    uint8_t swizLen = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) == 0) continue;
      const uint8_t sl = op.SourceLane(c);
      const auto* f = ctx.sigs.FindInput(op.Reg(), sl);
      if (!f || f->isScalarSysVal || f->sysVal == dxbc::SystemValue::IsFrontFace ||
          f->laneCount <= 1) {
        sameField = false;
        break;
      }
      if (!singleField) {
        singleField = f;
      } else if (f != singleField) {
        sameField = false;
        break;
      }
      swizBuf[swizLen++] = LaneChar(static_cast<uint8_t>((sl - f->firstLane) & 3u));
    }
    if (sameField && singleField) {
      const std::string_view swiz(swizBuf, swizLen);
      std::string base = singleField->fieldName;
      if (singleField->isArray1) base += "[0]";
      TypedExpr res;
      res.type = singleField->type;
      res.lanes = count;
      res.isAtomic = true;
      if (swiz == IdentitySwizzle(singleField->laneCount)) {
        res.code = std::move(base);
      } else {
        base.push_back('.');
        base.append(swiz);
        res.code = std::move(base);
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
      }
      return res;
    }
  }

  // Vector swizzle fast path for vector compute system values.
  if (op.type == dxbc::OperandType::InputThreadId ||
      op.type == dxbc::OperandType::InputThreadGroupId ||
      op.type == dxbc::OperandType::InputThreadIdInGroup) {
    char swizBuf[5] = {};
    uint8_t swizLen = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) != 0) swizBuf[swizLen++] = LaneChar(op.SourceLane(c));
    }
    const std::string_view swiz(swizBuf, swizLen);
    TypedExpr res;
    res.type = ValueType::Uint32;
    res.lanes = count;
    res.isAtomic = true;
    res.code = ReadSysValExpr(op.type);
    if (swiz != "xyz") {
      res.code.push_back('.');
      res.code.append(swiz);
    }
    res = Coerce(res, expected, ctx);
    if (op.modifier != dxbc::OperandModifier::None) {
      res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
      res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
    }
    return res;
  }

  // Named cbuffer member vector fast path in Mode::Readable.
  bool skipRawCbFastPath = false;
  if (op.type == dxbc::OperandType::ConstantBuffer &&
      ctx.mode == Mode::Readable) {
    const uint32_t rangeId = op.Reg();
    const auto* cb = ctx.layout.FindCBuffer(rangeId);
    const uint32_t idxDim = ctx.shader.IsSm51() ? 2u : 1u;
    if (cb && cb->canUseNamedMembers && op.indexDims > idxDim) {
      const auto& rIdx = op.indices[idxDim];
      if (rIdx.rep == dxbc::IndexRep::Imm32 ||
          rIdx.rep == dxbc::IndexRep::Imm64) {
        skipRawCbFastPath = true;
        const uint32_t rowByte = static_cast<uint32_t>(rIdx.imm) * 16u;
        const analysis::NamedCBufferVar* singleVar = nullptr;
        uint32_t firstElemIdx = 0;
        bool sameVar = true;
        char swizBuf[5] = {};
        uint8_t swizLen = 0;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((dstMask & (1u << c)) == 0) continue;
          const uint8_t sl = op.SourceLane(c);
          const uint32_t byteOff = rowByte + static_cast<uint32_t>(sl) * 4u;
          uint32_t elemIdx = 0;
          uint8_t localLane = 0;
          const auto* nv = cb->FindNamedVarAt(byteOff, elemIdx, localLane);
          if (!nv) {
            sameVar = false;
            break;
          }
          if (!singleVar) {
            singleVar = nv;
            firstElemIdx = elemIdx;
          } else if (nv != singleVar || elemIdx != firstElemIdx) {
            sameVar = false;
            break;
          }
          swizBuf[swizLen++] = LaneChar(localLane);
        }
        if (sameVar && singleVar) {
          const std::string_view swiz(swizBuf, swizLen);
          TypedExpr res;
          res.type = singleVar->type;
          res.lanes = count;
          res.isAtomic = true;
          res.code =
              singleVar->arrayLen > 0
                  ? (singleVar->name + "[" + std::to_string(firstElemIdx) + "]")
                  : singleVar->name;
          if (!(singleVar->cols == 1 ||
                swiz == IdentitySwizzle(singleVar->cols))) {
            res.code.push_back('.');
            res.code.append(swiz);
          }
          res = Coerce(res, expected, ctx);
          if (op.modifier != dxbc::OperandModifier::None) {
            res.code =
                ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
            res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
          }
          return res;
        }
      } else {
        skipRawCbFastPath = true;
        const uint32_t baseRow =
            (rIdx.rep == dxbc::IndexRep::Relative)
                ? 0u
                : static_cast<uint32_t>(rIdx.imm);
        uint32_t elemIdx = 0;
        uint8_t localLane = 0;
        const auto* nv = cb->FindNamedVarAt(baseRow * 16u, elemIdx, localLane);
        if (nv && nv->arrayLen > 0 && nv->startOffset == baseRow * 16u) {
          bool lanesOk = true;
          char swizBuf[5] = {};
          uint8_t swizLen = 0;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((dstMask & (1u << c)) == 0) continue;
            const uint8_t sl = op.SourceLane(c);
            if (sl >= nv->cols) {
              lanesOk = false;
              break;
            }
            swizBuf[swizLen++] = LaneChar(sl);
          }
          if (lanesOk) {
            const std::string_view swiz(swizBuf, swizLen);
            const std::string relCode =
                ReadCBufferRelOnlyIndex(op, idxDim, instIdx, opIdx, ctx);
            TypedExpr res;
            res.type = nv->type;
            res.lanes = count;
            res.isAtomic = true;
            res.code = nv->name + "[" + relCode + "]";
            if (!(nv->cols == 1 || swiz == IdentitySwizzle(nv->cols))) {
              res.code.push_back('.');
              res.code.append(swiz);
            }
            res = Coerce(res, expected, ctx);
            if (op.modifier != dxbc::OperandModifier::None) {
              res.code =
                  ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
              res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
            }
            return res;
          }
        }
      }
    }
  }

  // Fast path for ConstantBuffer / ICB / IndexableTemp multi-lane swizzle.
  if ((!skipRawCbFastPath && op.type == dxbc::OperandType::ConstantBuffer) ||
      op.type == dxbc::OperandType::ImmediateConstantBuffer ||
      op.type == dxbc::OperandType::IndexableTemp) {
    std::string base;
    ValueType baseType = ValueType::Float32;
    if (op.type == dxbc::OperandType::ConstantBuffer) {
      const uint32_t rangeId = op.Reg();
      const auto* cb = ctx.layout.FindCBuffer(rangeId);
      const std::string cbName = cb ? cb->name : ("cb" + std::to_string(rangeId));
      const uint32_t idxDim = ctx.shader.IsSm51() ? 2u : 1u;
      const std::string rowIdx = ReadCBufferIndex(op, idxDim, instIdx, opIdx, ctx);
      if (ctx.inInterfaceBody && op.indexDims >= 2 &&
          op.indices[0].rep != dxbc::IndexRep::Imm32) {
        base = "_this_cb[" + rowIdx + "]";
      } else if (ctx.shader.IsSm51() && cb && cb->upperBound != cb->lowerBound) {
        base = FormatResourceAccess(cbName, op, cb->lowerBound, cb->upperBound,
                                    instIdx, opIdx, ctx) +
               ".d[" + rowIdx + "]";
      } else {
        base = cbName + "[" + rowIdx + "]";
      }
    } else if (op.type == dxbc::OperandType::ImmediateConstantBuffer) {
      base = "icb[" + ReadCBufferIndex(op, 0u, instIdx, opIdx, ctx) + "]";
      baseType = ctx.layout.icbStorageType;
    } else {
      const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phaseIdx);
      base = "x" + std::to_string(op.Reg()) + "[" +
             ReadCBufferIndex(op, 1u, instIdx, opIdx, ctx) + "]";
      baseType = xt ? xt->storageType : ValueType::Float32;
    }
    std::string swiz;
    bool isScalarXt = false;
    if (op.type == dxbc::OperandType::IndexableTemp) {
      const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phaseIdx);
      isScalarXt = xt && xt->components == 1;
    }
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) != 0) swiz.push_back(LaneChar(op.SourceLane(c)));
    }
    bool omitSwiz = isScalarXt;
    if (ctx.mode == Mode::Readable && swiz == "xyzw") {
      if (op.type == dxbc::OperandType::ConstantBuffer ||
          op.type == dxbc::OperandType::ImmediateConstantBuffer) {
        omitSwiz = true;
      } else if (op.type == dxbc::OperandType::IndexableTemp) {
        const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phaseIdx);
        if (!xt || xt->components == 4) omitSwiz = true;
      }
    }
    TypedExpr res;
    res.type = baseType;
    res.lanes = count;
    res.isAtomic = true;
    res.code = omitSwiz ? base : (base + "." + swiz);
    res = Coerce(res, expected, ctx);
    if (op.modifier != dxbc::OperandModifier::None) {
      res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
      res.isAtomic = (op.modifier == dxbc::OperandModifier::Abs);
    }
    return res;
  }

  // General path: assemble vector constructor from individual lanes.
  const ValueType outType =
      expected == ValueType::Unknown ? ValueType::Float32 : expected;
  std::string s = VectorTypeName(outType, count) + "(";
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dstMask & (1u << c)) == 0) continue;
    if (!first) s += ", ";
    first = false;
    s += StripTopLevelNegParens(
        ReadOperandLane(op, c, outType, instIdx, opIdx, ctx).code, ctx.mode);
  }
  s.push_back(')');
  TypedExpr res;
  res.type = outType;
  res.lanes = count;
  res.isAtomic = true;
  res.code = std::move(s);
  return res;
}

}  // namespace dxbc2hlsl::emit

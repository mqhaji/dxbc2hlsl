#include "emit/writer.h"

#include <charconv>
#include <cstdio>
#include <cstring>

namespace dxbc2hlsl::emit {

namespace {

std::string HexU32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%xu", v);
  return buf;
}

std::string TempLaneExpr(uint32_t reg, StorageBank bank, uint8_t lane) {
  std::string s = TempName(reg, bank);
  s.push_back('.');
  s.push_back(LaneChar(lane));
  return s;
}

std::string FormatImmediateLane(uint32_t bits, ValueType target,
                                EmitContext& ctx) {
  switch (target) {
    case ValueType::Bool:
      return bits != 0 ? "true" : "false";
    case ValueType::Uint32:
      return FormatUint32(bits);
    case ValueType::Sint32:
      return FormatSint32(bits);
    case ValueType::Min16Float:
      return "(min16float)" + FormatFloat32(bits, ctx);
    case ValueType::Min16Int:
      return "(min16int)" + FormatSint32(bits);
    case ValueType::Min16Uint:
      return "(min16uint)" + FormatUint32(bits);
    case ValueType::Float32:
    default:
      return FormatFloat32(bits, ctx);
  }
}

std::string FormatImmediateVec(const uint32_t bits[4], uint8_t lanes,
                               ValueType target, EmitContext& ctx) {
  if (lanes == 1) return FormatImmediateLane(bits[0], target, ctx);
  bool allSame = true;
  for (uint8_t i = 1; i < lanes; ++i) {
    if (bits[i] != bits[0]) {
      allSame = false;
      break;
    }
  }
  if (allSame) {
    return FormatImmediateLane(bits[0], target, ctx);
  }
  std::string s = VectorTypeName(target, lanes) + "(";
  for (uint8_t i = 0; i < lanes; ++i) {
    if (i > 0) s += ", ";
    s += FormatImmediateLane(bits[i], target, ctx);
  }
  s.push_back(')');
  return s;
}

std::string ReadSysValExpr(dxbc::OperandType type, EmitContext& ctx) {
  (void)ctx;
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

std::string ReadCBufferIndex(const dxbc::Operand& op, uint32_t dim,
                             uint32_t instIdx, uint32_t opIdx,
                             EmitContext& ctx) {
  const auto& idx = op.indices[dim];
  if (idx.rep == dxbc::IndexRep::Imm32 || idx.rep == dxbc::IndexRep::Imm64) {
    return std::to_string(idx.imm);
  }
  const auto& rel = ctx.shader.relativeOperands[idx.relOperandIdx];
  std::string relCode;
  if (rel.type == dxbc::OperandType::Temp) {
    const uint8_t lane = rel.SourceLane(0);
    const StorageBank bank = ctx.PhaseTypes().GetRelUseBank(instIdx, opIdx, dim, lane);
    TypedExpr te{TempLaneExpr(rel.Reg(), bank, lane), BankToValueType(bank), 1, true, false, {}, false};
    relCode = Coerce(te, ValueType::Uint32, ctx).code;
  } else {
    relCode = ReadOperandLane(rel, 0, ValueType::Uint32, instIdx, opIdx, ctx).code;
  }
  if (idx.rep == dxbc::IndexRep::Relative) {
    return relCode;
  }
  if (idx.imm == 0) return relCode;
  return "(" + relCode + " + " + std::to_string(idx.imm) + "u)";
}

}  // namespace

std::string EmitContext::Indent() const {
  return std::string(static_cast<size_t>(indent > 0 ? indent * 2 : 0), ' ');
}

void EmitContext::Line(std::string_view text) {
  body += Indent();
  body += text;
  body.push_back('\n');
}

void EmitContext::RawLine(std::string_view text) {
  body += text;
  body.push_back('\n');
}

std::string FormatFloat32(uint32_t bits, EmitContext& ctx) {
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0x7F800000u) {
    return "asfloat(" + HexU32(bits) + ")";
  }
  if (exp == 0 && mant != 0) {
    // Subnormal float literal — protect from FXC /O3 denorm flush!
    ctx.needAsFloatBits = true;
    return "asfloatbits(" + HexU32(bits) + ")";
  }
  if (bits == 0x00000000u) return "0.0";
  if (bits == 0x80000000u) return "-0.0";
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  char buf[32];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), f,
                                 std::chars_format::general, 9);
  if (ec != std::errc{}) {
    return "asfloat(" + HexU32(bits) + ")";
  }
  std::string s(buf, static_cast<size_t>(ptr - buf));
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s;
}

std::string FormatUint32(uint32_t bits) {
  if (bits <= 999999u) return std::to_string(bits) + "u";
  return HexU32(bits);
}

std::string FormatSint32(uint32_t bits) {
  int32_t v = 0;
  std::memcpy(&v, &bits, sizeof(int32_t));
  if (v == INT32_MIN) return "(-2147483647 - 1)";
  return std::to_string(v);
}

char LaneChar(uint8_t lane) {
  static constexpr char kChars[4] = {'x', 'y', 'z', 'w'};
  return kChars[lane & 3u];
}

std::string MaskSuffix(uint8_t mask) {
  std::string s;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0) s.push_back(LaneChar(c));
  }
  return s;
}

uint8_t MaskLaneCount(uint8_t mask) {
  uint8_t n = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    n += static_cast<uint8_t>((mask >> c) & 1u);
  }
  return n;
}

const char* ScalarTypeName(ValueType t) {
  switch (t) {
    case ValueType::Uint32:
      return "uint";
    case ValueType::Sint32:
      return "int";
    case ValueType::Bool:
      return "bool";
    case ValueType::Double64:
      return "double";
    case ValueType::Min16Float:
      return "min16float";
    case ValueType::Min16Int:
      return "min16int";
    case ValueType::Min16Uint:
      return "min16uint";
    case ValueType::Float32:
    default:
      return "float";
  }
}

std::string VectorTypeName(ValueType t, uint8_t lanes) {
  std::string s = ScalarTypeName(t);
  if (lanes > 1) s.push_back(static_cast<char>('0' + lanes));
  return s;
}

ValueType BankToValueType(StorageBank b) {
  switch (b) {
    case StorageBank::Uint32:
      return ValueType::Uint32;
    case StorageBank::Sint32:
      return ValueType::Sint32;
    case StorageBank::Bool:
      return ValueType::Bool;
    case StorageBank::Min16Float:
      return ValueType::Min16Float;
    case StorageBank::Min16Int:
      return ValueType::Min16Int;
    case StorageBank::Min16Uint:
      return ValueType::Min16Uint;
    case StorageBank::Float32:
    default:
      return ValueType::Float32;
  }
}

std::string TempName(uint32_t reg, StorageBank bank) {
  std::string s = "r" + std::to_string(reg);
  switch (bank) {
    case StorageBank::Uint32:
      s += "_u";
      break;
    case StorageBank::Sint32:
      s += "_i";
      break;
    case StorageBank::Bool:
      s += "_b";
      break;
    case StorageBank::Min16Float:
      s += "_f16";
      break;
    case StorageBank::Min16Int:
      s += "_i16";
      break;
    case StorageBank::Min16Uint:
      s += "_u16";
      break;
    case StorageBank::Float32:
    default:
      break;
  }
  return s;
}

std::string WrapParens(const TypedExpr& e) {
  return e.isAtomic ? e.code : ("(" + e.code + ")");
}

TypedExpr Coerce(const TypedExpr& expr, ValueType target, EmitContext& ctx,
                 bool safeFloatBits) {
  // STRICT NO-OP when types already match!
  if (expr.type == target || target == ValueType::Unknown) {
    return expr;
  }

  // Re-emit immediate literals directly in the target type (no asuint(1) spam!).
  if (expr.isImmediate) {
    TypedExpr out;
    out.type = target;
    out.lanes = expr.lanes;
    out.isImmediate = true;
    out.isAtomic = (expr.lanes == 1 && !expr.isBroadcastImm) || true;
    std::memcpy(out.immBits, expr.immBits, sizeof(out.immBits));
    out.code = FormatImmediateVec(expr.immBits, expr.lanes, target, ctx);
    // Single negative int literal needs parens when used inside larger ops.
    out.isAtomic = (out.code.empty() || out.code[0] != '-');
    return out;
  }

  TypedExpr out;
  out.type = target;
  out.lanes = expr.lanes;
  out.isAtomic = true;

  const std::string inner = expr.code;
  if (target == ValueType::Bool) {
    if (expr.type == ValueType::Uint32) {
      out.code = "(" + WrapParens(expr) + " != 0u)";
    } else if (expr.type == ValueType::Sint32) {
      out.code = "(" + WrapParens(expr) + " != 0)";
    } else {
      out.code = "(asuint(" + inner + ") != 0u)";
    }
    out.isAtomic = false;
    return out;
  }

  if (expr.type == ValueType::Bool) {
    if (target == ValueType::Uint32) {
      out.code = "(" + WrapParens(expr) + " ? 0xffffffffu : 0u)";
    } else if (target == ValueType::Sint32) {
      out.code = "(" + WrapParens(expr) + " ? -1 : 0)";
    } else {
      out.code = "(" + WrapParens(expr) + " ? asfloat(0xffffffffu) : 0.0)";
    }
    out.isAtomic = false;
    return out;
  }

  // Min16 conversions: asuint/asint/asfloat are illegal directly on min16* in FXC,
  // so widen to 32-bit before bit-reinterpreting (and bit-reinterpret before narrowing)!
  auto isMin16 = [](ValueType t) {
    return t == ValueType::Min16Float || t == ValueType::Min16Int ||
           t == ValueType::Min16Uint;
  };
  if (isMin16(expr.type) || isMin16(target)) {
    if (target == ValueType::Bool) {
      out.code = "(" + WrapParens(expr) + " != " +
                 (expr.type == ValueType::Min16Float ? "0.0" : "0") + ")";
      out.isAtomic = false;
      return out;
    }
    if (expr.type == ValueType::Bool) {
      out.code = "(" + WrapParens(expr) + " ? (" +
                 ScalarTypeName(target) + ")1 : (" +
                 ScalarTypeName(target) + ")0)";
      out.isAtomic = false;
      return out;
    }
    // Same-family numeric widen/narrow
    if ((expr.type == ValueType::Min16Float && target == ValueType::Float32) ||
        (expr.type == ValueType::Float32 && target == ValueType::Min16Float) ||
        (expr.type == ValueType::Min16Int && target == ValueType::Sint32) ||
        (expr.type == ValueType::Sint32 && target == ValueType::Min16Int) ||
        (expr.type == ValueType::Min16Uint && target == ValueType::Uint32) ||
        (expr.type == ValueType::Uint32 && target == ValueType::Min16Uint) ||
        (expr.type == ValueType::Min16Int && target == ValueType::Min16Uint) ||
        (expr.type == ValueType::Min16Uint && target == ValueType::Min16Int)) {
      out.code = "((" + VectorTypeName(target, expr.lanes) + ")" +
                 WrapParens(expr) + ")";
      out.isAtomic = false;
      return out;
    }
    // Cross-family bit reinterpretation: widen expr to its 32-bit peer first!
    TypedExpr wide = expr;
    if (expr.type == ValueType::Min16Float) {
      wide.type = ValueType::Float32;
      wide.code = "(" + VectorTypeName(ValueType::Float32, expr.lanes) + ")" + WrapParens(expr);
      wide.isAtomic = false;
    } else if (expr.type == ValueType::Min16Int) {
      wide.type = ValueType::Sint32;
      wide.code = "(" + VectorTypeName(ValueType::Sint32, expr.lanes) + ")" + WrapParens(expr);
      wide.isAtomic = false;
    } else if (expr.type == ValueType::Min16Uint) {
      wide.type = ValueType::Uint32;
      wide.code = "(" + VectorTypeName(ValueType::Uint32, expr.lanes) + ")" + WrapParens(expr);
      wide.isAtomic = false;
    }
    const ValueType wideTarget =
        target == ValueType::Min16Float ? ValueType::Float32
        : target == ValueType::Min16Int ? ValueType::Sint32
        : target == ValueType::Min16Uint ? ValueType::Uint32
                                         : target;
    TypedExpr bits = Coerce(wide, wideTarget, ctx, safeFloatBits);
    if (isMin16(target)) {
      bits.code = "((" + VectorTypeName(target, expr.lanes) + ")" +
                  WrapParens(bits) + ")";
      bits.type = target;
      bits.isAtomic = false;
    }
    return bits;
  }

  if (target == ValueType::Float32) {
    if (expr.type == ValueType::Uint32 || expr.type == ValueType::Sint32) {
      if (safeFloatBits) {
        ctx.needAsFloatBits = true;
        out.code = "asfloatbits(" + inner + ")";
      } else {
        out.code = "asfloat(" + inner + ")";
      }
      return out;
    }
  } else if (target == ValueType::Uint32) {
    if (expr.type == ValueType::Sint32) {
      out.code = "asuint(" + inner + ")";
      return out;
    }
    if (expr.type == ValueType::Float32) {
      out.code = "asuint(" + inner + ")";
      return out;
    }
  } else if (target == ValueType::Sint32) {
    if (expr.type == ValueType::Uint32 || expr.type == ValueType::Float32) {
      out.code = "asint(" + inner + ")";
      return out;
    }
  }

  out.code = VectorTypeName(target, expr.lanes) + "(" + inner + ")";
  return out;
}

std::string ApplyModifier(const std::string& expr, dxbc::OperandModifier mod,
                          ValueType type, bool isAtomic) {
  if (mod == dxbc::OperandModifier::None) return expr;
  const std::string wrapped = isAtomic ? expr : ("(" + expr + ")");
  if (type == ValueType::Sint32 || type == ValueType::Uint32) {
    if (mod == dxbc::OperandModifier::Neg) return "(-" + wrapped + ")";
    return expr;
  }
  switch (mod) {
    case dxbc::OperandModifier::Neg:
      return "(-" + wrapped + ")";
    case dxbc::OperandModifier::Abs:
      return "abs(" + expr + ")";
    case dxbc::OperandModifier::AbsNeg:
      return "(-abs(" + expr + "))";
    default:
      return expr;
  }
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
                    : ("(" + relCode + " - " + std::to_string(lowerBound) + "u)");
    } else {
      const uint64_t adj = idx.imm >= lowerBound ? (idx.imm - lowerBound) : 0u;
      idxCode = adj == 0
                    ? relCode
                    : ("(" + relCode + " + " + std::to_string(adj) + "u)");
    }
  }
  if (op.nonUniform) {
    idxCode = "NonUniformResourceIndex(" + idxCode + ")";
  }
  return baseName + "[" + idxCode + "]";
}

static std::string ReadSigFieldLane(const analysis::SigField& f, uint8_t lane,
                                    bool isOutput) {
  std::string base = isOutput ? ("o." + f.fieldName) : f.fieldName;
  if (f.isArray1) base += "[0]";
  if (f.isScalarSysVal || f.laneCount == 1) return base;
  const uint8_t local = static_cast<uint8_t>((lane - f.firstLane) & 3u);
  base.push_back('.');
  base.push_back(LaneChar(local));
  return base;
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
      res.code = FormatImmediateLane(res.immBits[0], res.type, ctx);
      res.isAtomic = (res.code.empty() || res.code[0] != '-');
      return res;
    }
    case dxbc::OperandType::Temp: {
      const auto& pt = ctx.PhaseTypes();
      const int32_t fusedDef = pt.GetFusedDefInst(instIdx, opIdx, srcLane);
      if (fusedDef >= 0) {
        res = FormatFusedComparison(static_cast<uint32_t>(fusedDef), ctx);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::None) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
          res.isAtomic = false;
        }
        return res;
      }
      const StorageBank bank = pt.GetUseBank(instIdx, opIdx, srcLane);
      res.type = BankToValueType(bank);
      res.code = TempLaneExpr(op.Reg(), bank, srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = false;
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
          res.isAtomic = false;
        }
        return res;
      }
      if (const auto* f = ctx.sigs.FindInput(op.Reg(), srcLane)) {
        res.type = f->type;
        res.code = ReadSigFieldLane(*f, srcLane, false);
        // Handle SV_IsFrontFace: DXBC sees 0xFFFFFFFF for front, 0 for back; HLSL bool is true/false.
        if (f->sysVal == dxbc::SystemValue::IsFrontFace) {
          res.type = ValueType::Bool;
          res.isAtomic = true;
          res = Coerce(res, expected == ValueType::Unknown ? ValueType::Uint32 : expected, ctx);
          return res;
        }
      } else {
        res.type = ValueType::Float32;
        res.code = "0.0";
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = false;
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
        res.isAtomic = false;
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
        res.isAtomic = false;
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
        res.isAtomic = false;
      }
      return res;
    }
    case dxbc::OperandType::InputDomainPoint: {
      res.type = ValueType::Float32;
      res.code = std::string("vDomain.") + LaneChar(srcLane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = false;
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
          res.isAtomic = false;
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
        res.isAtomic = false;
      }
      return res;
    }
    case dxbc::OperandType::ConstantBuffer: {
      const uint32_t rangeId = op.Reg();
      const auto* cb = ctx.layout.FindCBuffer(rangeId);
      const std::string cbName = cb ? cb->name : ("cb" + std::to_string(rangeId));
      const uint32_t idxDim = ctx.shader.IsSm51() ? 2u : 1u;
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
        res.isAtomic = false;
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
        res.isAtomic = false;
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
        res.isAtomic = false;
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
      res.code = ReadSysValExpr(op.type, ctx);
      if (!IsScalarSysValOperand(op.type)) {
        res.code.push_back('.');
        res.code.push_back(LaneChar(srcLane));
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = false;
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

  // Fast path for immediate vector literals.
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

  // Fast path: if all masked lanes come from the same Temp bank and aren't fused.
  if (op.type == dxbc::OperandType::Temp) {
    const auto& pt = ctx.PhaseTypes();
    bool sameBank = true;
    bool anyFused = false;
    StorageBank firstBank = StorageBank::Float32;
    bool first = true;
    std::string swiz;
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
      swiz.push_back(LaneChar(sl));
    }
    if (sameBank && !anyFused) {
      TypedExpr res;
      res.type = BankToValueType(firstBank);
      res.lanes = count;
      res.isAtomic = true;
      res.code = TempName(op.Reg(), firstBank) + "." + swiz;
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::None) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
        res.isAtomic = false;
      }
      return res;
    }
  }

  // Fast path for ConstantBuffer / ICB / IndexableTemp multi-lane swizzle.
  if (op.type == dxbc::OperandType::ConstantBuffer ||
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
    TypedExpr res;
    res.type = baseType;
    res.lanes = count;
    res.isAtomic = true;
    res.code = isScalarXt ? base : (base + "." + swiz);
    res = Coerce(res, expected, ctx);
    if (op.modifier != dxbc::OperandModifier::None) {
      res.code = ApplyModifier(res.code, op.modifier, res.type, res.isAtomic);
      res.isAtomic = false;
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
    s += ReadOperandLane(op, c, outType, instIdx, opIdx, ctx).code;
  }
  s.push_back(')');
  TypedExpr res;
  res.type = outType;
  res.lanes = count;
  res.isAtomic = true;
  res.code = std::move(s);
  return res;
}

TypedExpr FormatFusedComparison(uint32_t defInstIdx, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phaseIdx].insts[defInstIdx];
  if (inst.opcode == dxbc::Opcode::CheckAccessFullyMapped) {
    const auto st = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32,
                                    defInstIdx, 1, ctx);
    TypedExpr res;
    res.type = ValueType::Bool;
    res.lanes = 1;
    res.isAtomic = true;
    res.code = "CheckAccessFullyMapped(" + st.code + ")";
    return res;
  }
  const char* opStr = "==";
  ValueType cmpType = ValueType::Float32;
  switch (inst.opcode) {
    case dxbc::Opcode::Eq:
      opStr = "==";
      cmpType = ValueType::Float32;
      break;
    case dxbc::Opcode::Ne:
      opStr = "!=";
      cmpType = ValueType::Float32;
      break;
    case dxbc::Opcode::Ge:
      opStr = ">=";
      cmpType = ValueType::Float32;
      break;
    case dxbc::Opcode::Lt:
      opStr = "<";
      cmpType = ValueType::Float32;
      break;
    case dxbc::Opcode::IEq:
      opStr = "==";
      cmpType = ValueType::Sint32;
      break;
    case dxbc::Opcode::INe:
      opStr = "!=";
      cmpType = ValueType::Sint32;
      break;
    case dxbc::Opcode::IGe:
      opStr = ">=";
      cmpType = ValueType::Sint32;
      break;
    case dxbc::Opcode::ILt:
      opStr = "<";
      cmpType = ValueType::Sint32;
      break;
    case dxbc::Opcode::UGe:
      opStr = ">=";
      cmpType = ValueType::Uint32;
      break;
    case dxbc::Opcode::ULt:
      opStr = "<";
      cmpType = ValueType::Uint32;
      break;
    default:
      break;
  }
  const uint8_t dstLane = static_cast<uint8_t>(
      (inst.operands[0].writeMask & 1) ? 0
      : (inst.operands[0].writeMask & 2) ? 1
      : (inst.operands[0].writeMask & 4) ? 2
                                         : 3);
  const auto lhs =
      ReadOperandLane(inst.operands[1], dstLane, cmpType, defInstIdx, 1, ctx);
  const auto rhs =
      ReadOperandLane(inst.operands[2], dstLane, cmpType, defInstIdx, 2, ctx);
  TypedExpr res;
  res.type = ValueType::Bool;
  res.lanes = 1;
  res.isAtomic = false;
  res.code = WrapParens(lhs) + " " + opStr + " " + WrapParens(rhs);
  return res;
}

void WriteOperand(const dxbc::Operand& dst, const TypedExpr& rhsIn,
                  uint32_t instIdx, uint32_t dstSlot, bool saturate,
                  uint8_t preciseMask, EmitContext& ctx) {
  (void)preciseMask;
  if (dst.type == dxbc::OperandType::Null) return;

  TypedExpr rhs = rhsIn;
  if (saturate && rhs.type == ValueType::Float32) {
    rhs.code = "saturate(" + rhs.code + ")";
    rhs.isAtomic = true;
  }

  switch (dst.type) {
    case dxbc::OperandType::OutputDepth:
      ctx.Line("o.oDepth = " + Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputDepthGreaterEqual:
      ctx.Line("o.oDepthGE = " + Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputDepthLessEqual:
      ctx.Line("o.oDepthLE = " + Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputCoverageMask:
      ctx.Line("o.oMask = " + Coerce(rhs, ValueType::Uint32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputStencilRef:
      ctx.Line("o.oStencilRef = " + Coerce(rhs, ValueType::Uint32, ctx).code + ";");
      return;
    case dxbc::OperandType::Temp: {
      const auto& pt = ctx.PhaseTypes();
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      if (count == 0) return;
      bool sameBank = true;
      StorageBank firstBank = StorageBank::Float32;
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const StorageBank b = pt.GetDefBank(instIdx, dstSlot, c);
        if (first) {
          firstBank = b;
          first = false;
        } else if (b != firstBank) {
          sameBank = false;
        }
      }
      if (sameBank) {
        const ValueType targetType = BankToValueType(firstBank);
        const bool safeBits = (targetType == ValueType::Float32 &&
                               (rhs.type == ValueType::Uint32 ||
                                rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, targetType, ctx, safeBits);
        ctx.Line(TempName(dst.Reg(), firstBank) + "." + MaskSuffix(mask) +
                 " = " + val.code + ";");
        return;
      }
      // Split across heterogeneous banks using a typed temporary to avoid WAR/re-eval.
      const std::string tmpName = "_w";
      ctx.Line("{ " + VectorTypeName(rhs.type, count) + " " + tmpName + " = " +
               rhs.code + ";");
      uint8_t sub = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const StorageBank b = pt.GetDefBank(instIdx, dstSlot, c);
        const ValueType targetType = BankToValueType(b);
        TypedExpr lane;
        lane.type = rhs.type;
        lane.lanes = 1;
        lane.isAtomic = true;
        lane.code = count == 1 ? tmpName : (tmpName + "." + LaneChar(sub));
        const bool safeBits = (targetType == ValueType::Float32 &&
                               (rhs.type == ValueType::Uint32 ||
                                rhs.type == ValueType::Sint32));
        ctx.Line("  " + TempLaneExpr(dst.Reg(), b, c) + " = " +
                 Coerce(lane, targetType, ctx, safeBits).code + ";");
        ++sub;
      }
      ctx.Line("}");
      return;
    }
    case dxbc::OperandType::Output: {
      if (ctx.useRawRegArrays) {
        const std::string idxCode =
            dst.indexDims > 0 ? ReadCBufferIndex(dst, 0u, instIdx, dstSlot, ctx)
                              : std::to_string(dst.Reg());
        const uint32_t reg =
            (dst.indexDims > 0 && dst.indices[0].rep == dxbc::IndexRep::Imm32)
                ? static_cast<uint32_t>(dst.indices[0].imm)
                : 0u;
        const char* arrName = ctx.inHullPatchFunc ? "oPC" : "oRaw";
        const auto& tbl =
            ctx.inHullPatchFunc ? ctx.patchRegTypes : ctx.outputRegTypes;
        const ValueType targetType =
            reg < tbl.size() ? tbl[reg] : ValueType::Float32;
        const bool safeBits = (targetType == ValueType::Float32 &&
                               (rhs.type == ValueType::Uint32 ||
                                rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, targetType, ctx, safeBits);
        ctx.Line(std::string(arrName) + "[" + idxCode + "]." +
                 MaskSuffix(dst.writeMask) + " = " + val.code + ";");
        return;
      }
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      if (count == 0) return;
      // Group consecutive writes into the same output field.
      const analysis::SigField* singleField = nullptr;
      bool allSameField = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const auto* f = ctx.sigs.FindOutput(dst.Reg(), c);
        if (!singleField) {
          singleField = f;
        } else if (f != singleField) {
          allSameField = false;
        }
      }
      if (allSameField && singleField) {
        const ValueType targetType = singleField->type;
        // NEVER wrap integer outputs in asfloatbits; only use asfloatbits when
        // transferring integer bits into a Float32 output!
        const bool safeBits = (targetType == ValueType::Float32 &&
                               (rhs.type == ValueType::Uint32 ||
                                rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, targetType, ctx, safeBits);
        std::string lhs = ctx.returnsStruct ? ("o." + singleField->fieldName)
                                            : singleField->fieldName;
        if (singleField->isArray1) lhs += "[0]";
        if (!singleField->isScalarSysVal && singleField->laneCount > 1) {
          lhs.push_back('.');
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) != 0) {
              lhs.push_back(LaneChar(static_cast<uint8_t>(c - singleField->firstLane)));
            }
          }
        }
        ctx.Line(lhs + " = " + val.code + ";");
        return;
      }
      // Split write across multiple packed output fields.
      const std::string tmpName = "_ow";
      ctx.Line("{ " + VectorTypeName(rhs.type, count) + " " + tmpName + " = " +
               rhs.code + ";");
      uint8_t sub = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
          TypedExpr lane;
          lane.type = rhs.type;
          lane.lanes = 1;
          lane.isAtomic = true;
          lane.code = count == 1 ? tmpName : (tmpName + "." + LaneChar(sub));
          const bool safeBits = (f->type == ValueType::Float32 &&
                                 (rhs.type == ValueType::Uint32 ||
                                  rhs.type == ValueType::Sint32));
          ctx.Line("  " + ReadSigFieldLane(*f, c, ctx.returnsStruct) + " = " +
                   Coerce(lane, f->type, ctx, safeBits).code + ";");
        }
        ++sub;
      }
      ctx.Line("}");
      return;
    }
    case dxbc::OperandType::IndexableTemp: {
      const auto* xt = ctx.layout.FindIndexableTemp(dst.Reg(), ctx.phaseIdx);
      const ValueType targetType = xt ? xt->storageType : ValueType::Float32;
      const std::string rowIdx = ReadCBufferIndex(dst, 1u, instIdx, dstSlot, ctx);
      const bool safeBits = (targetType == ValueType::Float32 &&
                             (rhs.type == ValueType::Uint32 ||
                              rhs.type == ValueType::Sint32));
      const auto val = Coerce(rhs, targetType, ctx, safeBits);
      std::string lhs = "x" + std::to_string(dst.Reg()) + "[" + rowIdx + "]";
      if (!xt || xt->components > 1) {
        lhs += "." + MaskSuffix(dst.writeMask);
      }
      ctx.Line(lhs + " = " + val.code + ";");
      return;
    }
    default:
      return;
  }
}

void WriteOperandVectorSplitSafe(const dxbc::Operand& dst,
                                 const TypedExpr& rhs, uint32_t instIdx,
                                 uint32_t dstSlot, bool saturate,
                                 uint8_t preciseMask, EmitContext& ctx) {
  WriteOperand(dst, rhs, instIdx, dstSlot, saturate, preciseMask, ctx);
}

}  // namespace dxbc2hlsl::emit

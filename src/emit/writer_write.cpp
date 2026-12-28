// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string TempLaneExpr(uint32_t reg, StorageBank bank, uint8_t lane) {
  std::string s = TempName(reg, bank);
  s.push_back('.');
  s.push_back(LaneChar(lane));
  return s;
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

TypedExpr FormatFusedExpr(uint32_t defInstIdx, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phaseIdx].insts[defInstIdx];
  using Op = dxbc::Opcode;

  const uint8_t dstLane = static_cast<uint8_t>(
      (inst.operands[0].writeMask & 1) ? 0
      : (inst.operands[0].writeMask & 2) ? 1
      : (inst.operands[0].writeMask & 4) ? 2
                                         : 3);

  auto finish = [&](TypedExpr res) {
    if (inst.saturate && res.type == ValueType::Float32) {
      res.code = "saturate(" + res.code + ")";
      res.isAtomic = true;
    }
    return res;
  };

  if (analysis::IsComparisonOpcode(inst.opcode)) {
    return FormatFusedComparison(defInstIdx, ctx);
  }

  auto emitBin = [&](const char* opStr, ValueType t, bool maskShift = false) {
    const auto lhs = ReadOperandLane(inst.operands[1], dstLane, t, defInstIdx, 1, ctx);
    const auto rhs = ReadOperandLane(inst.operands[2], dstLane, t, defInstIdx, 2, ctx);
    const bool isMulDiv = (opStr[0] == '*' || opStr[0] == '/') && opStr[1] == '\0';
    const bool isAdd = opStr[0] == '+' && opStr[1] == '\0';
    const ExprPrec lhsMin = isMulDiv ? ExprPrec::Unary
                            : isAdd  ? ExprPrec::MulDiv
                                     : ExprPrec::Atomic;
    ExprPrec resPrec = ExprPrec::Lowest;
    if (isAdd) resPrec = ExprPrec::AddSub;
    else if (opStr[0] == '/' && opStr[1] == '\0') resPrec = ExprPrec::MulDiv;
    std::string rCode;
    if (maskShift) {
      if (rhs.isImmediate) {
        rCode = std::to_string(rhs.immBits[0] & 31u) + "u";
      } else if (t == ValueType::Sint32) {
        rCode = "((uint)" + WrapParens(rhs) + " & 31u)";
      } else {
        rCode = "(" + WrapParens(rhs) + " & 31u)";
      }
    } else if (isMulDiv || isAdd) {
      const bool rhsIsNeg = (rhs.code.size() > 1 && rhs.code[0] == '-') ||
                            (rhs.code.size() > 2 && rhs.code[0] == '(' && rhs.code[1] == '-');
      rCode = (isAdd && rhsIsNeg) ? WrapParens(rhs)
                                  : WrapForPrec(rhs, lhsMin, ctx.mode);
    } else {
      rCode = WrapParens(rhs);
    }
    if (isAdd) {
      auto unwrapNeg = [](const std::string& s, std::string& out) -> bool {
        if (s.size() <= 3 || s[0] != '(' || s[1] != '-' || s.back() != ')') return false;
        int d = 0;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
          if (s[i] == '(') ++d;
          else if (s[i] == ')') --d;
          if (d == 0) return false;
        }
        out = s.substr(2, s.size() - 3);
        return true;
      };
      std::string inner;
      if (inst.operands[2].modifier == dxbc::OperandModifier::Neg &&
          unwrapNeg(rhs.code, inner)) {
        if (rhs.prec >= ExprPrec::MulDiv) {
          inner = StripOuterBalancedParens(inner, ctx.mode);
        }
        return finish({WrapForPrec(lhs, ExprPrec::MulDiv, ctx.mode) + " - " + inner,
                       t, 1, false, false, {}, false, ExprPrec::AddSub});
      }
      if (inst.operands[1].modifier == dxbc::OperandModifier::Neg &&
          inst.operands[2].modifier == dxbc::OperandModifier::None &&
          unwrapNeg(lhs.code, inner)) {
        if (lhs.prec >= ExprPrec::MulDiv) {
          inner = StripOuterBalancedParens(inner, ctx.mode);
        }
        return finish({WrapForPrec(rhs, ExprPrec::MulDiv, ctx.mode) + " - " + inner,
                       t, 1, false, false, {}, false, ExprPrec::AddSub});
      }
      if (rhs.isImmediate && rhs.code.size() > 1 &&
          rhs.code[0] == '-' && rhs.code[1] != '(' && rhs.code != "-0.0" &&
          rhs.code != "-2147483648" && rhs.code.find(',') == std::string::npos) {
        return finish({WrapForPrec(lhs, ExprPrec::MulDiv, ctx.mode) + " - " +
                           rhs.code.substr(1),
                       t, 1, false, false, {}, false, ExprPrec::AddSub});
      }
    }
    return finish({WrapForPrec(lhs, lhsMin, ctx.mode) + " " + opStr + " " + rCode,
                   t, 1, false, false, {}, false, resPrec});
  };
  auto emitFn1 = [&](const char* fn, ValueType st, ValueType dt) {
    const auto a = ReadOperandLane(inst.operands[1], dstLane, st, defInstIdx, 1, ctx);
    return finish({std::string(fn) + "(" + a.code + ")", dt, 1, true, false, {}, false});
  };
  auto emitFn2 = [&](const char* fn, ValueType t) {
    const auto a = ReadOperandLane(inst.operands[1], dstLane, t, defInstIdx, 1, ctx);
    const auto b = ReadOperandLane(inst.operands[2], dstLane, t, defInstIdx, 2, ctx);
    return finish({std::string(fn) + "(" + a.code + ", " + b.code + ")", t, 1, true, false, {}, false});
  };
  auto emitDot = [&](uint8_t dim) {
    const uint8_t rm = static_cast<uint8_t>((1u << dim) - 1u);
    const auto a = ReadOperand(inst.operands[1], rm, ValueType::Float32, defInstIdx, 1, ctx);
    const auto b = ReadOperand(inst.operands[2], rm, ValueType::Float32, defInstIdx, 2, ctx);
    return finish({"dot(" + a.code + ", " + b.code + ")", ValueType::Float32, 1, true, false, {}, false});
  };

  switch (inst.opcode) {
    case Op::Add: return emitBin("+", ValueType::Float32);
    case Op::Mul: return emitBin("*", ValueType::Float32);
    case Op::Div: return emitBin("/", ValueType::Float32);
    case Op::Min: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Float32, defInstIdx, 1, ctx);
      const auto b = ReadOperandLane(inst.operands[2], dstLane, ValueType::Float32, defInstIdx, 2, ctx);
      if (ctx.mode == Mode::Readable) {
        auto trySat = [](const TypedExpr& one, const TypedExpr& mx,
                         std::string& outInner) -> bool {
          if (!one.isImmediate || one.immBits[0] != 0x3F800000u) return false;
          if (mx.code.size() < 10 || !mx.code.starts_with("max(") || mx.code.back() != ')') return false;
          const std::string body = mx.code.substr(4, mx.code.size() - 5);
          int d = 0;
          size_t comma = std::string::npos;
          for (size_t i = 0; i < body.size(); ++i) {
            if (body[i] == '(') ++d;
            else if (body[i] == ')') --d;
            else if (body[i] == ',' && d == 0) { comma = i; break; }
          }
          if (comma == std::string::npos) return false;
          const std::string l = body.substr(0, comma);
          size_t rs = comma + 1;
          while (rs < body.size() && body[rs] == ' ') ++rs;
          const std::string r = body.substr(rs);
          if (r == "0.0") { outInner = l; return true; }
          if (l == "0.0") { outInner = r; return true; }
          return false;
        };
        std::string inner;
        if (trySat(b, a, inner) || trySat(a, b, inner)) {
          return finish({"saturate(" + inner + ")", ValueType::Float32, 1, true, false, {}, false});
        }
      }
      return finish({"min(" + a.code + ", " + b.code + ")", ValueType::Float32, 1, true, false, {}, false});
    }
    case Op::Max: return emitFn2("max", ValueType::Float32);
    case Op::Rcp: return emitFn1("rcp", ValueType::Float32, ValueType::Float32);
    case Op::Rsq: return emitFn1("rsqrt", ValueType::Float32, ValueType::Float32);
    case Op::Sqrt: return emitFn1("sqrt", ValueType::Float32, ValueType::Float32);
    case Op::Exp: return emitFn1("exp2", ValueType::Float32, ValueType::Float32);
    case Op::Log: return emitFn1("log2", ValueType::Float32, ValueType::Float32);
    case Op::Frc: return emitFn1("frac", ValueType::Float32, ValueType::Float32);
    case Op::RoundNe: return emitFn1("round", ValueType::Float32, ValueType::Float32);
    case Op::RoundNi: return emitFn1("floor", ValueType::Float32, ValueType::Float32);
    case Op::RoundPi: return emitFn1("ceil", ValueType::Float32, ValueType::Float32);
    case Op::RoundZ: return emitFn1("trunc", ValueType::Float32, ValueType::Float32);
    case Op::IAdd: {
      const ValueType addT =
          ShouldUseUnsignedIntArith(inst, defInstIdx, 0, 1, 2,
                                    static_cast<uint8_t>(1u << dstLane), ctx)
              ? ValueType::Uint32
              : ValueType::Sint32;
      return emitBin("+", addT);
    }
    case Op::INeg: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Sint32, defInstIdx, 1, ctx);
      return finish({"-" + WrapParens(a), ValueType::Sint32, 1, false, false, {}, false});
    }
    case Op::And: return emitBin("&", ValueType::Uint32);
    case Op::Or: return emitBin("|", ValueType::Uint32);
    case Op::Xor: return emitBin("^", ValueType::Uint32);
    case Op::Not: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Uint32, defInstIdx, 1, ctx);
      return finish({"~" + WrapParens(a), ValueType::Uint32, 1, false, false, {}, false});
    }
    case Op::IShl: return emitBin("<<", ValueType::Uint32, true);
    case Op::UShr: return emitBin(">>", ValueType::Uint32, true);
    case Op::IShr: return emitBin(">>", ValueType::Sint32, true);
    case Op::ItoF: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Sint32, defInstIdx, 1, ctx);
      return finish({"(float)" + WrapParens(a), ValueType::Float32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::UtoF: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Uint32, defInstIdx, 1, ctx);
      return finish({"(float)" + WrapParens(a), ValueType::Float32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::FtoI: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Float32, defInstIdx, 1, ctx);
      return finish({"(int)" + WrapParens(a), ValueType::Sint32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::FtoU: {
      const auto a = ReadOperandLane(inst.operands[1], dstLane, ValueType::Float32, defInstIdx, 1, ctx);
      return finish({"(uint)" + WrapParens(a), ValueType::Uint32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::F16toF32: return emitFn1("f16tof32", ValueType::Uint32, ValueType::Float32);
    case Op::F32toF16: return emitFn1("f32tof16", ValueType::Float32, ValueType::Uint32);
    case Op::Dp2: return emitDot(2);
    case Op::Dp3: return emitDot(3);
    case Op::Dp4: return emitDot(4);
    default: return FormatFusedComparison(defInstIdx, ctx);
  }
}

TypedExpr FormatFusedComparison(uint32_t defInstIdx, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phaseIdx].insts[defInstIdx];
  if (inst.opcode == dxbc::Opcode::CheckAccessFullyMapped) {
    const auto st = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32,
                                    defInstIdx, 1, ctx);
    return {"CheckAccessFullyMapped(" + st.code + ")", ValueType::Bool, 1, true,
            false, {}, false};
  }
  const char* opStr = "==";
  ValueType cmpType = ValueType::Float32;
  switch (inst.opcode) {
    case dxbc::Opcode::Eq: opStr = "=="; cmpType = ValueType::Float32; break;
    case dxbc::Opcode::Ne: opStr = "!="; cmpType = ValueType::Float32; break;
    case dxbc::Opcode::Ge: opStr = ">="; cmpType = ValueType::Float32; break;
    case dxbc::Opcode::Lt: opStr = "<";  cmpType = ValueType::Float32; break;
    case dxbc::Opcode::IEq: opStr = "=="; cmpType = ValueType::Sint32; break;
    case dxbc::Opcode::INe: opStr = "!="; cmpType = ValueType::Sint32; break;
    case dxbc::Opcode::IGe: opStr = ">="; cmpType = ValueType::Sint32; break;
    case dxbc::Opcode::ILt: opStr = "<";  cmpType = ValueType::Sint32; break;
    case dxbc::Opcode::UGe: opStr = ">="; cmpType = ValueType::Uint32; break;
    case dxbc::Opcode::ULt: opStr = "<";  cmpType = ValueType::Uint32; break;
    default: break;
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
  return {WrapForPrec(lhs, ExprPrec::AddSub, ctx.mode) + " " + opStr + " " +
              WrapForPrec(rhs, ExprPrec::AddSub, ctx.mode),
          ValueType::Bool, 1, false, false, {}, false, ExprPrec::Compare};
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
      ctx.Line(std::string(ctx.returnsStruct ? "o.oDepth = " : "oDepth = ") +
               Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputDepthGreaterEqual:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oDepthGE = " : "oDepthGE = ") +
               Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputDepthLessEqual:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oDepthLE = " : "oDepthLE = ") +
               Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputCoverageMask:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oMask = " : "oMask = ") +
               Coerce(rhs, ValueType::Uint32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputStencilRef:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oStencilRef = " : "oStencilRef = ") +
               Coerce(rhs, ValueType::Uint32, ctx).code + ";");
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
        const std::string lhs = (ctx.mode == Mode::Readable && mask == 0xFu)
                                    ? TempName(dst.Reg(), firstBank)
                                    : (TempName(dst.Reg(), firstBank) + "." + MaskSuffix(mask));
        ctx.Line(lhs + " = " +
                 StripOuterBalancedParens(
                     StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) +
                 ";");
        return;
      }
      if (rhs.isImmediate && !saturate) {
        uint8_t sub = 0;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(instIdx, dstSlot, c);
          const ValueType targetType = BankToValueType(b);
          const uint32_t laneBits = rhs.immBits[count == 1 ? 0 : sub];
          const std::string lit =
              FormatImmediateVec(&laneBits, 1, targetType, ctx);
          ctx.Line(TempLaneExpr(dst.Reg(), b, c) + " = " +
                   StripOuterBalancedParens(
                       StripTopLevelNegParens(lit, ctx.mode), ctx.mode) +
                   ";");
          ++sub;
        }
        return;
      }
      const std::string tmpName = "_w";
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(VectorTypeName(rhs.type, count) + " " + tmpName + " = " +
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
        ctx.Line(TempLaneExpr(dst.Reg(), b, c) + " = " +
                 Coerce(lane, targetType, ctx, safeBits).code + ";");
        ++sub;
      }
      ctx.indent--;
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
        const bool safeBits = (targetType == ValueType::Float32 &&
                               (rhs.type == ValueType::Uint32 ||
                                rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, targetType, ctx, safeBits);
        std::string lhs = ctx.returnsStruct ? ("o." + singleField->fieldName)
                                            : singleField->fieldName;
        if (singleField->isArray1) lhs += "[0]";
        if (!singleField->isScalarSysVal && singleField->laneCount > 1) {
          std::string swiz;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) != 0) {
              swiz.push_back(LaneChar(static_cast<uint8_t>(c - singleField->firstLane)));
            }
          }
          if (!(ctx.mode == Mode::Readable &&
                swiz == IdentitySwizzle(singleField->laneCount))) {
            lhs.push_back('.');
            lhs += swiz;
          }
        }
        ctx.Line(lhs + " = " +
                 StripOuterBalancedParens(
                     StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) +
                 ";");
        return;
      }
      const std::string tmpName = "_ow";
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(VectorTypeName(rhs.type, count) + " " + tmpName + " = " +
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
          ctx.Line(ReadSigFieldLane(*f, c, ctx.returnsStruct) + " = " +
                   Coerce(lane, f->type, ctx, safeBits).code + ";");
        }
        ++sub;
      }
      ctx.indent--;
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

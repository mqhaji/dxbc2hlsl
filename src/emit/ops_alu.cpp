// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

std::string EmitAluBinaryOp(const dxbc::Instruction& inst, uint32_t instIdx,
                            const char* opStr, ValueType type, EmitContext& ctx,
                            bool maskShift) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.type == dxbc::OperandType::Temp ||
                               dst.type == dxbc::OperandType::Output ||
                               dst.type == dxbc::OperandType::IndexableTemp
                           ? (dst.writeMask & 0xFu)
                           : 1u;
  const bool isMulDiv = (opStr[0] == '*' || opStr[0] == '/') && opStr[1] == '\0';
  const bool isAdd = opStr[0] == '+' && opStr[1] == '\0';
  const uint8_t firstLane = FirstMaskLane(mask);
  uint8_t dummyLane = 0;
  const bool allowSplat = (ctx.mode == Mode::Readable && !maskShift &&
                           (isMulDiv || isAdd) && MaskLaneCount(mask) > 1);
  const bool aSplat = allowSplat && IsSplattedScalarOperand(inst.operands[1], mask, dummyLane);
  const bool bSplat = allowSplat && IsSplattedScalarOperand(inst.operands[2], mask, dummyLane);
  const auto a = (aSplat && !bSplat)
                     ? ReadOperandLane(inst.operands[1], firstLane, type, instIdx, 1, ctx)
                     : ReadOperand(inst.operands[1], mask, type, instIdx, 1, ctx);
  const auto b = (bSplat && !aSplat)
                     ? ReadOperandLane(inst.operands[2], firstLane, type, instIdx, 2, ctx)
                     : ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
  const ExprPrec opMin = isMulDiv ? ExprPrec::Unary
                         : isAdd  ? ExprPrec::MulDiv
                                  : ExprPrec::Atomic;
  std::string bCode;
  if (maskShift) {
    bool allSameImm = b.isImmediate;
    for (uint8_t k = 1; k < b.lanes && allSameImm; ++k) {
      if (b.immBits[k] != b.immBits[0]) allSameImm = false;
    }
    if (allSameImm) {
      bCode = std::to_string(b.immBits[0] & 31u) + "u";
    } else if (type == ValueType::Sint32) {
      bCode = "((uint)" + WrapParens(b) + " & 31u)";
    } else {
      bCode = "(" + WrapParens(b) + " & 31u)";
    }
  } else if (isMulDiv || isAdd) {
    const bool bIsNeg = (b.code.size() > 1 && b.code[0] == '-') ||
                        (b.code.size() > 2 && b.code[0] == '(' && b.code[1] == '-');
    bCode = (isAdd && bIsNeg) ? WrapParens(b)
                              : WrapForPrec(b, opMin, ctx.mode);
  } else {
    bCode = WrapParens(b);
  }
  if (isAdd) {
    auto unwrapNegParen = [](const std::string& s, std::string& out) -> bool {
      if (s.size() <= 3 || s[0] != '(' || s[1] != '-' || s.back() != ')') {
        return false;
      }
      int depth = 0;
      for (size_t i = 0; i + 1 < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        else if (s[i] == ')') --depth;
        if (depth == 0) return false;
      }
      out = s.substr(2, s.size() - 3);
      return true;
    };
    std::string inner;
    const auto isNegOrAbsNeg = [](dxbc::OperandModifier m) {
      return m == dxbc::OperandModifier::Neg ||
             m == dxbc::OperandModifier::AbsNeg;
    };
    if (isNegOrAbsNeg(inst.operands[2].modifier) &&
        unwrapNegParen(b.code, inner)) {
      if (inst.operands[2].modifier == dxbc::OperandModifier::Neg &&
          b.prec >= ExprPrec::MulDiv) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      return WrapForPrec(a, ExprPrec::MulDiv, ctx.mode) + " - " + inner;
    }
    if (ctx.mode == Mode::Readable &&
        isNegOrAbsNeg(inst.operands[1].modifier) &&
        inst.operands[2].modifier == dxbc::OperandModifier::None &&
        unwrapNegParen(a.code, inner)) {
      if (inst.operands[1].modifier == dxbc::OperandModifier::Neg &&
          a.prec >= ExprPrec::MulDiv) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      return WrapForPrec(b, ExprPrec::MulDiv, ctx.mode) + " - " + inner;
    }
    if (ctx.mode == Mode::Readable && b.isImmediate &&
        b.code.size() > 1 && b.code[0] == '-' && b.code[1] != '(' &&
        b.code != "-0.0" && b.code != "-2147483648" &&
        b.code.find(',') == std::string::npos) {
      return WrapForPrec(a, ExprPrec::MulDiv, ctx.mode) + " - " + b.code.substr(1);
    }
  }
  return WrapForPrec(a, opMin, ctx.mode) + " " + opStr + " " + bCode;
}

bool TryEmitAluCompoundBinary(const dxbc::Instruction& inst, uint32_t instIdx,
                              const char* compoundOp, const char* plainOp,
                              ValueType type, EmitContext& ctx,
                              bool maskShift) {
  if (ctx.mode != Mode::Readable || inst.saturate) return false;
  const auto& dst = inst.operands[0];
  const auto& srcA = inst.operands[1];
  if (dst.type != dxbc::OperandType::Temp ||
      srcA.type != dxbc::OperandType::Temp ||
      dst.Reg() != srcA.Reg() ||
      srcA.modifier != dxbc::OperandModifier::None) {
    return false;
  }
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  if (count == 0) return false;
  const auto& pt = ctx.PhaseTypes();
  StorageBank firstBank = StorageBank::Float32;
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    if (srcA.SourceLane(c) != c) return false;
    if (pt.GetFusedDefInst(instIdx, 1, c) >= 0) return false;
    const StorageBank db = pt.GetDefBank(instIdx, 0, c);
    const StorageBank ub = pt.GetUseBank(instIdx, 1, c);
    if (db != ub) return false;
    if (first) {
      firstBank = db;
      first = false;
    } else if (db != firstBank) {
      return false;
    }
  }
  if (BankToValueType(firstBank) != type) return false;

  const std::string lhs = (mask == 0xFu)
                              ? TempName(dst.Reg(), firstBank)
                              : (TempName(dst.Reg(), firstBank) + "." + MaskSuffix(mask));
  uint8_t dummyLane = 0;
  const bool bSplat = (ctx.mode == Mode::Readable && !maskShift && count > 1 &&
                       IsSplattedScalarOperand(inst.operands[2], mask, dummyLane));
  const auto b = bSplat
                     ? ReadOperandLane(inst.operands[2], FirstMaskLane(mask), type, instIdx, 2, ctx)
                     : ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
  std::string bCode;
  if (maskShift) {
    bool allSameImm = b.isImmediate;
    for (uint8_t k = 1; k < b.lanes && allSameImm; ++k) {
      if (b.immBits[k] != b.immBits[0]) allSameImm = false;
    }
    if (allSameImm) {
      bCode = std::to_string(b.immBits[0] & 31u) + "u";
    } else if (type == ValueType::Sint32) {
      bCode = "(uint)" + WrapParens(b) + " & 31u";
    } else {
      bCode = WrapParens(b) + " & 31u";
    }
  } else {
    bCode = b.code;
  }
  if (plainOp[0] == '+' && plainOp[1] == '\0') {
    if (inst.operands[2].modifier == dxbc::OperandModifier::Neg &&
        b.code.size() > 3 && b.code[0] == '(' && b.code[1] == '-' &&
        b.code.back() == ')') {
      int depth = 0;
      bool wraps = true;
      for (size_t i = 0; i + 1 < b.code.size(); ++i) {
        if (b.code[i] == '(') ++depth;
        else if (b.code[i] == ')') --depth;
        if (depth == 0) { wraps = false; break; }
      }
      if (wraps) {
        ctx.Line(lhs + " -= " + b.code.substr(2, b.code.size() - 3) + ";");
        return true;
      }
    }
    if (b.isImmediate && b.code.size() > 1 &&
        b.code[0] == '-' && b.code[1] != '(' && b.code != "-0.0" &&
        b.code != "-2147483648" && b.code.find(',') == std::string::npos) {
      ctx.Line(lhs + " -= " + b.code.substr(1) + ";");
      return true;
    }
  }
  ctx.Line(lhs + " " + compoundOp + " " + bCode + ";");
  return true;
}

bool EmitAluCall1(const dxbc::Instruction& inst, uint32_t instIdx,
                  const char* fn, ValueType srcType, ValueType dstType,
                  EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, srcType, instIdx, 1, ctx);
  TypedExpr res;
  res.type = dstType;
  res.lanes = MaskLaneCount(mask);
  res.isAtomic = true;
  res.code = std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

bool EmitAluCall2(const dxbc::Instruction& inst, uint32_t instIdx,
                  const char* fn, ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, instIdx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
  TypedExpr res;
  res.type = type;
  res.lanes = MaskLaneCount(mask);
  res.isAtomic = true;
  res.code = std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) +
             ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")";
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

ValueType MinPrecToValueType(dxbc::MinPrecision mp, ValueType fallback) {
  switch (mp) {
    case dxbc::MinPrecision::Float16:
    case dxbc::MinPrecision::Float2_8:
      return ValueType::Min16Float;
    case dxbc::MinPrecision::Sint16:
      return ValueType::Min16Int;
    case dxbc::MinPrecision::Uint16:
      return ValueType::Min16Uint;
    default:
      return fallback;
  }
}

namespace {

bool EmitMinCall(const dxbc::Instruction& inst, uint32_t instIdx,
                 ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, instIdx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
  if (ctx.mode == Mode::Readable && type == ValueType::Float32) {
    auto trySaturate = [](const TypedExpr& one, const TypedExpr& mx,
                          std::string& outInner) -> bool {
      if (!one.isImmediate || one.lanes != 1 || one.immBits[0] != 0x3F800000u) {
        return false;
      }
      if (mx.code.size() < 10 || !mx.code.starts_with("max(") ||
          mx.code.back() != ')') {
        return false;
      }
      const std::string body = mx.code.substr(4, mx.code.size() - 5);
      int depth = 0;
      size_t comma = std::string::npos;
      for (size_t i = 0; i < body.size(); ++i) {
        if (body[i] == '(') ++depth;
        else if (body[i] == ')') --depth;
        else if (body[i] == ',' && depth == 0) {
          comma = i;
          break;
        }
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
    if (trySaturate(b, a, inner) || trySaturate(a, b, inner)) {
      TypedExpr res{"saturate(" + StripTopLevelNegParens(inner, ctx.mode) + ")",
                    type, MaskLaneCount(mask), true, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
  }
  TypedExpr res{"min(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " +
                    StripTopLevelNegParens(b.code, ctx.mode) + ")",
                type, MaskLaneCount(mask), true, false, {}, false};
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

bool EmitDot(const dxbc::Instruction& inst, uint32_t instIdx, uint8_t dim,
             EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t readMask = static_cast<uint8_t>((1u << dim) - 1u);
  const auto a =
      ReadOperand(inst.operands[1], readMask, ValueType::Float32, instIdx, 1, ctx);
  const auto b =
      ReadOperand(inst.operands[2], readMask, ValueType::Float32, instIdx, 2, ctx);
  TypedExpr res{"dot(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " +
                    StripTopLevelNegParens(b.code, ctx.mode) + ")",
                ValueType::Float32, MaskLaneCount(dst.writeMask & 0xFu), true,
                false, {}, false};
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

}  // namespace

bool EmitAluInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType fType = MinPrecToValueType(dst.minPrecision, ValueType::Float32);

  switch (inst.opcode) {
    case Op::Mov: {
      if (ctx.mode == Mode::Readable && !inst.saturate &&
          inst.preciseMask == 0 && dst.type == dxbc::OperandType::Temp &&
          inst.operands[1].type == dxbc::OperandType::Temp &&
          dst.Reg() == inst.operands[1].Reg() &&
          inst.operands[1].modifier == dxbc::OperandModifier::None &&
          dst.minPrecision == dxbc::MinPrecision::Default &&
          inst.operands[1].minPrecision == dxbc::MinPrecision::Default &&
          count > 0) {
        const auto& pt = ctx.PhaseTypes();
        bool allNoOp = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (inst.operands[1].SourceLane(c) != c ||
              pt.GetFusedDefInst(instIdx, 1, c) >= 0 ||
              pt.GetDefBank(instIdx, 0, c) != pt.GetUseBank(instIdx, 1, c)) {
            allNoOp = false;
            break;
          }
        }
        if (allNoOp) return true;
      }
      if (dst.minPrecision != dxbc::MinPrecision::Default ||
          inst.operands[1].minPrecision != dxbc::MinPrecision::Default) {
        const ValueType srcT =
            MinPrecToValueType(inst.operands[1].minPrecision,
                               dst.minPrecision == dxbc::MinPrecision::Sint16
                                   ? ValueType::Sint32
                               : dst.minPrecision == dxbc::MinPrecision::Uint16
                                   ? ValueType::Uint32
                                   : ValueType::Float32);
        const ValueType dstT = MinPrecToValueType(dst.minPrecision, srcT);
        auto src = ReadOperand(inst.operands[1], mask, srcT, instIdx, 1, ctx);
        if (dst.minPrecision == dxbc::MinPrecision::Default) {
          const ValueType wideT =
              srcT == ValueType::Min16Int ? ValueType::Sint32
              : srcT == ValueType::Min16Uint ? ValueType::Uint32
                                             : ValueType::Float32;
          src = Coerce(src, wideT, ctx);
        } else {
          src = Coerce(src, dstT, ctx);
        }
        WriteOperand(dst, src, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        return true;
      }
      ValueType readType = ValueType::Unknown;
      bool mixedTempBanks = false;
      if (dst.type == dxbc::OperandType::Temp && count > 0) {
        const auto& pt = ctx.PhaseTypes();
        StorageBank firstBank = StorageBank::Float32;
        bool same = true;
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(instIdx, 0, c);
          if (first) { firstBank = b; first = false; }
          else if (b != firstBank) same = false;
        }
        if (same) {
          readType = BankToValueType(firstBank);
        } else {
          mixedTempBanks = true;
          if (!inst.saturate &&
              inst.operands[1].modifier == dxbc::OperandModifier::None) {
            readType = ValueType::Uint32;
          }
        }
      } else if (dst.type == dxbc::OperandType::Output) {
        bool firstOut = true;
        bool mixedOutTypes = false;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
            if (firstOut) {
              readType = f->type;
              firstOut = false;
            } else if (f->type != readType) {
              mixedOutTypes = true;
            }
          }
        }
        if (mixedOutTypes && !inst.saturate &&
            inst.operands[1].modifier == dxbc::OperandModifier::None) {
          readType = ValueType::Uint32;
        }
      } else if (dst.type == dxbc::OperandType::OutputDepth ||
                 dst.type == dxbc::OperandType::OutputDepthGreaterEqual ||
                 dst.type == dxbc::OperandType::OutputDepthLessEqual) {
        readType = ValueType::Float32;
      } else if (dst.type == dxbc::OperandType::OutputCoverageMask ||
                 dst.type == dxbc::OperandType::OutputStencilRef) {
        readType = ValueType::Uint32;
      } else if (dst.type == dxbc::OperandType::IndexableTemp) {
        if (const auto* xt = ctx.layout.FindIndexableTemp(dst.Reg(), ctx.phaseIdx)) {
          readType = xt->storageType;
        }
      }
      if (readType == ValueType::Unknown) readType = ValueType::Float32;
      if (inst.operands[1].modifier == dxbc::OperandModifier::Abs ||
          inst.operands[1].modifier == dxbc::OperandModifier::AbsNeg) {
        readType = ValueType::Float32;
      }
      if (mixedTempBanks && !inst.saturate &&
          inst.operands[1].type == dxbc::OperandType::Immediate32 &&
          inst.operands[1].modifier == dxbc::OperandModifier::None) {
        const auto& pt = ctx.PhaseTypes();
        const auto& srcOp = inst.operands[1];
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(instIdx, 0, c);
          const ValueType laneT = BankToValueType(b);
          const uint32_t laneBits = srcOp.imm32[srcOp.SourceLane(c)];
          const std::string lit = FormatImmediateVec(&laneBits, 1, laneT, ctx);
          ctx.Line(TempName(dst.Reg(), b) + "." + LaneChar(c) + " = " +
                   StripTopLevelNegParens(lit, ctx.mode) + ";");
        }
        return true;
      }
      const auto src = ReadOperand(inst.operands[1], mask, readType, instIdx, 1, ctx);
      WriteOperand(dst, src, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::MovC: {
      const auto& pt = ctx.PhaseTypes();
      ValueType dataType = MinPrecToValueType(dst.minPrecision, ValueType::Float32);
      const bool aIsFloatMod =
          inst.operands[2].modifier == dxbc::OperandModifier::Abs ||
          inst.operands[2].modifier == dxbc::OperandModifier::AbsNeg;
      const bool bIsFloatMod =
          inst.operands[3].modifier == dxbc::OperandModifier::Abs ||
          inst.operands[3].modifier == dxbc::OperandModifier::AbsNeg;
      if (dst.minPrecision == dxbc::MinPrecision::Default && count > 0) {
        bool first = true;
        bool mixedDstTypes = false;
        if (dst.type == dxbc::OperandType::Temp) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const ValueType lt = BankToValueType(pt.GetDefBank(instIdx, 0, c));
            if (first) { dataType = lt; first = false; }
            else if (lt != dataType) mixedDstTypes = true;
          }
        } else if (dst.type == dxbc::OperandType::Output) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
              if (first) { dataType = f->type; first = false; }
              else if (f->type != dataType) mixedDstTypes = true;
            }
          }
        }
        if (mixedDstTypes && !inst.saturate && !aIsFloatMod && !bIsFloatMod &&
            inst.operands[2].modifier == dxbc::OperandModifier::None &&
            inst.operands[3].modifier == dxbc::OperandModifier::None) {
          dataType = ValueType::Uint32;
        }
      }
      const auto cond = ReadOperand(inst.operands[1], mask, ValueType::Bool,
                                    instIdx, 1, ctx,
                                    inst.operands[1].selMode ==
                                        dxbc::OperandSelectionMode::Select1);
      const ValueType aReadT = aIsFloatMod ? ValueType::Float32 : dataType;
      const ValueType bReadT = bIsFloatMod ? ValueType::Float32 : dataType;
      const bool coerceToF = (aIsFloatMod || bIsFloatMod);
      const ValueType armType = coerceToF ? ValueType::Float32 : dataType;
      const auto a = Coerce(ReadOperand(inst.operands[2], mask, aReadT, instIdx, 2, ctx),
                            armType, ctx);
      const auto b = Coerce(ReadOperand(inst.operands[3], mask, bReadT, instIdx, 3, ctx),
                            armType, ctx);
      auto wrapArm = [&](const TypedExpr& e) -> std::string {
        if (ctx.mode == Mode::Readable) {
          std::string s = WrapForPrec(e, ExprPrec::Unary, ctx.mode);
          if (s.find('?') == std::string::npos) {
            s = StripTopLevelNegParens(s, ctx.mode);
          }
          return s;
        }
        return WrapParens(e);
      };
      TypedExpr res{WrapParens(cond) + " ? " + wrapArm(a) + " : " + wrapArm(b),
                    armType, count, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::SwapC: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const auto cond = ReadOperand(inst.operands[2], mask, ValueType::Bool,
                                    instIdx, 2, ctx);
      const auto a = ReadOperand(inst.operands[3], mask, ValueType::Uint32, instIdx, 3, ctx);
      const auto b = ReadOperand(inst.operands[4], mask, ValueType::Uint32, instIdx, 4, ctx);
      const std::string vt = VectorTypeName(ValueType::Uint32, count);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(vt + " _sa = " + StripTopLevelNegParens(a.code, ctx.mode) + ";");
      ctx.Line(vt + " _sb = " + StripTopLevelNegParens(b.code, ctx.mode) + ";");
      ctx.Line(VectorTypeName(ValueType::Bool, count) + " _sc = " + cond.code + ";");
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_sc ? _sb : _sa", ValueType::Uint32, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        WriteOperand(d1, {"_sc ? _sa : _sb", ValueType::Uint32, count, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::Add:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "+=", "+", fType, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "+", fType, ctx), fType, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Mul:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "*=", "*", fType, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "*", fType, ctx), fType, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Div:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "/=", "/", fType, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "/", fType, ctx), fType, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Mad: {
      const uint8_t firstLane = FirstMaskLane(mask);
      uint8_t dummyLane = 0;
      const bool aSplat = ctx.mode == Mode::Readable && count > 1 &&
                          IsSplattedScalarOperand(inst.operands[1], mask, dummyLane);
      const bool bSplat = ctx.mode == Mode::Readable && count > 1 &&
                          IsSplattedScalarOperand(inst.operands[2], mask, dummyLane);
      const bool cSplat = ctx.mode == Mode::Readable && count > 1 &&
                          IsSplattedScalarOperand(inst.operands[3], mask, dummyLane);
      const bool keepVec = !(aSplat && bSplat && cSplat);
      const auto a = (keepVec && aSplat)
                         ? ReadOperandLane(inst.operands[1], firstLane, fType, instIdx, 1, ctx)
                         : ReadOperand(inst.operands[1], mask, fType, instIdx, 1, ctx);
      const auto b = (keepVec && bSplat)
                         ? ReadOperandLane(inst.operands[2], firstLane, fType, instIdx, 2, ctx)
                         : ReadOperand(inst.operands[2], mask, fType, instIdx, 2, ctx);
      const auto c = (keepVec && cSplat)
                         ? ReadOperandLane(inst.operands[3], firstLane, fType, instIdx, 3, ctx)
                         : ReadOperand(inst.operands[3], mask, fType, instIdx, 3, ctx);
      const std::string call =
          "mad(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " +
          StripTopLevelNegParens(b.code, ctx.mode) + ", " +
          StripTopLevelNegParens(c.code, ctx.mode) + ")";
      if (fType == ValueType::Float32 &&
          dst.type != dxbc::OperandType::Null &&
          ctx.PhaseTypes().MadNeedsPrecise(instIdx)) {
        const std::string vt = VectorTypeName(fType, count);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("precise " + vt + " _m = " + call + ";");
        WriteOperand(dst, {"_m", fType, count, true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, fType, count, true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }
    case Op::Dp2: return EmitDot(inst, instIdx, 2, ctx);
    case Op::Dp3: return EmitDot(inst, instIdx, 3, ctx);
    case Op::Dp4: return EmitDot(inst, instIdx, 4, ctx);
    case Op::Min: return EmitMinCall(inst, instIdx, fType, ctx);
    case Op::Max: return EmitAluCall2(inst, instIdx, "max", fType, ctx);
    case Op::Rcp: return EmitAluCall1(inst, instIdx, "rcp", fType, fType, ctx);
    case Op::Rsq: return EmitAluCall1(inst, instIdx, "rsqrt", fType, fType, ctx);
    case Op::Sqrt: return EmitAluCall1(inst, instIdx, "sqrt", fType, fType, ctx);
    case Op::Exp: return EmitAluCall1(inst, instIdx, "exp2", fType, fType, ctx);
    case Op::Log: return EmitAluCall1(inst, instIdx, "log2", fType, fType, ctx);
    case Op::Frc: return EmitAluCall1(inst, instIdx, "frac", fType, fType, ctx);
    case Op::RoundNe: return EmitAluCall1(inst, instIdx, "round", fType, fType, ctx);
    case Op::RoundNi: return EmitAluCall1(inst, instIdx, "floor", fType, fType, ctx);
    case Op::RoundPi: return EmitAluCall1(inst, instIdx, "ceil", fType, fType, ctx);
    case Op::RoundZ: return EmitAluCall1(inst, instIdx, "trunc", fType, fType, ctx);
    case Op::DerivRtx:
      return EmitAluCall1(inst, instIdx, ctx.shader.major < 5 ? "ddx" : "ddx_coarse", fType, fType, ctx);
    case Op::DerivRtxCoarse:
      return EmitAluCall1(inst, instIdx, "ddx_coarse", fType, fType, ctx);
    case Op::DerivRtxFine:
      return EmitAluCall1(inst, instIdx, "ddx_fine", fType, fType, ctx);
    case Op::DerivRty:
      return EmitAluCall1(inst, instIdx, ctx.shader.major < 5 ? "ddy" : "ddy_coarse", fType, fType, ctx);
    case Op::DerivRtyCoarse:
      return EmitAluCall1(inst, instIdx, "ddy_coarse", fType, fType, ctx);
    case Op::DerivRtyFine:
      return EmitAluCall1(inst, instIdx, "ddy_fine", fType, fType, ctx);

    case Op::SinCos: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.writeMask & 0xFu) : (d1.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto x = ReadOperand(inst.operands[2], m, ValueType::Float32, instIdx, 2, ctx);
      const std::string xCode = StripTopLevelNegParens(x.code, ctx.mode);
      if (d0.type != dxbc::OperandType::Null && d1.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::Float32, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _sc_s, _sc_c;");
        ctx.Line("sincos(" + xCode + ", _sc_s, _sc_c);");
        WriteOperand(d0, {"_sc_s", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        WriteOperand(d1, {"_sc_c", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 1, inst.saturate, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"sin(" + xCode + ")", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      } else if (d1.type != dxbc::OperandType::Null) {
        WriteOperand(d1, {"cos(" + xCode + ")", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 1, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::F16toF32:
      return EmitAluCall1(inst, instIdx, "f16tof32", ValueType::Uint32, ValueType::Float32, ctx);
    case Op::F32toF16:
      return EmitAluCall1(inst, instIdx, "f32tof16", ValueType::Float32, ValueType::Uint32, ctx);
    case Op::ItoF: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Sint32, instIdx, 1, ctx);
      WriteOperand(dst, {"(float" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Float32, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
    case Op::UtoF: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
      WriteOperand(dst, {"(float" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Float32, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
    case Op::FtoI: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Float32, instIdx, 1, ctx);
      WriteOperand(dst, {"(int" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Sint32, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FtoU: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Float32, instIdx, 1, ctx);
      WriteOperand(dst, {"(uint" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Uint32, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::Eq:
    case Op::Ne:
    case Op::Ge:
    case Op::Lt:
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
    case Op::UGe:
    case Op::ULt: {
      const char* opStr = "==";
      ValueType cmpType = ValueType::Float32;
      switch (inst.opcode) {
        case Op::Eq: opStr = "=="; cmpType = ValueType::Float32; break;
        case Op::Ne: opStr = "!="; cmpType = ValueType::Float32; break;
        case Op::Ge: opStr = ">="; cmpType = ValueType::Float32; break;
        case Op::Lt: opStr = "<";  cmpType = ValueType::Float32; break;
        case Op::IEq: opStr = "=="; cmpType = ValueType::Sint32; break;
        case Op::INe: opStr = "!="; cmpType = ValueType::Sint32; break;
        case Op::IGe: opStr = ">="; cmpType = ValueType::Sint32; break;
        case Op::ILt: opStr = "<";  cmpType = ValueType::Sint32; break;
        case Op::UGe: opStr = ">="; cmpType = ValueType::Uint32; break;
        case Op::ULt: opStr = "<";  cmpType = ValueType::Uint32; break;
        default: break;
      }
      const auto cmpMp = inst.operands[1].minPrecision != dxbc::MinPrecision::Default
                             ? inst.operands[1].minPrecision
                             : inst.operands[2].minPrecision;
      cmpType = MinPrecToValueType(cmpMp, cmpType);
      const auto a = ReadOperand(inst.operands[1], mask, cmpType, instIdx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, cmpType, instIdx, 2, ctx);
      TypedExpr res{WrapForPrec(a, ExprPrec::AddSub, ctx.mode) + " " + opStr +
                        " " + WrapForPrec(b, ExprPrec::AddSub, ctx.mode),
                    ValueType::Bool, count, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::CheckAccessFullyMapped: {
      const auto st =
          ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
      TypedExpr res{"CheckAccessFullyMapped(" + st.code + ")",
                    ValueType::Bool, count, true, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    default:
      return EmitIntAluInst(inst, instIdx, ctx);
  }
}

}  // namespace dxbc2hlsl::emit

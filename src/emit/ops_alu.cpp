#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string EmitBinaryOp(const dxbc::Instruction& inst, uint32_t instIdx,
                         const char* opStr, ValueType type, EmitContext& ctx,
                         bool maskShift = false) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.type == dxbc::OperandType::Temp ||
                               dst.type == dxbc::OperandType::Output ||
                               dst.type == dxbc::OperandType::IndexableTemp
                           ? (dst.writeMask & 0xFu)
                           : 1u;
  const auto a = ReadOperand(inst.operands[1], mask, type, instIdx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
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
  } else {
    bCode = WrapParens(b);
  }
  if (opStr[0] == '+' && opStr[1] == '\0') {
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
    if (inst.operands[2].modifier == dxbc::OperandModifier::Neg &&
        unwrapNegParen(b.code, inner)) {
      return WrapParens(a) + " - " + inner;
    }
    if (ctx.mode == Mode::Readable &&
        inst.operands[1].modifier == dxbc::OperandModifier::Neg &&
        inst.operands[2].modifier == dxbc::OperandModifier::None &&
        unwrapNegParen(a.code, inner)) {
      return WrapParens(b) + " - " + inner;
    }
    if (ctx.mode == Mode::Readable && b.isImmediate &&
        b.code.size() > 1 && b.code[0] == '-' && b.code[1] != '(' &&
        b.code != "-0.0" && b.code != "-2147483648" &&
        b.code.find(',') == std::string::npos) {
      return WrapParens(a) + " - " + b.code.substr(1);
    }
  }
  return WrapParens(a) + " " + opStr + " " + bCode;
}

bool TryEmitCompoundBinary(const dxbc::Instruction& inst, uint32_t instIdx,
                           const char* compoundOp, const char* plainOp,
                           ValueType type, EmitContext& ctx,
                           bool maskShift = false) {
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
  const auto b = ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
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
      if (r == "0.0") {
        outInner = l;
        return true;
      }
      if (l == "0.0") {
        outInner = r;
        return true;
      }
      return false;
    };
    std::string inner;
    if (trySaturate(b, a, inner) || trySaturate(a, b, inner)) {
      TypedExpr res{"saturate(" + inner + ")", type, MaskLaneCount(mask), true,
                    false, {}, false};
      WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
  }
  TypedExpr res{"min(" + a.code + ", " + b.code + ")", type,
                MaskLaneCount(mask), true, false, {}, false};
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

bool EmitCall1(const dxbc::Instruction& inst, uint32_t instIdx,
               const char* fn, ValueType srcType, ValueType dstType,
               EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, srcType, instIdx, 1, ctx);
  TypedExpr res;
  res.type = dstType;
  res.lanes = MaskLaneCount(mask);
  res.isAtomic = true;
  res.code = std::string(fn) + "(" + a.code + ")";
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

bool EmitCall2(const dxbc::Instruction& inst, uint32_t instIdx,
               const char* fn, ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, instIdx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, instIdx, 2, ctx);
  TypedExpr res;
  res.type = type;
  res.lanes = MaskLaneCount(mask);
  res.isAtomic = true;
  res.code = std::string(fn) + "(" + a.code + ", " + b.code + ")";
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
  TypedExpr res;
  res.type = ValueType::Float32;
  res.lanes = MaskLaneCount(dst.writeMask & 0xFu);
  res.isAtomic = true;
  res.code = "dot(" + a.code + ", " + b.code + ")";
  WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

}  // namespace

static ValueType MinPrecToValueType(dxbc::MinPrecision mp, ValueType fallback) {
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

bool EmitAluInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType fType = MinPrecToValueType(dst.minPrecision, ValueType::Float32);
  const ValueType sType = MinPrecToValueType(dst.minPrecision, ValueType::Sint32);
  const ValueType uType = MinPrecToValueType(dst.minPrecision, ValueType::Uint32);

  switch (inst.opcode) {
    case Op::Mov: {
      // Skip provably no-op self-moves (r0.xy = r0.xy;) in Mode::Readable.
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
      // Handle min16 precision narrowing/widening cleanly.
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
          // Widening min16* -> def32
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
      // Determine desired read type matching destination storage to avoid
      // redundant asuint/asfloat casts on pure moves!
      ValueType readType = ValueType::Unknown;
      if (dst.type == dxbc::OperandType::Temp && count > 0) {
        const auto& pt = ctx.PhaseTypes();
        StorageBank firstBank = StorageBank::Float32;
        bool same = true;
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(instIdx, 0, c);
          if (first) {
            firstBank = b;
            first = false;
          } else if (b != firstBank) {
            same = false;
          }
        }
        if (same) readType = BankToValueType(firstBank);
      } else if (dst.type == dxbc::OperandType::Output) {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) != 0) {
            if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
              readType = f->type;
            }
            break;
          }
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
      const auto src = ReadOperand(inst.operands[1], mask, readType, instIdx, 1, ctx);
      WriteOperand(dst, src, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::MovC: {
      const auto& pt = ctx.PhaseTypes();
      ValueType dataType = MinPrecToValueType(dst.minPrecision, ValueType::Float32);
      if (dst.minPrecision == dxbc::MinPrecision::Default &&
          dst.type == dxbc::OperandType::Temp && count > 0) {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) != 0) {
            dataType = BankToValueType(pt.GetDefBank(instIdx, 0, c));
            break;
          }
        }
      } else if (dst.type == dxbc::OperandType::Output) {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) != 0) {
            if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
              dataType = f->type;
            }
            break;
          }
        }
      }
      const auto cond = ReadOperand(inst.operands[1], mask, ValueType::Bool,
                                    instIdx, 1, ctx,
                                    inst.operands[1].selMode ==
                                        dxbc::OperandSelectionMode::Select1);
      const auto a = ReadOperand(inst.operands[2], mask, dataType, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], mask, dataType, instIdx, 3, ctx);
      TypedExpr res;
      res.type = dataType;
      res.lanes = count;
      res.isAtomic = false;
      res.code = WrapParens(cond) + " ? " + WrapParens(a) + " : " + WrapParens(b);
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
      ctx.Line("{ " + vt + " _sa = " + a.code + "; " + vt + " _sb = " + b.code + ";");
      ctx.Line("  " + VectorTypeName(ValueType::Bool, count) + " _sc = " + cond.code + ";");
      ctx.indent++;
      if (d0.type != dxbc::OperandType::Null) {
        TypedExpr r0{"_sc ? _sb : _sa", ValueType::Uint32, count, false, false, {}, false};
        WriteOperand(d0, r0, instIdx, 0, false, inst.preciseMask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        TypedExpr r1{"_sc ? _sa : _sb", ValueType::Uint32, count, false, false, {}, false};
        WriteOperand(d1, r1, instIdx, 1, false, inst.preciseMask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    // Float binary / ternary ops (precision-aware for min16float)
    case Op::Add:
      if (!TryEmitCompoundBinary(inst, instIdx, "+=", "+", fType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "+", fType, ctx), fType, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Mul:
      if (!TryEmitCompoundBinary(inst, instIdx, "*=", "*", fType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "*", fType, ctx), fType, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Div:
      if (!TryEmitCompoundBinary(inst, instIdx, "/=", "/", fType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "/", fType, ctx), fType, count, false, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Mad: {
      const auto a = ReadOperand(inst.operands[1], mask, fType, instIdx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, fType, instIdx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, fType, instIdx, 3, ctx);
      if (fType == ValueType::Float32 &&
          dst.type != dxbc::OperandType::Null &&
          ctx.PhaseTypes().MadNeedsPrecise(instIdx)) {
        const std::string vt = VectorTypeName(fType, count);
        ctx.Line("{ precise " + vt + " _m = mad(" + a.code + ", " + b.code +
                 ", " + c.code + ");");
        ctx.indent++;
        WriteOperand(dst, {"_m", fType, count, true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        TypedExpr res{"mad(" + a.code + ", " + b.code + ", " + c.code + ")", fType, count, true, false, {}, false};
        WriteOperand(dst, res, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }
    case Op::Dp2:
      return EmitDot(inst, instIdx, 2, ctx);
    case Op::Dp3:
      return EmitDot(inst, instIdx, 3, ctx);
    case Op::Dp4:
      return EmitDot(inst, instIdx, 4, ctx);
    case Op::Min:
      return EmitMinCall(inst, instIdx, fType, ctx);
    case Op::Max:
      return EmitCall2(inst, instIdx, "max", fType, ctx);
    case Op::Rcp:
      return EmitCall1(inst, instIdx, "rcp", fType, fType, ctx);
    case Op::Rsq:
      return EmitCall1(inst, instIdx, "rsqrt", fType, fType, ctx);
    case Op::Sqrt:
      return EmitCall1(inst, instIdx, "sqrt", fType, fType, ctx);
    case Op::Exp:
      return EmitCall1(inst, instIdx, "exp2", fType, fType, ctx);
    case Op::Log:
      return EmitCall1(inst, instIdx, "log2", fType, fType, ctx);
    case Op::Frc:
      return EmitCall1(inst, instIdx, "frac", fType, fType, ctx);
    case Op::RoundNe:
      return EmitCall1(inst, instIdx, "round", fType, fType, ctx);
    case Op::RoundNi:
      return EmitCall1(inst, instIdx, "floor", fType, fType, ctx);
    case Op::RoundPi:
      return EmitCall1(inst, instIdx, "ceil", fType, fType, ctx);
    case Op::RoundZ:
      return EmitCall1(inst, instIdx, "trunc", fType, fType, ctx);
    case Op::DerivRtx:
      return EmitCall1(inst, instIdx, ctx.shader.major < 5 ? "ddx" : "ddx_coarse", fType, fType, ctx);
    case Op::DerivRtxCoarse:
      return EmitCall1(inst, instIdx, "ddx_coarse", fType, fType, ctx);
    case Op::DerivRtxFine:
      return EmitCall1(inst, instIdx, "ddx_fine", fType, fType, ctx);
    case Op::DerivRty:
      return EmitCall1(inst, instIdx, ctx.shader.major < 5 ? "ddy" : "ddy_coarse", fType, fType, ctx);
    case Op::DerivRtyCoarse:
      return EmitCall1(inst, instIdx, "ddy_coarse", fType, fType, ctx);
    case Op::DerivRtyFine:
      return EmitCall1(inst, instIdx, "ddy_fine", fType, fType, ctx);

    case Op::SinCos: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.writeMask & 0xFu) : (d1.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto x = ReadOperand(inst.operands[2], m, ValueType::Float32, instIdx, 2, ctx);
      if (d0.type != dxbc::OperandType::Null && d1.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::Float32, cnt);
        ctx.Line("{ " + vt + " _sc_s, _sc_c; sincos(" + x.code + ", _sc_s, _sc_c);");
        ctx.indent++;
        WriteOperand(d0, {"_sc_s", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        WriteOperand(d1, {"_sc_c", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 1, inst.saturate, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"sin(" + x.code + ")", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      } else if (d1.type != dxbc::OperandType::Null) {
        WriteOperand(d1, {"cos(" + x.code + ")", ValueType::Float32, cnt, true, false, {}, false}, instIdx, 1, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    // Conversions
    case Op::F16toF32:
      return EmitCall1(inst, instIdx, "f16tof32", ValueType::Uint32, ValueType::Float32, ctx);
    case Op::F32toF16:
      return EmitCall1(inst, instIdx, "f32tof16", ValueType::Float32, ValueType::Uint32, ctx);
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

    // Comparisons (produce native bool; WriteOperand coerces to mask bits only if web is Uint32!)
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
      TypedExpr res{WrapParens(a) + " " + opStr + " " + WrapParens(b),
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

    // Integer / bitwise ops (precision-aware for min16int/min16uint)
    case Op::IAdd:
      if (!TryEmitCompoundBinary(inst, instIdx, "+=", "+", sType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "+", sType, ctx), sType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::IMad: {
      const auto a = ReadOperand(inst.operands[1], mask, sType, instIdx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, sType, instIdx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, sType, instIdx, 3, ctx);
      TypedExpr res{WrapParens(a) + " * " + WrapParens(b) + " + " + WrapParens(c), sType, count, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::UMad: {
      const auto a = ReadOperand(inst.operands[1], mask, uType, instIdx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, uType, instIdx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, uType, instIdx, 3, ctx);
      TypedExpr res{WrapParens(a) + " * " + WrapParens(b) + " + " + WrapParens(c), uType, count, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IMin:
      return EmitCall2(inst, instIdx, "min", sType, ctx);
    case Op::IMax:
      return EmitCall2(inst, instIdx, "max", sType, ctx);
    case Op::UMin:
      return EmitCall2(inst, instIdx, "min", uType, ctx);
    case Op::UMax:
      return EmitCall2(inst, instIdx, "max", uType, ctx);
    case Op::INeg: {
      const auto a = ReadOperand(inst.operands[1], mask, sType, instIdx, 1, ctx);
      WriteOperand(dst, {"-" + WrapParens(a), sType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::And:
      if (!TryEmitCompoundBinary(inst, instIdx, "&=", "&", uType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "&", uType, ctx), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Or:
      if (!TryEmitCompoundBinary(inst, instIdx, "|=", "|", uType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "|", uType, ctx), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Xor:
      if (!TryEmitCompoundBinary(inst, instIdx, "^=", "^", uType, ctx)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "^", uType, ctx), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Not: {
      const auto a = ReadOperand(inst.operands[1], mask, uType, instIdx, 1, ctx);
      WriteOperand(dst, {"~" + WrapParens(a), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IShl:
      if (!TryEmitCompoundBinary(inst, instIdx, "<<=", "<<", uType, ctx, true)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, "<<", uType, ctx, true), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::UShr:
      if (!TryEmitCompoundBinary(inst, instIdx, ">>=", ">>", uType, ctx, true)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, ">>", uType, ctx, true), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::IShr:
      if (!TryEmitCompoundBinary(inst, instIdx, ">>=", ">>", sType, ctx, true)) {
        WriteOperand(dst, {EmitBinaryOp(inst, instIdx, ">>", sType, ctx, true), sType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;

    case Op::IMul:
    case Op::UMul: {
      const bool isSigned = (inst.opcode == Op::IMul);
      const ValueType t = isSigned ? ValueType::Sint32 : ValueType::Uint32;
      const auto& dHi = inst.operands[0];
      const auto& dLo = inst.operands[1];
      const uint8_t m = dHi.type != dxbc::OperandType::Null ? (dHi.writeMask & 0xFu) : (dLo.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, t, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, t, instIdx, 3, ctx);
      if (dHi.type != dxbc::OperandType::Null && dLo.type != dxbc::OperandType::Null) {
        if (isSigned) ctx.needImulHi = true; else ctx.needUmulHi = true;
        const std::string vt = VectorTypeName(t, cnt);
        ctx.Line("{ " + vt + " _ma = " + a.code + "; " + vt + " _mb = " + b.code + ";");
        ctx.indent++;
        std::string hiExpr = isSigned ? "dxbc_imul_hi(_ma, _mb)" : "dxbc_umul_hi(_ma, _mb)";
        if (cnt > 1) {
          hiExpr = vt + "(";
          uint8_t k = 0;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((m & (1u << c)) == 0) continue;
            if (k > 0) hiExpr += ", ";
            hiExpr += std::string(isSigned ? "dxbc_imul_hi" : "dxbc_umul_hi") +
                      "(_ma." + LaneChar(k) + ", _mb." + LaneChar(k) + ")";
            ++k;
          }
          hiExpr += ")";
        }
        WriteOperand(dHi, {hiExpr, t, cnt, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
        WriteOperand(dLo, {"_ma * _mb", t, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (dLo.type != dxbc::OperandType::Null) {
        WriteOperand(dLo, {WrapParens(a) + " * " + WrapParens(b), t, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
      } else if (dHi.type != dxbc::OperandType::Null) {
        if (isSigned) ctx.needImulHi = true; else ctx.needUmulHi = true;
        std::string hiExpr = std::string(isSigned ? "dxbc_imul_hi(" : "dxbc_umul_hi(") + a.code + ", " + b.code + ")";
        WriteOperand(dHi, {hiExpr, t, cnt, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::UDiv: {
      const auto& dQ = inst.operands[0];
      const auto& dR = inst.operands[1];
      const uint8_t m = dQ.type != dxbc::OperandType::Null ? (dQ.writeMask & 0xFu) : (dR.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::Uint32, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::Uint32, instIdx, 3, ctx);
      if (dQ.type != dxbc::OperandType::Null && dR.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::Uint32, cnt);
        ctx.Line("{ " + vt + " _da = " + a.code + "; " + vt + " _db = " + b.code + ";");
        ctx.indent++;
        WriteOperand(dQ, {"_da / _db", ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
        WriteOperand(dR, {"_da % _db", ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (dQ.type != dxbc::OperandType::Null) {
        WriteOperand(dQ, {WrapParens(a) + " / " + WrapParens(b), ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      } else if (dR.type != dxbc::OperandType::Null) {
        WriteOperand(dR, {WrapParens(a) + " % " + WrapParens(b), ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::UAddC:
    case Op::USubB: {
      const bool isAdd = (inst.opcode == Op::UAddC);
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.writeMask & 0xFu) : (d1.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::Uint32, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::Uint32, instIdx, 3, ctx);
      const std::string vt = VectorTypeName(ValueType::Uint32, cnt);
      ctx.Line("{ " + vt + " _ua = " + a.code + "; " + vt + " _ub = " + b.code + ";");
      ctx.Line("  " + vt + " _ur = _ua " + (isAdd ? "+" : "-") + " _ub;");
      ctx.indent++;
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_ur", ValueType::Uint32, cnt, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        const std::string cb = isAdd ? "(_ur < _ua ? 1u : 0u)" : "(_ua < _ub ? 1u : 0u)";
        WriteOperand(d1, {cb, ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::CountBits:
      return EmitCall1(inst, instIdx, "countbits", ValueType::Uint32, ValueType::Uint32, ctx);
    case Op::BfRev:
      return EmitCall1(inst, instIdx, "reversebits", ValueType::Uint32, ValueType::Uint32, ctx);
    case Op::FirstBitHi: {
      ctx.needFirstBitHi = true;
      std::string expr;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        expr = "dxbc_firstbit_hi(" + a.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          expr += "dxbc_firstbit_hi(" + a.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FirstBitSHi: {
      ctx.needFirstBitSHi = true;
      std::string expr;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::Sint32, instIdx, 1, ctx);
        expr = "dxbc_firstbit_shi(" + a.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::Sint32, instIdx, 1, ctx);
          expr += "dxbc_firstbit_shi(" + a.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FirstBitLo:
      return EmitCall1(inst, instIdx, "firstbitlow", ValueType::Uint32, ValueType::Sint32, ctx);

    case Op::Bfi: {
      ctx.needBfi = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, instIdx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Uint32, instIdx, 3, ctx);
        const auto d = ReadOperand(inst.operands[4], mask, ValueType::Uint32, instIdx, 4, ctx);
        expr = "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, instIdx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Uint32, instIdx, 3, ctx);
          const auto d = ReadOperandLane(inst.operands[4], c, ValueType::Uint32, instIdx, 4, ctx);
          expr += "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::UBfe: {
      ctx.needUbfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, instIdx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Uint32, instIdx, 3, ctx);
        expr = "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, instIdx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Uint32, instIdx, 3, ctx);
          expr += "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IBfe: {
      ctx.needIbfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, instIdx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Sint32, instIdx, 3, ctx);
        expr = "dxbc_ibfe(" + w.code + ", " + o.code + ", " + s.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, instIdx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Sint32, instIdx, 3, ctx);
          expr += "dxbc_ibfe(" + w.code + ", " + o.code + ", " + s.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::Msad: {
      const auto ref = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
      const auto src = ReadOperand(inst.operands[2], 0x3u, ValueType::Uint32, instIdx, 2, ctx);
      const auto acc = ReadOperand(inst.operands[3], mask, ValueType::Uint32, instIdx, 3, ctx);
      std::string expr = "msad4(" + ref.code + ", " + src.code + ", " +
                         ReadOperand(inst.operands[3], 0xFu, ValueType::Uint32, instIdx, 3, ctx).code +
                         ")";
      if (mask != 0xFu) expr += "." + MaskSuffix(mask);
      (void)acc;
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit

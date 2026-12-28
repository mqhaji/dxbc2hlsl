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

std::string IdentitySwizzle(uint8_t lane_count) {
  static constexpr const char* IDS[5] = {"", "x", "xy", "xyz", "xyzw"};
  return lane_count <= 4 ? IDS[lane_count] : "xyzw";
}

std::string ReadSigFieldLane(const analysis::SigField& f, uint8_t lane,
                             bool is_output) {
  std::string base = is_output ? ("o." + f.fieldName) : f.fieldName;
  if (f.isArray1) base += "[0]";
  if (f.isScalarSysVal || f.laneCount == 1) return base;
  const uint8_t local = static_cast<uint8_t>((lane - f.firstLane) & 3u);
  base.push_back('.');
  base.push_back(LaneChar(local));
  return base;
}

}  // namespace

TypedExpr FormatFusedExpr(uint32_t def_inst_idx, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phaseIdx].insts[def_inst_idx];
  using Op = dxbc::Opcode;

  const uint8_t dst_lane = static_cast<uint8_t>(
      (inst.operands[0].writeMask & 1)   ? 0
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
    return FormatFusedComparison(def_inst_idx, ctx);
  }

  auto emit_bin = [&](const char* op_str, ValueType t, bool mask_shift = false) {
    const auto lhs = ReadOperandLane(inst.operands[1], dst_lane, t, def_inst_idx, 1, ctx);
    const auto rhs = ReadOperandLane(inst.operands[2], dst_lane, t, def_inst_idx, 2, ctx);
    const bool is_mul_div = (op_str[0] == '*' || op_str[0] == '/') && op_str[1] == '\0';
    const bool is_add = op_str[0] == '+' && op_str[1] == '\0';
    const ExprPrec lhs_min = is_mul_div ? ExprPrec::Unary
                             : is_add   ? ExprPrec::MulDiv
                                        : ExprPrec::Atomic;
    ExprPrec res_prec = ExprPrec::Lowest;
    if (is_add)
      res_prec = ExprPrec::AddSub;
    else if (op_str[0] == '/' && op_str[1] == '\0')
      res_prec = ExprPrec::MulDiv;
    std::string r_code;
    if (mask_shift) {
      if (rhs.isImmediate) {
        r_code = std::to_string(rhs.immBits[0] & 31u) + "u";
      } else if (t == ValueType::Sint32) {
        r_code = "((uint)" + WrapParens(rhs) + " & 31u)";
      } else {
        r_code = "(" + WrapParens(rhs) + " & 31u)";
      }
    } else if (is_mul_div || is_add) {
      const bool rhs_is_neg = (rhs.code.size() > 1 && rhs.code[0] == '-') || (rhs.code.size() > 2 && rhs.code[0] == '(' && rhs.code[1] == '-');
      r_code = (is_add && rhs_is_neg) ? WrapParens(rhs)
                                      : WrapForPrec(rhs, lhs_min, ctx.mode);
    } else {
      r_code = WrapParens(rhs);
    }
    if (is_add) {
      auto unwrap_neg = [](const std::string& s, std::string& out) -> bool {
        if (s.size() <= 3 || s[0] != '(' || s[1] != '-' || s.back() != ')') return false;
        int d = 0;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
          if (s[i] == '(')
            ++d;
          else if (s[i] == ')')
            --d;
          if (d == 0) return false;
        }
        out = s.substr(2, s.size() - 3);
        return true;
      };
      std::string inner;
      if (inst.operands[2].modifier == dxbc::OperandModifier::Neg && unwrap_neg(rhs.code, inner)) {
        if (rhs.prec >= ExprPrec::MulDiv) {
          inner = StripOuterBalancedParens(inner, ctx.mode);
        }
        return finish({WrapForPrec(lhs, ExprPrec::MulDiv, ctx.mode) + " - " + inner,
                       t,
                       1,
                       false,
                       false,
                       {},
                       false,
                       ExprPrec::AddSub});
      }
      if (inst.operands[1].modifier == dxbc::OperandModifier::Neg && inst.operands[2].modifier == dxbc::OperandModifier::None && unwrap_neg(lhs.code, inner)) {
        if (lhs.prec >= ExprPrec::MulDiv) {
          inner = StripOuterBalancedParens(inner, ctx.mode);
        }
        return finish({WrapForPrec(rhs, ExprPrec::MulDiv, ctx.mode) + " - " + inner,
                       t,
                       1,
                       false,
                       false,
                       {},
                       false,
                       ExprPrec::AddSub});
      }
      if (rhs.isImmediate && rhs.code.size() > 1 && rhs.code[0] == '-' && rhs.code[1] != '(' && rhs.code != "-0.0" && rhs.code != "-2147483648" && rhs.code.find(',') == std::string::npos) {
        return finish({WrapForPrec(lhs, ExprPrec::MulDiv, ctx.mode) + " - " + rhs.code.substr(1),
                       t,
                       1,
                       false,
                       false,
                       {},
                       false,
                       ExprPrec::AddSub});
      }
    }
    return finish({WrapForPrec(lhs, lhs_min, ctx.mode) + " " + op_str + " " + r_code,
                   t,
                   1,
                   false,
                   false,
                   {},
                   false,
                   res_prec});
  };
  auto emit_fn1 = [&](const char* fn, ValueType st, ValueType dt) {
    const auto a = ReadOperandLane(inst.operands[1], dst_lane, st, def_inst_idx, 1, ctx);
    return finish({std::string(fn) + "(" + a.code + ")", dt, 1, true, false, {}, false});
  };
  auto emit_fn2 = [&](const char* fn, ValueType t) {
    const auto a = ReadOperandLane(inst.operands[1], dst_lane, t, def_inst_idx, 1, ctx);
    const auto b = ReadOperandLane(inst.operands[2], dst_lane, t, def_inst_idx, 2, ctx);
    return finish({std::string(fn) + "(" + a.code + ", " + b.code + ")", t, 1, true, false, {}, false});
  };
  auto emit_dot = [&](uint8_t dim) {
    const uint8_t rm = static_cast<uint8_t>((1u << dim) - 1u);
    const auto a = ReadOperand(inst.operands[1], rm, ValueType::Float32, def_inst_idx, 1, ctx);
    const auto b = ReadOperand(inst.operands[2], rm, ValueType::Float32, def_inst_idx, 2, ctx);
    return finish({"dot(" + a.code + ", " + b.code + ")", ValueType::Float32, 1, true, false, {}, false});
  };

  switch (inst.opcode) {
    case Op::Add: return emit_bin("+", ValueType::Float32);
    case Op::Mul: return emit_bin("*", ValueType::Float32);
    case Op::Div: return emit_bin("/", ValueType::Float32);
    case Op::Min: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Float32, def_inst_idx, 1, ctx);
      const auto b = ReadOperandLane(inst.operands[2], dst_lane, ValueType::Float32, def_inst_idx, 2, ctx);
      if (ctx.mode == Mode::Readable) {
        auto try_sat = [](const TypedExpr& one, const TypedExpr& mx,
                          std::string& out_inner) -> bool {
          if (!one.isImmediate || one.immBits[0] != 0x3F800000u) return false;
          if (mx.code.size() < 10 || !mx.code.starts_with("max(") || mx.code.back() != ')') return false;
          const std::string body = mx.code.substr(4, mx.code.size() - 5);
          int d = 0;
          size_t comma = std::string::npos;
          for (size_t i = 0; i < body.size(); ++i) {
            if (body[i] == '(')
              ++d;
            else if (body[i] == ')')
              --d;
            else if (body[i] == ',' && d == 0) {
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
            out_inner = l;
            return true;
          }
          if (l == "0.0") {
            out_inner = r;
            return true;
          }
          return false;
        };
        std::string inner;
        if (try_sat(b, a, inner) || try_sat(a, b, inner)) {
          return finish({"saturate(" + inner + ")", ValueType::Float32, 1, true, false, {}, false});
        }
      }
      return finish({"min(" + a.code + ", " + b.code + ")", ValueType::Float32, 1, true, false, {}, false});
    }
    case Op::Max:     return emit_fn2("max", ValueType::Float32);
    case Op::Rcp:     return emit_fn1("rcp", ValueType::Float32, ValueType::Float32);
    case Op::Rsq:     return emit_fn1("rsqrt", ValueType::Float32, ValueType::Float32);
    case Op::Sqrt:    return emit_fn1("sqrt", ValueType::Float32, ValueType::Float32);
    case Op::Exp:     return emit_fn1("exp2", ValueType::Float32, ValueType::Float32);
    case Op::Log:     return emit_fn1("log2", ValueType::Float32, ValueType::Float32);
    case Op::Frc:     return emit_fn1("frac", ValueType::Float32, ValueType::Float32);
    case Op::RoundNe: return emit_fn1("round", ValueType::Float32, ValueType::Float32);
    case Op::RoundNi: return emit_fn1("floor", ValueType::Float32, ValueType::Float32);
    case Op::RoundPi: return emit_fn1("ceil", ValueType::Float32, ValueType::Float32);
    case Op::RoundZ:  return emit_fn1("trunc", ValueType::Float32, ValueType::Float32);
    case Op::IAdd:    {
      const ValueType add_t =
          ShouldUseUnsignedIntArith(inst, def_inst_idx, 0, 1, 2,
                                    static_cast<uint8_t>(1u << dst_lane), ctx)
              ? ValueType::Uint32
              : ValueType::Sint32;
      return emit_bin("+", add_t);
    }
    case Op::INeg: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Sint32, def_inst_idx, 1, ctx);
      return finish({"-" + WrapParens(a), ValueType::Sint32, 1, false, false, {}, false});
    }
    case Op::And: return emit_bin("&", ValueType::Uint32);
    case Op::Or:  return emit_bin("|", ValueType::Uint32);
    case Op::Xor: return emit_bin("^", ValueType::Uint32);
    case Op::Not: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Uint32, def_inst_idx, 1, ctx);
      return finish({"~" + WrapParens(a), ValueType::Uint32, 1, false, false, {}, false});
    }
    case Op::IShl: return emit_bin("<<", ValueType::Uint32, true);
    case Op::UShr: return emit_bin(">>", ValueType::Uint32, true);
    case Op::IShr: return emit_bin(">>", ValueType::Sint32, true);
    case Op::ItoF: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Sint32, def_inst_idx, 1, ctx);
      return finish({"(float)" + WrapParens(a), ValueType::Float32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::UtoF: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Uint32, def_inst_idx, 1, ctx);
      return finish({"(float)" + WrapParens(a), ValueType::Float32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::FtoI: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Float32, def_inst_idx, 1, ctx);
      return finish({"(int)" + WrapParens(a), ValueType::Sint32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::FtoU: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::Float32, def_inst_idx, 1, ctx);
      return finish({"(uint)" + WrapParens(a), ValueType::Uint32, 1, false, false, {}, false, ExprPrec::Unary});
    }
    case Op::F16toF32: return emit_fn1("f16tof32", ValueType::Uint32, ValueType::Float32);
    case Op::F32toF16: return emit_fn1("f32tof16", ValueType::Float32, ValueType::Uint32);
    case Op::Dp2:      return emit_dot(2);
    case Op::Dp3:      return emit_dot(3);
    case Op::Dp4:      return emit_dot(4);
    default:           return FormatFusedComparison(def_inst_idx, ctx);
  }
}

TypedExpr FormatFusedComparison(uint32_t def_inst_idx, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phaseIdx].insts[def_inst_idx];
  if (inst.opcode == dxbc::Opcode::CheckAccessFullyMapped) {
    const auto st = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32,
                                    def_inst_idx, 1, ctx);
    return {"CheckAccessFullyMapped(" + st.code + ")", ValueType::Bool, 1, true, false, {}, false};
  }
  const char* op_str = "==";
  ValueType cmp_type = ValueType::Float32;
  switch (inst.opcode) {
    case dxbc::Opcode::Eq:
      op_str = "==";
      cmp_type = ValueType::Float32;
      break;
    case dxbc::Opcode::Ne:
      op_str = "!=";
      cmp_type = ValueType::Float32;
      break;
    case dxbc::Opcode::Ge:
      op_str = ">=";
      cmp_type = ValueType::Float32;
      break;
    case dxbc::Opcode::Lt:
      op_str = "<";
      cmp_type = ValueType::Float32;
      break;
    case dxbc::Opcode::IEq:
      op_str = "==";
      cmp_type = ValueType::Sint32;
      break;
    case dxbc::Opcode::INe:
      op_str = "!=";
      cmp_type = ValueType::Sint32;
      break;
    case dxbc::Opcode::IGe:
      op_str = ">=";
      cmp_type = ValueType::Sint32;
      break;
    case dxbc::Opcode::ILt:
      op_str = "<";
      cmp_type = ValueType::Sint32;
      break;
    case dxbc::Opcode::UGe:
      op_str = ">=";
      cmp_type = ValueType::Uint32;
      break;
    case dxbc::Opcode::ULt:
      op_str = "<";
      cmp_type = ValueType::Uint32;
      break;
    default: break;
  }
  const uint8_t dst_lane = static_cast<uint8_t>(
      (inst.operands[0].writeMask & 1)   ? 0
      : (inst.operands[0].writeMask & 2) ? 1
      : (inst.operands[0].writeMask & 4) ? 2
                                         : 3);
  const auto lhs =
      ReadOperandLane(inst.operands[1], dst_lane, cmp_type, def_inst_idx, 1, ctx);
  const auto rhs =
      ReadOperandLane(inst.operands[2], dst_lane, cmp_type, def_inst_idx, 2, ctx);
  return {WrapForPrec(lhs, ExprPrec::AddSub, ctx.mode) + " " + op_str + " " + WrapForPrec(rhs, ExprPrec::AddSub, ctx.mode),
          ValueType::Bool,
          1,
          false,
          false,
          {},
          false,
          ExprPrec::Compare};
}

void WriteOperand(const dxbc::Operand& dst, const TypedExpr& rhs_in,
                  uint32_t inst_idx, uint32_t dst_slot, bool saturate,
                  uint8_t precise_mask, EmitContext& ctx) {
  (void)precise_mask;
  if (dst.type == dxbc::OperandType::Null) return;

  TypedExpr rhs = rhs_in;
  if (saturate && rhs.type == ValueType::Float32) {
    rhs.code = "saturate(" + rhs.code + ")";
    rhs.isAtomic = true;
  }

  switch (dst.type) {
    case dxbc::OperandType::OutputDepth:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oDepth = " : "oDepth = ") + Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputDepthGreaterEqual:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oDepthGE = " : "oDepthGE = ") + Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputDepthLessEqual:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oDepthLE = " : "oDepthLE = ") + Coerce(rhs, ValueType::Float32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputCoverageMask:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oMask = " : "oMask = ") + Coerce(rhs, ValueType::Uint32, ctx).code + ";");
      return;
    case dxbc::OperandType::OutputStencilRef:
      ctx.Line(std::string(ctx.returnsStruct ? "o.oStencilRef = " : "oStencilRef = ") + Coerce(rhs, ValueType::Uint32, ctx).code + ";");
      return;
    case dxbc::OperandType::Temp: {
      const auto& pt = ctx.PhaseTypes();
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      if (count == 0) return;
      bool same_bank = true;
      StorageBank first_bank = StorageBank::Float32;
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const StorageBank b = pt.GetDefBank(inst_idx, dst_slot, c);
        if (first) {
          first_bank = b;
          first = false;
        } else if (b != first_bank) {
          same_bank = false;
        }
      }
      if (same_bank) {
        const ValueType target_type = BankToValueType(first_bank);
        const bool safe_bits = (target_type == ValueType::Float32 && (rhs.type == ValueType::Uint32 || rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, target_type, ctx, safe_bits);
        const std::string lhs = (ctx.mode == Mode::Readable && mask == 0xFu)
                                    ? TempName(dst.Reg(), first_bank)
                                    : (TempName(dst.Reg(), first_bank) + "." + MaskSuffix(mask));
        ctx.Line(lhs + " = " + StripOuterBalancedParens(StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) + ";");
        return;
      }
      if (rhs.isImmediate && !saturate) {
        uint8_t sub = 0;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(inst_idx, dst_slot, c);
          const ValueType target_type = BankToValueType(b);
          const uint32_t lane_bits = rhs.immBits[count == 1 ? 0 : sub];
          const std::string lit =
              FormatImmediateVec(&lane_bits, 1, target_type, ctx);
          ctx.Line(TempLaneExpr(dst.Reg(), b, c) + " = " + StripOuterBalancedParens(StripTopLevelNegParens(lit, ctx.mode), ctx.mode) + ";");
          ++sub;
        }
        return;
      }
      const std::string tmp_name = "_w";
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(VectorTypeName(rhs.type, count) + " " + tmp_name + " = " + rhs.code + ";");
      uint8_t sub = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const StorageBank b = pt.GetDefBank(inst_idx, dst_slot, c);
        const ValueType target_type = BankToValueType(b);
        TypedExpr lane;
        lane.type = rhs.type;
        lane.lanes = 1;
        lane.isAtomic = true;
        lane.code = count == 1 ? tmp_name : (tmp_name + "." + LaneChar(sub));
        const bool safe_bits = (target_type == ValueType::Float32 && (rhs.type == ValueType::Uint32 || rhs.type == ValueType::Sint32));
        ctx.Line(TempLaneExpr(dst.Reg(), b, c) + " = " + Coerce(lane, target_type, ctx, safe_bits).code + ";");
        ++sub;
      }
      ctx.indent--;
      ctx.Line("}");
      return;
    }
    case dxbc::OperandType::Output: {
      if (ctx.useRawRegArrays) {
        const std::string idx_code =
            dst.indexDims > 0 ? ReadCBufferIndex(dst, 0u, inst_idx, dst_slot, ctx)
                              : std::to_string(dst.Reg());
        const uint32_t reg =
            (dst.indexDims > 0 && dst.indices[0].rep == dxbc::IndexRep::Imm32)
                ? static_cast<uint32_t>(dst.indices[0].imm)
                : 0u;
        const char* arr_name = ctx.inHullPatchFunc ? "oPC" : "oRaw";
        const auto& tbl =
            ctx.inHullPatchFunc ? ctx.patchRegTypes : ctx.outputRegTypes;
        const ValueType target_type =
            reg < tbl.size() ? tbl[reg] : ValueType::Float32;
        const bool safe_bits = (target_type == ValueType::Float32 && (rhs.type == ValueType::Uint32 || rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, target_type, ctx, safe_bits);
        ctx.Line(std::string(arr_name) + "[" + idx_code + "]." + MaskSuffix(dst.writeMask) + " = " + val.code + ";");
        return;
      }
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      if (count == 0) return;
      const analysis::SigField* single_field = nullptr;
      bool all_same_field = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const auto* f = ctx.sigs.FindOutput(dst.Reg(), c);
        if (!single_field) {
          single_field = f;
        } else if (f != single_field) {
          all_same_field = false;
        }
      }
      if (all_same_field && single_field) {
        const ValueType target_type = single_field->type;
        const bool safe_bits = (target_type == ValueType::Float32 && (rhs.type == ValueType::Uint32 || rhs.type == ValueType::Sint32));
        const auto val = Coerce(rhs, target_type, ctx, safe_bits);
        std::string lhs = ctx.returnsStruct ? ("o." + single_field->fieldName)
                                            : single_field->fieldName;
        if (single_field->isArray1) lhs += "[0]";
        if (!single_field->isScalarSysVal && single_field->laneCount > 1) {
          std::string swiz;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) != 0) {
              swiz.push_back(LaneChar(static_cast<uint8_t>(c - single_field->firstLane)));
            }
          }
          if (!(ctx.mode == Mode::Readable && swiz == IdentitySwizzle(single_field->laneCount))) {
            lhs.push_back('.');
            lhs += swiz;
          }
        }
        ctx.Line(lhs + " = " + StripOuterBalancedParens(StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) + ";");
        return;
      }
      const std::string tmp_name = "_ow";
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(VectorTypeName(rhs.type, count) + " " + tmp_name + " = " + rhs.code + ";");
      uint8_t sub = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
          TypedExpr lane;
          lane.type = rhs.type;
          lane.lanes = 1;
          lane.isAtomic = true;
          lane.code = count == 1 ? tmp_name : (tmp_name + "." + LaneChar(sub));
          const bool safe_bits = (f->type == ValueType::Float32 && (rhs.type == ValueType::Uint32 || rhs.type == ValueType::Sint32));
          ctx.Line(ReadSigFieldLane(*f, c, ctx.returnsStruct) + " = " + Coerce(lane, f->type, ctx, safe_bits).code + ";");
        }
        ++sub;
      }
      ctx.indent--;
      ctx.Line("}");
      return;
    }
    case dxbc::OperandType::IndexableTemp: {
      const auto* xt = ctx.layout.FindIndexableTemp(dst.Reg(), ctx.phaseIdx);
      const ValueType target_type = xt ? xt->storageType : ValueType::Float32;
      const std::string row_idx = ReadCBufferIndex(dst, 1u, inst_idx, dst_slot, ctx);
      const bool safe_bits = (target_type == ValueType::Float32 && (rhs.type == ValueType::Uint32 || rhs.type == ValueType::Sint32));
      const auto val = Coerce(rhs, target_type, ctx, safe_bits);
      std::string lhs = "x" + std::to_string(dst.Reg()) + "[" + row_idx + "]";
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
                                 const TypedExpr& rhs, uint32_t inst_idx,
                                 uint32_t dst_slot, bool saturate,
                                 uint8_t precise_mask, EmitContext& ctx) {
  WriteOperand(dst, rhs, inst_idx, dst_slot, saturate, precise_mask, ctx);
}

}  // namespace dxbc2hlsl::emit

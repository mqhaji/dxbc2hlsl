// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include "analysis/collapse.h"

namespace dxbc2hlsl::emit {

namespace {

std::string FormatBoolCond(const dxbc::Instruction& inst, uint32_t inst_idx,
                           EmitContext& ctx, bool invert = false) {
  const bool test_non_zero = invert ? !inst.test_non_zero : inst.test_non_zero;
  if (ctx.mode == Mode::READABLE && !test_non_zero && inst.operands[0].type == dxbc::OperandType::TEMP) {
    const uint8_t sl = inst.operands[0].SourceLane(0);
    const auto& pt = ctx.PhaseTypes();
    const int32_t fused = pt.GetFusedDefInst(inst_idx, 0, sl);
    if (fused >= 0 && static_cast<size_t>(fused) < pt.has_collapse.size() && pt.has_collapse[fused]) {
      const auto cit = pt.collapsed_ops.find(static_cast<uint32_t>(fused));
      if (cit != pt.collapsed_ops.end() && !cit->second.select_one_float && (cit->second.kind == analysis::CollapseKind::BOOL_AND || cit->second.kind == analysis::CollapseKind::BOOL_OR)) {
        const auto& cop = cit->second;
        const auto& phase = ctx.shader.phases[ctx.phase_idx];
        auto invert_op = [](dxbc::Opcode op, const char*& out_op, ValueType& out_type) {
          switch (op) {
            case dxbc::Opcode::EQ:
              out_op = "!=";
              out_type = ValueType::FLOAT32;
              return true;
            case dxbc::Opcode::NE:
              out_op = "==";
              out_type = ValueType::FLOAT32;
              return true;
            case dxbc::Opcode::I_EQ:
              out_op = "!=";
              out_type = ValueType::SINT32;
              return true;
            case dxbc::Opcode::I_NE:
              out_op = "==";
              out_type = ValueType::SINT32;
              return true;
            case dxbc::Opcode::I_LT:
              out_op = ">=";
              out_type = ValueType::SINT32;
              return true;
            case dxbc::Opcode::I_GE:
              out_op = "<";
              out_type = ValueType::SINT32;
              return true;
            case dxbc::Opcode::U_LT:
              out_op = ">=";
              out_type = ValueType::UINT32;
              return true;
            case dxbc::Opcode::U_GE:
              out_op = "<";
              out_type = ValueType::UINT32;
              return true;
            default: return false;
          }
        };
        auto invert_arm = [&](uint16_t cmp_opc, uint8_t a_idx, uint8_t b_idx, std::string& out) -> bool {
          if (cmp_opc != 0) {
            const char* inv_op = nullptr;
            ValueType cmp_type = ValueType::SINT32;
            if (!invert_op(static_cast<dxbc::Opcode>(cmp_opc), inv_op, cmp_type)) return false;
            const auto& l_ref = cop.args[a_idx];
            const auto& r_ref = cop.args[b_idx];
            const auto& l_op = phase.insts[l_ref.inst_idx].operands[l_ref.op_idx];
            const auto& r_op = phase.insts[r_ref.inst_idx].operands[r_ref.op_idx];
            const auto mp = l_op.min_precision != dxbc::MinPrecision::DEFAULT ? l_op.min_precision : r_op.min_precision;
            cmp_type = MinPrecToValueType(mp, cmp_type);
            if (l_ref.inst_idx == r_ref.inst_idx && ShouldUseUnsignedIntCompare(phase.insts[l_ref.inst_idx], l_ref.inst_idx, l_ref.op_idx, r_ref.op_idx, l_ref.read_mask, ctx)) {
              cmp_type = ValueType::UINT32;
            }
            const auto lhs = ReadOperand(l_op, l_ref.read_mask, cmp_type, l_ref.inst_idx, l_ref.op_idx, ctx, false);
            const auto rhs = ReadOperand(r_op, r_ref.read_mask, cmp_type, r_ref.inst_idx, r_ref.op_idx, ctx, false);
            out = FormatComparisonPair(l_op, r_op, lhs, rhs, inv_op, cmp_type, l_ref.read_mask, ctx);
            return true;
          }
          const auto& ref = cop.args[a_idx];
          const auto be = ReadOperand(phase.insts[ref.inst_idx].operands[ref.op_idx],
                                      ref.read_mask, ValueType::BOOL, ref.inst_idx, ref.op_idx, ctx, false);
          const std::string inner = StripOuterBalancedParens(be.code, ctx.mode);
          const bool simple = (inner.find("&&") == std::string::npos && inner.find("||") == std::string::npos && inner.find('?') == std::string::npos);
          if (simple) {
            const size_t ne_u = inner.rfind(" != 0u");
            if (ne_u != std::string::npos && ne_u + 6 == inner.size()) {
              out = inner.substr(0, ne_u) + " == 0u";
              return true;
            }
            const size_t eq_u = inner.rfind(" == 0u");
            if (eq_u != std::string::npos && eq_u + 6 == inner.size()) {
              out = inner.substr(0, eq_u) + " != 0u";
              return true;
            }
            const size_t ne_i = inner.rfind(" != 0");
            if (ne_i != std::string::npos && ne_i + 5 == inner.size()) {
              out = inner.substr(0, ne_i) + " == 0";
              return true;
            }
            const size_t eq_i = inner.rfind(" == 0");
            if (eq_i != std::string::npos && eq_i + 5 == inner.size()) {
              out = inner.substr(0, eq_i) + " != 0";
              return true;
            }
          }
          if (be.is_atomic) {
            out = "!" + inner;
            return true;
          }
          return false;
        };
        std::string inv1, inv2;
        if (invert_arm(cop.cmp_opcode, 0, 1, inv1) && invert_arm(cop.cmp_opcode2, 2, 3, inv2)) {
          const char* logic = (cop.kind == analysis::CollapseKind::BOOL_AND) ? " || " : " && ";
          return inv1 + logic + inv2;
        }
      }
    }
    if (fused >= 0) {
      const auto& def_inst = ctx.shader.phases[ctx.phase_idx].insts[fused];
      // Invert integer comparisons and float equality (never float </<=/>/>= due to NaN!).
      const char* inv_op = nullptr;
      ValueType cmp_type = ValueType::SINT32;
      switch (def_inst.opcode) {
        case dxbc::Opcode::EQ:
          inv_op = "!=";
          cmp_type = ValueType::FLOAT32;
          break;
        case dxbc::Opcode::NE:
          inv_op = "==";
          cmp_type = ValueType::FLOAT32;
          break;
        case dxbc::Opcode::I_EQ:
          inv_op = "!=";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::I_NE:
          inv_op = "==";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::I_LT:
          inv_op = ">=";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::I_GE:
          inv_op = "<";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::U_LT:
          inv_op = ">=";
          cmp_type = ValueType::UINT32;
          break;
        case dxbc::Opcode::U_GE:
          inv_op = "<";
          cmp_type = ValueType::UINT32;
          break;
        default: break;
      }
      if (inv_op) {
        const auto cmp_mp = def_inst.operands[1].min_precision != dxbc::MinPrecision::DEFAULT
                                ? def_inst.operands[1].min_precision
                                : def_inst.operands[2].min_precision;
        cmp_type = MinPrecToValueType(cmp_mp, cmp_type);
        const uint8_t dst_lane = static_cast<uint8_t>(
            (def_inst.operands[0].write_mask & 1)   ? 0
            : (def_inst.operands[0].write_mask & 2) ? 1
            : (def_inst.operands[0].write_mask & 4) ? 2
                                                    : 3);
        const uint8_t cmp_mask = static_cast<uint8_t>(1u << dst_lane);
        if (ShouldUseUnsignedIntCompare(def_inst, static_cast<uint32_t>(fused), 1, 2, cmp_mask, ctx)) {
          cmp_type = ValueType::UINT32;
        }
        const auto lhs =
            ReadOperandLane(def_inst.operands[1], dst_lane, cmp_type,
                            static_cast<uint32_t>(fused), 1, ctx);
        const auto rhs =
            ReadOperandLane(def_inst.operands[2], dst_lane, cmp_type,
                            static_cast<uint32_t>(fused), 2, ctx);
        return FormatComparisonPair(def_inst.operands[1], def_inst.operands[2],
                                    lhs, rhs, inv_op, cmp_type,
                                    cmp_mask, ctx);
      }
    }
  }
  const auto cond =
      ReadOperandLane(inst.operands[0], 0, ValueType::BOOL, inst_idx, 0, ctx);
  if (ctx.mode == Mode::READABLE) {
    std::string inner = StripOuterBalancedParens(cond.code, ctx.mode);
    if (test_non_zero) return inner;
    // Flip simple (x != 0u) -> x == 0u or (x != 0) -> x == 0 safely.
    const bool is_simple = (inner.find("&&") == std::string::npos && inner.find("||") == std::string::npos && inner.find('?') == std::string::npos);
    if (is_simple) {
      const size_t ne_pos = inner.rfind(" != 0u");
      if (ne_pos != std::string::npos && ne_pos + 6 == inner.size()) {
        return inner.substr(0, ne_pos) + " == 0u";
      }
      const size_t ne_int_pos = inner.rfind(" != 0");
      if (ne_int_pos != std::string::npos && ne_int_pos + 5 == inner.size()) {
        return inner.substr(0, ne_int_pos) + " == 0";
      }
    }
    if (cond.is_atomic) return "!" + inner;
    return "!(" + inner + ")";
  }
  if (test_non_zero) return cond.code;
  return "!(" + WrapParens(cond) + ")";
}

void EmitReturnStmt(EmitContext& ctx) {
  if (ctx.hull_phase_break_on_ret) {
    ctx.Line(ctx.hull_phase_is_loop ? "continue;" : "break;");
    return;
  }
  if (ctx.in_subroutine) {
    ctx.Line("return;");
  } else if (ctx.single_return_output) {
    ctx.Line("return " + ctx.sigs.outputs[0].field_name + ";");
  } else if (ctx.returns_struct) {
    ctx.Line("return o;");
  } else {
    ctx.Line("return;");
  }
}

}  // namespace

bool EmitFlowInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                  EmitContext& ctx) {
  using Op = dxbc::Opcode;
  switch (inst.opcode) {
    case Op::NOP:
      return true;
    case Op::IF:
      if (inst_idx < ctx.is_else_if_head.size() && ctx.is_else_if_head[inst_idx] == 2) {
        if (ctx.indent > 1) ctx.indent--;
        ctx.Line("} else if (" + FormatBoolCond(inst, inst_idx, ctx) + ") {");
        ctx.indent++;
      } else if (auto mit = ctx.merged_if_conds.find(inst_idx);
                 mit != ctx.merged_if_conds.end()) {
        auto wrap_if_needed = [](const std::string& c) -> std::string {
          if (c.find("||") != std::string::npos || c.find('?') != std::string::npos) {
            return "(" + c + ")";
          }
          return c;
        };
        std::string cond = wrap_if_needed(FormatBoolCond(inst, inst_idx, ctx));
        const auto& insts = ctx.shader.phases[ctx.phase_idx].insts;
        for (uint32_t sub_idx : mit->second) {
          cond += " && " + wrap_if_needed(FormatBoolCond(insts[sub_idx], sub_idx, ctx));
        }
        ctx.Line("if (" + cond + ") {");
        ctx.indent++;
      } else {
        ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") {");
        ctx.indent++;
      }
      return true;
    case Op::ELSE:
      if (inst_idx < ctx.is_else_if_head.size() && ctx.is_else_if_head[inst_idx] == 1) {
        return true;
      }
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("} else {");
      ctx.indent++;
      return true;
    case Op::END_IF:
      if (inst_idx < ctx.skip_end_if.size() && ctx.skip_end_if[inst_idx] != 0) {
        return true;
      }
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::LOOP:
      ctx.Line("[loop]");
      if (auto fit = ctx.loop_for_header.find(inst_idx);
          fit != ctx.loop_for_header.end()) {
        ctx.Line(fit->second);
      } else if (inst_idx < ctx.loop_header_break.size() && ctx.loop_header_break[inst_idx] >= 0) {
        const uint32_t bc_idx = static_cast<uint32_t>(ctx.loop_header_break[inst_idx]);
        const auto& bc_inst = ctx.shader.phases[ctx.phase_idx].insts[bc_idx];
        ctx.Line("while (" + FormatBoolCond(bc_inst, bc_idx, ctx, true) + ") {");
      } else {
        ctx.Line("while (true) {");
      }
      ctx.indent++;
      return true;
    case Op::END_LOOP:
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::BREAK:
      ctx.Line("break;");
      return true;
    case Op::BREAK_C:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") break;");
      return true;
    case Op::CONTINUE:
      ctx.Line("continue;");
      return true;
    case Op::CONTINUE_C:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") continue;");
      return true;
    case Op::SWITCH: {
      const auto sel =
          ReadOperandLane(inst.operands[0], 0, ValueType::UINT32, inst_idx, 0, ctx);
      ctx.Line("switch (" + sel.code + ") {");
      ctx.indent += 2;
      return true;
    }
    case Op::CASE: {
      const uint32_t val = inst.operands[0].imm32[0];
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("case " + FormatUint32(val) + ":");
      ctx.indent++;
      return true;
    }
    case Op::DEFAULT:
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("default:");
      ctx.indent++;
      return true;
    case Op::END_SWITCH:
      ctx.indent = (ctx.indent >= 2 ? ctx.indent - 2 : 0);
      ctx.Line("}");
      return true;
    case Op::DISCARD:
      if (ctx.mode == Mode::READABLE && inst.operands[0].type == dxbc::OperandType::IMMEDIATE32) {
        const uint32_t imm = inst.operands[0].imm32[inst.operands[0].SourceLane(0)];
        const bool always_true = inst.test_non_zero ? (imm != 0u) : (imm == 0u);
        if (always_true) ctx.Line("discard;");
        return true;
      }
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") discard;");
      return true;
    case Op::RET:
      EmitReturnStmt(ctx);
      return true;
    case Op::RET_C:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") {");
      ctx.indent++;
      EmitReturnStmt(ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::CALL:
      ctx.Line("sub_l" + std::to_string(inst.operands[0].Reg()) + "();");
      return true;
    case Op::CALL_C:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") sub_l" + std::to_string(inst.operands[1].Reg()) + "();");
      return true;
    case Op::INTERFACE_CALL: {
      const auto& op = inst.operands[0];
      const uint32_t fp_id = op.Reg();
      const auto it = ctx.iface_array_sizes.find(fp_id);
      const uint32_t arr_size = it != ctx.iface_array_sizes.end() ? it->second : 1u;
      if (arr_size <= 1u) {
        ctx.Line("fp" + std::to_string(fp_id) + ".fp" + std::to_string(fp_id) + "_m" + std::to_string(inst.func_index) + "();");
      } else {
        std::string idx_code = "0u";
        if (op.index_dims >= 2) {
          const auto& idx = op.indices[1];
          if (idx.rep == dxbc::IndexRep::IMM32) {
            idx_code = std::to_string(idx.imm) + "u";
          } else if (idx.rel_operand_idx < 0 || static_cast<size_t>(idx.rel_operand_idx) >= ctx.shader.relative_operands.size()) {
            idx_code = "0u";
          } else {
            const auto& rel = ctx.shader.relative_operands[idx.rel_operand_idx];
            if (rel.type == dxbc::OperandType::TEMP) {
              const uint8_t lane = rel.SourceLane(0);
              const StorageBank bank =
                  ctx.PhaseTypes().GetRelUseBank(inst_idx, 0, 1, lane);
              TypedExpr te{TempName(rel.Reg(), bank) + "." + LaneChar(lane),
                           BankToValueType(bank),
                           1,
                           true,
                           false,
                           {}};
              idx_code = Coerce(te, ValueType::UINT32, ctx).code;
            } else {
              idx_code =
                  ReadOperandLane(rel, 0, ValueType::UINT32, inst_idx, 0, ctx)
                      .code;
            }
            if (idx.rep == dxbc::IndexRep::IMM32_PLUS_RELATIVE && idx.imm != 0) {
              idx_code = "(" + idx_code + " + " + std::to_string(idx.imm) + "u)";
            }
          }
        }
        ctx.Line("fp" + std::to_string(fp_id) + "[" + idx_code + "].fp" + std::to_string(fp_id) + "_m" + std::to_string(inst.func_index) + "();");
      }
      return true;
    }
    case Op::EMIT:
      EmitGsStreamEmit(0, ctx);
      return true;
    case Op::CUT:
      EmitGsStreamCut(0, ctx);
      return true;
    case Op::EMIT_THEN_CUT:
      EmitGsStreamEmit(0, ctx);
      EmitGsStreamCut(0, ctx);
      return true;
    case Op::EMIT_STREAM:
      EmitGsStreamEmit(inst.operands[0].Reg(), ctx);
      return true;
    case Op::CUT_STREAM:
      EmitGsStreamCut(inst.operands[0].Reg(), ctx);
      return true;
    case Op::EMIT_THEN_CUT_STREAM:
      EmitGsStreamEmit(inst.operands[0].Reg(), ctx);
      EmitGsStreamCut(inst.operands[0].Reg(), ctx);
      return true;
    case Op::ABORT:
      ctx.Line("/* abort */");
      return true;
    case Op::DEBUG_BREAK:
      ctx.Line("/* debugbreak */");
      return true;
    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit

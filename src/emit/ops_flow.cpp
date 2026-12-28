// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string FormatBoolCond(const dxbc::Instruction& inst, uint32_t inst_idx,
                           EmitContext& ctx, bool invert = false) {
  const bool test_non_zero = invert ? !inst.testNonZero : inst.testNonZero;
  if (ctx.mode == Mode::Readable && !test_non_zero && inst.operands[0].type == dxbc::OperandType::Temp) {
    const uint8_t sl = inst.operands[0].SourceLane(0);
    const int32_t fused = ctx.PhaseTypes().GetFusedDefInst(inst_idx, 0, sl);
    if (fused >= 0) {
      const auto& def_inst = ctx.shader.phases[ctx.phaseIdx].insts[fused];
      // ONLY invert integer comparisons (never float comparisons, due to NaN!).
      const char* inv_op = nullptr;
      ValueType cmp_type = ValueType::Sint32;
      switch (def_inst.opcode) {
        case dxbc::Opcode::IEq:
          inv_op = "!=";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::INe:
          inv_op = "==";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::ILt:
          inv_op = ">=";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::IGe:
          inv_op = "<";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::ULt:
          inv_op = ">=";
          cmp_type = ValueType::Uint32;
          break;
        case dxbc::Opcode::UGe:
          inv_op = "<";
          cmp_type = ValueType::Uint32;
          break;
        default: break;
      }
      if (inv_op) {
        const uint8_t dst_lane = static_cast<uint8_t>(
            (def_inst.operands[0].writeMask & 1)   ? 0
            : (def_inst.operands[0].writeMask & 2) ? 1
            : (def_inst.operands[0].writeMask & 4) ? 2
                                                   : 3);
        const auto lhs =
            ReadOperandLane(def_inst.operands[1], dst_lane, cmp_type,
                            static_cast<uint32_t>(fused), 1, ctx);
        const auto rhs =
            ReadOperandLane(def_inst.operands[2], dst_lane, cmp_type,
                            static_cast<uint32_t>(fused), 2, ctx);
        return WrapForPrec(lhs, ExprPrec::AddSub, ctx.mode) + " " + inv_op + " " + WrapForPrec(rhs, ExprPrec::AddSub, ctx.mode);
      }
    }
  }
  const auto cond =
      ReadOperandLane(inst.operands[0], 0, ValueType::Bool, inst_idx, 0, ctx);
  if (ctx.mode == Mode::Readable) {
    const std::string inner = StripOuterBalancedParens(cond.code, ctx.mode);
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
    return "!(" + inner + ")";
  }
  if (test_non_zero) return cond.code;
  return "!(" + WrapParens(cond) + ")";
}

void EmitReturnStmt(EmitContext& ctx) {
  if (ctx.hullPhaseBreakOnRet) {
    ctx.Line(ctx.hullPhaseIsLoop ? "continue;" : "break;");
    return;
  }
  if (ctx.inSubroutine) {
    ctx.Line("return;");
  } else if (ctx.singleReturnOutput) {
    ctx.Line("return " + ctx.sigs.outputs[0].fieldName + ";");
  } else if (ctx.returnsStruct) {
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
    case Op::Nop:
      return true;
    case Op::If:
      if (inst_idx < ctx.isElseIfHead.size() && ctx.isElseIfHead[inst_idx] == 2) {
        if (ctx.indent > 1) ctx.indent--;
        ctx.Line("} else if (" + FormatBoolCond(inst, inst_idx, ctx) + ") {");
        ctx.indent++;
      } else if (auto mit = ctx.mergedIfConds.find(inst_idx);
                 mit != ctx.mergedIfConds.end()) {
        auto wrap_if_needed = [](const std::string& c) -> std::string {
          if (c.find("||") != std::string::npos || c.find('?') != std::string::npos) {
            return "(" + c + ")";
          }
          return c;
        };
        std::string cond = wrap_if_needed(FormatBoolCond(inst, inst_idx, ctx));
        const auto& insts = ctx.shader.phases[ctx.phaseIdx].insts;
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
    case Op::Else:
      if (inst_idx < ctx.isElseIfHead.size() && ctx.isElseIfHead[inst_idx] == 1) {
        return true;
      }
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("} else {");
      ctx.indent++;
      return true;
    case Op::EndIf:
      if (inst_idx < ctx.skipEndIf.size() && ctx.skipEndIf[inst_idx] != 0) {
        return true;
      }
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::Loop:
      ctx.Line("[loop]");
      if (auto fit = ctx.loopForHeader.find(inst_idx);
          fit != ctx.loopForHeader.end()) {
        ctx.Line(fit->second);
      } else if (inst_idx < ctx.loopHeaderBreak.size() && ctx.loopHeaderBreak[inst_idx] >= 0) {
        const uint32_t bc_idx = static_cast<uint32_t>(ctx.loopHeaderBreak[inst_idx]);
        const auto& bc_inst = ctx.shader.phases[ctx.phaseIdx].insts[bc_idx];
        ctx.Line("while (" + FormatBoolCond(bc_inst, bc_idx, ctx, true) + ") {");
      } else {
        ctx.Line("while (true) {");
      }
      ctx.indent++;
      return true;
    case Op::EndLoop:
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::Break:
      ctx.Line("break;");
      return true;
    case Op::BreakC:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") break;");
      return true;
    case Op::Continue:
      ctx.Line("continue;");
      return true;
    case Op::ContinueC:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") continue;");
      return true;
    case Op::Switch: {
      const auto sel =
          ReadOperandLane(inst.operands[0], 0, ValueType::Uint32, inst_idx, 0, ctx);
      ctx.Line("switch (" + sel.code + ") {");
      ctx.indent += 2;
      return true;
    }
    case Op::Case: {
      const uint32_t val = inst.operands[0].imm32[0];
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("case " + FormatUint32(val) + ":");
      ctx.indent++;
      return true;
    }
    case Op::Default:
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("default:");
      ctx.indent++;
      return true;
    case Op::EndSwitch:
      ctx.indent = (ctx.indent >= 2 ? ctx.indent - 2 : 0);
      ctx.Line("}");
      return true;
    case Op::Discard:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") discard;");
      return true;
    case Op::Ret:
      EmitReturnStmt(ctx);
      return true;
    case Op::RetC:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") {");
      ctx.indent++;
      EmitReturnStmt(ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::Call:
      ctx.Line("sub_l" + std::to_string(inst.operands[0].Reg()) + "();");
      return true;
    case Op::CallC:
      ctx.Line("if (" + FormatBoolCond(inst, inst_idx, ctx) + ") sub_l" + std::to_string(inst.operands[1].Reg()) + "();");
      return true;
    case Op::InterfaceCall: {
      const auto& op = inst.operands[0];
      const uint32_t fp_id = op.Reg();
      const auto it = ctx.ifaceArraySizes.find(fp_id);
      const uint32_t arr_size = it != ctx.ifaceArraySizes.end() ? it->second : 1u;
      if (arr_size <= 1u) {
        ctx.Line("fp" + std::to_string(fp_id) + ".m" + std::to_string(inst.funcIndex) + "();");
      } else {
        std::string idx_code = "0u";
        if (op.indexDims >= 2) {
          const auto& idx = op.indices[1];
          if (idx.rep == dxbc::IndexRep::Imm32) {
            idx_code = std::to_string(idx.imm) + "u";
          } else if (idx.relOperandIdx < 0 || static_cast<size_t>(idx.relOperandIdx) >= ctx.shader.relativeOperands.size()) {
            idx_code = "0u";
          } else {
            const auto& rel = ctx.shader.relativeOperands[idx.relOperandIdx];
            if (rel.type == dxbc::OperandType::Temp) {
              const uint8_t lane = rel.SourceLane(0);
              const StorageBank bank =
                  ctx.PhaseTypes().GetRelUseBank(inst_idx, 0, 1, lane);
              TypedExpr te{TempName(rel.Reg(), bank) + "." + LaneChar(lane),
                           BankToValueType(bank),
                           1,
                           true,
                           false,
                           {},
                           false};
              idx_code = Coerce(te, ValueType::Uint32, ctx).code;
            } else {
              idx_code =
                  ReadOperandLane(rel, 0, ValueType::Uint32, inst_idx, 0, ctx)
                      .code;
            }
            if (idx.rep == dxbc::IndexRep::Imm32PlusRelative && idx.imm != 0) {
              idx_code = "(" + idx_code + " + " + std::to_string(idx.imm) + "u)";
            }
          }
        }
        ctx.Line("fp" + std::to_string(fp_id) + "[" + idx_code + "].m" + std::to_string(inst.funcIndex) + "();");
      }
      return true;
    }
    case Op::Emit:
      EmitGsStreamEmit(0, ctx);
      return true;
    case Op::Cut:
      EmitGsStreamCut(0, ctx);
      return true;
    case Op::EmitThenCut:
      EmitGsStreamEmit(0, ctx);
      EmitGsStreamCut(0, ctx);
      return true;
    case Op::EmitStream:
      EmitGsStreamEmit(inst.operands[0].Reg(), ctx);
      return true;
    case Op::CutStream:
      EmitGsStreamCut(inst.operands[0].Reg(), ctx);
      return true;
    case Op::EmitThenCutStream:
      EmitGsStreamEmit(inst.operands[0].Reg(), ctx);
      EmitGsStreamCut(inst.operands[0].Reg(), ctx);
      return true;
    case Op::Abort:
      ctx.Line("/* abort */");
      return true;
    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit

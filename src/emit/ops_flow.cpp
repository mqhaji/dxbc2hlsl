// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string FormatBoolCond(const dxbc::Instruction& inst, uint32_t instIdx,
                           EmitContext& ctx, bool invert = false) {
  const bool testNonZero = invert ? !inst.testNonZero : inst.testNonZero;
  if (ctx.mode == Mode::Readable && !testNonZero &&
      inst.operands[0].type == dxbc::OperandType::Temp) {
    const uint8_t sl = inst.operands[0].SourceLane(0);
    const int32_t fused = ctx.PhaseTypes().GetFusedDefInst(instIdx, 0, sl);
    if (fused >= 0) {
      const auto& defInst = ctx.shader.phases[ctx.phaseIdx].insts[fused];
      // ONLY invert integer comparisons (never float comparisons, due to NaN!).
      const char* invOp = nullptr;
      ValueType cmpType = ValueType::Sint32;
      switch (defInst.opcode) {
        case dxbc::Opcode::IEq: invOp = "!="; cmpType = ValueType::Sint32; break;
        case dxbc::Opcode::INe: invOp = "=="; cmpType = ValueType::Sint32; break;
        case dxbc::Opcode::ILt: invOp = ">="; cmpType = ValueType::Sint32; break;
        case dxbc::Opcode::IGe: invOp = "<";  cmpType = ValueType::Sint32; break;
        case dxbc::Opcode::ULt: invOp = ">="; cmpType = ValueType::Uint32; break;
        case dxbc::Opcode::UGe: invOp = "<";  cmpType = ValueType::Uint32; break;
        default: break;
      }
      if (invOp) {
        const uint8_t dstLane = static_cast<uint8_t>(
            (defInst.operands[0].writeMask & 1) ? 0
            : (defInst.operands[0].writeMask & 2) ? 1
            : (defInst.operands[0].writeMask & 4) ? 2
                                                  : 3);
        const auto lhs =
            ReadOperandLane(defInst.operands[1], dstLane, cmpType,
                            static_cast<uint32_t>(fused), 1, ctx);
        const auto rhs =
            ReadOperandLane(defInst.operands[2], dstLane, cmpType,
                            static_cast<uint32_t>(fused), 2, ctx);
        return WrapForPrec(lhs, ExprPrec::AddSub, ctx.mode) + " " + invOp +
               " " + WrapForPrec(rhs, ExprPrec::AddSub, ctx.mode);
      }
    }
  }
  const auto cond =
      ReadOperandLane(inst.operands[0], 0, ValueType::Bool, instIdx, 0, ctx);
  if (ctx.mode == Mode::Readable) {
    const std::string inner = StripOuterBalancedParens(cond.code, ctx.mode);
    if (testNonZero) return inner;
    // Flip simple (x != 0u) -> x == 0u or (x != 0) -> x == 0 safely.
    const bool isSimple = (inner.find("&&") == std::string::npos &&
                           inner.find("||") == std::string::npos &&
                           inner.find('?') == std::string::npos);
    if (isSimple) {
      const size_t nePos = inner.rfind(" != 0u");
      if (nePos != std::string::npos && nePos + 6 == inner.size()) {
        return inner.substr(0, nePos) + " == 0u";
      }
      const size_t neIntPos = inner.rfind(" != 0");
      if (neIntPos != std::string::npos && neIntPos + 5 == inner.size()) {
        return inner.substr(0, neIntPos) + " == 0";
      }
    }
    return "!(" + inner + ")";
  }
  if (testNonZero) return cond.code;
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

bool EmitFlowInst(const dxbc::Instruction& inst, uint32_t instIdx,
                  EmitContext& ctx) {
  using Op = dxbc::Opcode;
  switch (inst.opcode) {
    case Op::Nop:
      return true;
    case Op::If:
      if (instIdx < ctx.isElseIfHead.size() && ctx.isElseIfHead[instIdx] == 2) {
        if (ctx.indent > 1) ctx.indent--;
        ctx.Line("} else if (" + FormatBoolCond(inst, instIdx, ctx) + ") {");
        ctx.indent++;
      } else if (auto mit = ctx.mergedIfConds.find(instIdx);
                 mit != ctx.mergedIfConds.end()) {
        auto wrapIfNeeded = [](const std::string& c) -> std::string {
          if (c.find("||") != std::string::npos ||
              c.find('?') != std::string::npos) {
            return "(" + c + ")";
          }
          return c;
        };
        std::string cond = wrapIfNeeded(FormatBoolCond(inst, instIdx, ctx));
        const auto& insts = ctx.shader.phases[ctx.phaseIdx].insts;
        for (uint32_t subIdx : mit->second) {
          cond += " && " +
                  wrapIfNeeded(FormatBoolCond(insts[subIdx], subIdx, ctx));
        }
        ctx.Line("if (" + cond + ") {");
        ctx.indent++;
      } else {
        ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") {");
        ctx.indent++;
      }
      return true;
    case Op::Else:
      if (instIdx < ctx.isElseIfHead.size() && ctx.isElseIfHead[instIdx] == 1) {
        return true;
      }
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("} else {");
      ctx.indent++;
      return true;
    case Op::EndIf:
      if (instIdx < ctx.skipEndIf.size() && ctx.skipEndIf[instIdx] != 0) {
        return true;
      }
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::Loop:
      ctx.Line("[loop]");
      if (auto fit = ctx.loopForHeader.find(instIdx);
          fit != ctx.loopForHeader.end()) {
        ctx.Line(fit->second);
      } else if (instIdx < ctx.loopHeaderBreak.size() &&
                 ctx.loopHeaderBreak[instIdx] >= 0) {
        const uint32_t bcIdx = static_cast<uint32_t>(ctx.loopHeaderBreak[instIdx]);
        const auto& bcInst = ctx.shader.phases[ctx.phaseIdx].insts[bcIdx];
        ctx.Line("while (" + FormatBoolCond(bcInst, bcIdx, ctx, true) + ") {");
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
      ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") break;");
      return true;
    case Op::Continue:
      ctx.Line("continue;");
      return true;
    case Op::ContinueC:
      ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") continue;");
      return true;
    case Op::Switch: {
      const auto sel =
          ReadOperandLane(inst.operands[0], 0, ValueType::Uint32, instIdx, 0, ctx);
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
      ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") discard;");
      return true;
    case Op::Ret:
      EmitReturnStmt(ctx);
      return true;
    case Op::RetC:
      ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") {");
      ctx.indent++;
      EmitReturnStmt(ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::Call:
      ctx.Line("sub_l" + std::to_string(inst.operands[0].Reg()) + "();");
      return true;
    case Op::CallC:
      ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") sub_l" +
               std::to_string(inst.operands[1].Reg()) + "();");
      return true;
    case Op::InterfaceCall: {
      const auto& op = inst.operands[0];
      const uint32_t fpId = op.Reg();
      const auto it = ctx.ifaceArraySizes.find(fpId);
      const uint32_t arrSize = it != ctx.ifaceArraySizes.end() ? it->second : 1u;
      if (arrSize <= 1u) {
        ctx.Line("fp" + std::to_string(fpId) + ".m" +
                 std::to_string(inst.funcIndex) + "();");
      } else {
        std::string idxCode = "0u";
        if (op.indexDims >= 2) {
          const auto& idx = op.indices[1];
          if (idx.rep == dxbc::IndexRep::Imm32) {
            idxCode = std::to_string(idx.imm) + "u";
          } else if (idx.relOperandIdx < 0 ||
                     static_cast<size_t>(idx.relOperandIdx) >= ctx.shader.relativeOperands.size()) {
            idxCode = "0u";
          } else {
            const auto& rel = ctx.shader.relativeOperands[idx.relOperandIdx];
            if (rel.type == dxbc::OperandType::Temp) {
              const uint8_t lane = rel.SourceLane(0);
              const StorageBank bank =
                  ctx.PhaseTypes().GetRelUseBank(instIdx, 0, 1, lane);
              TypedExpr te{TempName(rel.Reg(), bank) + "." + LaneChar(lane),
                           BankToValueType(bank), 1, true, false, {}, false};
              idxCode = Coerce(te, ValueType::Uint32, ctx).code;
            } else {
              idxCode =
                  ReadOperandLane(rel, 0, ValueType::Uint32, instIdx, 0, ctx)
                      .code;
            }
            if (idx.rep == dxbc::IndexRep::Imm32PlusRelative && idx.imm != 0) {
              idxCode = "(" + idxCode + " + " + std::to_string(idx.imm) + "u)";
            }
          }
        }
        ctx.Line("fp" + std::to_string(fpId) + "[" + idxCode + "].m" +
                 std::to_string(inst.funcIndex) + "();");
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

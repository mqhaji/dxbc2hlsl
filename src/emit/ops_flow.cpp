#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string FormatBoolCond(const dxbc::Instruction& inst, uint32_t instIdx,
                           EmitContext& ctx) {
  const auto cond =
      ReadOperandLane(inst.operands[0], 0, ValueType::Bool, instIdx, 0, ctx);
  if (inst.testNonZero) return cond.code;
  return "!(" + WrapParens(cond) + ")";
}

void EmitReturnStmt(EmitContext& ctx) {
  ctx.Line((ctx.returnsStruct && !ctx.inSubroutine) ? "return o;" : "return;");
}

}  // namespace

bool EmitFlowInst(const dxbc::Instruction& inst, uint32_t instIdx,
                  EmitContext& ctx) {
  using Op = dxbc::Opcode;
  switch (inst.opcode) {
    case Op::Nop:
      return true;
    case Op::If:
      ctx.Line("if (" + FormatBoolCond(inst, instIdx, ctx) + ") {");
      ctx.indent++;
      return true;
    case Op::Else:
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("} else {");
      ctx.indent++;
      return true;
    case Op::EndIf:
      if (ctx.indent > 1) ctx.indent--;
      ctx.Line("}");
      return true;
    case Op::Loop:
      ctx.Line("[loop] while (true) {");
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
      ctx.indent++;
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
      if (ctx.indent > 1) ctx.indent--;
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
    case Op::Abort:
      ctx.Line("/* abort */");
      return true;
    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit

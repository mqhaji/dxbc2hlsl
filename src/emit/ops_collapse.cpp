// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include "analysis/collapse.h"

namespace dxbc2hlsl::emit {

bool EmitCollapsedInst(uint32_t instIdx, EmitContext& ctx) {
  const auto& pt = ctx.PhaseTypes();
  if (instIdx >= pt.hasCollapse.size() || pt.hasCollapse[instIdx] == 0) {
    return false;
  }
  const auto it = pt.collapsedOps.find(instIdx);
  if (it == pt.collapsedOps.end()) return false;
  const auto& cop = it->second;
  const auto& phase = ctx.shader.phases[ctx.phaseIdx];
  const auto& sinkInst = phase.insts[instIdx];
  const auto& dst = sinkInst.operands[0];
  const uint8_t dstMask = dst.writeMask & 0xFu;
  const uint8_t dstCount = MaskLaneCount(dstMask);
  const ValueType vt = static_cast<ValueType>(cop.valueType);

  auto readArg = [&](uint8_t i) -> std::string {
    const auto& ref = cop.args[i];
    const auto& srcInst = phase.insts[ref.instIdx];
    dxbc::Operand op = srcInst.operands[ref.opIdx];
    if (ref.forceNeg) {
      if (op.type == dxbc::OperandType::Immediate32) {
        for (int k = 0; k < 4; ++k) op.imm32[k] ^= 0x80000000u;
      } else {
        switch (op.modifier) {
          case dxbc::OperandModifier::None: op.modifier = dxbc::OperandModifier::Neg; break;
          case dxbc::OperandModifier::Neg: op.modifier = dxbc::OperandModifier::None; break;
          case dxbc::OperandModifier::Abs: op.modifier = dxbc::OperandModifier::AbsNeg; break;
          case dxbc::OperandModifier::AbsNeg: op.modifier = dxbc::OperandModifier::Abs; break;
          default: break;
        }
      }
    }
    const auto expr = ReadOperand(op, ref.readMask, vt, ref.instIdx,
                                  ref.opIdx, ctx, ref.isScalar);
    return StripTopLevelNegParens(expr.code, ctx.mode);
  };

  using CK = analysis::CollapseKind;
  std::string code;
  switch (cop.kind) {
    case CK::Saturate:
      code = "saturate(" + readArg(0) + ")";
      break;
    case CK::Clamp:
      code = "clamp(" + readArg(0) + ", " + readArg(1) + ", " + readArg(2) + ")";
      break;
    case CK::Pow:
      code = "pow(" + readArg(0) + ", " + readArg(1) + ")";
      break;
    case CK::Lerp:
      code = "lerp(" + readArg(0) + ", " + readArg(1) + ", " + readArg(2) + ")";
      break;
    case CK::Length:
      code = "length(" + readArg(0) + ")";
      break;
    case CK::Distance:
      code = "distance(" + readArg(0) + ", " + readArg(1) + ")";
      break;
    case CK::Normalize:
      code = "normalize(" + readArg(0) + ")";
      break;
    case CK::Step:
      code = "step(" + readArg(0) + ", " + readArg(1) + ")";
      break;
    case CK::Smoothstep:
      code = "smoothstep(" + readArg(0) + ", " + readArg(1) + ", " + readArg(2) + ")";
      break;
    case CK::Reflect:
      code = "reflect(" + readArg(0) + ", " + readArg(1) + ")";
      break;
    case CK::Sign:
      code = "sign(" + readArg(0) + ")";
      break;
    case CK::Exp:
      code = "exp(" + readArg(0) + ")";
      break;
    case CK::Log:
      code = "log(" + readArg(0) + ")";
      break;
    case CK::Faceforward:
      code = "faceforward(" + readArg(0) + ", " + readArg(1) + ", " + readArg(2) + ")";
      break;
    default:
      return false;
  }

  const bool sat = (cop.kind == CK::Saturate) ? false : sinkInst.saturate;
  TypedExpr res{std::move(code), vt, dstCount, true, false, {}, false};
  WriteOperand(dst, res, instIdx, 0, sat, sinkInst.preciseMask, ctx);
  return true;
}

}  // namespace dxbc2hlsl::emit

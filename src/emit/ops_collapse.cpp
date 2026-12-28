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
    case CK::Lerp: {
      const auto& wRef = cop.args[2];
      const auto& wInst = phase.insts[wRef.instIdx];
      uint8_t dummyLane = 0;
      std::string wStr;
      if (dstCount > 1 &&
          IsSplattedScalarOperand(wInst.operands[wRef.opIdx], wRef.readMask,
                                  dummyLane)) {
        const auto wExpr = ReadOperandLane(
            wInst.operands[wRef.opIdx], FirstMaskLane(wRef.readMask), vt,
            wRef.instIdx, wRef.opIdx, ctx);
        wStr = StripTopLevelNegParens(wExpr.code, ctx.mode);
      } else {
        wStr = readArg(2);
      }
      code = "lerp(" + readArg(0) + ", " + readArg(1) + ", " + wStr + ")";
      break;
    }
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
    case CK::SelectZero: {
      const char* opStr = "==";
      ValueType cmpType = ValueType::Float32;
      switch (static_cast<dxbc::Opcode>(cop.cmpOpcode)) {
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
        default: return false;
      }
      const auto& lRef = cop.args[0];
      const auto& rRef = cop.args[1];
      const auto lhs = ReadOperand(phase.insts[lRef.instIdx].operands[lRef.opIdx],
                                   lRef.readMask, cmpType, lRef.instIdx,
                                   lRef.opIdx, ctx, lRef.isScalar);
      const auto rhs = ReadOperand(phase.insts[rRef.instIdx].operands[rRef.opIdx],
                                   rRef.readMask, cmpType, rRef.instIdx,
                                   rRef.opIdx, ctx, rRef.isScalar);
      std::string valStr = readArg(2);
      if (cop.valOpcode != 0) {
        const char* fn = nullptr;
        switch (static_cast<dxbc::Opcode>(cop.valOpcode)) {
          case dxbc::Opcode::Sqrt:    fn = "sqrt";  break;
          case dxbc::Opcode::Rsq:     fn = "rsqrt"; break;
          case dxbc::Opcode::Rcp:     fn = "rcp";   break;
          case dxbc::Opcode::Exp:     fn = "exp2";  break;
          case dxbc::Opcode::Log:     fn = "log2";  break;
          case dxbc::Opcode::Frc:     fn = "frac";  break;
          case dxbc::Opcode::RoundNe: fn = "round"; break;
          case dxbc::Opcode::RoundNi: fn = "floor"; break;
          case dxbc::Opcode::RoundPi: fn = "ceil";  break;
          case dxbc::Opcode::RoundZ:  fn = "trunc"; break;
          default: return false;
        }
        valStr = std::string(fn) + "(" + valStr + ")";
        if (cop.valSaturate) valStr = "saturate(" + valStr + ")";
      }
      code = "(" + WrapForPrec(lhs, ExprPrec::AddSub, ctx.mode) + " " + opStr +
             " " + WrapForPrec(rhs, ExprPrec::AddSub, ctx.mode) + ") ? " +
             valStr + " : 0.0";
      const bool sat = sinkInst.saturate;
      TypedExpr res{std::move(code), vt, dstCount, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, sat, sinkInst.preciseMask, ctx);
      return true;
    }
    default:
      return false;
  }

  const bool sat = (cop.kind == CK::Saturate) ? false : sinkInst.saturate;
  TypedExpr res{std::move(code), vt, dstCount, true, false, {}, false};
  WriteOperand(dst, res, instIdx, 0, sat, sinkInst.preciseMask, ctx);
  return true;
}

}  // namespace dxbc2hlsl::emit

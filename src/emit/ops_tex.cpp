// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

uint8_t TexCoordLanes(dxbc::ResourceDim dim) {
  switch (dim) {
    case dxbc::ResourceDim::Buffer:
    case dxbc::ResourceDim::Texture1D:
      return 1;
    case dxbc::ResourceDim::Texture1DArray:
    case dxbc::ResourceDim::Texture2D:
    case dxbc::ResourceDim::Texture2DMS:
      return 2;
    case dxbc::ResourceDim::Texture2DArray:
    case dxbc::ResourceDim::Texture2DMSArray:
    case dxbc::ResourceDim::Texture3D:
    case dxbc::ResourceDim::TextureCube:
      return 3;
    case dxbc::ResourceDim::TextureCubeArray:
      return 4;
    default:
      return 2;
  }
}

uint8_t TexGradLanes(dxbc::ResourceDim dim) {
  switch (dim) {
    case dxbc::ResourceDim::Texture1D:
    case dxbc::ResourceDim::Texture1DArray:
      return 1;
    case dxbc::ResourceDim::Texture2D:
    case dxbc::ResourceDim::Texture2DArray:
      return 2;
    case dxbc::ResourceDim::Texture3D:
    case dxbc::ResourceDim::TextureCube:
    case dxbc::ResourceDim::TextureCubeArray:
      return 3;
    default:
      return 2;
  }
}

uint8_t TexOffsetLanes(dxbc::ResourceDim dim) {
  switch (dim) {
    case dxbc::ResourceDim::Texture1D:
    case dxbc::ResourceDim::Texture1DArray:
      return 1;
    case dxbc::ResourceDim::Texture2D:
    case dxbc::ResourceDim::Texture2DArray:
    case dxbc::ResourceDim::Texture2DMS:
    case dxbc::ResourceDim::Texture2DMSArray:
      return 2;
    case dxbc::ResourceDim::Texture3D:
      return 3;
    default:
      return 0;
  }
}

std::string FormatOffsetArg(const dxbc::Instruction& inst, uint8_t lanes) {
  if (lanes == 0) return "";
  std::string s = lanes == 1 ? "int(" : ("int" + std::to_string(lanes) + "(");
  for (uint8_t i = 0; i < lanes; ++i) {
    if (i > 0) s += ", ";
    s += std::to_string(inst.hasSampleOffset ? static_cast<int>(inst.sampleOffset[i]) : 0);
  }
  s.push_back(')');
  return s;
}

std::string SwizzleForDst(const dxbc::Operand& resOp, uint8_t dstMask) {
  std::string s;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dstMask & (1u << c)) != 0) {
      s.push_back(LaneChar(resOp.SourceLane(c)));
    }
  }
  return s;
}

std::string ResExpr(const dxbc::Operand& op, const analysis::SrvLayout* srv,
                    uint32_t instIdx, uint32_t opIdx, EmitContext& ctx) {
  const std::string name = srv ? srv->name : ("t" + std::to_string(op.Reg()));
  if (!srv) return name;
  return FormatResourceAccess(name, op, srv->bindSlot, srv->upperBound,
                              instIdx, opIdx, ctx);
}

std::string UavExpr(const dxbc::Operand& op, const analysis::UavLayout* uav,
                    uint32_t instIdx, uint32_t opIdx, EmitContext& ctx) {
  const std::string name = uav ? uav->name : ("u" + std::to_string(op.Reg()));
  if (!uav) return name;
  return FormatResourceAccess(name, op, uav->bindSlot, uav->upperBound,
                              instIdx, opIdx, ctx);
}

std::string SampExpr(const dxbc::Operand& op,
                     const analysis::SamplerLayout* samp,
                     uint32_t instIdx, uint32_t opIdx, EmitContext& ctx) {
  const std::string name = samp ? samp->name : ("s" + std::to_string(op.Reg()));
  if (!samp) return name;
  return FormatResourceAccess(name, op, samp->bindSlot, samp->upperBound,
                              instIdx, opIdx, ctx);
}

ValueType ReturnTypeToValueType(dxbc::ReturnType rt) {
  switch (rt) {
    case dxbc::ReturnType::Uint:
      return ValueType::Uint32;
    case dxbc::ReturnType::Sint:
      return ValueType::Sint32;
    default:
      return ValueType::Float32;
  }
}

const char* GatherMethod(uint8_t channel, bool isCmp) {
  static constexpr const char* kGather[4] = {"GatherRed", "GatherGreen",
                                             "GatherBlue", "GatherAlpha"};
  static constexpr const char* kGatherCmp[4] = {
      "GatherCmpRed", "GatherCmpGreen", "GatherCmpBlue", "GatherCmpAlpha"};
  return isCmp ? kGatherCmp[channel & 3u] : kGather[channel & 3u];
}

// Formats an input interpolant parameter directly for EvaluateAttribute*.
std::string FormatEvalInputArg(const dxbc::Operand& op, uint8_t dstMask,
                               EmitContext& ctx) {
  const uint8_t count = MaskLaneCount(dstMask);
  if (count == 0) return "0.0";
  // Find single input field covering all masked lanes.
  const analysis::SigField* field = nullptr;
  bool sameField = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dstMask & (1u << c)) == 0) continue;
    const auto* f = ctx.sigs.FindInput(op.Reg(), op.SourceLane(c));
    if (!field) {
      field = f;
    } else if (f != field) {
      sameField = false;
    }
  }
  if (sameField && field) {
    std::string base = field->fieldName;
    if (field->isArray1) base += "[0]";
    if (field->isScalarSysVal || field->laneCount == 1) return base;
    base.push_back('.');
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dstMask & (1u << c)) != 0) {
        const uint8_t local =
            static_cast<uint8_t>((op.SourceLane(c) - field->firstLane) & 3u);
        base.push_back(LaneChar(local));
      }
    }
    return base;
  }
  return "0.0";
}

}  // namespace

bool EmitTexInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;

  switch (inst.opcode) {
    case Op::Sample:
    case Op::SampleB:
    case Op::SampleL:
    case Op::SampleD:
    case Op::SampleC:
    case Op::SampleCLz:
    case Op::SampleClS:
    case Op::SampleBClS:
    case Op::SampleDClS:
    case Op::SampleCClS:
    case Op::SampleLS:
    case Op::SampleCLzS: {
      const bool isStatus =
          (inst.opcode == Op::SampleClS || inst.opcode == Op::SampleBClS ||
           inst.opcode == Op::SampleDClS || inst.opcode == Op::SampleCClS ||
           inst.opcode == Op::SampleLS || inst.opcode == Op::SampleCLzS);
      const bool hasClamp =
          (inst.opcode == Op::SampleClS || inst.opcode == Op::SampleBClS ||
           inst.opcode == Op::SampleDClS || inst.opcode == Op::SampleCClS);
      const uint32_t shift = isStatus ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t coordIdx = 1u + shift;
      const uint32_t resIdx = 2u + shift;
      const uint32_t sampIdx = 3u + shift;
      const auto& coordOp = inst.operands[coordIdx];
      const auto& resOp = inst.operands[resIdx];
      const auto& sampOp = inst.operands[sampIdx];
      const auto* srv = ctx.layout.FindSrv(resOp.Reg());
      const auto* samp = ctx.layout.FindSampler(sampOp.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t coordLanes = TexCoordLanes(dim);
      const uint8_t coordMask = static_cast<uint8_t>((1u << coordLanes) - 1u);
      const auto coord =
          ReadOperand(coordOp, coordMask, ValueType::Float32, instIdx, coordIdx, ctx);
      const std::string coordCode =
          StripTopLevelNegParens(ForceVectorCode(coord, coordLanes), ctx.mode);
      const bool isCmp = (inst.opcode == Op::SampleC ||
                          inst.opcode == Op::SampleCLz ||
                          inst.opcode == Op::SampleCClS ||
                          inst.opcode == Op::SampleCLzS);
      std::string call = ResExpr(resOp, srv, instIdx, resIdx, ctx) + ".";
      switch (inst.opcode) {
        case Op::Sample:
        case Op::SampleClS:   call += "Sample("; break;
        case Op::SampleB:
        case Op::SampleBClS:  call += "SampleBias("; break;
        case Op::SampleL:
        case Op::SampleLS:    call += "SampleLevel("; break;
        case Op::SampleD:
        case Op::SampleDClS:  call += "SampleGrad("; break;
        case Op::SampleC:
        case Op::SampleCClS:  call += "SampleCmp("; break;
        case Op::SampleCLz:
        case Op::SampleCLzS:  call += "SampleCmpLevelZero("; break;
        default: break;
      }
      call += SampExpr(sampOp, samp, instIdx, sampIdx, ctx) + ", " + coordCode;
      uint32_t nextIdx = 4u + shift;
      if (inst.opcode == Op::SampleB || inst.opcode == Op::SampleBClS ||
          inst.opcode == Op::SampleL || inst.opcode == Op::SampleLS ||
          inst.opcode == Op::SampleC || inst.opcode == Op::SampleCClS ||
          inst.opcode == Op::SampleCLz || inst.opcode == Op::SampleCLzS) {
        const auto extra =
            ReadOperandLane(inst.operands[nextIdx], 0, ValueType::Float32, instIdx, nextIdx, ctx);
        call += ", " + StripTopLevelNegParens(extra.code, ctx.mode);
        ++nextIdx;
      } else if (inst.opcode == Op::SampleD || inst.opcode == Op::SampleDClS) {
        const uint8_t gLanes = TexGradLanes(dim);
        const uint8_t gMask = static_cast<uint8_t>((1u << gLanes) - 1u);
        const auto ddx =
            ReadOperand(inst.operands[nextIdx], gMask, ValueType::Float32, instIdx, nextIdx, ctx);
        const auto ddy =
            ReadOperand(inst.operands[nextIdx + 1u], gMask, ValueType::Float32, instIdx, nextIdx + 1u, ctx);
        call += ", " +
                StripTopLevelNegParens(ForceVectorCode(ddx, gLanes), ctx.mode) +
                ", " +
                StripTopLevelNegParens(ForceVectorCode(ddy, gLanes), ctx.mode);
        nextIdx += 2u;
      }
      if (inst.hasSampleOffset || isStatus) {
        const uint8_t offLanes = TexOffsetLanes(dim);
        if (offLanes > 0) call += ", " + FormatOffsetArg(inst, offLanes);
      }
      if (hasClamp) {
        const auto cl =
            ReadOperandLane(inst.operands[nextIdx], 0, ValueType::Float32, instIdx, nextIdx, ctx);
        call += ", " + cl.code;
      }
      if (isStatus) call += ", _ts";
      call += ")";
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const ValueType rt =
          isCmp ? ValueType::Float32
                : ReturnTypeToValueType(srv ? srv->returnType : dxbc::ReturnType::Float);
      if (!isCmp) {
        const std::string swiz = SwizzleForDst(resOp, dstMask);
        if (swiz != "xyzw") call += "." + swiz;
      }
      if (isStatus) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                       instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::Gather4:
    case Op::Gather4C:
    case Op::Gather4Po:
    case Op::Gather4PoC:
    case Op::Gather4S:
    case Op::Gather4CS:
    case Op::Gather4PoS:
    case Op::Gather4PoCS: {
      const bool isStatus =
          (inst.opcode == Op::Gather4S || inst.opcode == Op::Gather4CS ||
           inst.opcode == Op::Gather4PoS || inst.opcode == Op::Gather4PoCS);
      const bool isPo = (inst.opcode == Op::Gather4Po ||
                         inst.opcode == Op::Gather4PoC ||
                         inst.opcode == Op::Gather4PoS ||
                         inst.opcode == Op::Gather4PoCS);
      const bool isCmp = (inst.opcode == Op::Gather4C ||
                          inst.opcode == Op::Gather4PoC ||
                          inst.opcode == Op::Gather4CS ||
                          inst.opcode == Op::Gather4PoCS);
      const uint32_t shift = isStatus ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t coordIdx = 1u + shift;
      const uint32_t offIdx = 2u + shift;
      const uint32_t resIdx = (isPo ? 3u : 2u) + shift;
      const uint32_t sampIdx = (isPo ? 4u : 3u) + shift;
      const auto& coordOp = inst.operands[coordIdx];
      const auto& resOp = inst.operands[resIdx];
      const auto& sampOp = inst.operands[sampIdx];
      const auto* srv = ctx.layout.FindSrv(resOp.Reg());
      const auto* samp = ctx.layout.FindSampler(sampOp.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t coordLanes = TexCoordLanes(dim);
      const uint8_t coordMask = static_cast<uint8_t>((1u << coordLanes) - 1u);
      const auto coord =
          ReadOperand(coordOp, coordMask, ValueType::Float32, instIdx, coordIdx, ctx);
      const uint8_t channel = sampOp.swizzle[0] & 3u;
      std::string call =
          ResExpr(resOp, srv, instIdx, resIdx, ctx) + "." +
          GatherMethod(channel, isCmp) + "(" +
          SampExpr(sampOp, samp, instIdx, sampIdx, ctx) + ", " +
          StripTopLevelNegParens(ForceVectorCode(coord, coordLanes), ctx.mode);
      if (isCmp) {
        const uint32_t cmpIdx = (isPo ? 5u : 4u) + shift;
        const auto cmpVal =
            ReadOperandLane(inst.operands[cmpIdx], 0, ValueType::Float32, instIdx, cmpIdx, ctx);
        call += ", " + StripTopLevelNegParens(cmpVal.code, ctx.mode);
      }
      if (isPo) {
        const uint8_t offLanes = TexOffsetLanes(dim);
        const uint8_t actualOff = offLanes ? offLanes : 2;
        const uint8_t offMask = static_cast<uint8_t>((1u << actualOff) - 1u);
        const auto off =
            ReadOperand(inst.operands[offIdx], offMask, ValueType::Sint32, instIdx, offIdx, ctx);
        call += ", " +
                StripTopLevelNegParens(ForceVectorCode(off, actualOff), ctx.mode);
      } else if (inst.hasSampleOffset || isStatus) {
        const uint8_t offLanes = TexOffsetLanes(dim);
        if (offLanes > 0) call += ", " + FormatOffsetArg(inst, offLanes);
      }
      if (isStatus) call += ", _ts";
      call += ")";
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const std::string swiz = SwizzleForDst(resOp, dstMask);
      if (swiz != "xyzw") call += "." + swiz;
      const ValueType rt =
          ReturnTypeToValueType(srv ? srv->returnType : dxbc::ReturnType::Float);
      if (isStatus) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                       instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::Ld:
    case Op::LdMs:
    case Op::LdS:
    case Op::LdMsS: {
      const bool isStatus = (inst.opcode == Op::LdS || inst.opcode == Op::LdMsS);
      const bool isMs = (inst.opcode == Op::LdMs || inst.opcode == Op::LdMsS);
      const uint32_t shift = isStatus ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addrIdx = 1u + shift;
      const uint32_t resIdx = 2u + shift;
      const auto& addrOp = inst.operands[addrIdx];
      const auto& resOp = inst.operands[resIdx];
      const auto* srv = ctx.layout.FindSrv(resOp.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t addrLanes = (dim == dxbc::ResourceDim::Buffer)
                                    ? 1
                                    : (isMs ? TexCoordLanes(dim)
                                            : static_cast<uint8_t>(TexCoordLanes(dim) + 1));
      const uint8_t addrMask = static_cast<uint8_t>((1u << addrLanes) - 1u);
      const auto addr =
          ReadOperand(addrOp, addrMask, ValueType::Sint32, instIdx, addrIdx, ctx);
      std::string call =
          ResExpr(resOp, srv, instIdx, resIdx, ctx) + ".Load(" +
          StripTopLevelNegParens(ForceVectorCode(addr, addrLanes), ctx.mode);
      if (isMs) {
        const uint32_t sIdxOp = 3u + shift;
        const auto sIdx =
            ReadOperandLane(inst.operands[sIdxOp], 0, ValueType::Sint32, instIdx, sIdxOp, ctx);
        call += ", " + sIdx.code;
      }
      if ((inst.hasSampleOffset || isStatus) && dim != dxbc::ResourceDim::Buffer) {
        const uint8_t offLanes = TexOffsetLanes(dim);
        if (offLanes > 0) call += ", " + FormatOffsetArg(inst, offLanes);
      }
      if (isStatus) call += ", _ts";
      call += ")";
      const ValueType rt =
          ReturnTypeToValueType(srv ? srv->returnType : dxbc::ReturnType::Float);
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const std::string swiz = SwizzleForDst(resOp, dstMask);
      if (swiz != "xyzw") call += "." + swiz;
      if (isStatus) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                       instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::LdUavTyped:
    case Op::LdUavTypedS: {
      const bool isStatus = (inst.opcode == Op::LdUavTypedS);
      const uint32_t shift = isStatus ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addrIdx = 1u + shift;
      const uint32_t uavIdx = 2u + shift;
      const auto& addrOp = inst.operands[addrIdx];
      const auto& uavOp = inst.operands[uavIdx];
      const auto* uav = ctx.layout.FindUav(uavOp.Reg());
      const dxbc::ResourceDim dim =
          uav ? uav->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t coordLanes = TexCoordLanes(dim);
      const uint8_t coordMask = static_cast<uint8_t>((1u << coordLanes) - 1u);
      const auto coord =
          ReadOperand(addrOp, coordMask, ValueType::Uint32, instIdx, addrIdx, ctx);
      const std::string coordCode =
          StripTopLevelNegParens(ForceVectorCode(coord, coordLanes), ctx.mode);
      std::string call =
          isStatus
              ? (UavExpr(uavOp, uav, instIdx, uavIdx, ctx) + ".Load(" +
                 coordCode + ", _ts)")
              : (UavExpr(uavOp, uav, instIdx, uavIdx, ctx) + "[" + coordCode +
                 "]");
      ValueType rt =
          ReturnTypeToValueType(uav ? uav->returnType : dxbc::ReturnType::Float);
      if (uav && uav->isScalar && uav->hasSignedAtomic) rt = ValueType::Sint32;
      const uint8_t dstMask = dst.writeMask & 0xFu;
      if (!uav || !uav->isScalar) {
        const std::string swiz = SwizzleForDst(uavOp, dstMask);
        if (swiz != "xyzw") call += "." + swiz;
      }
      if (isStatus) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                       instIdx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                     instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::ResInfo: {
      const auto& dst = inst.operands[0];
      const auto& mipOp = inst.operands[1];
      const auto& resOp = inst.operands[2];
      const auto* srv = ctx.layout.FindSrv(resOp.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const bool isUint = (inst.resInfoReturn == dxbc::ResInfoReturnType::Uint);
      const bool isRcp =
          (inst.resInfoReturn == dxbc::ResInfoReturnType::RcpFloat);
      const ValueType rt = isUint ? ValueType::Uint32 : ValueType::Float32;
      const std::string st = isUint ? "uint" : "float";
      const std::string zero = isUint ? "0u" : "0.0";
      const std::string name = ResExpr(resOp, srv, instIdx, 2, ctx);
      const auto mip =
          ReadOperandLane(mipOp, 0, ValueType::Uint32, instIdx, 1, ctx);
      std::string v[4] = {zero, zero, zero, zero};

      ctx.Line("{");
      ctx.indent++;
      ctx.Line(st + " _ri0 = " + zero + ", _ri1 = " + zero +
               ", _ri2 = " + zero + ", _ri3 = " + zero + ";");
      switch (dim) {
        case dxbc::ResourceDim::Texture1D:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture1DArray:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = "_ri1";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture2D:
        case dxbc::ResourceDim::TextureCube:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = isRcp ? "(1.0 / _ri1)" : "_ri1";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture2DArray:
        case dxbc::ResourceDim::TextureCubeArray:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri2, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = isRcp ? "(1.0 / _ri1)" : "_ri1";
          v[2] = "_ri2";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture3D:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri2, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = isRcp ? "(1.0 / _ri1)" : "_ri1";
          v[2] = isRcp ? "(1.0 / _ri2)" : "_ri2";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture2DMS:
          ctx.Line(name + ".GetDimensions(_ri0, _ri1, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = isRcp ? "(1.0 / _ri1)" : "_ri1";
          v[3] = zero;
          break;
        case dxbc::ResourceDim::Texture2DMSArray:
          ctx.Line(name + ".GetDimensions(_ri0, _ri1, _ri2, _ri3);");
          v[0] = isRcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = isRcp ? "(1.0 / _ri1)" : "_ri1";
          v[2] = "_ri2";
          v[3] = zero;
          break;
        default:
          ctx.Line(name + ".GetDimensions(_ri0);");
          v[0] = "_ri0";
          break;
      }
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dstMask);
      std::string expr = count == 1 ? "" : (VectorTypeName(rt, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dstMask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        expr += v[resOp.SourceLane(c) & 3u];
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, rt, count, true, false, {}, false},
                   instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::BufInfo: {
      const auto& dst = inst.operands[0];
      const auto& resOp = inst.operands[1];
      bool isStruct = false;
      std::string name;
      if (resOp.type == dxbc::OperandType::UnorderedAccessView) {
        const auto* uav = ctx.layout.FindUav(resOp.Reg());
        isStruct = uav && uav->isStructured;
        name = UavExpr(resOp, uav, instIdx, 1, ctx);
      } else {
        const auto* srv = ctx.layout.FindSrv(resOp.Reg());
        isStruct = srv && srv->isStructured;
        name = ResExpr(resOp, srv, instIdx, 1, ctx);
      }
      ctx.Line("{");
      ctx.indent++;
      ctx.Line("uint _bi0 = 0u, _bi1 = 0u;");
      if (isStruct) {
        ctx.Line(name + ".GetDimensions(_bi0, _bi1);");
      } else {
        ctx.Line(name + ".GetDimensions(_bi0);");
      }
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dstMask);
      std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dstMask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint8_t sl = resOp.SourceLane(c) & 3u;
        expr += sl == 0 ? "_bi0" : (sl == 1 ? "_bi1" : "0u");
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                   instIdx, 0, false, inst.preciseMask, ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::Lod: {
      const auto& dst = inst.operands[0];
      const auto& coordOp = inst.operands[1];
      const auto& resOp = inst.operands[2];
      const auto& sampOp = inst.operands[3];
      const auto* srv = ctx.layout.FindSrv(resOp.Reg());
      const auto* samp = ctx.layout.FindSampler(sampOp.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t gLanes = TexGradLanes(dim);
      const uint8_t gMask = static_cast<uint8_t>((1u << gLanes) - 1u);
      const auto coord =
          ReadOperand(coordOp, gMask, ValueType::Float32, instIdx, 1, ctx);
      const std::string coordCode =
          StripTopLevelNegParens(ForceVectorCode(coord, gLanes), ctx.mode);
      const std::string resName = ResExpr(resOp, srv, instIdx, 2, ctx);
      const std::string sampName = SampExpr(sampOp, samp, instIdx, 3, ctx);
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dstMask);
      std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Float32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dstMask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint8_t sl = resOp.SourceLane(c) & 3u;
        if (sl == 0) {
          expr += resName + ".CalculateLevelOfDetail(" + sampName + ", " + coordCode + ")";
        } else if (sl == 1) {
          expr += resName + ".CalculateLevelOfDetailUnclamped(" + sampName + ", " + coordCode + ")";
        } else {
          expr += "0.0";
        }
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Float32, count, true, false, {}, false},
                   instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::SampleInfo: {
      const auto& dst = inst.operands[0];
      const auto& srcOp = inst.operands[1];
      const bool isUint = (inst.rawToken & 0x800u) != 0;
      const ValueType rt = isUint ? ValueType::Uint32 : ValueType::Float32;
      std::string val;
      if (srcOp.type == dxbc::OperandType::Rasterizer) {
        val = isUint ? "GetRenderTargetSampleCount()"
                     : "(float)GetRenderTargetSampleCount()";
      } else {
        const auto* srv = ctx.layout.FindSrv(srcOp.Reg());
        const std::string name = ResExpr(srcOp, srv, instIdx, 1, ctx);
        const bool isArr = srv && srv->dim == dxbc::ResourceDim::Texture2DMSArray;
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _sw = 0u, _sh = 0u, _sa = 0u, _sc = 0u;");
        if (isArr) {
          ctx.Line(name + ".GetDimensions(_sw, _sh, _sa, _sc);");
        } else {
          ctx.Line(name + ".GetDimensions(_sw, _sh, _sc);");
        }
        WriteOperand(dst, {isUint ? "_sc" : "(float)_sc", rt, 1, true, false, {}, false},
                     instIdx, 0, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      WriteOperand(dst, {val, rt, MaskLaneCount(dst.writeMask & 0xFu), true, false, {}, false},
                   instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::SamplePos: {
      const auto& dst = inst.operands[0];
      const auto& srcOp = inst.operands[1];
      const auto idx =
          ReadOperandLane(inst.operands[2], 0, ValueType::Sint32, instIdx, 2, ctx);
      std::string call;
      if (srcOp.type == dxbc::OperandType::Rasterizer) {
        call = "GetRenderTargetSamplePosition(" + idx.code + ")";
      } else {
        const auto* srv = ctx.layout.FindSrv(srcOp.Reg());
        call = ResExpr(srcOp, srv, instIdx, 1, ctx) + ".GetSamplePosition(" + idx.code + ")";
      }
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dstMask);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line("float2 _sp = " + call + ";");
      std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Float32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dstMask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint8_t sl = srcOp.SourceLane(c) & 3u;
        expr += sl == 0 ? "_sp.x" : (sl == 1 ? "_sp.y" : "0.0");
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Float32, count, true, false, {}, false},
                   instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::EvalCentroid:
    case Op::EvalSampleIndex:
    case Op::EvalSnapped: {
      const auto& dst = inst.operands[0];
      const uint8_t dstMask = dst.writeMask & 0xFu;
      const std::string inArg = FormatEvalInputArg(inst.operands[1], dstMask, ctx);
      std::string call;
      if (inst.opcode == Op::EvalCentroid) {
        call = "EvaluateAttributeCentroid(" + inArg + ")";
      } else if (inst.opcode == Op::EvalSampleIndex) {
        const auto sIdx =
            ReadOperandLane(inst.operands[2], 0, ValueType::Sint32, instIdx, 2, ctx);
        call = "EvaluateAttributeAtSample(" + inArg + ", " + sIdx.code + ")";
      } else {
        const auto off =
            ReadOperand(inst.operands[2], 0x3u, ValueType::Sint32, instIdx, 2, ctx);
        call = "EvaluateAttributeSnapped(" + inArg + ", " + off.code + ")";
      }
      WriteOperand(dst, {call, ValueType::Float32, MaskLaneCount(dstMask), true, false, {}, false},
                   instIdx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit

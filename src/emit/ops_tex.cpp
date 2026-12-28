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

std::string SwizzleForDst(const dxbc::Operand& res_op, uint8_t dst_mask) {
  std::string s;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dst_mask & (1u << c)) != 0) {
      s.push_back(LaneChar(res_op.SourceLane(c)));
    }
  }
  return s;
}

std::string ResExpr(const dxbc::Operand& op, const analysis::SrvLayout* srv,
                    uint32_t inst_idx, uint32_t op_idx, EmitContext& ctx) {
  const std::string name = srv ? srv->name : ("t" + std::to_string(op.Reg()));
  if (!srv) return name;
  return FormatResourceAccess(name, op, srv->bindSlot, srv->upperBound,
                              inst_idx, op_idx, ctx);
}

std::string UavExpr(const dxbc::Operand& op, const analysis::UavLayout* uav,
                    uint32_t inst_idx, uint32_t op_idx, EmitContext& ctx) {
  const std::string name = uav ? uav->name : ("u" + std::to_string(op.Reg()));
  if (!uav) return name;
  return FormatResourceAccess(name, op, uav->bindSlot, uav->upperBound,
                              inst_idx, op_idx, ctx);
}

std::string SampExpr(const dxbc::Operand& op,
                     const analysis::SamplerLayout* samp,
                     uint32_t inst_idx, uint32_t op_idx, EmitContext& ctx) {
  const std::string name = samp ? samp->name : ("s" + std::to_string(op.Reg()));
  if (!samp) return name;
  return FormatResourceAccess(name, op, samp->bindSlot, samp->upperBound,
                              inst_idx, op_idx, ctx);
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

const char* GatherMethod(uint8_t channel, bool is_cmp) {
  static constexpr const char* GATHER[4] = {"GatherRed", "GatherGreen",
                                            "GatherBlue", "GatherAlpha"};
  static constexpr const char* GATHER_CMP[4] = {
      "GatherCmpRed", "GatherCmpGreen", "GatherCmpBlue", "GatherCmpAlpha"};
  return is_cmp ? GATHER_CMP[channel & 3u] : GATHER[channel & 3u];
}

// Formats an input interpolant parameter directly for EvaluateAttribute*.
std::string FormatEvalInputArg(const dxbc::Operand& op, uint8_t dst_mask,
                               EmitContext& ctx) {
  const uint8_t count = MaskLaneCount(dst_mask);
  if (count == 0) return "0.0";
  // Find single input field covering all masked lanes.
  const analysis::SigField* field = nullptr;
  bool same_field = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dst_mask & (1u << c)) == 0) continue;
    const auto* f = ctx.sigs.FindInput(op.Reg(), op.SourceLane(c));
    if (!field) {
      field = f;
    } else if (f != field) {
      same_field = false;
    }
  }
  if (same_field && field) {
    std::string base = field->fieldName;
    if (field->isArray1) base += "[0]";
    if (field->isScalarSysVal || field->laneCount == 1) return base;
    base.push_back('.');
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) != 0) {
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

bool EmitTexInst(const dxbc::Instruction& inst, uint32_t inst_idx,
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
      const bool is_status =
          (inst.opcode == Op::SampleClS || inst.opcode == Op::SampleBClS || inst.opcode == Op::SampleDClS || inst.opcode == Op::SampleCClS || inst.opcode == Op::SampleLS || inst.opcode == Op::SampleCLzS);
      const bool has_clamp =
          (inst.opcode == Op::SampleClS || inst.opcode == Op::SampleBClS || inst.opcode == Op::SampleDClS || inst.opcode == Op::SampleCClS);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t coord_idx = 1u + shift;
      const uint32_t res_idx = 2u + shift;
      const uint32_t samp_idx = 3u + shift;
      const auto& coord_op = inst.operands[coord_idx];
      const auto& res_op = inst.operands[res_idx];
      const auto& samp_op = inst.operands[samp_idx];
      const auto* srv = ctx.layout.FindSrv(res_op.Reg());
      const auto* samp = ctx.layout.FindSampler(samp_op.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t coord_lanes = TexCoordLanes(dim);
      const uint8_t coord_mask = static_cast<uint8_t>((1u << coord_lanes) - 1u);
      const auto coord =
          ReadOperand(coord_op, coord_mask, ValueType::Float32, inst_idx, coord_idx, ctx);
      const std::string coord_code =
          StripTopLevelNegParens(ForceVectorCode(coord, coord_lanes), ctx.mode);
      const bool is_cmp = (inst.opcode == Op::SampleC || inst.opcode == Op::SampleCLz || inst.opcode == Op::SampleCClS || inst.opcode == Op::SampleCLzS);
      std::string call = ResExpr(res_op, srv, inst_idx, res_idx, ctx) + ".";
      switch (inst.opcode) {
        case Op::Sample:
        case Op::SampleClS:  call += "Sample("; break;
        case Op::SampleB:
        case Op::SampleBClS: call += "SampleBias("; break;
        case Op::SampleL:
        case Op::SampleLS:   call += "SampleLevel("; break;
        case Op::SampleD:
        case Op::SampleDClS: call += "SampleGrad("; break;
        case Op::SampleC:
        case Op::SampleCClS: call += "SampleCmp("; break;
        case Op::SampleCLz:
        case Op::SampleCLzS: call += "SampleCmpLevelZero("; break;
        default:             break;
      }
      call += SampExpr(samp_op, samp, inst_idx, samp_idx, ctx) + ", " + coord_code;
      uint32_t next_idx = 4u + shift;
      if (inst.opcode == Op::SampleB || inst.opcode == Op::SampleBClS || inst.opcode == Op::SampleL || inst.opcode == Op::SampleLS || inst.opcode == Op::SampleC || inst.opcode == Op::SampleCClS || inst.opcode == Op::SampleCLz || inst.opcode == Op::SampleCLzS) {
        const auto extra =
            ReadOperandLane(inst.operands[next_idx], 0, ValueType::Float32, inst_idx, next_idx, ctx);
        call += ", " + StripTopLevelNegParens(extra.code, ctx.mode);
        ++next_idx;
      } else if (inst.opcode == Op::SampleD || inst.opcode == Op::SampleDClS) {
        const uint8_t g_lanes = TexGradLanes(dim);
        const uint8_t g_mask = static_cast<uint8_t>((1u << g_lanes) - 1u);
        const auto ddx =
            ReadOperand(inst.operands[next_idx], g_mask, ValueType::Float32, inst_idx, next_idx, ctx);
        const auto ddy =
            ReadOperand(inst.operands[next_idx + 1u], g_mask, ValueType::Float32, inst_idx, next_idx + 1u, ctx);
        call += ", " + StripTopLevelNegParens(ForceVectorCode(ddx, g_lanes), ctx.mode) + ", " + StripTopLevelNegParens(ForceVectorCode(ddy, g_lanes), ctx.mode);
        next_idx += 2u;
      }
      if (inst.hasSampleOffset || is_status) {
        const uint8_t off_lanes = TexOffsetLanes(dim);
        if (off_lanes > 0) call += ", " + FormatOffsetArg(inst, off_lanes);
      }
      if (has_clamp) {
        const auto cl =
            ReadOperandLane(inst.operands[next_idx], 0, ValueType::Float32, inst_idx, next_idx, ctx);
        call += ", " + cl.code;
      }
      if (is_status) call += ", _ts";
      call += ")";
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const ValueType rt =
          is_cmp ? ValueType::Float32
                 : ReturnTypeToValueType(srv ? srv->returnType : dxbc::ReturnType::Float);
      if (!is_cmp) {
        const std::string swiz = SwizzleForDst(res_op, dst_mask);
        if (swiz != "xyzw") call += "." + swiz;
      }
      if (is_status) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                       inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                     inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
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
      const bool is_status =
          (inst.opcode == Op::Gather4S || inst.opcode == Op::Gather4CS || inst.opcode == Op::Gather4PoS || inst.opcode == Op::Gather4PoCS);
      const bool is_po = (inst.opcode == Op::Gather4Po || inst.opcode == Op::Gather4PoC || inst.opcode == Op::Gather4PoS || inst.opcode == Op::Gather4PoCS);
      const bool is_cmp = (inst.opcode == Op::Gather4C || inst.opcode == Op::Gather4PoC || inst.opcode == Op::Gather4CS || inst.opcode == Op::Gather4PoCS);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t coord_idx = 1u + shift;
      const uint32_t off_idx = 2u + shift;
      const uint32_t res_idx = (is_po ? 3u : 2u) + shift;
      const uint32_t samp_idx = (is_po ? 4u : 3u) + shift;
      const auto& coord_op = inst.operands[coord_idx];
      const auto& res_op = inst.operands[res_idx];
      const auto& samp_op = inst.operands[samp_idx];
      const auto* srv = ctx.layout.FindSrv(res_op.Reg());
      const auto* samp = ctx.layout.FindSampler(samp_op.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t coord_lanes = TexCoordLanes(dim);
      const uint8_t coord_mask = static_cast<uint8_t>((1u << coord_lanes) - 1u);
      const auto coord =
          ReadOperand(coord_op, coord_mask, ValueType::Float32, inst_idx, coord_idx, ctx);
      const uint8_t channel = samp_op.swizzle[0] & 3u;
      std::string call =
          ResExpr(res_op, srv, inst_idx, res_idx, ctx) + "." + GatherMethod(channel, is_cmp) + "(" + SampExpr(samp_op, samp, inst_idx, samp_idx, ctx) + ", " + StripTopLevelNegParens(ForceVectorCode(coord, coord_lanes), ctx.mode);
      if (is_cmp) {
        const uint32_t cmp_idx = (is_po ? 5u : 4u) + shift;
        const auto cmp_val =
            ReadOperandLane(inst.operands[cmp_idx], 0, ValueType::Float32, inst_idx, cmp_idx, ctx);
        call += ", " + StripTopLevelNegParens(cmp_val.code, ctx.mode);
      }
      if (is_po) {
        const uint8_t off_lanes = TexOffsetLanes(dim);
        const uint8_t actual_off = off_lanes ? off_lanes : 2;
        const uint8_t off_mask = static_cast<uint8_t>((1u << actual_off) - 1u);
        const auto off =
            ReadOperand(inst.operands[off_idx], off_mask, ValueType::Sint32, inst_idx, off_idx, ctx);
        call += ", " + StripTopLevelNegParens(ForceVectorCode(off, actual_off), ctx.mode);
      } else if (inst.hasSampleOffset || is_status) {
        const uint8_t off_lanes = TexOffsetLanes(dim);
        if (off_lanes > 0) call += ", " + FormatOffsetArg(inst, off_lanes);
      }
      if (is_status) call += ", _ts";
      call += ")";
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const std::string swiz = SwizzleForDst(res_op, dst_mask);
      if (swiz != "xyzw") call += "." + swiz;
      const ValueType rt =
          ReturnTypeToValueType(srv ? srv->returnType : dxbc::ReturnType::Float);
      if (is_status) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                       inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                     inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::Ld:
    case Op::LdMs:
    case Op::LdS:
    case Op::LdMsS: {
      const bool is_status = (inst.opcode == Op::LdS || inst.opcode == Op::LdMsS);
      const bool is_ms = (inst.opcode == Op::LdMs || inst.opcode == Op::LdMsS);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addr_idx = 1u + shift;
      const uint32_t res_idx = 2u + shift;
      const auto& addr_op = inst.operands[addr_idx];
      const auto& res_op = inst.operands[res_idx];
      const auto* srv = ctx.layout.FindSrv(res_op.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t addr_lanes = (dim == dxbc::ResourceDim::Buffer)
                                     ? 1
                                     : (is_ms ? TexCoordLanes(dim)
                                              : static_cast<uint8_t>(TexCoordLanes(dim) + 1));
      const uint8_t addr_mask = static_cast<uint8_t>((1u << addr_lanes) - 1u);
      const auto addr =
          ReadOperand(addr_op, addr_mask, ValueType::Sint32, inst_idx, addr_idx, ctx);
      std::string call =
          ResExpr(res_op, srv, inst_idx, res_idx, ctx) + ".Load(" + StripTopLevelNegParens(ForceVectorCode(addr, addr_lanes), ctx.mode);
      if (is_ms) {
        const uint32_t s_idx_op = 3u + shift;
        const auto s_idx =
            ReadOperandLane(inst.operands[s_idx_op], 0, ValueType::Sint32, inst_idx, s_idx_op, ctx);
        call += ", " + s_idx.code;
      }
      if ((inst.hasSampleOffset || is_status) && dim != dxbc::ResourceDim::Buffer) {
        const uint8_t off_lanes = TexOffsetLanes(dim);
        if (off_lanes > 0) call += ", " + FormatOffsetArg(inst, off_lanes);
      }
      if (is_status) call += ", _ts";
      call += ")";
      const ValueType rt =
          ReturnTypeToValueType(srv ? srv->returnType : dxbc::ReturnType::Float);
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const std::string swiz = SwizzleForDst(res_op, dst_mask);
      if (swiz != "xyzw") call += "." + swiz;
      if (is_status) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                       inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                     inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::LdUavTyped:
    case Op::LdUavTypedS: {
      const bool is_status = (inst.opcode == Op::LdUavTypedS);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addr_idx = 1u + shift;
      const uint32_t uav_idx = 2u + shift;
      const auto& addr_op = inst.operands[addr_idx];
      const auto& uav_op = inst.operands[uav_idx];
      const auto* uav = ctx.layout.FindUav(uav_op.Reg());
      const dxbc::ResourceDim dim =
          uav ? uav->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t coord_lanes = TexCoordLanes(dim);
      const uint8_t coord_mask = static_cast<uint8_t>((1u << coord_lanes) - 1u);
      const auto coord =
          ReadOperand(addr_op, coord_mask, ValueType::Uint32, inst_idx, addr_idx, ctx);
      const std::string coord_code =
          StripTopLevelNegParens(ForceVectorCode(coord, coord_lanes), ctx.mode);
      std::string call =
          is_status
              ? (UavExpr(uav_op, uav, inst_idx, uav_idx, ctx) + ".Load(" + coord_code + ", _ts)")
              : (UavExpr(uav_op, uav, inst_idx, uav_idx, ctx) + "[" + coord_code + "]");
      ValueType rt =
          ReturnTypeToValueType(uav ? uav->returnType : dxbc::ReturnType::Float);
      if (uav && uav->isScalar && uav->hasSignedAtomic) rt = ValueType::Sint32;
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      if (!uav || !uav->isScalar) {
        const std::string swiz = SwizzleForDst(uav_op, dst_mask);
        if (swiz != "xyzw") call += "." + swiz;
      }
      if (is_status) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        if (dst.type == dxbc::OperandType::Null) {
          ctx.Line(call + ";");
        } else {
          WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                       inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, rt, MaskLaneCount(dst_mask), true, false, {}, false},
                     inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::ResInfo: {
      const auto& dst = inst.operands[0];
      const auto& mip_op = inst.operands[1];
      const auto& res_op = inst.operands[2];
      const auto* srv = ctx.layout.FindSrv(res_op.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const bool is_uint = (inst.resInfoReturn == dxbc::ResInfoReturnType::Uint);
      const bool is_rcp =
          (inst.resInfoReturn == dxbc::ResInfoReturnType::RcpFloat);
      const ValueType rt = is_uint ? ValueType::Uint32 : ValueType::Float32;
      const std::string st = is_uint ? "uint" : "float";
      const std::string zero = is_uint ? "0u" : "0.0";
      const std::string name = ResExpr(res_op, srv, inst_idx, 2, ctx);
      const auto mip =
          ReadOperandLane(mip_op, 0, ValueType::Uint32, inst_idx, 1, ctx);
      std::string v[4] = {zero, zero, zero, zero};

      ctx.Line("{");
      ctx.indent++;
      ctx.Line(st + " _ri0 = " + zero + ", _ri1 = " + zero + ", _ri2 = " + zero + ", _ri3 = " + zero + ";");
      switch (dim) {
        case dxbc::ResourceDim::Texture1D:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture1DArray:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = "_ri1";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture2D:
        case dxbc::ResourceDim::TextureCube:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = is_rcp ? "(1.0 / _ri1)" : "_ri1";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture2DArray:
        case dxbc::ResourceDim::TextureCubeArray:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri2, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = is_rcp ? "(1.0 / _ri1)" : "_ri1";
          v[2] = "_ri2";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture3D:
          ctx.Line(name + ".GetDimensions(" + mip.code + ", _ri0, _ri1, _ri2, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = is_rcp ? "(1.0 / _ri1)" : "_ri1";
          v[2] = is_rcp ? "(1.0 / _ri2)" : "_ri2";
          v[3] = "_ri3";
          break;
        case dxbc::ResourceDim::Texture2DMS:
          ctx.Line(name + ".GetDimensions(_ri0, _ri1, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = is_rcp ? "(1.0 / _ri1)" : "_ri1";
          v[3] = zero;
          break;
        case dxbc::ResourceDim::Texture2DMSArray:
          ctx.Line(name + ".GetDimensions(_ri0, _ri1, _ri2, _ri3);");
          v[0] = is_rcp ? "(1.0 / _ri0)" : "_ri0";
          v[1] = is_rcp ? "(1.0 / _ri1)" : "_ri1";
          v[2] = "_ri2";
          v[3] = zero;
          break;
        default:
          ctx.Line(name + ".GetDimensions(_ri0);");
          v[0] = "_ri0";
          break;
      }
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dst_mask);
      std::string expr = count == 1 ? "" : (VectorTypeName(rt, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dst_mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        expr += v[res_op.SourceLane(c) & 3u];
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, rt, count, true, false, {}, false},
                   inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::BufInfo: {
      const auto& dst = inst.operands[0];
      const auto& res_op = inst.operands[1];
      bool is_struct = false;
      std::string name;
      if (res_op.type == dxbc::OperandType::UnorderedAccessView) {
        const auto* uav = ctx.layout.FindUav(res_op.Reg());
        is_struct = uav && uav->isStructured;
        name = UavExpr(res_op, uav, inst_idx, 1, ctx);
      } else {
        const auto* srv = ctx.layout.FindSrv(res_op.Reg());
        is_struct = srv && srv->isStructured;
        name = ResExpr(res_op, srv, inst_idx, 1, ctx);
      }
      ctx.Line("{");
      ctx.indent++;
      ctx.Line("uint _bi0 = 0u, _bi1 = 0u;");
      if (is_struct) {
        ctx.Line(name + ".GetDimensions(_bi0, _bi1);");
      } else {
        ctx.Line(name + ".GetDimensions(_bi0);");
      }
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dst_mask);
      std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dst_mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint8_t sl = res_op.SourceLane(c) & 3u;
        expr += sl == 0 ? "_bi0" : (sl == 1 ? "_bi1" : "0u");
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                   inst_idx, 0, false, inst.preciseMask, ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::Lod: {
      const auto& dst = inst.operands[0];
      const auto& coord_op = inst.operands[1];
      const auto& res_op = inst.operands[2];
      const auto& samp_op = inst.operands[3];
      const auto* srv = ctx.layout.FindSrv(res_op.Reg());
      const auto* samp = ctx.layout.FindSampler(samp_op.Reg());
      const dxbc::ResourceDim dim =
          srv ? srv->dim : dxbc::ResourceDim::Texture2D;
      const uint8_t g_lanes = TexGradLanes(dim);
      const uint8_t g_mask = static_cast<uint8_t>((1u << g_lanes) - 1u);
      const auto coord =
          ReadOperand(coord_op, g_mask, ValueType::Float32, inst_idx, 1, ctx);
      const std::string coord_code =
          StripTopLevelNegParens(ForceVectorCode(coord, g_lanes), ctx.mode);
      const std::string res_name = ResExpr(res_op, srv, inst_idx, 2, ctx);
      const std::string samp_name = SampExpr(samp_op, samp, inst_idx, 3, ctx);
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dst_mask);
      std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Float32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dst_mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint8_t sl = res_op.SourceLane(c) & 3u;
        if (sl == 0) {
          expr += res_name + ".CalculateLevelOfDetail(" + samp_name + ", " + coord_code + ")";
        } else if (sl == 1) {
          expr += res_name + ".CalculateLevelOfDetailUnclamped(" + samp_name + ", " + coord_code + ")";
        } else {
          expr += "0.0";
        }
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Float32, count, true, false, {}, false},
                   inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::SampleInfo: {
      const auto& dst = inst.operands[0];
      const auto& src_op = inst.operands[1];
      const bool is_uint = (inst.rawToken & 0x800u) != 0;
      const ValueType rt = is_uint ? ValueType::Uint32 : ValueType::Float32;
      std::string val;
      if (src_op.type == dxbc::OperandType::Rasterizer) {
        val = is_uint ? "GetRenderTargetSampleCount()"
                      : "(float)GetRenderTargetSampleCount()";
      } else {
        const auto* srv = ctx.layout.FindSrv(src_op.Reg());
        const std::string name = ResExpr(src_op, srv, inst_idx, 1, ctx);
        const bool is_arr = srv && srv->dim == dxbc::ResourceDim::Texture2DMSArray;
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _sw = 0u, _sh = 0u, _sa = 0u, _sc = 0u;");
        if (is_arr) {
          ctx.Line(name + ".GetDimensions(_sw, _sh, _sa, _sc);");
        } else {
          ctx.Line(name + ".GetDimensions(_sw, _sh, _sc);");
        }
        WriteOperand(dst, {is_uint ? "_sc" : "(float)_sc", rt, 1, true, false, {}, false},
                     inst_idx, 0, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      WriteOperand(dst, {val, rt, MaskLaneCount(dst.writeMask & 0xFu), true, false, {}, false},
                   inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::SamplePos: {
      const auto& dst = inst.operands[0];
      const auto& src_op = inst.operands[1];
      const auto idx =
          ReadOperandLane(inst.operands[2], 0, ValueType::Sint32, inst_idx, 2, ctx);
      std::string call;
      if (src_op.type == dxbc::OperandType::Rasterizer) {
        call = "GetRenderTargetSamplePosition(" + idx.code + ")";
      } else {
        const auto* srv = ctx.layout.FindSrv(src_op.Reg());
        call = ResExpr(src_op, srv, inst_idx, 1, ctx) + ".GetSamplePosition(" + idx.code + ")";
      }
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(dst_mask);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line("float2 _sp = " + call + ";");
      std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Float32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dst_mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint8_t sl = src_op.SourceLane(c) & 3u;
        expr += sl == 0 ? "_sp.x" : (sl == 1 ? "_sp.y" : "0.0");
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Float32, count, true, false, {}, false},
                   inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::EvalCentroid:
    case Op::EvalSampleIndex:
    case Op::EvalSnapped:     {
      const auto& dst = inst.operands[0];
      const uint8_t dst_mask = dst.writeMask & 0xFu;
      const std::string in_arg = FormatEvalInputArg(inst.operands[1], dst_mask, ctx);
      std::string call;
      if (inst.opcode == Op::EvalCentroid) {
        call = "EvaluateAttributeCentroid(" + in_arg + ")";
      } else if (inst.opcode == Op::EvalSampleIndex) {
        const auto s_idx =
            ReadOperandLane(inst.operands[2], 0, ValueType::Sint32, inst_idx, 2, ctx);
        call = "EvaluateAttributeAtSample(" + in_arg + ", " + s_idx.code + ")";
      } else {
        const auto off =
            ReadOperand(inst.operands[2], 0x3u, ValueType::Sint32, inst_idx, 2, ctx);
        call = "EvaluateAttributeSnapped(" + in_arg + ", " + off.code + ")";
      }
      WriteOperand(dst, {call, ValueType::Float32, MaskLaneCount(dst_mask), true, false, {}, false},
                   inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit

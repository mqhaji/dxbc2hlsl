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
    s += std::to_string(static_cast<int>(inst.sampleOffset[i]));
  }
  s.push_back(')');
  return s;
}

std::string ResExpr(const dxbc::Operand& op, const analysis::SrvLayout* srv) {
  std::string name = srv ? srv->name : ("t" + std::to_string(op.Reg()));
  return name;
}

std::string SampExpr(const dxbc::Operand& op,
                     const analysis::SamplerLayout* samp) {
  return samp ? samp->name : ("s" + std::to_string(op.Reg()));
}

}  // namespace

bool EmitTexInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;
  if (inst.opcode == Op::Sample) {
    const auto& dst = inst.operands[0];
    const auto& coordOp = inst.operands[1];
    const auto& resOp = inst.operands[2];
    const auto& sampOp = inst.operands[3];
    const auto* srv = ctx.layout.FindSrv(resOp.Reg());
    const auto* samp = ctx.layout.FindSampler(sampOp.Reg());
    const dxbc::ResourceDim dim =
        srv ? srv->dim : dxbc::ResourceDim::Texture2D;
    const uint8_t coordLanes = TexCoordLanes(dim);
    const uint8_t coordMask = static_cast<uint8_t>((1u << coordLanes) - 1u);
    const auto coord =
        ReadOperand(coordOp, coordMask, ValueType::Float32, instIdx, 1, ctx);
    std::string call = ResExpr(resOp, srv) + ".Sample(" + SampExpr(sampOp, samp) +
                       ", " + coord.code;
    if (inst.hasSampleOffset) {
      const uint8_t offLanes = TexOffsetLanes(dim);
      if (offLanes > 0) call += ", " + FormatOffsetArg(inst, offLanes);
    }
    call += ")";
    const uint8_t dstMask = dst.writeMask & 0xFu;
    if (dstMask != 0xFu) call += "." + MaskSuffix(dstMask);
    WriteOperand(dst, {call, ValueType::Float32, MaskLaneCount(dstMask), true, false, {}, false},
                 instIdx, 0, inst.saturate, inst.preciseMask, ctx);
    return true;
  }

  if (inst.opcode == Op::Ld) {
    const auto& dst = inst.operands[0];
    const auto& addrOp = inst.operands[1];
    const auto& resOp = inst.operands[2];
    const auto* srv = ctx.layout.FindSrv(resOp.Reg());
    const dxbc::ResourceDim dim =
        srv ? srv->dim : dxbc::ResourceDim::Texture2D;
    const uint8_t addrLanes = (dim == dxbc::ResourceDim::Buffer) ? 1 : (TexCoordLanes(dim) + 1);
    const uint8_t addrMask = static_cast<uint8_t>((1u << addrLanes) - 1u);
    const auto addr =
        ReadOperand(addrOp, addrMask, ValueType::Sint32, instIdx, 1, ctx);
    std::string call = ResExpr(resOp, srv) + ".Load(" + addr.code;
    if (inst.hasSampleOffset && dim != dxbc::ResourceDim::Buffer) {
      const uint8_t offLanes = TexOffsetLanes(dim);
      if (offLanes > 0) call += ", " + FormatOffsetArg(inst, offLanes);
    }
    call += ")";
    ValueType rt = ValueType::Float32;
    if (srv) {
      if (srv->returnType == dxbc::ReturnType::Uint) rt = ValueType::Uint32;
      else if (srv->returnType == dxbc::ReturnType::Sint) rt = ValueType::Sint32;
    }
    const uint8_t dstMask = dst.writeMask & 0xFu;
    if (dstMask != 0xFu) call += "." + MaskSuffix(dstMask);
    WriteOperand(dst, {call, rt, MaskLaneCount(dstMask), true, false, {}, false},
                 instIdx, 0, inst.saturate, inst.preciseMask, ctx);
    return true;
  }

  return false;
}

}  // namespace dxbc2hlsl::emit

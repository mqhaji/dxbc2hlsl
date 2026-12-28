#include "emit/emitter.h"

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

bool HasSysVal(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& phase : shader.phases) {
    for (const auto& d : phase.decls) {
      if (d.numOperands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

bool HasInterfaces(const dxbc::DecodedShader& shader) {
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DclInterface) return true;
    }
  }
  return false;
}

void AppendMainSignatureWithGlobals(EmitContext& ctx, std::string& out) {
  const bool isCs = (ctx.shader.stage == dxbc::ShaderStage::Compute);
  if (isCs) {
    out += "[numthreads(" + std::to_string(ctx.shader.threadGroupSize[0]) +
           ", " + std::to_string(ctx.shader.threadGroupSize[1]) + ", " +
           std::to_string(ctx.shader.threadGroupSize[2]) + ")]\n";
  }
  if ((ctx.shader.globalFlags & dxbc::GlobalFlags::kForceEarlyDepthStencil) != 0) {
    out += "[earlydepthstencil]\n";
  }
  out += ctx.returnsStruct ? "PSOut main(" : "void main(";
  bool first = true;
  std::string copies;
  auto addParam = [&](const std::string& p, const std::string& dstGlobal,
                      const std::string& srcParam) {
    if (!first) out += ",\n          ";
    first = false;
    out += p;
    copies += "  " + dstGlobal + " = " + srcParam + ";\n";
  };

  if (!isCs) {
    for (const auto& f : ctx.sigs.inputs) {
      std::string type;
      if (f.sysVal == dxbc::SystemValue::IsFrontFace) {
        type = "bool";
      } else if (f.isScalarSysVal || f.laneCount == 1) {
        type = ScalarTypeName(f.type);
      } else {
        type = VectorTypeName(f.type, f.laneCount);
      }
      std::string p;
      if (ctx.shader.stage == dxbc::ShaderStage::Pixel &&
          !f.isPostInterpSysVal) {
        p += analysis::InterpolationQualifier(f.interp);
      }
      const std::string pname = "_in_" + f.fieldName;
      p += type + " " + pname + (f.isArray1 ? "[1]" : "") + " : " + f.semantic;
      addParam(p, f.isArray1 ? (f.fieldName + "[0]") : f.fieldName,
               f.isArray1 ? (pname + "[0]") : pname);
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputPrimitiveId)) {
      addParam("uint _in_vPrim : SV_PrimitiveID", "vPrim", "_in_vPrim");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputCoverageMask)) {
      addParam("uint _in_vCoverage : SV_Coverage", "vCoverage", "_in_vCoverage");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InnerCoverage)) {
      addParam("uint _in_vInnerCoverage : SV_InnerCoverage", "vInnerCoverage",
               "_in_vInnerCoverage");
    }
  } else {
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputThreadId)) {
      addParam("uint3 _in_vThreadID : SV_DispatchThreadID", "vThreadID",
               "_in_vThreadID");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputThreadGroupId)) {
      addParam("uint3 _in_vThreadGroupID : SV_GroupID", "vThreadGroupID",
               "_in_vThreadGroupID");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputThreadIdInGroup)) {
      addParam("uint3 _in_vThreadIDInGroup : SV_GroupThreadID",
               "vThreadIDInGroup", "_in_vThreadIDInGroup");
    }
    if (HasSysVal(ctx.shader,
                  dxbc::OperandType::InputThreadIdInGroupFlattened)) {
      addParam("uint _in_vThreadIDInGroupFlattened : SV_GroupIndex",
               "vThreadIDInGroupFlattened", "_in_vThreadIDInGroupFlattened");
    }
  }
  out += ") {\n";
  if (ctx.returnsStruct) out += "  o = (PSOut)0;\n";
  out += copies;
}

}  // namespace

bool EmitSingleInstAll(const dxbc::Instruction& inst, uint32_t instIdx,
                       EmitContext& ctx, std::string& error) {
  if (EmitAluInst(inst, instIdx, ctx)) return true;
  if (EmitDoubleInst(inst, instIdx, ctx)) return true;
  if (EmitFlowInst(inst, instIdx, ctx)) return true;
  if (EmitTexInst(inst, instIdx, ctx)) return true;
  if (EmitMemInst(inst, instIdx, ctx)) return true;
  error = "Unhandled opcode " +
          std::to_string(static_cast<uint32_t>(inst.opcode)) +
          " at inst " + std::to_string(instIdx);
  return false;
}

bool EmitHlsl(const dxbc::DecodedShader& shader,
              const analysis::ShaderLayout& layout,
              const analysis::SignatureLayout& sigs,
              const analysis::ShaderTypeAnalysis& types,
              const dxbc::IfceInfo& ifce, const dxbc::DebugInfo& debugInfo,
              const Options& options, std::string& outHlsl,
              std::string& error) {
  outHlsl.clear();
  const size_t estInsts = shader.phases.empty() ? 0 : shader.phases[0].insts.size();
  outHlsl.reserve(estInsts * 64 + 2048);

  EmitContext ctx{shader, layout, sigs, types};
  ctx.ifce = &ifce;
  ctx.debugInfo = &debugInfo;
  ctx.mode = options.mode;
  ctx.emitDebugNames = options.emitDebugNames;
  ctx.emitComments = options.emitComments;
  ctx.body.reserve(estInsts * 64 + 1024);
  ctx.returnsStruct = (shader.stage != dxbc::ShaderStage::Compute &&
                       !sigs.outputs.empty());
  ctx.phaseIdx = 0;

  if (shader.phases.empty()) {
    EmitDecls(ctx, outHlsl);
    outHlsl += "}\n";
    return true;
  }

  // Stage-specific dispatch (GS / DS / HS / IFCE)
  if (shader.stage == dxbc::ShaderStage::Geometry) {
    return EmitGeometryShader(ctx, outHlsl, error);
  }
  if (shader.stage == dxbc::ShaderStage::Domain) {
    return EmitDomainShader(ctx, outHlsl, error);
  }
  if (shader.stage == dxbc::ShaderStage::Hull) {
    return EmitHullShader(ctx, outHlsl, error);
  }
  if (HasInterfaces(shader)) {
    return EmitInterfaceShader(ctx, outHlsl, error);
  }

  const auto& phase = shader.phases[0];
  const auto& pt = ctx.PhaseTypes();
  ctx.hasSubroutines = pt.hasSubroutines;

  if (!ctx.hasSubroutines) {
    for (uint32_t i = 0; i < phase.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      if (!EmitSingleInstAll(phase.insts[i], i, ctx, error)) return false;
    }
    EmitDecls(ctx, outHlsl);
    outHlsl += ctx.body;
    outHlsl += "}\n";
    return true;
  }

  // Subroutine path: split at first Label. Emit each sub_lK() before main().
  size_t firstLabel = phase.insts.size();
  for (size_t i = 0; i < phase.insts.size(); ++i) {
    if (phase.insts[i].opcode == dxbc::Opcode::Label) {
      firstLabel = i;
      break;
    }
  }

  std::string subsCode;
  ctx.inSubroutine = true;
  size_t i = firstLabel;
  while (i < phase.insts.size()) {
    if (phase.insts[i].opcode != dxbc::Opcode::Label) {
      ++i;
      continue;
    }
    const uint32_t lbl = phase.insts[i].operands[0].Reg();
    ctx.body.clear();
    ctx.indent = 1;
    ++i;
    while (i < phase.insts.size() &&
           phase.insts[i].opcode != dxbc::Opcode::Label) {
      if (!EmitSingleInstAll(phase.insts[i], static_cast<uint32_t>(i), ctx, error)) {
        return false;
      }
      ++i;
    }
    subsCode += "void sub_l" + std::to_string(lbl) + "() {\n" + ctx.body + "}\n\n";
  }

  // Emit main() instructions before firstLabel.
  ctx.inSubroutine = false;
  ctx.body.clear();
  ctx.indent = 1;
  for (size_t k = 0; k < firstLabel; ++k) {
    if (pt.IsDefSkipped(static_cast<uint32_t>(k))) continue;
    if (!EmitSingleInstAll(phase.insts[k], static_cast<uint32_t>(k), ctx, error)) {
      return false;
    }
  }

  EmitDecls(ctx, outHlsl);
  outHlsl += subsCode;
  AppendMainSignatureWithGlobals(ctx, outHlsl);
  outHlsl += ctx.body;
  outHlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

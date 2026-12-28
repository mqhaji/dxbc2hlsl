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
  if (EmitCollapsedInst(instIdx, ctx)) return true;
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

  if (ctx.mode == Mode::Readable) {
    const size_t n = phase.insts.size();
    ctx.isElseIfHead.assign(n, 0);
    ctx.skipEndIf.assign(n, 0);
    std::vector<size_t> matchEnd(n, n);
    std::vector<size_t> ifStack;
    for (size_t k = 0; k < n; ++k) {
      const auto op = phase.insts[k].opcode;
      if (op == dxbc::Opcode::If || op == dxbc::Opcode::Loop ||
          op == dxbc::Opcode::Switch) {
        ifStack.push_back(k);
      } else if (op == dxbc::Opcode::EndIf || op == dxbc::Opcode::EndLoop ||
                 op == dxbc::Opcode::EndSwitch) {
        if (!ifStack.empty()) {
          matchEnd[ifStack.back()] = k;
          ifStack.pop_back();
        }
      }
    }
    auto nextLive = [&](size_t idx) -> size_t {
      while (idx < n && pt.IsDefSkipped(static_cast<uint32_t>(idx))) ++idx;
      return idx;
    };
    std::vector<size_t> elseForIf(n, n);
    std::vector<size_t> stack2;
    for (size_t k = 0; k < n; ++k) {
      const auto op = phase.insts[k].opcode;
      if (op == dxbc::Opcode::If) stack2.push_back(k);
      else if (op == dxbc::Opcode::Else && !stack2.empty()) {
        elseForIf[stack2.back()] = k;
      } else if (op == dxbc::Opcode::EndIf && !stack2.empty()) {
        stack2.pop_back();
      }
    }
    for (size_t outerIf = 0; outerIf < n; ++outerIf) {
      const size_t e = elseForIf[outerIf];
      const size_t outerEnd = matchEnd[outerIf];
      if (e >= n || outerEnd >= n) continue;
      const size_t innerIf = nextLive(e + 1);
      if (innerIf >= outerEnd || phase.insts[innerIf].opcode != dxbc::Opcode::If) {
        continue;
      }
      const size_t innerEnd = matchEnd[innerIf];
      if (innerEnd >= outerEnd) continue;
      if (nextLive(innerEnd + 1) == outerEnd) {
        ctx.isElseIfHead[e] = 1;
        ctx.isElseIfHead[innerIf] = 2;
        ctx.skipEndIf[innerEnd] = 1;
      }
    }
    ctx.loopHeaderBreak.assign(n, -1);
    ctx.skipInst.assign(n, 0);
    ctx.mergedIfConds.clear();
    for (size_t outerIf = 0; outerIf < n; ++outerIf) {
      if (phase.insts[outerIf].opcode != dxbc::Opcode::If) continue;
      if (ctx.skipInst[outerIf] != 0) continue;
      if (elseForIf[outerIf] < n) continue;
      const size_t outerEnd = matchEnd[outerIf];
      if (outerEnd >= n) continue;
      size_t curIf = outerIf;
      size_t curEnd = outerEnd;
      std::vector<uint32_t> chain;
      while (true) {
        const size_t inner = nextLive(curIf + 1);
        if (inner >= curEnd || phase.insts[inner].opcode != dxbc::Opcode::If) {
          break;
        }
        if (elseForIf[inner] < n) break;
        const size_t innerEnd = matchEnd[inner];
        if (innerEnd >= curEnd || nextLive(innerEnd + 1) != curEnd) break;
        chain.push_back(static_cast<uint32_t>(inner));
        ctx.skipInst[inner] = 1;
        ctx.skipEndIf[innerEnd] = 1;
        curIf = inner;
        curEnd = innerEnd;
      }
      if (!chain.empty()) {
        ctx.mergedIfConds[static_cast<uint32_t>(outerIf)] = std::move(chain);
      }
    }
    for (size_t lp = 0; lp < n; ++lp) {
      if (phase.insts[lp].opcode != dxbc::Opcode::Loop) continue;
      const size_t endLp = matchEnd[lp];
      if (endLp >= n) continue;
      const size_t bc = nextLive(lp + 1);
      if (bc < endLp && phase.insts[bc].opcode == dxbc::Opcode::BreakC) {
        ctx.loopHeaderBreak[lp] = static_cast<int32_t>(bc);
        ctx.skipInst[bc] = 1;
      }
    }
  }

  if (!ctx.hasSubroutines) {
    for (uint32_t i = 0; i < phase.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      if (i < ctx.skipInst.size() && ctx.skipInst[i] != 0) continue;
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

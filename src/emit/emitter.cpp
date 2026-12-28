#include "emit/emitter.h"

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

bool EmitHlsl(const dxbc::DecodedShader& shader,
              const analysis::ShaderLayout& layout,
              const analysis::SignatureLayout& sigs,
              const analysis::ShaderTypeAnalysis& types,
              const Options& options, std::string& outHlsl,
              std::string& error) {
  (void)options;
  outHlsl.clear();
  outHlsl.reserve(4096);

  EmitContext ctx{shader, layout, sigs, types};
  ctx.body.reserve(4096);
  ctx.returnsStruct = (shader.stage != dxbc::ShaderStage::Compute &&
                       !sigs.outputs.empty());
  ctx.phaseIdx = 0;

  if (!shader.phases.empty()) {
    const auto& phase = shader.phases[0];
    const auto& pt = ctx.PhaseTypes();
    for (uint32_t i = 0; i < phase.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      const auto& inst = phase.insts[i];
      if (EmitAluInst(inst, i, ctx)) continue;
      if (EmitFlowInst(inst, i, ctx)) continue;
      if (EmitTexInst(inst, i, ctx)) continue;
      if (EmitMemInst(inst, i, ctx)) continue;
      error = "Unhandled opcode " +
              std::to_string(static_cast<uint32_t>(inst.opcode)) +
              " at inst " + std::to_string(i);
      return false;
    }
  }

  // Emit header, conditional helpers, declarations, entry signature, then body.
  EmitDecls(ctx, outHlsl);
  outHlsl += ctx.body;
  outHlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

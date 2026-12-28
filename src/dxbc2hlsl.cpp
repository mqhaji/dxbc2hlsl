#include "dxbc2hlsl/dxbc2hlsl.h"

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "analysis/types.h"
#include "dxbc/container.h"
#include "dxbc/decoder.h"
#include "dxbc/ifce.h"
#include "dxbc/rdef.h"
#include "dxbc/spdb.h"
#include "emit/emitter.h"

namespace dxbc2hlsl {

Result Decompile(std::span<const uint8_t> dxbcBytes, const Options& options) {
  Result result;

  dxbc::Container container;
  if (!dxbc::ParseContainer(dxbcBytes, container, result.error)) {
    return result;
  }

  dxbc::DecodedShader shader;
  if (!dxbc::DecodeShader(container.shdr, shader, result.error)) {
    return result;
  }
  result.targetProfile = shader.ProfileString();

  dxbc::ReflectionInfo rdef;
  if (!container.rdef.empty()) {
    std::string rdefErr;
    if (!dxbc::ParseRdef(container.rdef, rdef, rdefErr)) {
      result.warnings.push_back("RDEF parse warning: " + rdefErr);
      rdef = {};
    }
  }

  std::vector<dxbc::SignatureElement> isgn, osgn, pcsg;
  if (!dxbc::ParseSignatureChunk(container.isgn, container.isgnHasStream,
                                 container.isgnHasMinPrec, isgn,
                                 result.error)) {
    return result;
  }
  if (!dxbc::ParseSignatureChunk(container.osgn, container.osgnHasStream,
                                 container.osgnHasMinPrec, osgn,
                                 result.error)) {
    return result;
  }
  if (!dxbc::ParseSignatureChunk(container.pcsg, container.pcsgHasStream,
                                 container.pcsgHasMinPrec, pcsg,
                                 result.error)) {
    return result;
  }

  dxbc::IfceInfo ifce;
  if (!container.ifce.empty()) {
    std::string ifceErr;
    if (!dxbc::ParseIfce(container.ifce, ifce, ifceErr)) {
      result.warnings.push_back("IFCE parse warning: " + ifceErr);
      ifce = {};
    }
  }

  dxbc::DebugInfo debugInfo;
  if (options.emitDebugNames && !container.spdb.empty()) {
    dxbc::ParseDebugInfo(container.spdb, container.spdbFourCC, debugInfo);
  }

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto sigs = analysis::BuildSignatureLayout(
      shader, isgn, osgn, pcsg, options.mode, &layout);
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, options.mode);

  if (!emit::EmitHlsl(shader, layout, sigs, types, ifce, debugInfo, options,
                      result.hlsl, result.error)) {
    return result;
  }

  result.ok = true;
  return result;
}

}  // namespace dxbc2hlsl

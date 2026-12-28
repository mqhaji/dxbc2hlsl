// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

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

Result Decompile(std::span<const uint8_t> dxbc_bytes, const Options& options) {
  Result result;

  dxbc::Container container;
  if (!dxbc::ParseContainer(dxbc_bytes, container, result.error)) {
    return result;
  }

  dxbc::DecodedShader shader;
  if (!dxbc::DecodeShader(container.shdr, shader, result.error)) {
    return result;
  }
  result.targetProfile = shader.ProfileString();

  dxbc::ReflectionInfo rdef;
  if (!container.rdef.empty()) {
    std::string rdef_err;
    if (!dxbc::ParseRdef(container.rdef, rdef, rdef_err)) {
      result.warnings.push_back("RDEF parse warning: " + rdef_err);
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
    std::string ifce_err;
    if (!dxbc::ParseIfce(container.ifce, ifce, ifce_err)) {
      result.warnings.push_back("IFCE parse warning: " + ifce_err);
      ifce = {};
    }
  }

  dxbc::DebugInfo debug_info;
  if (options.emitDebugNames && !container.spdb.empty()) {
    dxbc::ParseDebugInfo(container.spdb, container.spdbFourCC, debug_info);
  }

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto sigs = analysis::BuildSignatureLayout(
      shader, isgn, osgn, pcsg, options.mode, &layout);
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, options.mode);

  if (!emit::EmitHlsl(shader, layout, sigs, types, ifce, debug_info, options,
                      result.hlsl, result.error)) {
    return result;
  }

  result.ok = true;
  return result;
}

namespace {

std::string StageToShortName(dxbc::ShaderStage stage) {
  switch (stage) {
    case dxbc::ShaderStage::Pixel:    return "ps";
    case dxbc::ShaderStage::Vertex:   return "vs";
    case dxbc::ShaderStage::Geometry: return "gs";
    case dxbc::ShaderStage::Hull:     return "hs";
    case dxbc::ShaderStage::Domain:   return "ds";
    case dxbc::ShaderStage::Compute:  return "cs";
    default:                          return "unknown";
  }
}

std::string SrvKindString(const analysis::SrvLayout& s) {
  if (s.isRaw) return "ByteAddressBuffer";
  if (s.isStructured) return "StructuredBuffer";
  switch (s.dim) {
    case dxbc::ResourceDim::Buffer:           return "Buffer";
    case dxbc::ResourceDim::Texture1D:        return "Texture1D";
    case dxbc::ResourceDim::Texture1DArray:   return "Texture1DArray";
    case dxbc::ResourceDim::Texture2D:        return "Texture2D";
    case dxbc::ResourceDim::Texture2DArray:   return "Texture2DArray";
    case dxbc::ResourceDim::Texture2DMS:      return "Texture2DMS";
    case dxbc::ResourceDim::Texture2DMSArray: return "Texture2DMSArray";
    case dxbc::ResourceDim::Texture3D:        return "Texture3D";
    case dxbc::ResourceDim::TextureCube:      return "TextureCube";
    case dxbc::ResourceDim::TextureCubeArray: return "TextureCubeArray";
    default:                                  return "Texture";
  }
}

std::string UavKindString(const analysis::UavLayout& u) {
  const std::string p = u.isRov ? "RasterizerOrdered" : "RW";
  if (u.isRaw) return p + "ByteAddressBuffer";
  if (u.isStructured) return p + "StructuredBuffer";
  switch (u.dim) {
    case dxbc::ResourceDim::Buffer:         return p + "Buffer";
    case dxbc::ResourceDim::Texture1D:      return p + "Texture1D";
    case dxbc::ResourceDim::Texture1DArray: return p + "Texture1DArray";
    case dxbc::ResourceDim::Texture2D:      return p + "Texture2D";
    case dxbc::ResourceDim::Texture2DArray: return p + "Texture2DArray";
    case dxbc::ResourceDim::Texture3D:      return p + "Texture3D";
    default:                                return p + "Texture";
  }
}

}  // namespace

std::vector<DebugSourceFile> ExtractDebugSources(
    std::span<const uint8_t> dxbc_bytes) {
  std::vector<DebugSourceFile> result;
  dxbc::Container container;
  std::string err;
  if (!dxbc::ParseContainer(dxbc_bytes, container, err) || container.spdb.empty()) {
    return result;
  }
  std::vector<dxbc::DebugSourceChunkFile> raw_files;
  if (!dxbc::ExtractSdbgSources(container.spdb, container.spdbFourCC,
                                raw_files)) {
    return result;
  }
  result.reserve(raw_files.size());
  for (auto& f : raw_files) {
    result.push_back({std::move(f.filename), std::move(f.content)});
  }
  return result;
}

InspectInfo Inspect(std::span<const uint8_t> dxbc_bytes) {
  InspectInfo info;
  dxbc::Container container;
  if (!dxbc::ParseContainer(dxbc_bytes, container, info.error)) {
    return info;
  }
  dxbc::DecodedShader shader;
  if (!dxbc::DecodeShader(container.shdr, shader, info.error)) {
    return info;
  }
  info.targetProfile = shader.ProfileString();
  info.stage = StageToShortName(shader.stage);
  info.tempCount = shader.tempCount;
  for (const auto& ph : shader.phases) {
    info.instructionCount += static_cast<uint32_t>(ph.insts.size());
  }

  dxbc::ReflectionInfo rdef;
  if (!container.rdef.empty()) {
    std::string rdef_err;
    if (dxbc::ParseRdef(container.rdef, rdef, rdef_err)) {
      info.hasRdef = rdef.valid;
    }
  }

  std::vector<dxbc::SignatureElement> isgn, osgn, pcsg;
  if (!dxbc::ParseSignatureChunk(container.isgn, container.isgnHasStream,
                                 container.isgnHasMinPrec, isgn, info.error)) {
    return info;
  }
  if (!dxbc::ParseSignatureChunk(container.osgn, container.osgnHasStream,
                                 container.osgnHasMinPrec, osgn, info.error)) {
    return info;
  }
  if (!dxbc::ParseSignatureChunk(container.pcsg, container.pcsgHasStream,
                                 container.pcsgHasMinPrec, pcsg, info.error)) {
    return info;
  }

  if (!container.spdb.empty()) {
    dxbc::DebugInfo dbg;
    if (dxbc::ParseDebugInfo(container.spdb, container.spdbFourCC, dbg)) {
      info.hasDebugInfo = true;
      info.sourceFile = std::move(dbg.sourceFile);
      info.entryPoint = std::move(dbg.entryPoint);
      info.compilerInfo = std::move(dbg.compilerInfo);
    }
    std::vector<dxbc::DebugSourceChunkFile> raw_files;
    if (dxbc::ExtractSdbgSources(container.spdb, container.spdbFourCC,
                                 raw_files)) {
      info.debugSourceFileCount = static_cast<uint32_t>(raw_files.size());
    }
  }

  auto format_sem = [](const dxbc::SignatureElement& e) {
    return e.semanticIndex > 0
               ? (e.semanticName + std::to_string(e.semanticIndex))
               : e.semanticName;
  };
  info.inputCount = static_cast<uint32_t>(isgn.size());
  for (const auto& e : isgn) info.inputSemantics.push_back(format_sem(e));
  info.outputCount = static_cast<uint32_t>(osgn.size());
  for (const auto& e : osgn) info.outputSemantics.push_back(format_sem(e));

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  info.cbufferCount = static_cast<uint32_t>(layout.cbuffers.size());
  info.srvCount = static_cast<uint32_t>(layout.srvs.size());
  info.uavCount = static_cast<uint32_t>(layout.uavs.size());
  info.samplerCount = static_cast<uint32_t>(layout.samplers.size());
  info.tgsmCount = static_cast<uint32_t>(layout.tgsm.size());

  for (const auto& c : layout.cbuffers) {
    info.resources.push_back({c.bindSlot, c.space, c.rangeId, c.name, "cbuffer"});
  }
  for (const auto& s : layout.srvs) {
    info.resources.push_back(
        {s.bindSlot, s.space, s.rangeId, s.name, SrvKindString(s)});
  }
  for (const auto& u : layout.uavs) {
    info.resources.push_back(
        {u.bindSlot, u.space, u.rangeId, u.name, UavKindString(u)});
  }
  for (const auto& s : layout.samplers) {
    info.resources.push_back(
        {s.bindSlot, s.space, s.rangeId, s.name,
         s.mode == dxbc::SamplerMode::Comparison ? "SamplerComparisonState"
                                                 : "SamplerState"});
  }

  info.ok = true;
  return info;
}

}  // namespace dxbc2hlsl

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
  result.target_profile = shader.ProfileString();

  dxbc::ReflectionInfo rdef;
  if (!container.rdef.empty()) {
    std::string rdef_err;
    if (!dxbc::ParseRdef(container.rdef, rdef, rdef_err)) {
      result.warnings.push_back("RDEF parse warning: " + rdef_err);
      rdef = {};
    }
  }

  std::vector<dxbc::SignatureElement> isgn, osgn, pcsg;
  if (!dxbc::ParseSignatureChunk(container.isgn, container.isgn_has_stream,
                                 container.isgn_has_min_prec, isgn,
                                 result.error)) {
    return result;
  }
  if (!dxbc::ParseSignatureChunk(container.osgn, container.osgn_has_stream,
                                 container.osgn_has_min_prec, osgn,
                                 result.error)) {
    return result;
  }
  if (!dxbc::ParseSignatureChunk(container.pcsg, container.pcsg_has_stream,
                                 container.pcsg_has_min_prec, pcsg,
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
  if (options.emit_debug_names && !container.spdb.empty()) {
    dxbc::ParseDebugInfo(container.spdb, container.spdb_four_cc, debug_info,
                         true);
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
    case dxbc::ShaderStage::PIXEL:    return "ps";
    case dxbc::ShaderStage::VERTEX:   return "vs";
    case dxbc::ShaderStage::GEOMETRY: return "gs";
    case dxbc::ShaderStage::HULL:     return "hs";
    case dxbc::ShaderStage::Domain:   return "ds";
    case dxbc::ShaderStage::COMPUTE:  return "cs";
    default:                          return "unknown";
  }
}

std::string SrvKindString(const analysis::SrvLayout& s) {
  if (s.is_raw) return "ByteAddressBuffer";
  if (s.is_structured) return "StructuredBuffer";
  switch (s.dim) {
    case dxbc::ResourceDim::BUFFER:             return "Buffer";
    case dxbc::ResourceDim::TEXTURE1_D:         return "Texture1D";
    case dxbc::ResourceDim::TEXTURE1_D_ARRAY:   return "Texture1DArray";
    case dxbc::ResourceDim::TEXTURE2_D:         return "Texture2D";
    case dxbc::ResourceDim::TEXTURE2_D_ARRAY:   return "Texture2DArray";
    case dxbc::ResourceDim::TEXTURE2_DMS:       return "Texture2DMS";
    case dxbc::ResourceDim::TEXTURE2_DMS_ARRAY: return "Texture2DMSArray";
    case dxbc::ResourceDim::TEXTURE3_D:         return "Texture3D";
    case dxbc::ResourceDim::TEXTURE_CUBE:       return "TextureCube";
    case dxbc::ResourceDim::TEXTURE_CUBE_ARRAY: return "TextureCubeArray";
    default:                                    return "Texture";
  }
}

std::string UavKindString(const analysis::UavLayout& u) {
  const std::string p = u.is_rov ? "RasterizerOrdered" : "RW";
  if (u.is_raw) return p + "ByteAddressBuffer";
  if (u.is_structured) return p + "StructuredBuffer";
  switch (u.dim) {
    case dxbc::ResourceDim::BUFFER:           return p + "Buffer";
    case dxbc::ResourceDim::TEXTURE1_D:       return p + "Texture1D";
    case dxbc::ResourceDim::TEXTURE1_D_ARRAY: return p + "Texture1DArray";
    case dxbc::ResourceDim::TEXTURE2_D:       return p + "Texture2D";
    case dxbc::ResourceDim::TEXTURE2_D_ARRAY: return p + "Texture2DArray";
    case dxbc::ResourceDim::TEXTURE3_D:       return p + "Texture3D";
    default:                                  return p + "Texture";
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
  if (!dxbc::ExtractSdbgSources(container.spdb, container.spdb_four_cc,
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
  info.target_profile = shader.ProfileString();
  info.stage = StageToShortName(shader.stage);
  info.temp_count = shader.temp_count;
  for (const auto& ph : shader.phases) {
    info.instruction_count += static_cast<uint32_t>(ph.insts.size());
  }

  dxbc::ReflectionInfo rdef;
  if (!container.rdef.empty()) {
    std::string rdef_err;
    if (dxbc::ParseRdef(container.rdef, rdef, rdef_err)) {
      info.has_rdef = rdef.valid;
    }
  }

  std::vector<dxbc::SignatureElement> isgn, osgn, pcsg;
  if (!dxbc::ParseSignatureChunk(container.isgn, container.isgn_has_stream,
                                 container.isgn_has_min_prec, isgn, info.error)) {
    return info;
  }
  if (!dxbc::ParseSignatureChunk(container.osgn, container.osgn_has_stream,
                                 container.osgn_has_min_prec, osgn, info.error)) {
    return info;
  }
  if (!dxbc::ParseSignatureChunk(container.pcsg, container.pcsg_has_stream,
                                 container.pcsg_has_min_prec, pcsg, info.error)) {
    return info;
  }

  if (!container.spdb.empty()) {
    dxbc::DebugInfo dbg;
    if (dxbc::ParseDebugInfo(container.spdb, container.spdb_four_cc, dbg)) {
      info.has_debug_info = true;
      info.source_file = std::move(dbg.source_file);
      info.entry_point = std::move(dbg.entry_point);
      info.compiler_info = std::move(dbg.compiler_info);
    }
    std::vector<dxbc::DebugSourceChunkFile> raw_files;
    if (dxbc::ExtractSdbgSources(container.spdb, container.spdb_four_cc,
                                 raw_files)) {
      info.debug_source_file_count = static_cast<uint32_t>(raw_files.size());
    }
  }

  auto format_sem = [](const dxbc::SignatureElement& e) {
    return e.semantic_index > 0
               ? (e.semantic_name + std::to_string(e.semantic_index))
               : e.semantic_name;
  };
  info.input_count = static_cast<uint32_t>(isgn.size());
  for (const auto& e : isgn) info.input_semantics.push_back(format_sem(e));
  info.output_count = static_cast<uint32_t>(osgn.size());
  for (const auto& e : osgn) info.output_semantics.push_back(format_sem(e));

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  info.cbuffer_count = static_cast<uint32_t>(layout.cbuffers.size());
  info.srv_count = static_cast<uint32_t>(layout.srvs.size());
  info.uav_count = static_cast<uint32_t>(layout.uavs.size());
  info.sampler_count = static_cast<uint32_t>(layout.samplers.size());
  info.tgsm_count = static_cast<uint32_t>(layout.tgsm.size());

  for (const auto& c : layout.cbuffers) {
    info.resources.push_back({c.bind_slot, c.space, c.range_id, c.name, "cbuffer"});
  }
  for (const auto& s : layout.srvs) {
    info.resources.push_back(
        {s.bind_slot, s.space, s.range_id, s.name, SrvKindString(s)});
  }
  for (const auto& u : layout.uavs) {
    info.resources.push_back(
        {u.bind_slot, u.space, u.range_id, u.name, UavKindString(u)});
  }
  for (const auto& s : layout.samplers) {
    info.resources.push_back(
        {s.bind_slot, s.space, s.range_id, s.name,
         s.mode == dxbc::SamplerMode::COMPARISON ? "SamplerComparisonState"
                                                 : "SamplerState"});
  }

  info.ok = true;
  return info;
}

}  // namespace dxbc2hlsl

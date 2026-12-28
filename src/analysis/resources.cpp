// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/resources.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace dxbc2hlsl::analysis {

namespace {

const dxbc::ReflectionResource* FindRdefResource(
    const dxbc::ReflectionInfo& rdef, bool is_sm51, dxbc::ShaderInputType group,
    uint32_t range_or_slot, uint32_t space) {
  if (!rdef.valid) return nullptr;
  auto matches_group = [group](dxbc::ShaderInputType t) {
    switch (group) {
      case dxbc::ShaderInputType::CBuffer:
        return t == dxbc::ShaderInputType::CBuffer;
      case dxbc::ShaderInputType::Sampler:
        return t == dxbc::ShaderInputType::Sampler;
      case dxbc::ShaderInputType::Texture:
        return t == dxbc::ShaderInputType::TBuffer || t == dxbc::ShaderInputType::Texture || t == dxbc::ShaderInputType::Structured || t == dxbc::ShaderInputType::ByteAddress;
      case dxbc::ShaderInputType::UavRWTyped:
        return t == dxbc::ShaderInputType::UavRWTyped || t == dxbc::ShaderInputType::UavRWStructured || t == dxbc::ShaderInputType::UavRWByteAddress || t == dxbc::ShaderInputType::UavAppendStructured || t == dxbc::ShaderInputType::UavConsumeStructured || t == dxbc::ShaderInputType::UavRWStructuredWithCounter;
      default:
        return false;
    }
  };
  for (const auto& r : rdef.resources) {
    if (!matches_group(r.type)) continue;
    if (is_sm51) {
      if (r.rangeId == range_or_slot) return &r;
    } else {
      if (r.bindPoint == range_or_slot && r.space == space) return &r;
    }
  }
  return nullptr;
}

}  // namespace

std::string StructTypeNameForResource(bool is_uav, uint32_t range_id) {
  return (is_uav ? "u" : "t") + std::to_string(range_id) + "_t";
}

ValueType ReflectionScalarToValueType(dxbc::ShaderVarType t) {
  switch (t) {
    case dxbc::ShaderVarType::Bool:
      return ValueType::Uint32;
    case dxbc::ShaderVarType::Int:
    case dxbc::ShaderVarType::Min12Int:
    case dxbc::ShaderVarType::Min16Int:
      return ValueType::Sint32;
    case dxbc::ShaderVarType::Uint:
    case dxbc::ShaderVarType::Uint8:
    case dxbc::ShaderVarType::Min16Uint:
      return ValueType::Uint32;
    case dxbc::ShaderVarType::Double:
      return ValueType::Double64;
    case dxbc::ShaderVarType::Min8Float:
    case dxbc::ShaderVarType::Min10Float:
    case dxbc::ShaderVarType::Min16Float:
    case dxbc::ShaderVarType::Float:
    default:
      return ValueType::Float32;
  }
}

const CBufferLayout* ShaderLayout::FindCBuffer(uint32_t range_id) const {
  if (range_id < cbufferIdx.size()) {
    const int32_t idx = cbufferIdx[range_id];
    return idx >= 0 ? &cbuffers[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& c : cbuffers) {
    if (c.rangeId == range_id) return &c;
  }
  return nullptr;
}
const SrvLayout* ShaderLayout::FindSrv(uint32_t range_id) const {
  if (range_id < srvIdx.size()) {
    const int32_t idx = srvIdx[range_id];
    return idx >= 0 ? &srvs[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& s : srvs) {
    if (s.rangeId == range_id) return &s;
  }
  return nullptr;
}
const UavLayout* ShaderLayout::FindUav(uint32_t range_id) const {
  if (range_id < uavIdx.size()) {
    const int32_t idx = uavIdx[range_id];
    return idx >= 0 ? &uavs[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& u : uavs) {
    if (u.rangeId == range_id) return &u;
  }
  return nullptr;
}
const SamplerLayout* ShaderLayout::FindSampler(uint32_t range_id) const {
  if (range_id < samplerIdx.size()) {
    const int32_t idx = samplerIdx[range_id];
    return idx >= 0 ? &samplers[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& s : samplers) {
    if (s.rangeId == range_id) return &s;
  }
  return nullptr;
}
const TgsmLayout* ShaderLayout::FindTgsm(uint32_t reg) const {
  for (const auto& g : tgsm) {
    if (g.reg == reg) return &g;
  }
  return nullptr;
}
const IndexableTempLayout* ShaderLayout::FindIndexableTemp(
    uint32_t reg, size_t phase_idx) const {
  for (const auto& x : indexableTemps) {
    if (x.reg == reg && x.phaseIdx == phase_idx) return &x;
  }
  for (const auto& x : indexableTemps) {
    if (x.reg == reg) return &x;
  }
  return nullptr;
}

bool ShaderLayout::TryGetConstAddrOffset(size_t phase_idx, uint32_t inst_idx,
                                         uint32_t op_idx, uint8_t lane,
                                         uint32_t& out_byte_off) const {
  const uint64_t key = (static_cast<uint64_t>(phase_idx) << 32) | (static_cast<uint64_t>(inst_idx) << 8) | (static_cast<uint64_t>(op_idx & 0xFu) << 2) | static_cast<uint64_t>(lane & 3u);
  const auto it = constAddrOffsets.find(key);
  if (it == constAddrOffsets.end()) return false;
  out_byte_off = it->second;
  return true;
}

ShaderLayout BuildShaderLayout(const dxbc::DecodedShader& shader,
                               const dxbc::ReflectionInfo& rdef) {
  ShaderLayout layout;
  const bool is_sm51 = shader.IsSm51();

  for (size_t p_idx = 0; p_idx < shader.phases.size(); ++p_idx) {
    const auto& phase = shader.phases[p_idx];
    for (const auto& decl : phase.decls) {
      switch (decl.opcode) {
        case dxbc::Opcode::DclConstantBuffer: {
          CBufferLayout cb;
          const auto& op = decl.operands[0];
          cb.rangeId = op.Reg();
          cb.space = decl.space;
          if (is_sm51) {
            cb.lowerBound = static_cast<uint32_t>(op.indices[1].imm);
            cb.upperBound = decl.upperBound;
            cb.bindSlot = cb.lowerBound;
            cb.vec4Size = decl.cbVec4Size;
          } else {
            cb.bindSlot = cb.rangeId;
            cb.lowerBound = cb.rangeId;
            cb.upperBound = cb.rangeId;
            cb.vec4Size = decl.cbVec4Size;
          }
          cb.name = "cb" + std::to_string(cb.rangeId);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::CBuffer, cb.rangeId, cb.space);
          if (rr && rr->cbufferIndex >= 0 && static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
            cb.rdef = &rdef.cbuffers[rr->cbufferIndex];
            if (IsValidHlslIdentifier(rr->name)) cb.name = rr->name;
            if (cb.vec4Size == 0) {
              cb.vec4Size = (cb.rdef->sizeInBytes + 15u) / 16u;
            }
            for (const auto& v : cb.rdef->vars) {
              FindBoolOffsetsRecursive(v.type, v.startOffset, cb.boolOffsets);
            }
          }
          cb.useRawArray = true;
          if (cb.vec4Size == 0) cb.vec4Size = 1;
          layout.cbuffers.push_back(std::move(cb));
          break;
        }
        case dxbc::Opcode::DclResource:
        case dxbc::Opcode::DclResourceRaw:
        case dxbc::Opcode::DclResourceStructured: {
          SrvLayout srv;
          const auto& op = decl.operands[0];
          srv.rangeId = op.Reg();
          srv.space = decl.space;
          srv.bindSlot = is_sm51 ? static_cast<uint32_t>(op.indices[1].imm) : srv.rangeId;
          srv.upperBound = is_sm51 ? decl.upperBound : srv.bindSlot;
          srv.isRaw = (decl.opcode == dxbc::Opcode::DclResourceRaw);
          srv.isStructured = (decl.opcode == dxbc::Opcode::DclResourceStructured);
          srv.stride = decl.stride;
          srv.dim = srv.isRaw          ? dxbc::ResourceDim::RawBuffer
                    : srv.isStructured ? dxbc::ResourceDim::StructuredBuffer
                                       : decl.resourceDim;
          srv.returnType = decl.returnType[0];
          srv.sampleCount = decl.sampleCount;
          srv.name = "t" + std::to_string(srv.rangeId);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::Texture, srv.rangeId, srv.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) srv.name = rr->name;
            if (srv.sampleCount == 0 && rr->numSamples > 0) {
              srv.sampleCount = rr->numSamples;
            }
            if (srv.isStructured && rr->cbufferIndex >= 0 && static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
              srv.rdefStruct = &rdef.cbuffers[rr->cbufferIndex];
            }
          }
          if (srv.isStructured) {
            srv.elemTypeName = StructTypeNameForResource(false, srv.rangeId);
          }
          layout.srvs.push_back(std::move(srv));
          break;
        }
        case dxbc::Opcode::DclUavTyped:
        case dxbc::Opcode::DclUavRaw:
        case dxbc::Opcode::DclUavStructured: {
          UavLayout uav;
          const auto& op = decl.operands[0];
          uav.rangeId = op.Reg();
          uav.space = decl.space;
          uav.bindSlot = is_sm51 ? static_cast<uint32_t>(op.indices[1].imm) : uav.rangeId;
          uav.upperBound = is_sm51 ? decl.upperBound : uav.bindSlot;
          uav.isRaw = (decl.opcode == dxbc::Opcode::DclUavRaw);
          uav.isStructured = (decl.opcode == dxbc::Opcode::DclUavStructured);
          uav.stride = decl.stride;
          uav.hasCounter = decl.uavHasCounter;
          uav.globallyCoherent = decl.uavGloballyCoherent;
          uav.isRov = decl.uavRov;
          uav.dim = uav.isRaw          ? dxbc::ResourceDim::RawBuffer
                    : uav.isStructured ? dxbc::ResourceDim::StructuredBuffer
                                       : decl.resourceDim;
          uav.returnType = decl.returnType[0];
          uav.name = "u" + std::to_string(uav.rangeId);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::UavRWTyped, uav.rangeId, uav.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) uav.name = rr->name;
            if (rr->type == dxbc::ShaderInputType::UavAppendStructured) {
              uav.isAppend = true;
              uav.hasCounter = true;
            } else if (rr->type == dxbc::ShaderInputType::UavConsumeStructured) {
              uav.isConsume = true;
              uav.hasCounter = true;
            } else if (rr->type == dxbc::ShaderInputType::UavRWStructuredWithCounter) {
              uav.hasCounter = true;
            }
            if (uav.isStructured && rr->cbufferIndex >= 0 && static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
              uav.rdefStruct = &rdef.cbuffers[rr->cbufferIndex];
            }
          }
          if (uav.isStructured) {
            uav.elemTypeName = StructTypeNameForResource(true, uav.rangeId);
          }
          layout.uavs.push_back(std::move(uav));
          break;
        }
        case dxbc::Opcode::DclSampler: {
          SamplerLayout s;
          const auto& op = decl.operands[0];
          s.rangeId = op.Reg();
          s.space = decl.space;
          s.bindSlot = is_sm51 ? static_cast<uint32_t>(op.indices[1].imm) : s.rangeId;
          s.upperBound = is_sm51 ? decl.upperBound : s.bindSlot;
          s.mode = decl.samplerMode;
          s.name = "s" + std::to_string(s.rangeId);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::Sampler, s.rangeId, s.space);
          if (rr && IsValidHlslIdentifier(rr->name)) s.name = rr->name;
          layout.samplers.push_back(std::move(s));
          break;
        }
        case dxbc::Opcode::DclTgsmRaw:
        case dxbc::Opcode::DclTgsmStructured: {
          TgsmLayout g;
          g.reg = decl.operands[0].Reg();
          g.name = "g" + std::to_string(g.reg);
          g.isStructured = (decl.opcode == dxbc::Opcode::DclTgsmStructured);
          g.stride = decl.stride ? decl.stride : 4u;
          g.count = decl.elemCount ? decl.elemCount : 1u;
          layout.tgsm.push_back(std::move(g));
          break;
        }
        case dxbc::Opcode::DclIndexableTemp: {
          IndexableTempLayout x;
          x.phaseIdx = p_idx;
          x.reg = decl.indexableTempReg;
          x.count = decl.indexableTempCount;
          x.components = decl.indexableTempComponents ? decl.indexableTempComponents : 4u;
          x.storageType = ValueType::Float32;
          layout.indexableTemps.push_back(std::move(x));
          break;
        }
        default:
          break;
      }
    }
  }

  auto dedup_by_range = [](auto& vec) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = i + 1; j < vec.size();) {
        if (vec[j].rangeId == vec[i].rangeId) {
          vec.erase(vec.begin() + static_cast<ptrdiff_t>(j));
        } else {
          ++j;
        }
      }
    }
  };
  dedup_by_range(layout.cbuffers);
  dedup_by_range(layout.srvs);
  dedup_by_range(layout.uavs);
  dedup_by_range(layout.samplers);

  auto fill_lookup = [](const auto& vec, std::array<int32_t, 64>& lut) {
    lut.fill(-1);
    for (size_t i = 0; i < vec.size(); ++i) {
      if (vec[i].rangeId < lut.size()) {
        lut[vec[i].rangeId] = static_cast<int32_t>(i);
      }
    }
  };
  fill_lookup(layout.cbuffers, layout.cbufferIdx);
  fill_lookup(layout.srvs, layout.srvIdx);
  fill_lookup(layout.uavs, layout.uavIdx);
  fill_lookup(layout.samplers, layout.samplerIdx);

  auto uniquify_names = [](auto& vec, const char* prefix) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (vec[j].name == vec[i].name) {
          vec[i].name = std::string(prefix) + std::to_string(vec[i].rangeId);
          break;
        }
      }
    }
  };
  uniquify_names(layout.cbuffers, "cb");
  uniquify_names(layout.srvs, "t");
  uniquify_names(layout.uavs, "u");
  uniquify_names(layout.samplers, "s");

  std::vector<std::string> used_names;
  auto ensure_unique_across = [&](auto& vec, const char* prefix) {
    for (auto& item : vec) {
      if (std::find(used_names.begin(), used_names.end(), item.name) != used_names.end()) {
        item.name = std::string(prefix) + std::to_string(item.rangeId);
      }
      if (std::find(used_names.begin(), used_names.end(), item.name) != used_names.end()) {
        item.name += "_res";
      }
      used_names.push_back(item.name);
    }
  };
  ensure_unique_across(layout.cbuffers, "cb");
  ensure_unique_across(layout.srvs, "t");
  ensure_unique_across(layout.uavs, "u");
  ensure_unique_across(layout.samplers, "s");

  MarkShadowSamplers(shader, layout);
  AnalyzeUavAndTgsmAtomics(shader, layout);
  AnalyzeIcbAndIndexableTemps(shader, layout);
  AnalyzeCBufferDynamicIndexingAndNamedMembers(shader, layout);
  return layout;
}

}  // namespace dxbc2hlsl::analysis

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
      case dxbc::ShaderInputType::C_BUFFER:
        return t == dxbc::ShaderInputType::C_BUFFER;
      case dxbc::ShaderInputType::SAMPLER:
        return t == dxbc::ShaderInputType::SAMPLER;
      case dxbc::ShaderInputType::TEXTURE:
        return t == dxbc::ShaderInputType::T_BUFFER || t == dxbc::ShaderInputType::TEXTURE || t == dxbc::ShaderInputType::STRUCTURED || t == dxbc::ShaderInputType::BYTE_ADDRESS;
      case dxbc::ShaderInputType::UAV_RW_TYPED:
        return t == dxbc::ShaderInputType::UAV_RW_TYPED || t == dxbc::ShaderInputType::UAV_RW_STRUCTURED || t == dxbc::ShaderInputType::UAV_RW_BYTE_ADDRESS || t == dxbc::ShaderInputType::UAV_APPEND_STRUCTURED || t == dxbc::ShaderInputType::UAV_CONSUME_STRUCTURED || t == dxbc::ShaderInputType::UAV_RW_STRUCTURED_WITH_COUNTER;
      default:
        return false;
    }
  };
  for (const auto& r : rdef.resources) {
    if (!matches_group(r.type)) continue;
    if (is_sm51) {
      if (r.range_id == range_or_slot) return &r;
    } else {
      if (r.bind_point == range_or_slot && r.space == space) return &r;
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
    case dxbc::ShaderVarType::BOOL:
      return ValueType::UINT32;
    case dxbc::ShaderVarType::INT:
    case dxbc::ShaderVarType::MIN12_INT:
    case dxbc::ShaderVarType::MIN16_INT:
      return ValueType::SINT32;
    case dxbc::ShaderVarType::UINT:
    case dxbc::ShaderVarType::UINT8:
    case dxbc::ShaderVarType::MIN16_UINT:
      return ValueType::UINT32;
    case dxbc::ShaderVarType::DOUBLE:
      return ValueType::DOUBLE64;
    case dxbc::ShaderVarType::MIN8_FLOAT:
    case dxbc::ShaderVarType::MIN10_FLOAT:
    case dxbc::ShaderVarType::MIN16_FLOAT:
    case dxbc::ShaderVarType::FLOAT:
    default:
      return ValueType::FLOAT32;
  }
}

const CBufferLayout* ShaderLayout::FindCBuffer(uint32_t range_id) const {
  if (range_id < cbuffer_idx.size()) {
    const int32_t idx = cbuffer_idx[range_id];
    return idx >= 0 ? &cbuffers[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& c : cbuffers) {
    if (c.range_id == range_id) return &c;
  }
  return nullptr;
}
const SrvLayout* ShaderLayout::FindSrv(uint32_t range_id) const {
  if (range_id < srv_idx.size()) {
    const int32_t idx = srv_idx[range_id];
    return idx >= 0 ? &srvs[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& s : srvs) {
    if (s.range_id == range_id) return &s;
  }
  return nullptr;
}
const UavLayout* ShaderLayout::FindUav(uint32_t range_id) const {
  if (range_id < uav_idx.size()) {
    const int32_t idx = uav_idx[range_id];
    return idx >= 0 ? &uavs[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& u : uavs) {
    if (u.range_id == range_id) return &u;
  }
  return nullptr;
}
const SamplerLayout* ShaderLayout::FindSampler(uint32_t range_id) const {
  if (range_id < sampler_idx.size()) {
    const int32_t idx = sampler_idx[range_id];
    return idx >= 0 ? &samplers[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& s : samplers) {
    if (s.range_id == range_id) return &s;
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
  for (const auto& x : indexable_temps) {
    if (x.reg == reg && x.phase_idx == phase_idx) return &x;
  }
  for (const auto& x : indexable_temps) {
    if (x.reg == reg) return &x;
  }
  return nullptr;
}

bool ShaderLayout::TryGetConstAddrOffset(size_t phase_idx, uint32_t inst_idx,
                                         uint32_t op_idx, uint8_t lane,
                                         uint32_t& out_byte_off) const {
  const uint64_t key = (static_cast<uint64_t>(phase_idx) << 32) | (static_cast<uint64_t>(inst_idx) << 8) | (static_cast<uint64_t>(op_idx & 0xFu) << 2) | static_cast<uint64_t>(lane & 3u);
  const auto it = const_addr_offsets.find(key);
  if (it == const_addr_offsets.end()) return false;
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
        case dxbc::Opcode::DCL_CONSTANT_BUFFER: {
          CBufferLayout cb;
          const auto& op = decl.operands[0];
          cb.range_id = op.Reg();
          cb.space = decl.space;
          if (is_sm51) {
            cb.lower_bound = static_cast<uint32_t>(op.indices[1].imm);
            cb.upper_bound = decl.upper_bound;
            cb.bind_slot = cb.lower_bound;
            cb.vec4_size = decl.cb_vec4_size;
          } else {
            cb.bind_slot = cb.range_id;
            cb.lower_bound = cb.range_id;
            cb.upper_bound = cb.range_id;
            cb.vec4_size = decl.cb_vec4_size;
          }
          cb.name = "cb" + std::to_string(cb.range_id);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::C_BUFFER, cb.range_id, cb.space);
          if (rr && rr->cbuffer_index >= 0 && static_cast<size_t>(rr->cbuffer_index) < rdef.cbuffers.size()) {
            cb.rdef = &rdef.cbuffers[rr->cbuffer_index];
            if (IsValidHlslIdentifier(rr->name)) cb.name = rr->name;
            if (cb.vec4_size == 0) {
              cb.vec4_size = (cb.rdef->size_in_bytes + 15u) / 16u;
            }
            for (const auto& v : cb.rdef->vars) {
              FindBoolOffsetsRecursive(v.type, v.start_offset, cb.bool_offsets);
            }
          }
          cb.use_raw_array = true;
          if (cb.vec4_size == 0) cb.vec4_size = 1;
          layout.cbuffers.push_back(std::move(cb));
          break;
        }
        case dxbc::Opcode::DCL_RESOURCE:
        case dxbc::Opcode::DCL_RESOURCE_RAW:
        case dxbc::Opcode::DCL_RESOURCE_STRUCTURED: {
          SrvLayout srv;
          const auto& op = decl.operands[0];
          srv.range_id = op.Reg();
          srv.space = decl.space;
          srv.bind_slot = is_sm51 ? static_cast<uint32_t>(op.indices[1].imm) : srv.range_id;
          srv.upper_bound = is_sm51 ? decl.upper_bound : srv.bind_slot;
          srv.is_raw = (decl.opcode == dxbc::Opcode::DCL_RESOURCE_RAW);
          srv.is_structured = (decl.opcode == dxbc::Opcode::DCL_RESOURCE_STRUCTURED);
          srv.stride = decl.stride;
          srv.dim = srv.is_raw          ? dxbc::ResourceDim::RAW_BUFFER
                    : srv.is_structured ? dxbc::ResourceDim::STRUCTURED_BUFFER
                                        : decl.resource_dim;
          srv.return_type = decl.return_type[0];
          srv.sample_count = decl.sample_count;
          srv.name = "t" + std::to_string(srv.range_id);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::TEXTURE, srv.range_id, srv.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) srv.name = rr->name;
            if (srv.sample_count == 0 && rr->num_samples > 0) {
              srv.sample_count = rr->num_samples;
            }
            if (srv.is_structured && rr->cbuffer_index >= 0 && static_cast<size_t>(rr->cbuffer_index) < rdef.cbuffers.size()) {
              srv.rdef_struct = &rdef.cbuffers[rr->cbuffer_index];
            }
          }
          if (srv.is_structured) {
            srv.elem_type_name = StructTypeNameForResource(false, srv.range_id);
          }
          layout.srvs.push_back(std::move(srv));
          break;
        }
        case dxbc::Opcode::DCL_UAV_TYPED:
        case dxbc::Opcode::DCL_UAV_RAW:
        case dxbc::Opcode::DCL_UAV_STRUCTURED: {
          UavLayout uav;
          const auto& op = decl.operands[0];
          uav.range_id = op.Reg();
          uav.space = decl.space;
          uav.bind_slot = is_sm51 ? static_cast<uint32_t>(op.indices[1].imm) : uav.range_id;
          uav.upper_bound = is_sm51 ? decl.upper_bound : uav.bind_slot;
          uav.is_raw = (decl.opcode == dxbc::Opcode::DCL_UAV_RAW);
          uav.is_structured = (decl.opcode == dxbc::Opcode::DCL_UAV_STRUCTURED);
          uav.stride = decl.stride;
          uav.has_counter = decl.uav_has_counter;
          uav.globally_coherent = decl.uav_globally_coherent;
          uav.is_rov = decl.uav_rov;
          uav.dim = uav.is_raw          ? dxbc::ResourceDim::RAW_BUFFER
                    : uav.is_structured ? dxbc::ResourceDim::STRUCTURED_BUFFER
                                        : decl.resource_dim;
          uav.return_type = decl.return_type[0];
          uav.name = "u" + std::to_string(uav.range_id);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::UAV_RW_TYPED, uav.range_id, uav.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) uav.name = rr->name;
            if (rr->type == dxbc::ShaderInputType::UAV_APPEND_STRUCTURED) {
              uav.is_append = true;
              uav.has_counter = true;
            } else if (rr->type == dxbc::ShaderInputType::UAV_CONSUME_STRUCTURED) {
              uav.is_consume = true;
              uav.has_counter = true;
            } else if (rr->type == dxbc::ShaderInputType::UAV_RW_STRUCTURED_WITH_COUNTER) {
              uav.has_counter = true;
            }
            if (uav.is_structured && rr->cbuffer_index >= 0 && static_cast<size_t>(rr->cbuffer_index) < rdef.cbuffers.size()) {
              uav.rdef_struct = &rdef.cbuffers[rr->cbuffer_index];
            }
          }
          if (uav.is_structured) {
            uav.elem_type_name = StructTypeNameForResource(true, uav.range_id);
          }
          layout.uavs.push_back(std::move(uav));
          break;
        }
        case dxbc::Opcode::DCL_SAMPLER: {
          SamplerLayout s;
          const auto& op = decl.operands[0];
          s.range_id = op.Reg();
          s.space = decl.space;
          s.bind_slot = is_sm51 ? static_cast<uint32_t>(op.indices[1].imm) : s.range_id;
          s.upper_bound = is_sm51 ? decl.upper_bound : s.bind_slot;
          s.mode = decl.sampler_mode;
          s.name = "s" + std::to_string(s.range_id);
          const auto* rr = FindRdefResource(
              rdef, is_sm51, dxbc::ShaderInputType::SAMPLER, s.range_id, s.space);
          if (rr && IsValidHlslIdentifier(rr->name)) s.name = rr->name;
          layout.samplers.push_back(std::move(s));
          break;
        }
        case dxbc::Opcode::DCL_TGSM_RAW:
        case dxbc::Opcode::DCL_TGSM_STRUCTURED: {
          TgsmLayout g;
          g.reg = decl.operands[0].Reg();
          g.name = "g" + std::to_string(g.reg);
          g.is_structured = (decl.opcode == dxbc::Opcode::DCL_TGSM_STRUCTURED);
          g.stride = decl.stride ? decl.stride : 4u;
          g.count = decl.elem_count ? decl.elem_count : 1u;
          layout.tgsm.push_back(std::move(g));
          break;
        }
        case dxbc::Opcode::DCL_INDEXABLE_TEMP: {
          IndexableTempLayout x;
          x.phase_idx = p_idx;
          x.reg = decl.indexable_temp_reg;
          x.count = decl.indexable_temp_count;
          x.components = decl.indexable_temp_components ? decl.indexable_temp_components : 4u;
          x.storage_type = ValueType::FLOAT32;
          layout.indexable_temps.push_back(std::move(x));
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
        if (vec[j].range_id == vec[i].range_id) {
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
      if (vec[i].range_id < lut.size()) {
        lut[vec[i].range_id] = static_cast<int32_t>(i);
      }
    }
  };
  fill_lookup(layout.cbuffers, layout.cbuffer_idx);
  fill_lookup(layout.srvs, layout.srv_idx);
  fill_lookup(layout.uavs, layout.uav_idx);
  fill_lookup(layout.samplers, layout.sampler_idx);

  auto uniquify_names = [](auto& vec, const char* prefix) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (vec[j].name == vec[i].name) {
          vec[i].name = std::string(prefix) + std::to_string(vec[i].range_id);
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
        item.name = std::string(prefix) + std::to_string(item.range_id);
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

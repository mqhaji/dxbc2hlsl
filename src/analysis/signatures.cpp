// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/signatures.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cctype>
#include <string_view>
#include <unordered_set>

namespace dxbc2hlsl::analysis {

namespace {

bool IEquals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

bool IStartsWith(std::string_view s, std::string_view prefix) {
  if (s.size() < prefix.size()) return false;
  return IEquals(s.substr(0, prefix.size()), prefix);
}

uint8_t LowestBit(uint8_t mask) {
  for (uint8_t i = 0; i < 4; ++i) {
    if ((mask >> i) & 1u) return i;
  }
  return 0;
}

uint8_t PopCount4(uint8_t mask) {
  return static_cast<uint8_t>(std::bitset<4>(mask & 0xFu).count());
}

bool IsPostInterpPsSysVal(dxbc::SystemValue sv) {
  switch (sv) {
    case dxbc::SystemValue::IS_FRONT_FACE:
    case dxbc::SystemValue::SAMPLE_INDEX:
    case dxbc::SystemValue::PRIMITIVE_ID:
    case dxbc::SystemValue::COVERAGE:
    case dxbc::SystemValue::INNER_COVERAGE:
      return true;
    default:
      return false;
  }
}

bool IsScalarSysVal(dxbc::SystemValue sv) {
  switch (sv) {
    case dxbc::SystemValue::IS_FRONT_FACE:
    case dxbc::SystemValue::SAMPLE_INDEX:
    case dxbc::SystemValue::PRIMITIVE_ID:
    case dxbc::SystemValue::COVERAGE:
    case dxbc::SystemValue::INNER_COVERAGE:
    case dxbc::SystemValue::VERTEX_ID:
    case dxbc::SystemValue::INSTANCE_ID:
    case dxbc::SystemValue::RENDER_TARGET_ARRAY_INDEX:
    case dxbc::SystemValue::VIEWPORT_ARRAY_INDEX:
    case dxbc::SystemValue::DEPTH:
    case dxbc::SystemValue::DEPTH_GREATER_EQUAL:
    case dxbc::SystemValue::DEPTH_LESS_EQUAL:
    case dxbc::SystemValue::STENCIL_REF:
      return true;
    default:
      return false;
  }
}

struct SeparateFieldFlags {
  std::vector<uint8_t> array;
  std::vector<uint8_t> no_interp;
};

SeparateFieldFlags ComputeSeparateFields(
    const std::vector<dxbc::SignatureElement>& sig) {
  SeparateFieldFlags res;
  res.array.assign(sig.size(), 0);
  res.no_interp.assign(sig.size(), 0);
  uint32_t max_reg = 0;
  for (const auto& s : sig) {
    if (s.reg != 0xFFFFFFFFu && s.reg + 1u > max_reg) max_reg = s.reg + 1u;
  }
  std::array<uint8_t, 32> reg_masks_inline{};
  std::array<uint32_t, 32> reg_counts_inline{};
  std::vector<uint8_t> reg_masks_heap;
  std::vector<uint32_t> reg_counts_heap;
  uint8_t* reg_masks = reg_masks_inline.data();
  uint32_t* reg_counts = reg_counts_inline.data();
  if (max_reg > 32u) {
    reg_masks_heap.assign(max_reg, 0);
    reg_counts_heap.assign(max_reg, 0);
    reg_masks = reg_masks_heap.data();
    reg_counts = reg_counts_heap.data();
  }
  for (const auto& s : sig) {
    if (s.reg != 0xFFFFFFFFu) {
      reg_masks[s.reg] |= s.mask;
      reg_counts[s.reg]++;
    }
  }
  for (size_t i = 0; i < sig.size(); ++i) {
    const auto& a = sig[i];
    if (a.reg == 0xFFFFFFFFu) continue;
    if (a.mask == 0xFu || (a.mask & 1u) == 0 || a.system_value != dxbc::SystemValue::UNDEFINED) {
      continue;
    }
    for (size_t j = 0; j < i; ++j) {
      const auto& b = sig[j];
      if (b.reg == 0xFFFFFFFFu || b.reg == a.reg || b.stream != a.stream || a.component_type != b.component_type || b.system_value != dxbc::SystemValue::UNDEFINED) {
        continue;
      }
      if (PopCount4(a.mask) + PopCount4(reg_masks[b.reg]) <= 4) {
        if (reg_counts[a.reg] > 1) {
          // Siblings share a.reg; mark the whole register nointerpolation so
          // it won't pack upward into b.reg while still packing together!
          for (size_t k = 0; k < sig.size(); ++k) {
            if (sig[k].reg == a.reg && sig[k].stream == a.stream) {
              res.no_interp[k] = 1;
            }
          }
        } else {
          res.array[i] = 1;
        }
        break;
      }
    }
  }
  return res;
}

bool HasDuplicateSemantic(const std::vector<dxbc::SignatureElement>& sorted,
                          std::string_view name) {
  uint32_t count = 0;
  for (const auto& el : sorted) {
    if (IEquals(el.semantic_name, name) && ++count > 1) return true;
  }
  return false;
}

dxbc::InterpolationMode FindInputInterp(const dxbc::DecodedShader& shader,
                                        uint32_t reg) {
  for (const auto& phase : shader.phases) {
    for (const auto& decl : phase.decls) {
      if (decl.opcode == dxbc::Opcode::DCL_INPUT_PS || decl.opcode == dxbc::Opcode::DCL_INPUT_PS_SIV || decl.opcode == dxbc::Opcode::DCL_INPUT_PS_SGV) {
        if (decl.num_operands > 0 && decl.operands[0].Reg() == reg) {
          return decl.interpolation;
        }
      }
    }
  }
  return dxbc::InterpolationMode::UNDEFINED;
}

}  // namespace

const char* InterpolationQualifier(dxbc::InterpolationMode mode) {
  switch (mode) {
    case dxbc::InterpolationMode::CONSTANT:
      return "nointerpolation ";
    case dxbc::InterpolationMode::LINEAR_CENTROID:
      return "centroid ";
    case dxbc::InterpolationMode::LINEAR_NO_PERSPECTIVE:
      return "noperspective ";
    case dxbc::InterpolationMode::LINEAR_NO_PERSPECTIVE_CENTROID:
      return "noperspective centroid ";
    case dxbc::InterpolationMode::LINEAR_SAMPLE:
      return "sample ";
    case dxbc::InterpolationMode::LINEAR_NO_PERSPECTIVE_SAMPLE:
      return "noperspective sample ";
    case dxbc::InterpolationMode::LINEAR:
    case dxbc::InterpolationMode::UNDEFINED:
    default:
      return "";
  }
}

std::string FormatSemantic(const dxbc::SignatureElement& el) {
  if (IEquals(el.semantic_name, "SV_Position")) return el.semantic_name;
  if (IEquals(el.semantic_name, "SV_Target") || IEquals(el.semantic_name, "SV_ClipDistance") || IEquals(el.semantic_name, "SV_CullDistance") || IEquals(el.semantic_name, "SV_TessFactor") || IEquals(el.semantic_name, "SV_InsideTessFactor")) {
    return el.semantic_name + std::to_string(el.semantic_index);
  }
  if (IStartsWith(el.semantic_name, "SV_")) {
    return el.semantic_name;
  }
  return el.semantic_name + std::to_string(el.semantic_index);
}

ValueType ComponentTypeToValueType(dxbc::RegisterComponentType ct,
                                   dxbc::MinPrecision mp) {
  switch (mp) {
    case dxbc::MinPrecision::FLOAT16:
    case dxbc::MinPrecision::FLOAT2_8:
      return ValueType::MIN16_FLOAT;
    case dxbc::MinPrecision::SINT16:
      return ValueType::MIN16_INT;
    case dxbc::MinPrecision::UINT16:
      return ValueType::MIN16_UINT;
    default:
      break;
  }
  switch (ct) {
    case dxbc::RegisterComponentType::UINT32:
      return ValueType::UINT32;
    case dxbc::RegisterComponentType::SINT32:
      return ValueType::SINT32;
    case dxbc::RegisterComponentType::FLOAT32:
    default:
      return ValueType::FLOAT32;
  }
}

const SigField* SignatureLayout::FindInput(uint32_t reg, uint8_t lane) const {
  const uint8_t bit = static_cast<uint8_t>(1u << (lane & 3u));
  for (const auto& f : inputs) {
    if (f.reg == reg && (f.mask & bit) != 0) return &f;
  }
  return nullptr;
}

const SigField* SignatureLayout::FindOutput(uint32_t reg, uint8_t lane) const {
  const uint8_t bit = static_cast<uint8_t>(1u << (lane & 3u));
  for (const auto& f : outputs) {
    if (f.reg == reg && (f.mask & bit) != 0) return &f;
  }
  return nullptr;
}

const SigField* SignatureLayout::FindOutputBySysVal(
    dxbc::SystemValue sv) const {
  for (const auto& f : outputs) {
    if (f.sys_val == sv) return &f;
  }
  return nullptr;
}

std::string UpperCopy(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return out;
}

bool IsHlslKeywordOrReserved(std::string_view name) {
  static constexpr std::string_view RESERVED[] = {
      "o",
      "v",
      "in",
      "out",
      "inout",
      "uniform",
      "static",
      "const",
      "extern",
      "shared",
      "volatile",
      "inline",
      "if",
      "else",
      "for",
      "while",
      "do",
      "switch",
      "case",
      "default",
      "break",
      "continue",
      "return",
      "discard",
      "struct",
      "cbuffer",
      "tbuffer",
      "void",
      "bool",
      "int",
      "uint",
      "dword",
      "half",
      "float",
      "double",
      "min16float",
      "min16int",
      "min16uint",
      "true",
      "false",
      "matrix",
      "vector",
      "texture",
      "sampler",
      "register",
      "packoffset",
      "point",
      "line",
      "triangle",
      "linear",
      "centroid",
      "sample",
      "noperspective",
      "nointerpolation",
  };
  for (std::string_view kw : RESERVED) {
    if (IEquals(name, kw)) return true;
  }
  return false;
}

std::string MakeSemanticFieldName(const dxbc::SignatureElement& el,
                                  const char* prefix, size_t fallback_idx,
                                  bool include_zero_index,
                                  std::unordered_set<std::string>& used_names) {
  std::string base;
  if (IEquals(el.semantic_name, "SV_Position")) {
    base = std::string(prefix) + "pos";
  } else if (IEquals(el.semantic_name, "SV_IsFrontFace")) {
    base = std::string(prefix) + "frontFace";
  } else if (IEquals(el.semantic_name, "SV_Target")) {
    base = std::string(prefix) + "target" + std::to_string(el.semantic_index);
  } else if (IEquals(el.semantic_name, "SV_ClipDistance")) {
    base = std::string(prefix) + "clip" + std::to_string(el.semantic_index);
  } else if (IEquals(el.semantic_name, "SV_CullDistance")) {
    base = std::string(prefix) + "cull" + std::to_string(el.semantic_index);
  } else if (IEquals(el.semantic_name, "SV_VertexID")) {
    base = std::string(prefix) + "vertexId";
  } else if (IEquals(el.semantic_name, "SV_InstanceID")) {
    base = std::string(prefix) + "instanceId";
  } else if (IEquals(el.semantic_name, "SV_PrimitiveID")) {
    base = std::string(prefix) + "primId";
  } else if (IEquals(el.semantic_name, "SV_SampleIndex")) {
    base = std::string(prefix) + "sampleIdx";
  } else if (IEquals(el.semantic_name, "SV_RenderTargetArrayIndex")) {
    base = std::string(prefix) + "rtIndex";
  } else if (IEquals(el.semantic_name, "SV_ViewportArrayIndex")) {
    base = std::string(prefix) + "vpIndex";
  } else if (IEquals(el.semantic_name, "SV_Coverage")) {
    base = std::string(prefix) + "coverage";
  } else if (IEquals(el.semantic_name, "SV_InnerCoverage")) {
    base = std::string(prefix) + "innerCoverage";
  } else {
    base = prefix;
    for (char ch : el.semantic_name) {
      if (base.size() >= 30) break;
      const unsigned char uc = static_cast<unsigned char>(ch);
      base.push_back(std::isalnum(uc) ? static_cast<char>(std::tolower(uc)) : '_');
    }
    if (base.size() == std::string_view(prefix).size()) {
      base += std::to_string(fallback_idx);
    } else if (el.semantic_index > 0 || include_zero_index) {
      base += std::to_string(el.semantic_index);
    }
  }
  if (prefix[0] == '\0' && IsHlslKeywordOrReserved(base)) {
    base = "o_" + base;
  }
  std::string cand = base;
  int suffix = 1;
  while (used_names.count(cand) > 0) {
    cand = base + "_" + std::to_string(suffix++);
  }
  used_names.insert(cand);
  return cand;
}

SignatureLayout BuildSignatureLayout(
    const dxbc::DecodedShader& shader,
    const std::vector<dxbc::SignatureElement>& isgn,
    const std::vector<dxbc::SignatureElement>& osgn,
    const std::vector<dxbc::SignatureElement>& pcsg,
    Mode mode,
    const ShaderLayout* res_layout) {
  SignatureLayout layout;
  const bool is_ps = (shader.stage == dxbc::ShaderStage::PIXEL);
  std::unordered_set<std::string> used_field_names;
  if (mode == Mode::READABLE && res_layout) {
    for (const auto& c : res_layout->cbuffers) {
      used_field_names.insert(c.name);
      for (const auto& nv : c.named_vars) used_field_names.insert(nv.name);
    }
    for (const auto& s : res_layout->srvs) used_field_names.insert(s.name);
    for (const auto& u : res_layout->uavs) used_field_names.insert(u.name);
    for (const auto& s : res_layout->samplers) used_field_names.insert(s.name);
    for (const auto& g : res_layout->tgsm) used_field_names.insert(g.name);
  }

  // Inputs
  {
    auto sorted = isgn;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) {
                       const bool ap = a.reg == 0xFFFFFFFFu;
                       const bool bp = b.reg == 0xFFFFFFFFu;
                       if (ap != bp) return !ap;
                       if (a.stream != b.stream) return a.stream < b.stream;
                       if (a.reg != b.reg) return a.reg < b.reg;
                       return LowestBit(a.mask) < LowestBit(b.mask);
                     });
    const SeparateFieldFlags sep_pair =
        is_ps ? ComputeSeparateFields(sorted) : SeparateFieldFlags{};
    const auto& sep = sep_pair.array;

    for (size_t i = 0; i < sorted.size(); ++i) {
      const auto& el = sorted[i];
      SigField f;
      f.reg = el.reg;
      f.stream = el.stream;
      f.mask = el.mask;
      f.first_lane = LowestBit(el.mask);
      f.lane_count = PopCount4(el.mask);
      f.sys_val = el.system_value;
      f.semantic = FormatSemantic(el);
      f.type = ComponentTypeToValueType(el.component_type, el.min_precision);
      f.is_scalar_sys_val = IsScalarSysVal(el.system_value) || IEquals(el.semantic_name, "SV_Coverage") || IEquals(el.semantic_name, "SV_InnerCoverage") || IEquals(el.semantic_name, "SV_IsFrontFace") || IEquals(el.semantic_name, "SV_SampleIndex") || IEquals(el.semantic_name, "SV_PrimitiveID") || IEquals(el.semantic_name, "SV_VertexID") || IEquals(el.semantic_name, "SV_InstanceID");
      if (el.system_value == dxbc::SystemValue::IS_FRONT_FACE || IEquals(el.semantic_name, "SV_IsFrontFace")) {
        f.type = ValueType::UINT32;
      }
      if (IEquals(el.semantic_name, "SV_Coverage") || IEquals(el.semantic_name, "SV_InnerCoverage") || IEquals(el.semantic_name, "SV_SampleIndex") || IEquals(el.semantic_name, "SV_PrimitiveID") || IEquals(el.semantic_name, "SV_ViewportArrayIndex") || IEquals(el.semantic_name, "SV_RenderTargetArrayIndex")) {
        f.type = ValueType::UINT32;
        if (IEquals(el.semantic_name, "SV_Coverage")) {
          f.sys_val = dxbc::SystemValue::COVERAGE;
        } else if (IEquals(el.semantic_name, "SV_InnerCoverage")) {
          f.sys_val = dxbc::SystemValue::INNER_COVERAGE;
        } else if (IEquals(el.semantic_name, "SV_ViewportArrayIndex")) {
          f.sys_val = dxbc::SystemValue::VIEWPORT_ARRAY_INDEX;
        } else if (IEquals(el.semantic_name, "SV_RenderTargetArrayIndex")) {
          f.sys_val = dxbc::SystemValue::RENDER_TARGET_ARRAY_INDEX;
        }
      }
      if (is_ps) {
        f.interp = FindInputInterp(shader, el.reg);
        f.is_post_interp_sys_val =
            IsPostInterpPsSysVal(f.sys_val) || IEquals(el.semantic_name, "SV_Coverage") || IEquals(el.semantic_name, "SV_InnerCoverage");
        f.is_array1 = i < sep.size() && sep[i] != 0 && !f.is_post_interp_sys_val;
      }
      f.field_name = (mode == Mode::READABLE)
                         ? MakeSemanticFieldName(
                               el, "v_", i,
                               HasDuplicateSemantic(sorted, el.semantic_name),
                               used_field_names)
                         : ("v" + std::to_string(i));
      layout.inputs.push_back(std::move(f));
    }

    // Ensure regular PS interpolants appear before rasterizer-generated sysvals.
    if (is_ps) {
      std::stable_sort(layout.inputs.begin(), layout.inputs.end(),
                       [](const auto& a, const auto& b) {
                         return a.is_post_interp_sys_val < b.is_post_interp_sys_val;
                       });
    }
  }

  // Outputs
  {
    auto sorted = osgn;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) {
                       const bool ap = a.reg == 0xFFFFFFFFu;
                       const bool bp = b.reg == 0xFFFFFFFFu;
                       if (ap != bp) return !ap;
                       if (a.stream != b.stream) return a.stream < b.stream;
                       if (a.reg != b.reg) return a.reg < b.reg;
                       return LowestBit(a.mask) < LowestBit(b.mask);
                     });
    const bool separate_out =
        (shader.stage == dxbc::ShaderStage::VERTEX || shader.stage == dxbc::ShaderStage::GEOMETRY || shader.stage == dxbc::ShaderStage::Domain);
    const SeparateFieldFlags sep_pair =
        separate_out ? ComputeSeparateFields(sorted) : SeparateFieldFlags{};
    const auto& sep = sep_pair.array;
    const auto& sep_no_interp = sep_pair.no_interp;

    std::unordered_set<std::string> used_out_struct_names;
    const bool single_local_out =
        (mode == Mode::READABLE && sorted.size() == 1 && (shader.stage == dxbc::ShaderStage::VERTEX || shader.stage == dxbc::ShaderStage::PIXEL));

    for (size_t i = 0; i < sorted.size(); ++i) {
      const auto& el = sorted[i];
      SigField f;
      f.reg = el.reg;
      f.stream = el.stream;
      f.mask = el.mask;
      f.first_lane = LowestBit(el.mask);
      f.lane_count = PopCount4(el.mask);
      f.sys_val = el.system_value;
      f.semantic = FormatSemantic(el);
      f.type = ComponentTypeToValueType(el.component_type, el.min_precision);
      f.is_array1 = i < sep.size() && sep[i] != 0;
      if (i < sep_no_interp.size() && sep_no_interp[i] != 0) {
        f.interp = dxbc::InterpolationMode::CONSTANT;
      }
      f.is_scalar_sys_val = IsScalarSysVal(el.system_value) || IEquals(el.semantic_name, "SV_Depth") || IEquals(el.semantic_name, "SV_DepthGreaterEqual") || IEquals(el.semantic_name, "SV_DepthLessEqual") || IEquals(el.semantic_name, "SV_Coverage") || IEquals(el.semantic_name, "SV_StencilRef");
      auto assign_special_out_name = [&](const char* readable_name,
                                         const char* exact_name) {
        if (mode != Mode::READABLE) return std::string(exact_name);
        auto& used = single_local_out ? used_field_names : used_out_struct_names;
        std::string cand = readable_name;
        int suffix = 1;
        while (used.count(cand) > 0) {
          cand = std::string(readable_name) + "_" + std::to_string(suffix++);
        }
        used.insert(cand);
        return cand;
      };
      if (IEquals(el.semantic_name, "SV_Depth")) {
        f.sys_val = dxbc::SystemValue::DEPTH;
        f.field_name = assign_special_out_name("depth", "oDepth");
        f.type = ValueType::FLOAT32;
        layout.has_output_depth = true;
        layout.output_depth_type = dxbc::OperandType::OUTPUT_DEPTH;
      } else if (IEquals(el.semantic_name, "SV_DepthGreaterEqual")) {
        f.sys_val = dxbc::SystemValue::DEPTH_GREATER_EQUAL;
        f.field_name = assign_special_out_name("depthGE", "oDepthGE");
        f.type = ValueType::FLOAT32;
        layout.has_output_depth = true;
        layout.output_depth_type = dxbc::OperandType::OUTPUT_DEPTH_GREATER_EQUAL;
      } else if (IEquals(el.semantic_name, "SV_DepthLessEqual")) {
        f.sys_val = dxbc::SystemValue::DEPTH_LESS_EQUAL;
        f.field_name = assign_special_out_name("depthLE", "oDepthLE");
        f.type = ValueType::FLOAT32;
        layout.has_output_depth = true;
        layout.output_depth_type = dxbc::OperandType::OUTPUT_DEPTH_LESS_EQUAL;
      } else if (IEquals(el.semantic_name, "SV_Coverage")) {
        f.sys_val = dxbc::SystemValue::COVERAGE;
        f.field_name = assign_special_out_name("coverage", "oMask");
        f.type = ValueType::UINT32;
        layout.has_output_coverage = true;
      } else if (IEquals(el.semantic_name, "SV_StencilRef")) {
        f.sys_val = dxbc::SystemValue::STENCIL_REF;
        f.field_name = assign_special_out_name("stencilRef", "oStencilRef");
        f.type = ValueType::UINT32;
        layout.has_output_stencil_ref = true;
      } else if (single_local_out) {
        std::string cand = "o0";
        int suffix = 1;
        while (used_field_names.count(cand) > 0) {
          cand = "o0_" + std::to_string(suffix++);
        }
        used_field_names.insert(cand);
        f.field_name = std::move(cand);
      } else {
        f.field_name = (mode == Mode::READABLE)
                           ? MakeSemanticFieldName(
                                 el, "", i,
                                 HasDuplicateSemantic(sorted, el.semantic_name),
                                 used_out_struct_names)
                           : ("o" + std::to_string(i));
      }
      layout.outputs.push_back(std::move(f));
    }
  }

  // Patch constants (for HS/DS PCSG/PSG1)
  if (!pcsg.empty()) {
    auto sorted = pcsg;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) {
                       if (a.reg != b.reg) return a.reg < b.reg;
                       return LowestBit(a.mask) < LowestBit(b.mask);
                     });
    std::vector<dxbc::SignatureElement> user_patches;
    for (const auto& el : sorted) {
      if (el.system_value == dxbc::SystemValue::UNDEFINED && !IStartsWith(el.semantic_name, "SV_")) {
        user_patches.push_back(el);
      }
    }
    auto sep_pair = ComputeSeparateFields(user_patches);
    auto& sep_pc = sep_pair.array;
    // SeparatePatchConstants: prevent user patch constants from packing into
    // SV_TessFactor / SV_InsideTessFactor registers!
    for (size_t i = 0; i < user_patches.size(); ++i) {
      const auto& p = user_patches[i];
      if (p.mask == 0xFu || (p.mask & 1u) == 0) continue;
      bool shares_reg = false;
      for (const auto& other : sorted) {
        if (other.reg == p.reg && (other.semantic_name != p.semantic_name || other.semantic_index != p.semantic_index || other.mask != p.mask)) {
          shares_reg = true;
          break;
        }
      }
      if (!shares_reg) sep_pc[i] = 1;
    }

    size_t user_idx = 0;
    for (size_t i = 0; i < sorted.size(); ++i) {
      const auto& el = sorted[i];
      SigField f;
      f.reg = el.reg;
      f.stream = el.stream;
      f.mask = el.mask;
      f.first_lane = LowestBit(el.mask);
      f.lane_count = PopCount4(el.mask);
      f.sys_val = el.system_value;
      f.semantic = FormatSemantic(el);
      f.type = ComponentTypeToValueType(el.component_type, el.min_precision);
      f.field_name = "pc" + std::to_string(i);
      if (el.system_value == dxbc::SystemValue::UNDEFINED && !IStartsWith(el.semantic_name, "SV_")) {
        f.is_array1 = user_idx < sep_pc.size() && sep_pc[user_idx] != 0;
        ++user_idx;
      }
      layout.patch_constants.push_back(std::move(f));
    }
  }
  return layout;
}

}  // namespace dxbc2hlsl::analysis

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/resources.h"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace dxbc2hlsl::analysis {

namespace {

bool MatchTypeAtOffset(const dxbc::ReflectionVarType& t,
                       const dxbc::ReflectionVar* root_var,
                       const std::string& path, uint32_t base_byte_offset,
                       uint32_t target_byte_offset, CBufferMemberRef& out) {
  if (t.elements > 0) {
    dxbc::ReflectionVarType single_type = t;
    single_type.elements = 0;
    const uint32_t single_size = dxbc::ComputeVarTypeByteSize(single_type);
    const uint32_t elem_stride = (single_size + 15u) & ~15u;
    if (target_byte_offset < base_byte_offset) return false;
    const uint32_t rel = target_byte_offset - base_byte_offset;
    const uint32_t idx = elem_stride ? (rel / elem_stride) : 0u;
    if (idx < t.elements) {
      const std::string elem_path = path + "[" + std::to_string(idx) + "]";
      if (MatchTypeAtOffset(single_type, root_var, elem_path,
                            base_byte_offset + idx * elem_stride,
                            target_byte_offset, out)) {
        return true;
      }
    }
    return false;
  }

  if (!t.members.empty()) {
    for (const auto& m : t.members) {
      const std::string m_path = path + "." + m.name;
      if (MatchTypeAtOffset(m, root_var, m_path, base_byte_offset + m.offset,
                            target_byte_offset, out)) {
        return true;
      }
    }
    return false;
  }

  const uint32_t size = dxbc::ComputeVarTypeByteSize(t);
  if (target_byte_offset >= base_byte_offset && target_byte_offset < base_byte_offset + size) {
    out.var = root_var;
    out.type = &t;
    out.expr = path;
    out.byte_offset = base_byte_offset;
    out.base_type = ReflectionScalarToValueType(t.var_type);
    out.rows = t.rows ? t.rows : 1u;
    out.cols = t.cols ? t.cols : 1u;
    out.elements = t.elements;
    out.is_bool = (t.var_type == dxbc::ShaderVarType::BOOL);
    out.is_row_major = (t.var_class == dxbc::ShaderVarClass::MATRIX_ROWS);
    out.is_col_major = (t.var_class == dxbc::ShaderVarClass::MATRIX_COLUMNS);
    out.is_matrix = out.is_row_major || out.is_col_major;
    return true;
  }
  return false;
}

bool IsReservedGeneratedName(const std::string& name) {
  if (name == "o" || name == "icb" || name == "PSOut" || name == "VSOut" || name == "GSIn" || name == "GSOut" || name == "HSOut" || name == "DSOut" || name == "PCOut" || name == "vicp" || name == "vocp" || name == "vpc" || name == "vDomain" || name == "oPC" || name == "oRaw" || name == "vThreadID" || name == "vThreadGroupID" || name == "vThreadIDInGroup" || name == "vThreadIDInGroupFlattened" || name == "vPrim" || name == "vCoverage" || name == "vInnerCoverage" || name == "vOutputControlPointID" || name == "vForkInstanceID" || name == "vJoinInstanceID" || name == "vGSInstanceID" || name == "oDepth" || name == "oDepthGE" || name == "oDepthLE" || name == "oMask" || name == "oStencilRef") {
    return true;
  }
  auto matches_prefix_digits = [&](std::string_view p) {
    if (!name.starts_with(p) || name.size() == p.size()) return false;
    for (size_t i = p.size(); i < name.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
    }
    return true;
  };
  return matches_prefix_digits("r") || matches_prefix_digits("v") || matches_prefix_digits("o") || matches_prefix_digits("cb") || matches_prefix_digits("t") || matches_prefix_digits("u") || matches_prefix_digits("s") || matches_prefix_digits("g") || matches_prefix_digits("x") || matches_prefix_digits("pc") || matches_prefix_digits("fp");
}

}  // namespace

namespace {

void FindBoolOffsetsRecursiveImpl(const dxbc::ReflectionVarType& t,
                                  uint32_t base_off,
                                  std::vector<uint32_t>& out,
                                  int depth) {
  if (depth > 8 || out.size() >= 4096u) return;
  if (!t.members.empty()) {
    const uint32_t count = t.elements > 0 ? t.elements : 1u;
    dxbc::ReflectionVarType single_type = t;
    single_type.elements = 0;
    const uint32_t single = dxbc::ComputeVarTypeByteSize(single_type);
    const uint32_t stride =
        count > 1 ? ((single + 15u) & ~15u) : 0u;
    for (uint32_t e = 0; e < count && out.size() < 4096u; ++e) {
      for (const auto& m : t.members) {
        FindBoolOffsetsRecursiveImpl(m, base_off + e * stride + m.offset, out, depth + 1);
        if (out.size() >= 4096u) return;
      }
    }
    return;
  }
  if (t.var_type == dxbc::ShaderVarType::BOOL) {
    out.push_back(base_off);
  }
}

}  // namespace

void FindBoolOffsetsRecursive(const dxbc::ReflectionVarType& t,
                              uint32_t base_off,
                              std::vector<uint32_t>& out) {
  FindBoolOffsetsRecursiveImpl(t, base_off, out, 0);
}

bool IsValidHlslIdentifier(const std::string& name) {
  if (name.empty()) return false;
  if (!(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_')) {
    return false;
  }
  for (char c : name) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
      return false;
    }
  }
  static const char* const KEYWORDS[] = {
      "sample",
      "point",
      "line",
      "triangle",
      "linear",
      "centroid",
      "min",
      "max",
      "abs",
      "bool",
      "int",
      "uint",
      "float",
      "double",
      "void",
      "struct",
      "return",
      "if",
      "else",
      "for",
      "while",
      "switch",
      "case",
      "default",
      "break",
      "continue",
      "discard",
      "register",
      "cbuffer",
      "out",
      "in",
      "inout",
      "static",
      "const",
      "uniform",
      "main",
  };
  for (const char* kw : KEYWORDS) {
    if (name == kw) return false;
  }
  return true;
}

bool ResolveCBufferMemberAtByteOffset(const dxbc::ReflectionCBuffer& cb,
                                      uint32_t byte_offset,
                                      CBufferMemberRef& out) {
  for (const auto& v : cb.vars) {
    if (byte_offset < v.start_offset || byte_offset >= v.start_offset + v.size) {
      continue;
    }
    if (MatchTypeAtOffset(v.type, &v, v.name, v.start_offset, byte_offset, out)) {
      return true;
    }
  }
  return false;
}

const NamedCBufferVar* CBufferLayout::FindNamedVarAt(
    uint32_t byte_offset, uint32_t& out_elem_idx, uint8_t& out_local_lane) const {
  if (named_vars.empty()) return nullptr;
  auto it = std::upper_bound(
      named_vars.begin(), named_vars.end(), byte_offset,
      [](uint32_t off, const NamedCBufferVar& nv) {
        return off < nv.start_offset;
      });
  if (it == named_vars.begin()) return nullptr;
  const auto& nv = *(it - 1);
  if (nv.array_len == 0) {
    if (byte_offset >= nv.start_offset && byte_offset < nv.start_offset + static_cast<uint32_t>(nv.cols) * 4u) {
      out_elem_idx = 0;
      out_local_lane = static_cast<uint8_t>((byte_offset - nv.start_offset) / 4u);
      return &nv;
    }
  } else if (byte_offset >= nv.start_offset) {
    const uint32_t rel = byte_offset - nv.start_offset;
    const uint32_t elem = rel / 16u;
    const uint32_t in_row = rel % 16u;
    if (elem < nv.array_len && in_row < static_cast<uint32_t>(nv.cols) * 4u) {
      out_elem_idx = elem;
      out_local_lane = static_cast<uint8_t>(in_row / 4u);
      return &nv;
    }
  }
  return nullptr;
}

void AnalyzeCBufferDynamicIndexingAndNamedMembers(
    const dxbc::DecodedShader& shader, ShaderLayout& layout) {
  const bool is_sm51 = shader.IsSm51();
  bool has_interfaces = false;
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DCL_INTERFACE) has_interfaces = true;
    }
  }

  struct CbUseRef {
    size_t phase_idx = 0;
    uint32_t inst_idx = 0;
    uint32_t op_idx = 0;
  };
  std::vector<std::vector<CbUseRef>> cb_uses(layout.cbuffers.size());

  for (size_t pi = 0; pi < shader.phases.size(); ++pi) {
    const auto& ph = shader.phases[pi];
    for (uint32_t ii = 0; ii < ph.insts.size(); ++ii) {
      const auto& inst = ph.insts[ii];
      for (uint32_t oi = 0; oi < inst.num_operands; ++oi) {
        const auto& op = inst.operands[oi];
        if (op.type != dxbc::OperandType::CONSTANT_BUFFER) continue;
        const uint32_t reg = op.Reg();
        size_t cb_i = layout.cbuffers.size();
        if (reg < layout.cbuffer_idx.size() && layout.cbuffer_idx[reg] >= 0) {
          cb_i = static_cast<size_t>(layout.cbuffer_idx[reg]);
        } else {
          for (size_t k = 0; k < layout.cbuffers.size(); ++k) {
            if (layout.cbuffers[k].range_id == reg) {
              cb_i = k;
              break;
            }
          }
        }
        if (cb_i >= layout.cbuffers.size()) continue;
        auto& cb = layout.cbuffers[cb_i];
        cb_uses[cb_i].push_back({pi, ii, oi});
        const uint32_t row_dim = is_sm51 ? 2u : 1u;
        if (op.index_dims > row_dim) {
          const auto rep = op.indices[row_dim].rep;
          if (rep != dxbc::IndexRep::IMM32 && rep != dxbc::IndexRep::IMM64) {
            cb.has_dynamic_index = true;
          }
        }
        if (is_sm51 && op.index_dims >= 2) {
          const auto rep = op.indices[1].rep;
          if (rep != dxbc::IndexRep::IMM32 && rep != dxbc::IndexRep::IMM64) {
            cb.has_dynamic_index = true;
          }
        }
      }
    }
  }

  if (has_interfaces) return;

  std::unordered_set<std::string> global_names;
  for (const auto& c : layout.cbuffers) global_names.insert(c.name);
  for (const auto& s : layout.srvs) global_names.insert(s.name);
  for (const auto& u : layout.uavs) global_names.insert(u.name);
  for (const auto& s : layout.samplers) global_names.insert(s.name);
  for (const auto& g : layout.tgsm) global_names.insert(g.name);

  std::unordered_set<std::string> used_member_names = global_names;
  std::unordered_set<std::string> used_struct_type_names = global_names;
  for (const auto& s : layout.srvs) {
    if (s.is_structured && !s.elem_type_name.empty()) {
      used_struct_type_names.insert(s.elem_type_name);
    }
  }
  for (const auto& u : layout.uavs) {
    if (u.is_structured && !u.elem_type_name.empty()) {
      used_struct_type_names.insert(u.elem_type_name);
    }
  }

  auto make_struct_sig = [](const std::vector<NamedCBufferVar>& fields) {
    std::string sig;
    for (const auto& f : fields) {
      sig += std::to_string(static_cast<int>(f.type)) + ":" + std::to_string(f.cols) + ":" + std::to_string(f.array_len) + ":" + f.name + ";";
    }
    return sig;
  };
  std::unordered_map<std::string, std::string> hoisted_sig_to_name;
  std::vector<HoistedCBufferStruct> pending_structs;

  for (size_t cb_i = 0; cb_i < layout.cbuffers.size(); ++cb_i) {
    auto& cb = layout.cbuffers[cb_i];
    if (!cb.rdef || cb.rdef->vars.empty()) continue;
    if (cb.upper_bound != cb.lower_bound) continue;

    struct CandEntry {
      NamedCBufferVar var;
      size_t item_idx = 0;
    };
    std::vector<CandEntry> candidates;
    std::vector<CBufferDeclItem> decl_items;
    std::vector<size_t> item_pending_struct_idx;
    std::unordered_set<std::string> local_names;
    bool ok = true;

    auto pick_name = [&](const std::string& leaf, const std::string& full) -> std::string {
      auto usable = [&](const std::string& s) {
        return IsValidHlslIdentifier(s) && !IsReservedGeneratedName(s) && used_member_names.count(s) == 0 && local_names.count(s) == 0;
      };
      if (usable(leaf)) return leaf;
      if (usable(full)) return full;
      return {};
    };

    auto map_scalar_type = [](dxbc::ShaderVarType st, ValueType& out) -> bool {
      switch (st) {
        case dxbc::ShaderVarType::FLOAT: out = ValueType::FLOAT32; return true;
        case dxbc::ShaderVarType::INT:   out = ValueType::SINT32; return true;
        case dxbc::ShaderVarType::UINT:  out = ValueType::UINT32; return true;
        case dxbc::ShaderVarType::BOOL:  out = ValueType::UINT32; return true;
        default:                         return false;
      }
    };

    auto try_hoist_struct = [&](const dxbc::ReflectionVar& v) -> bool {
      if (v.type.members.empty() || v.type.elements > 512u) return false;
      if ((v.start_offset % 16u) != 0) return false;
      if (!IsValidHlslIdentifier(v.name) || IsReservedGeneratedName(v.name) || used_member_names.count(v.name) > 0 || local_names.count(v.name) > 0) {
        return false;
      }
      std::vector<const dxbc::ReflectionVarType*> sorted;
      sorted.reserve(v.type.members.size());
      for (const auto& m : v.type.members) sorted.push_back(&m);
      std::sort(sorted.begin(), sorted.end(),
                [](const dxbc::ReflectionVarType* a,
                   const dxbc::ReflectionVarType* b) {
                  return a->offset < b->offset;
                });

      std::vector<NamedCBufferVar> fields;
      fields.reserve(sorted.size());
      std::unordered_set<std::string> field_names;
      uint32_t cur_byte = 0;
      for (const auto* m : sorted) {
        if (!m->members.empty()) return false;
        if (!IsValidHlslIdentifier(m->name) || field_names.count(m->name) > 0) {
          return false;
        }
        ValueType vt = ValueType::UNKNOWN;
        if (!map_scalar_type(m->var_type, vt)) return false;

        NamedCBufferVar fld;
        fld.name = m->name;
        fld.start_offset = m->offset;
        fld.type = vt;
        if (m->var_class == dxbc::ShaderVarClass::MATRIX_ROWS || m->var_class == dxbc::ShaderVarClass::MATRIX_COLUMNS) {
          const uint16_t reg_rows =
              (m->var_class == dxbc::ShaderVarClass::MATRIX_ROWS) ? m->rows
                                                                  : m->cols;
          const uint16_t vec_cols =
              (m->var_class == dxbc::ShaderVarClass::MATRIX_ROWS) ? m->cols
                                                                  : m->rows;
          if (reg_rows < 1 || vec_cols < 1 || vec_cols > 4) return false;
          const uint32_t total_rows =
              m->elements > 0 ? (static_cast<uint32_t>(m->elements) * reg_rows)
                              : reg_rows;
          if (total_rows > 4096u) return false;
          cur_byte = (cur_byte + 15u) & ~15u;
          if (m->offset != cur_byte) return false;
          fld.cols = static_cast<uint8_t>(vec_cols);
          fld.array_len = static_cast<uint16_t>(total_rows);
          cur_byte += total_rows * 16u;
        } else if (m->var_class == dxbc::ShaderVarClass::SCALAR || m->var_class == dxbc::ShaderVarClass::VECTOR) {
          if (m->rows != 1 || m->cols < 1 || m->cols > 4) return false;
          fld.cols = static_cast<uint8_t>(m->cols);
          fld.array_len = m->elements;
          if (m->elements > 0) {
            if (m->elements > 4096u) return false;
            cur_byte = (cur_byte + 15u) & ~15u;
            if (m->offset != cur_byte) return false;
            cur_byte += static_cast<uint32_t>(m->elements) * 16u;
          } else {
            const uint32_t sz = static_cast<uint32_t>(m->cols) * 4u;
            if ((cur_byte % 16u) + sz > 16u) {
              cur_byte = (cur_byte + 15u) & ~15u;
            }
            if (m->offset != cur_byte) return false;
            cur_byte += sz;
          }
        } else {
          return false;
        }
        field_names.insert(fld.name);
        fields.push_back(std::move(fld));
      }
      if (fields.empty()) return false;
      uint32_t natural_stride = 0;
      if (v.type.elements > 0) {
        natural_stride = (cur_byte + 15u) & ~15u;
        dxbc::ReflectionVarType single = v.type;
        single.elements = 0;
        const uint32_t rdef_stride =
            (dxbc::ComputeVarTypeByteSize(single) + 15u) & ~15u;
        if (natural_stride == 0 || rdef_stride != natural_stride) return false;
        const uint32_t min_size =
            (static_cast<uint32_t>(v.type.elements) - 1u) * natural_stride + cur_byte;
        const uint32_t max_size =
            static_cast<uint32_t>(v.type.elements) * natural_stride;
        if (v.size < min_size || v.size > max_size) return false;
      }

      const std::string sig = make_struct_sig(fields);
      std::string st_name;
      size_t pend_idx = static_cast<size_t>(-1);
      auto it = hoisted_sig_to_name.find(sig);
      if (it != hoisted_sig_to_name.end()) {
        st_name = it->second;
      } else {
        std::string base = (!v.type.type_name.empty() && IsValidHlslIdentifier(v.type.type_name) && !IsReservedGeneratedName(v.type.type_name))
                               ? v.type.type_name
                               : (v.name + "_t");
        st_name = base;
        int suffix = 1;
        while (used_struct_type_names.count(st_name) > 0 || used_member_names.count(st_name) > 0) {
          st_name = base + "_" + std::to_string(suffix++);
        }
        used_struct_type_names.insert(st_name);
        hoisted_sig_to_name[sig] = st_name;
        pend_idx = pending_structs.size();
        pending_structs.push_back({st_name, fields});
      }

      const size_t item_idx = decl_items.size();
      CBufferDeclItem item;
      item.is_struct = true;
      item.struct_type_name = st_name;
      item.var_name = v.name;
      item.start_offset = v.start_offset;
      item.array_len = v.type.elements;
      decl_items.push_back(std::move(item));
      item_pending_struct_idx.push_back(pend_idx);
      local_names.insert(v.name);
      if (v.type.elements == 0) {
        for (const auto& f : fields) {
          NamedCBufferVar nv;
          nv.name = v.name + "." + f.name;
          nv.start_offset = v.start_offset + f.start_offset;
          nv.type = f.type;
          nv.cols = f.cols;
          nv.array_len = f.array_len;
          candidates.push_back({std::move(nv), item_idx});
        }
      } else {
        for (uint32_t e = 0; e < v.type.elements; ++e) {
          const std::string ep = v.name + "[" + std::to_string(e) + "].";
          const uint32_t e_off = v.start_offset + e * natural_stride;
          for (const auto& f : fields) {
            NamedCBufferVar nv;
            nv.name = ep + f.name;
            nv.start_offset = e_off + f.start_offset;
            nv.type = f.type;
            nv.cols = f.cols;
            nv.array_len = f.array_len;
            candidates.push_back({std::move(nv), item_idx});
          }
        }
      }
      return true;
    };

    auto push_flat = [&](NamedCBufferVar nv) {
      const size_t item_idx = decl_items.size();
      CBufferDeclItem item;
      item.is_struct = false;
      item.var_name = nv.name;
      item.start_offset = nv.start_offset;
      item.type = nv.type;
      item.cols = nv.cols;
      item.array_len = nv.array_len;
      decl_items.push_back(std::move(item));
      item_pending_struct_idx.push_back(static_cast<size_t>(-1));
      local_names.insert(nv.name);
      candidates.push_back({std::move(nv), item_idx});
    };

    auto flatten = [&](auto& self, const dxbc::ReflectionVarType& t,
                       const std::string& leaf_name, const std::string& full_path,
                       uint32_t base_off, int depth) -> void {
      if (depth > 8) return;
      if (!t.members.empty()) {
        if (t.elements == 0) {
          for (const auto& m : t.members) {
            self(self, m, m.name, full_path + "_" + m.name,
                 base_off + m.offset, depth + 1);
          }
          return;
        }
        if (t.elements > 32) return;
        dxbc::ReflectionVarType single = t;
        single.elements = 0;
        const uint32_t single_size = dxbc::ComputeVarTypeByteSize(single);
        const uint32_t stride = (single_size + 15u) & ~15u;
        for (uint16_t e = 0; e < t.elements; ++e) {
          const std::string ep = full_path + "_" + std::to_string(e);
          const uint32_t e_off = base_off + static_cast<uint32_t>(e) * stride;
          for (const auto& m : t.members) {
            self(self, m, m.name + "_" + std::to_string(e),
                 ep + "_" + m.name, e_off + m.offset, depth + 1);
          }
        }
        return;
      }

      ValueType vt = ValueType::UNKNOWN;
      if (!map_scalar_type(t.var_type, vt)) return;

      if (t.var_class == dxbc::ShaderVarClass::MATRIX_ROWS || t.var_class == dxbc::ShaderVarClass::MATRIX_COLUMNS) {
        if ((base_off % 16u) != 0) return;
        const uint16_t reg_rows =
            (t.var_class == dxbc::ShaderVarClass::MATRIX_ROWS) ? t.rows : t.cols;
        const uint16_t vec_cols =
            (t.var_class == dxbc::ShaderVarClass::MATRIX_ROWS) ? t.cols : t.rows;
        if (reg_rows < 1 || vec_cols < 1 || vec_cols > 4) return;
        const uint32_t total_rows =
            t.elements > 0 ? (static_cast<uint32_t>(t.elements) * reg_rows) : reg_rows;
        if (total_rows > 4096u) return;
        const std::string chosen = pick_name(leaf_name, full_path);
        if (chosen.empty()) return;
        NamedCBufferVar nv;
        nv.name = chosen;
        nv.start_offset = base_off;
        nv.type = vt;
        nv.cols = static_cast<uint8_t>(vec_cols);
        nv.array_len = static_cast<uint16_t>(total_rows);
        push_flat(std::move(nv));
        return;
      }

      if (t.var_class != dxbc::ShaderVarClass::SCALAR && t.var_class != dxbc::ShaderVarClass::VECTOR) {
        return;
      }
      if (t.rows != 1 || t.cols < 1 || t.cols > 4 || (base_off % 4u) != 0) {
        return;
      }
      if (t.elements == 0) {
        const uint32_t end_byte = base_off + static_cast<uint32_t>(t.cols) * 4u - 1u;
        if ((base_off / 16u) != (end_byte / 16u)) return;
      } else {
        if ((base_off % 16u) != 0 || t.elements > 4096u) return;
      }
      const std::string chosen = pick_name(leaf_name, full_path);
      if (chosen.empty()) return;
      NamedCBufferVar nv;
      nv.name = chosen;
      nv.start_offset = base_off;
      nv.type = vt;
      nv.cols = static_cast<uint8_t>(t.cols);
      nv.array_len = t.elements;
      push_flat(std::move(nv));
    };

    for (const auto& v : cb.rdef->vars) {
      if (!try_hoist_struct(v)) {
        flatten(flatten, v.type, v.name, v.name, v.start_offset, 0);
      }
    }
    if (candidates.empty()) continue;

    std::sort(candidates.begin(), candidates.end(),
              [](const CandEntry& a, const CandEntry& b) {
                return a.var.start_offset < b.var.start_offset;
              });
    std::vector<CandEntry> non_overlap;
    non_overlap.reserve(candidates.size());
    std::vector<uint8_t> dropped_items(decl_items.size(), 0);
    uint32_t last_end = 0;
    for (auto& ce : candidates) {
      if (!non_overlap.empty() && ce.var.start_offset < last_end) {
        dropped_items[ce.item_idx] = 1;
        continue;
      }
      const auto& nv = ce.var;
      last_end =
          nv.array_len > 0
              ? (nv.start_offset + (static_cast<uint32_t>(nv.array_len) - 1u) * 16u + static_cast<uint32_t>(nv.cols) * 4u)
              : (nv.start_offset + static_cast<uint32_t>(nv.cols) * 4u);
      non_overlap.push_back(std::move(ce));
    }
    candidates = std::move(non_overlap);

    std::vector<uint8_t> cand_used(candidates.size(), 0);
    auto find_in_candidates = [&](uint32_t byte_off) -> bool {
      auto it = std::upper_bound(
          candidates.begin(), candidates.end(), byte_off,
          [](uint32_t off, const CandEntry& ce) {
            return off < ce.var.start_offset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = it->var;
      bool hit = false;
      if (nv.array_len == 0) {
        hit = (byte_off >= nv.start_offset && byte_off < nv.start_offset + static_cast<uint32_t>(nv.cols) * 4u);
      } else if (byte_off >= nv.start_offset) {
        const uint32_t rel = byte_off - nv.start_offset;
        const uint32_t elem = rel / 16u;
        const uint32_t in_row = rel % 16u;
        hit = (elem < nv.array_len && in_row < static_cast<uint32_t>(nv.cols) * 4u);
      }
      if (hit) cand_used[static_cast<size_t>(it - candidates.begin())] = 1;
      return hit;
    };
    auto find_dynamic_array_in_candidates = [&](uint32_t base_row, uint8_t read_mask,
                                                const dxbc::Operand& op,
                                                uint32_t& out_end_row) -> bool {
      const uint32_t byte_off = base_row * 16u;
      auto it = std::upper_bound(
          candidates.begin(), candidates.end(), byte_off,
          [](uint32_t off, const CandEntry& ce) {
            return off < ce.var.start_offset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = it->var;
      if (nv.array_len == 0 || nv.start_offset != byte_off) return false;
      const uint32_t end_row = base_row + static_cast<uint32_t>(nv.array_len);
      if (end_row > cb.vec4_size) return false;
      if (op.sel_mode == dxbc::OperandSelectionMode::SELECT1 || op.num_components == 1) {
        const uint8_t l = op.num_components == 1 ? 0 : op.swizzle[0];
        if (l >= nv.cols) return false;
      } else {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((read_mask & (1u << c)) == 0) continue;
          if (op.SourceLane(c) >= nv.cols) return false;
        }
      }
      cand_used[static_cast<size_t>(it - candidates.begin())] = 1;
      out_end_row = end_row;
      return true;
    };
    const uint32_t row_dim = is_sm51 ? 2u : 1u;
    uint32_t max_live_end_row = 0;
    for (const auto& ref : cb_uses[cb_i]) {
      if (!ok) break;
      const auto& inst = shader.phases[ref.phase_idx].insts[ref.inst_idx];
      const uint32_t oi = ref.op_idx;
      const auto& op = inst.operands[oi];
      if (op.index_dims <= row_dim) {
        ok = false;
        break;
      }
      if (is_sm51 && op.index_dims >= 2) {
        const auto d_rep = op.indices[1].rep;
        if (d_rep != dxbc::IndexRep::IMM32 && d_rep != dxbc::IndexRep::IMM64) {
          ok = false;
          break;
        }
      }
      uint8_t read_mask = 0xFu;
      if (inst.num_operands > 0 && inst.operands[0].type == dxbc::OperandType::TEMP && oi > 0 && inst.opcode != dxbc::Opcode::DP2 && inst.opcode != dxbc::Opcode::DP3 && inst.opcode != dxbc::Opcode::DP4) {
        read_mask = inst.operands[0].write_mask & 0xFu;
      }
      if (read_mask == 0) read_mask = 0xFu;
      const auto& row_idx = op.indices[row_dim];
      const bool is_static_row =
          (row_idx.rep == dxbc::IndexRep::IMM32 || row_idx.rep == dxbc::IndexRep::IMM64);
      if (!is_static_row) {
        const uint32_t base_row =
            (row_idx.rep == dxbc::IndexRep::RELATIVE)
                ? 0u
                : static_cast<uint32_t>(row_idx.imm);
        uint32_t dyn_end_row = 0;
        if (!find_dynamic_array_in_candidates(base_row, read_mask, op,
                                              dyn_end_row)) {
          ok = false;
        } else {
          max_live_end_row = std::max(max_live_end_row, dyn_end_row);
        }
        continue;
      }
      const uint32_t row = static_cast<uint32_t>(row_idx.imm);
      max_live_end_row = std::max(max_live_end_row, row + 1u);
      if (op.sel_mode == dxbc::OperandSelectionMode::SELECT1 || op.num_components == 1) {
        const uint8_t l = op.num_components == 1 ? 0 : op.swizzle[0];
        if (!find_in_candidates(row * 16u + static_cast<uint32_t>(l) * 4u)) {
          ok = false;
        }
      } else {
        for (uint8_t c = 0; c < 4 && ok; ++c) {
          if ((read_mask & (1u << c)) == 0) continue;
          const uint8_t sl = op.SourceLane(c);
          if (!find_in_candidates(row * 16u + static_cast<uint32_t>(sl) * 4u)) {
            ok = false;
          }
        }
      }
    }
    if (cb.has_dynamic_index && max_live_end_row < cb.vec4_size) ok = false;
    if (!ok) continue;

    std::vector<uint8_t> keep_item(decl_items.size(), 1);
    for (size_t i = 0; i < decl_items.size(); ++i) {
      if (dropped_items[i]) keep_item[i] = 0;
    }

    std::vector<NamedCBufferVar> final_vars;
    final_vars.reserve(candidates.size());
    for (auto& ce : candidates) {
      if (keep_item[ce.item_idx]) final_vars.push_back(std::move(ce.var));
    }
    std::vector<CBufferDeclItem> final_items;
    final_items.reserve(decl_items.size());
    for (size_t i = 0; i < decl_items.size(); ++i) {
      if (!keep_item[i]) continue;
      final_items.push_back(std::move(decl_items[i]));
    }
    if (final_vars.empty() || final_items.empty()) continue;

    std::sort(final_items.begin(), final_items.end(),
              [](const CBufferDeclItem& a, const CBufferDeclItem& b) {
                return a.start_offset < b.start_offset;
              });

    bool name_collision = !IsValidHlslIdentifier(cb.name);
    for (const auto& item : final_items) {
      if (item.var_name == cb.name) name_collision = true;
      used_member_names.insert(item.var_name);
    }
    cb.decl_buffer_name = name_collision ? (cb.name + "_cb") : cb.name;
    cb.can_use_named_members = true;
    cb.named_vars = std::move(final_vars);
    cb.decl_items = std::move(final_items);
  }

  // Emit only hoisted structs actually referenced by kept cbuffer declItems.
  std::unordered_set<std::string> emitted_struct_types;
  for (const auto& cb : layout.cbuffers) {
    if (!cb.can_use_named_members) continue;
    for (const auto& item : cb.decl_items) {
      if (!item.is_struct || emitted_struct_types.count(item.struct_type_name) > 0) {
        continue;
      }
      for (auto& ps : pending_structs) {
        if (ps.type_name == item.struct_type_name) {
          emitted_struct_types.insert(ps.type_name);
          layout.hoisted_c_buffer_structs.push_back(std::move(ps));
          break;
        }
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis

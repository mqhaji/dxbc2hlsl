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
    out.byteOffset = base_byte_offset;
    out.baseType = ReflectionScalarToValueType(t.varType);
    out.rows = t.rows ? t.rows : 1u;
    out.cols = t.cols ? t.cols : 1u;
    out.elements = t.elements;
    out.isBool = (t.varType == dxbc::ShaderVarType::Bool);
    out.isRowMajor = (t.varClass == dxbc::ShaderVarClass::MatrixRows);
    out.isColMajor = (t.varClass == dxbc::ShaderVarClass::MatrixColumns);
    out.isMatrix = out.isRowMajor || out.isColMajor;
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

void FindBoolOffsetsRecursive(const dxbc::ReflectionVarType& t,
                              uint32_t base_off,
                              std::vector<uint32_t>& out) {
  if (!t.members.empty()) {
    const uint32_t count = t.elements > 0 ? t.elements : 1u;
    const uint32_t single = dxbc::ComputeVarTypeByteSize(t);
    const uint32_t stride =
        count > 1 ? ((single / count + 15u) & ~15u) : 0u;
    for (uint32_t e = 0; e < count; ++e) {
      for (const auto& m : t.members) {
        FindBoolOffsetsRecursive(m, base_off + e * stride + m.offset, out);
      }
    }
    return;
  }
  if (t.varType == dxbc::ShaderVarType::Bool) {
    out.push_back(base_off);
  }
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
    if (byte_offset < v.startOffset || byte_offset >= v.startOffset + v.size) {
      continue;
    }
    if (MatchTypeAtOffset(v.type, &v, v.name, v.startOffset, byte_offset, out)) {
      return true;
    }
  }
  return false;
}

const NamedCBufferVar* CBufferLayout::FindNamedVarAt(
    uint32_t byte_offset, uint32_t& out_elem_idx, uint8_t& out_local_lane) const {
  if (namedVars.empty()) return nullptr;
  auto it = std::upper_bound(
      namedVars.begin(), namedVars.end(), byte_offset,
      [](uint32_t off, const NamedCBufferVar& nv) {
        return off < nv.startOffset;
      });
  if (it == namedVars.begin()) return nullptr;
  const auto& nv = *(it - 1);
  if (nv.arrayLen == 0) {
    if (byte_offset >= nv.startOffset && byte_offset < nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u) {
      out_elem_idx = 0;
      out_local_lane = static_cast<uint8_t>((byte_offset - nv.startOffset) / 4u);
      return &nv;
    }
  } else if (byte_offset >= nv.startOffset) {
    const uint32_t rel = byte_offset - nv.startOffset;
    const uint32_t elem = rel / 16u;
    const uint32_t in_row = rel % 16u;
    if (elem < nv.arrayLen && in_row < static_cast<uint32_t>(nv.cols) * 4u) {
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
      if (d.opcode == dxbc::Opcode::DclInterface) has_interfaces = true;
    }
  }

  for (const auto& ph : shader.phases) {
    for (const auto& inst : ph.insts) {
      for (uint32_t oi = 0; oi < inst.numOperands; ++oi) {
        const auto& op = inst.operands[oi];
        if (op.type != dxbc::OperandType::ConstantBuffer) continue;
        auto* cb = const_cast<CBufferLayout*>(layout.FindCBuffer(op.Reg()));
        if (!cb) continue;
        const uint32_t row_dim = is_sm51 ? 2u : 1u;
        if (op.indexDims > row_dim) {
          const auto rep = op.indices[row_dim].rep;
          if (rep != dxbc::IndexRep::Imm32 && rep != dxbc::IndexRep::Imm64) {
            cb->hasDynamicIndex = true;
          }
        }
        if (is_sm51 && op.indexDims >= 2) {
          const auto rep = op.indices[1].rep;
          if (rep != dxbc::IndexRep::Imm32 && rep != dxbc::IndexRep::Imm64) {
            cb->hasDynamicIndex = true;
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
    if (s.isStructured && !s.elemTypeName.empty()) {
      used_struct_type_names.insert(s.elemTypeName);
    }
  }
  for (const auto& u : layout.uavs) {
    if (u.isStructured && !u.elemTypeName.empty()) {
      used_struct_type_names.insert(u.elemTypeName);
    }
  }

  auto make_struct_sig = [](const std::vector<NamedCBufferVar>& fields) {
    std::string sig;
    for (const auto& f : fields) {
      sig += std::to_string(static_cast<int>(f.type)) + ":" + std::to_string(f.cols) + ":" + std::to_string(f.arrayLen) + ":" + f.name + ";";
    }
    return sig;
  };
  std::unordered_map<std::string, std::string> hoisted_sig_to_name;
  std::vector<HoistedCBufferStruct> pending_structs;

  for (auto& cb : layout.cbuffers) {
    if (!cb.rdef || cb.rdef->vars.empty()) continue;
    if (cb.upperBound != cb.lowerBound) continue;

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
        case dxbc::ShaderVarType::Float: out = ValueType::Float32; return true;
        case dxbc::ShaderVarType::Int:   out = ValueType::Sint32; return true;
        case dxbc::ShaderVarType::Uint:  out = ValueType::Uint32; return true;
        case dxbc::ShaderVarType::Bool:  out = ValueType::Uint32; return true;
        default:                         return false;
      }
    };

    auto try_hoist_struct = [&](const dxbc::ReflectionVar& v) -> bool {
      if (v.type.members.empty() || v.type.elements > 512u) return false;
      if ((v.startOffset % 16u) != 0) return false;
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
        ValueType vt = ValueType::Unknown;
        if (!map_scalar_type(m->varType, vt)) return false;

        NamedCBufferVar fld;
        fld.name = m->name;
        fld.startOffset = m->offset;
        fld.type = vt;
        if (m->varClass == dxbc::ShaderVarClass::MatrixRows || m->varClass == dxbc::ShaderVarClass::MatrixColumns) {
          const uint16_t reg_rows =
              (m->varClass == dxbc::ShaderVarClass::MatrixRows) ? m->rows
                                                                : m->cols;
          const uint16_t vec_cols =
              (m->varClass == dxbc::ShaderVarClass::MatrixRows) ? m->cols
                                                                : m->rows;
          if (reg_rows < 1 || vec_cols < 1 || vec_cols > 4) return false;
          const uint32_t total_rows =
              m->elements > 0 ? (static_cast<uint32_t>(m->elements) * reg_rows)
                              : reg_rows;
          if (total_rows > 4096u) return false;
          cur_byte = (cur_byte + 15u) & ~15u;
          if (m->offset != cur_byte) return false;
          fld.cols = static_cast<uint8_t>(vec_cols);
          fld.arrayLen = static_cast<uint16_t>(total_rows);
          cur_byte += total_rows * 16u;
        } else if (m->varClass == dxbc::ShaderVarClass::Scalar || m->varClass == dxbc::ShaderVarClass::Vector) {
          if (m->rows != 1 || m->cols < 1 || m->cols > 4) return false;
          fld.cols = static_cast<uint8_t>(m->cols);
          fld.arrayLen = m->elements;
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
        std::string base = (!v.type.typeName.empty() && IsValidHlslIdentifier(v.type.typeName) && !IsReservedGeneratedName(v.type.typeName))
                               ? v.type.typeName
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
      item.isStruct = true;
      item.structTypeName = st_name;
      item.varName = v.name;
      item.startOffset = v.startOffset;
      item.arrayLen = v.type.elements;
      decl_items.push_back(std::move(item));
      item_pending_struct_idx.push_back(pend_idx);
      local_names.insert(v.name);
      if (v.type.elements == 0) {
        for (const auto& f : fields) {
          NamedCBufferVar nv;
          nv.name = v.name + "." + f.name;
          nv.startOffset = v.startOffset + f.startOffset;
          nv.type = f.type;
          nv.cols = f.cols;
          nv.arrayLen = f.arrayLen;
          candidates.push_back({std::move(nv), item_idx});
        }
      } else {
        for (uint32_t e = 0; e < v.type.elements; ++e) {
          const std::string ep = v.name + "[" + std::to_string(e) + "].";
          const uint32_t e_off = v.startOffset + e * natural_stride;
          for (const auto& f : fields) {
            NamedCBufferVar nv;
            nv.name = ep + f.name;
            nv.startOffset = e_off + f.startOffset;
            nv.type = f.type;
            nv.cols = f.cols;
            nv.arrayLen = f.arrayLen;
            candidates.push_back({std::move(nv), item_idx});
          }
        }
      }
      return true;
    };

    auto push_flat = [&](NamedCBufferVar nv) {
      const size_t item_idx = decl_items.size();
      CBufferDeclItem item;
      item.isStruct = false;
      item.varName = nv.name;
      item.startOffset = nv.startOffset;
      item.type = nv.type;
      item.cols = nv.cols;
      item.arrayLen = nv.arrayLen;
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

      ValueType vt = ValueType::Unknown;
      if (!map_scalar_type(t.varType, vt)) return;

      if (t.varClass == dxbc::ShaderVarClass::MatrixRows || t.varClass == dxbc::ShaderVarClass::MatrixColumns) {
        if ((base_off % 16u) != 0) return;
        const uint16_t reg_rows =
            (t.varClass == dxbc::ShaderVarClass::MatrixRows) ? t.rows : t.cols;
        const uint16_t vec_cols =
            (t.varClass == dxbc::ShaderVarClass::MatrixRows) ? t.cols : t.rows;
        if (reg_rows < 1 || vec_cols < 1 || vec_cols > 4) return;
        const uint32_t total_rows =
            t.elements > 0 ? (static_cast<uint32_t>(t.elements) * reg_rows) : reg_rows;
        if (total_rows > 4096u) return;
        const std::string chosen = pick_name(leaf_name, full_path);
        if (chosen.empty()) return;
        NamedCBufferVar nv;
        nv.name = chosen;
        nv.startOffset = base_off;
        nv.type = vt;
        nv.cols = static_cast<uint8_t>(vec_cols);
        nv.arrayLen = static_cast<uint16_t>(total_rows);
        push_flat(std::move(nv));
        return;
      }

      if (t.varClass != dxbc::ShaderVarClass::Scalar && t.varClass != dxbc::ShaderVarClass::Vector) {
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
      nv.startOffset = base_off;
      nv.type = vt;
      nv.cols = static_cast<uint8_t>(t.cols);
      nv.arrayLen = t.elements;
      push_flat(std::move(nv));
    };

    for (const auto& v : cb.rdef->vars) {
      if (!try_hoist_struct(v)) {
        flatten(flatten, v.type, v.name, v.name, v.startOffset, 0);
      }
    }
    if (candidates.empty()) continue;

    std::sort(candidates.begin(), candidates.end(),
              [](const CandEntry& a, const CandEntry& b) {
                return a.var.startOffset < b.var.startOffset;
              });
    std::vector<CandEntry> non_overlap;
    non_overlap.reserve(candidates.size());
    std::vector<uint8_t> dropped_items(decl_items.size(), 0);
    uint32_t last_end = 0;
    for (auto& ce : candidates) {
      if (!non_overlap.empty() && ce.var.startOffset < last_end) {
        dropped_items[ce.item_idx] = 1;
        continue;
      }
      const auto& nv = ce.var;
      last_end =
          nv.arrayLen > 0
              ? (nv.startOffset + (static_cast<uint32_t>(nv.arrayLen) - 1u) * 16u + static_cast<uint32_t>(nv.cols) * 4u)
              : (nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u);
      non_overlap.push_back(std::move(ce));
    }
    candidates = std::move(non_overlap);

    std::vector<uint8_t> cand_used(candidates.size(), 0);
    auto find_in_candidates = [&](uint32_t byte_off) -> bool {
      auto it = std::upper_bound(
          candidates.begin(), candidates.end(), byte_off,
          [](uint32_t off, const CandEntry& ce) {
            return off < ce.var.startOffset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = it->var;
      bool hit = false;
      if (nv.arrayLen == 0) {
        hit = (byte_off >= nv.startOffset && byte_off < nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u);
      } else if (byte_off >= nv.startOffset) {
        const uint32_t rel = byte_off - nv.startOffset;
        const uint32_t elem = rel / 16u;
        const uint32_t in_row = rel % 16u;
        hit = (elem < nv.arrayLen && in_row < static_cast<uint32_t>(nv.cols) * 4u);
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
            return off < ce.var.startOffset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = it->var;
      if (nv.arrayLen == 0 || nv.startOffset != byte_off) return false;
      const uint32_t end_row = base_row + static_cast<uint32_t>(nv.arrayLen);
      if (end_row > cb.vec4Size) return false;
      if (op.selMode == dxbc::OperandSelectionMode::Select1 || op.numComponents == 1) {
        const uint8_t l = op.numComponents == 1 ? 0 : op.swizzle[0];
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
    for (const auto& ph : shader.phases) {
      for (const auto& inst : ph.insts) {
        for (uint32_t oi = 0; oi < inst.numOperands && ok; ++oi) {
          const auto& op = inst.operands[oi];
          if (op.type != dxbc::OperandType::ConstantBuffer || op.Reg() != cb.rangeId) {
            continue;
          }
          if (op.indexDims <= row_dim) {
            ok = false;
            break;
          }
          if (is_sm51 && op.indexDims >= 2) {
            const auto d_rep = op.indices[1].rep;
            if (d_rep != dxbc::IndexRep::Imm32 && d_rep != dxbc::IndexRep::Imm64) {
              ok = false;
              break;
            }
          }
          uint8_t read_mask = 0xFu;
          if (inst.numOperands > 0 && inst.operands[0].type == dxbc::OperandType::Temp && oi > 0 && inst.opcode != dxbc::Opcode::Dp2 && inst.opcode != dxbc::Opcode::Dp3 && inst.opcode != dxbc::Opcode::Dp4) {
            read_mask = inst.operands[0].writeMask & 0xFu;
          }
          if (read_mask == 0) read_mask = 0xFu;
          const auto& row_idx = op.indices[row_dim];
          const bool is_static_row =
              (row_idx.rep == dxbc::IndexRep::Imm32 || row_idx.rep == dxbc::IndexRep::Imm64);
          if (!is_static_row) {
            const uint32_t base_row =
                (row_idx.rep == dxbc::IndexRep::Relative)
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
          if (op.selMode == dxbc::OperandSelectionMode::Select1 || op.numComponents == 1) {
            const uint8_t l = op.numComponents == 1 ? 0 : op.swizzle[0];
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
      }
    }
    if (cb.hasDynamicIndex && max_live_end_row < cb.vec4Size) ok = false;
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
                return a.startOffset < b.startOffset;
              });

    bool name_collision = !IsValidHlslIdentifier(cb.name);
    for (const auto& item : final_items) {
      if (item.varName == cb.name) name_collision = true;
      used_member_names.insert(item.varName);
    }
    cb.declBufferName = name_collision ? (cb.name + "_cb") : cb.name;
    cb.canUseNamedMembers = true;
    cb.namedVars = std::move(final_vars);
    cb.declItems = std::move(final_items);
  }

  // Emit only hoisted structs actually referenced by kept cbuffer declItems.
  std::unordered_set<std::string> emitted_struct_types;
  for (const auto& cb : layout.cbuffers) {
    if (!cb.canUseNamedMembers) continue;
    for (const auto& item : cb.declItems) {
      if (!item.isStruct || emitted_struct_types.count(item.structTypeName) > 0) {
        continue;
      }
      for (auto& ps : pending_structs) {
        if (ps.typeName == item.structTypeName) {
          emitted_struct_types.insert(ps.typeName);
          layout.hoistedCBufferStructs.push_back(std::move(ps));
          break;
        }
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis

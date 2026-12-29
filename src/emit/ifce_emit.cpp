// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <algorithm>
#include <map>
#include <unordered_set>

namespace dxbc2hlsl::emit {

namespace {

std::string SigTypeStr(const analysis::SigField& f) {
  if (f.sys_val == dxbc::SystemValue::IS_FRONT_FACE) return "bool";
  if (f.is_scalar_sys_val || f.lane_count == 1) return ScalarTypeName(f.type);
  return VectorTypeName(f.type, f.lane_count);
}

bool HasInputSysVal(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.num_operands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

}  // namespace

bool EmitInterfaceShader(EmitContext& ctx, std::string& out_hlsl,
                         std::string& error) {
  const auto& phase = ctx.shader.phases[0];
  ctx.phase_idx = 0;
  ctx.has_subroutines = true;
  ctx.returns_struct = (ctx.shader.stage != dxbc::ShaderStage::COMPUTE && !ctx.sigs.outputs.empty());

  struct IfaceDecl {
    uint32_t id = 0;
    uint32_t num_methods = 0;
    uint32_t array_size = 1;
    std::vector<uint32_t> table_ids;
  };
  std::vector<IfaceDecl> ifaces;
  std::map<uint32_t, std::vector<uint32_t>> func_tables;
  for (const auto& d : phase.decls) {
    if (d.opcode == dxbc::Opcode::DCL_INTERFACE) {
      IfaceDecl id;
      id.id = d.interface_id;
      id.num_methods = d.interface_table_length;
      id.array_size = d.interface_array_length ? d.interface_array_length : 1u;
      id.table_ids = d.table_entries;
      ifaces.push_back(id);
      ctx.iface_array_sizes[id.id] = id.array_size;
    } else if (d.opcode == dxbc::Opcode::DCL_FUNCTION_TABLE) {
      func_tables[d.func_table_id] = d.table_entries;
    }
  }

  // Split instructions into main vs Label blocks (function bodies and subroutines).
  size_t first_label = phase.insts.size();
  for (size_t i = 0; i < phase.insts.size(); ++i) {
    if (phase.insts[i].opcode == dxbc::Opcode::LABEL) {
      first_label = i;
      break;
    }
  }

  // Identify which label IDs belong to function bodies (interface methods).
  std::map<uint32_t, bool> is_func_body_label;
  for (const auto& [ftId, bodies] : func_tables) {
    (void)ftId;
    for (uint32_t fb_id : bodies) is_func_body_label[fb_id] = true;
  }

  // Track max _this_cb row accessed per function body.
  std::map<uint32_t, std::string> label_code;
  std::map<uint32_t, uint32_t> body_max_this_cb;
  std::vector<uint32_t> regular_sub_labels;

  ctx.in_subroutine = true;
  size_t idx = first_label;
  while (idx < phase.insts.size()) {
    if (phase.insts[idx].opcode != dxbc::Opcode::LABEL) {
      ++idx;
      continue;
    }
    const auto& lbl_op = phase.insts[idx].operands[0];
    const uint32_t lbl_id = lbl_op.Reg();
    const bool is_body = (lbl_op.type == dxbc::OperandType::FUNCTION_BODY) || is_func_body_label.count(lbl_id) > 0;
    ctx.in_interface_body = is_body;
    ctx.body.clear();
    ctx.precise_mad_counter = 0;
    ctx.indent = is_body ? 2 : 1;
    ++idx;
    uint32_t max_row = 0;
    while (idx < phase.insts.size() && phase.insts[idx].opcode != dxbc::Opcode::LABEL) {
      const auto& inst = phase.insts[idx];
      if (is_body) {
        for (uint32_t oi = 0; oi < inst.num_operands; ++oi) {
          const auto& op = inst.operands[oi];
          if (op.type == dxbc::OperandType::CONSTANT_BUFFER && op.index_dims >= 2 && op.indices[0].rep != dxbc::IndexRep::IMM32) {
            const uint32_t row = static_cast<uint32_t>(op.indices[1].imm);
            if (row + 1u > max_row) max_row = row + 1u;
          }
        }
      }
      if (!EmitSingleInstAll(inst, static_cast<uint32_t>(idx), ctx, error)) {
        return false;
      }
      ++idx;
    }
    label_code[lbl_id] = ctx.body;
    body_max_this_cb[lbl_id] = max_row;
    if (!is_body) regular_sub_labels.push_back(lbl_id);
  }

  // Emit main body.
  ctx.in_subroutine = false;
  ctx.in_interface_body = false;
  ctx.body.clear();
  ctx.precise_mad_counter = 0;
  ctx.indent = 1;
  for (size_t k = 0; k < first_label; ++k) {
    if (!EmitSingleInstAll(phase.insts[k], static_cast<uint32_t>(k), ctx, error)) {
      return false;
    }
  }
  const std::string main_body = ctx.body;

  // Assemble HLSL: resources, structs, static globals, interfaces, classes, subs, main.
  EmitResourceDeclsOnly(ctx, out_hlsl);
  const std::string out_struct = OutStructName(ctx.shader.stage);
  const bool is_cs = (ctx.shader.stage == dxbc::ShaderStage::COMPUTE);
  auto has_input_sv = [&](dxbc::SystemValue sv) {
    for (const auto& f : ctx.sigs.inputs) {
      if (f.sys_val == sv) return true;
    }
    return false;
  };
  const bool need_vprim =
      !is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INPUT_PRIMITIVE_ID) && !has_input_sv(dxbc::SystemValue::PRIMITIVE_ID);
  const bool need_vcov =
      !is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INPUT_COVERAGE_MASK) && !has_input_sv(dxbc::SystemValue::COVERAGE);
  const bool need_vinner =
      !is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INNER_COVERAGE) && !has_input_sv(dxbc::SystemValue::INNER_COVERAGE);
  const bool need_tid =
      is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID);
  const bool need_tgid =
      is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_GROUP_ID);
  const bool need_tidig =
      is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP);
  const bool need_tidigf =
      is_cs && HasInputSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED);

  if (ctx.returns_struct) {
    out_hlsl += "struct " + out_struct + " {\n";
    for (const auto& f : ctx.sigs.outputs) {
      out_hlsl += std::string("  ") + (f.interp == dxbc::InterpolationMode::CONSTANT ? "nointerpolation " : "") + SigTypeStr(f) + " " + f.field_name + (f.is_array1 ? "[1]" : "") + " : " + f.semantic + ";\n";
    }
    out_hlsl += "};\n\nstatic " + out_struct + " o;\n";
  }
  if (!is_cs) {
    for (const auto& f : ctx.sigs.inputs) {
      out_hlsl += "static " + SigTypeStr(f) + " " + f.field_name + (f.is_array1 ? "[1]" : "") + ";\n";
    }
    if (need_vprim) out_hlsl += "static uint vPrim;\n";
    if (need_vcov) out_hlsl += "static uint vCoverage;\n";
    if (need_vinner) out_hlsl += "static uint vInnerCoverage;\n";
  } else {
    if (need_tid) out_hlsl += "static uint3 vThreadID;\n";
    if (need_tgid) out_hlsl += "static uint3 vThreadGroupID;\n";
    if (need_tidig) out_hlsl += "static uint3 vThreadIDInGroup;\n";
    if (need_tidigf) out_hlsl += "static uint vThreadIDInGroupFlattened;\n";
  }
  EmitTempDecls(ctx, out_hlsl, "static ", "");
  for (uint32_t lbl : regular_sub_labels) {
    out_hlsl += "void sub_l" + std::to_string(lbl) + "();\n";
  }
  out_hlsl.push_back('\n');

  // Interfaces & concrete class implementations (preserve real IFCE class names
  // when available so class-table reordering across FXC recompiles stays valid).
  for (const auto& id : ifaces) {
    out_hlsl += "interface IFp" + std::to_string(id.id) + " {\n";
    for (uint32_t m = 0; m < id.num_methods; ++m) {
      out_hlsl += "  void fp" + std::to_string(id.id) + "_m" + std::to_string(m) + "();\n";
    }
    out_hlsl += "};\n\n";
  }
  auto is_valid_class_name = [](std::string_view s) {
    if (s.empty()) return false;
    const auto is_start = [](unsigned char c) {
      return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
    };
    const auto is_rest = [&](unsigned char c) {
      return is_start(c) || (c >= '0' && c <= '9');
    };
    if (!is_start(static_cast<unsigned char>(s[0]))) return false;
    for (char ch : s) {
      if (!is_rest(static_cast<unsigned char>(ch))) return false;
    }
    if (s == "class" || s == "interface" || s == "struct" || s == "void" || s == "main" || s == "o" || s == "float" || s == "uint" || s == "int" || s == "bool" || s == "cbuffer" || s == "return" || s == "PSOut" || s == "VSOut" || s == "DSOut" || s.starts_with("IFp")) {
      return false;
    }
    return true;
  };
  struct ClassImplEntry {
    std::string class_name;
    uint32_t stride = 0;
    std::vector<std::pair<size_t, uint32_t>> impls;  // (iface_idx, ft_id)
  };
  std::vector<ClassImplEntry> class_impls;
  std::unordered_map<uint16_t, size_t> type_id_to_impl;
  std::unordered_set<std::string> used_class_names;
  for (size_t i_idx = 0; i_idx < ifaces.size(); ++i_idx) {
    const auto& id = ifaces[i_idx];
    for (uint32_t ft_id : id.table_ids) {
      uint32_t stride = 0;
      uint16_t type_id = 0xFFFFu;
      std::string valid_name;
      if (ctx.ifce && ctx.ifce->valid) {
        const auto tit = ctx.ifce->table_id_to_type_id.find(ft_id);
        if (tit != ctx.ifce->table_id_to_type_id.end() && tit->second < ctx.ifce->class_types.size()) {
          type_id = tit->second;
          stride = std::max(
              stride,
              static_cast<uint32_t>(ctx.ifce->class_types[type_id].cb_stride));
          if (is_valid_class_name(ctx.ifce->class_types[type_id].name)) {
            valid_name = ctx.ifce->class_types[type_id].name;
          }
        }
      }
      const auto fti = func_tables.find(ft_id);
      if (fti != func_tables.end()) {
        for (uint32_t fb_id : fti->second) {
          stride = std::max(stride, body_max_this_cb[fb_id]);
        }
      }
      bool grouped = false;
      if (!valid_name.empty() && type_id != 0xFFFFu) {
        const auto git = type_id_to_impl.find(type_id);
        if (git != type_id_to_impl.end()) {
          auto& existing = class_impls[git->second];
          bool dup_iface = false;
          for (const auto& [ei, eft] : existing.impls) {
            if (ei == i_idx) {
              dup_iface = true;
              break;
            }
          }
          if (!dup_iface) {
            existing.stride = std::max(existing.stride, stride);
            existing.impls.emplace_back(i_idx, ft_id);
            grouped = true;
          }
        } else {
          std::string cname = valid_name;
          uint32_t suffix = 1;
          while (used_class_names.count(cname) > 0) {
            cname = valid_name + "_" + std::to_string(suffix++);
          }
          used_class_names.insert(cname);
          type_id_to_impl[type_id] = class_impls.size();
          class_impls.push_back({std::move(cname), stride, {{i_idx, ft_id}}});
          grouped = true;
        }
      }
      if (!grouped) {
        std::string cname = "CFt" + std::to_string(ft_id);
        uint32_t suffix = 1;
        while (used_class_names.count(cname) > 0) {
          cname = "CFt" + std::to_string(ft_id) + "_" + std::to_string(suffix++);
        }
        used_class_names.insert(cname);
        class_impls.push_back({std::move(cname), stride, {{i_idx, ft_id}}});
      }
    }
  }
  for (const auto& cls : class_impls) {
    out_hlsl += "class " + cls.class_name + " : ";
    for (size_t k = 0; k < cls.impls.size(); ++k) {
      if (k > 0) out_hlsl += ", ";
      out_hlsl += "IFp" + std::to_string(ifaces[cls.impls[k].first].id);
    }
    out_hlsl += " {\n";
    if (cls.stride > 0) {
      out_hlsl += "  float4 _this_cb[" + std::to_string(cls.stride) + "];\n";
    }
    for (const auto& [i_idx, ft_id] : cls.impls) {
      const auto& id = ifaces[i_idx];
      const auto fti = func_tables.find(ft_id);
      for (uint32_t m = 0; m < id.num_methods; ++m) {
        out_hlsl += "  void fp" + std::to_string(id.id) + "_m" + std::to_string(m) + "() {\n";
        if (fti != func_tables.end() && m < fti->second.size()) {
          out_hlsl += label_code[fti->second[m]];
        }
        out_hlsl += "  }\n";
      }
    }
    out_hlsl += "};\n\n";
  }
  for (const auto& id : ifaces) {
    out_hlsl += "IFp" + std::to_string(id.id) + " fp" + std::to_string(id.id);
    if (id.array_size > 1) {
      out_hlsl += "[" + std::to_string(id.array_size) + "]";
    }
    out_hlsl += ";\n";
  }
  out_hlsl.push_back('\n');

  for (uint32_t lbl : regular_sub_labels) {
    out_hlsl += "void sub_l" + std::to_string(lbl) + "() {\n" + label_code[lbl] + "}\n\n";
  }

  // Entry point
  if (is_cs) {
    out_hlsl += "[numthreads(" + std::to_string(ctx.shader.thread_group_size[0]) + ", " + std::to_string(ctx.shader.thread_group_size[1]) + ", " + std::to_string(ctx.shader.thread_group_size[2]) + ")]\n";
  }
  if ((ctx.shader.global_flags & dxbc::global_flags::FORCE_EARLY_DEPTH_STENCIL) != 0) {
    out_hlsl += "[earlydepthstencil]\n";
  }
  const std::string sig_header =
      ctx.returns_struct ? (out_struct + " main(") : "void main(";
  out_hlsl += sig_header;
  const std::string param_cont = ",\n" + std::string(sig_header.size(), ' ');
  bool first = true;
  std::string copies;
  auto add_param = [&](const std::string& p, const std::string& dst_global,
                       const std::string& src_param) {
    if (!first) out_hlsl += param_cont;
    first = false;
    out_hlsl += p;
    copies += "  " + dst_global + " = " + src_param + ";\n";
  };
  if (!is_cs) {
    for (const auto& f : ctx.sigs.inputs) {
      std::string p;
      if (ctx.shader.stage == dxbc::ShaderStage::PIXEL && !f.is_post_interp_sys_val) {
        p += analysis::InterpolationQualifier(f.interp);
      }
      const std::string pn = "_in_" + f.field_name;
      p += SigTypeStr(f) + " " + pn + (f.is_array1 ? "[1]" : "") + ": " + f.semantic;
      add_param(p, f.is_array1 ? (f.field_name + "[0]") : f.field_name,
                f.is_array1 ? (pn + "[0]") : pn);
    }
    if (need_vprim) add_param("uint _in_vPrim: SV_PrimitiveID", "vPrim", "_in_vPrim");
    if (need_vcov) add_param("uint _in_vCoverage: SV_Coverage", "vCoverage", "_in_vCoverage");
    if (need_vinner) {
      add_param("uint _in_vInnerCoverage: SV_InnerCoverage", "vInnerCoverage",
                "_in_vInnerCoverage");
    }
  } else {
    if (need_tid) {
      add_param("uint3 _in_vThreadID: SV_DispatchThreadID", "vThreadID",
                "_in_vThreadID");
    }
    if (need_tgid) {
      add_param("uint3 _in_vThreadGroupID: SV_GroupID", "vThreadGroupID",
                "_in_vThreadGroupID");
    }
    if (need_tidig) {
      add_param("uint3 _in_vThreadIDInGroup: SV_GroupThreadID",
                "vThreadIDInGroup", "_in_vThreadIDInGroup");
    }
    if (need_tidigf) {
      add_param("uint _in_vThreadIDInGroupFlattened: SV_GroupIndex",
                "vThreadIDInGroupFlattened", "_in_vThreadIDInGroupFlattened");
    }
  }
  out_hlsl += ") {\n";
  if (ctx.returns_struct) out_hlsl += "  o = (" + out_struct + ")0;\n";
  out_hlsl += copies;
  out_hlsl += main_body;
  out_hlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

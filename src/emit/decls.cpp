// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <algorithm>
#include <unordered_set>

namespace dxbc2hlsl::emit {

namespace {

std::string RegisterDecl(char prefix, uint32_t slot, uint32_t space,
                         uint32_t lower, uint32_t upper, bool is_sm51) {
  std::string s = " : register(";
  s.push_back(prefix);
  s += std::to_string(is_sm51 ? lower : slot);
  if (is_sm51 && space > 0) {
    s += ", space" + std::to_string(space);
  }
  s.push_back(')');
  (void)upper;
  return s;
}

std::string ArraySuffix(uint32_t lower, uint32_t upper, bool is_sm51) {
  if (!is_sm51 || upper == lower) return "";
  if (upper == 0xFFFFFFFFu) return "[]";
  return "[" + std::to_string(upper - lower + 1u) + "]";
}

std::string TextureElemType(dxbc::ReturnType rt) {
  switch (rt) {
    case dxbc::ReturnType::UINT:
      return "uint4";
    case dxbc::ReturnType::SINT:
      return "int4";
    default:
      return "float4";
  }
}

std::string SrvTypeName(const analysis::SrvLayout& s) {
  if (s.is_raw) return "ByteAddressBuffer";
  if (s.is_structured) return "StructuredBuffer<" + s.elem_type_name + ">";
  const std::string elem = TextureElemType(s.return_type);
  switch (s.dim) {
    case dxbc::ResourceDim::BUFFER:
      return "Buffer<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE1_D:
      return "Texture1D<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE1_D_ARRAY:
      return "Texture1DArray<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE2_D:
      return "Texture2D<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE2_D_ARRAY:
      return "Texture2DArray<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE2_DMS:
      return "Texture2DMS<" + elem + ", " + std::to_string(s.sample_count ? s.sample_count : 4u) + ">";
    case dxbc::ResourceDim::TEXTURE2_DMS_ARRAY:
      return "Texture2DMSArray<" + elem + ", " + std::to_string(s.sample_count ? s.sample_count : 4u) + ">";
    case dxbc::ResourceDim::TEXTURE3_D:
      return "Texture3D<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE_CUBE:
      return "TextureCube<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE_CUBE_ARRAY:
      return "TextureCubeArray<" + elem + ">";
    default:
      return "Texture2D<" + elem + ">";
  }
}

std::string UavTypeName(const analysis::UavLayout& u) {
  const std::string prefix = u.is_rov ? "RasterizerOrdered" : "RW";
  if (u.is_raw) return prefix + "ByteAddressBuffer";
  // Always use RWStructuredBuffer for Append/Consume/Counter so both
  // IncrementCounter()/DecrementCounter() AND direct [idx] access compile cleanly!
  if (u.is_structured) return prefix + "StructuredBuffer<" + u.elem_type_name + ">";
  std::string elem = TextureElemType(u.return_type);
  if (u.is_scalar) {
    if (u.has_signed_atomic || u.return_type == dxbc::ReturnType::SINT) {
      elem = "int";
    } else {
      elem = "uint";
    }
  }
  switch (u.dim) {
    case dxbc::ResourceDim::BUFFER:
      return prefix + "Buffer<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE1_D:
      return prefix + "Texture1D<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE1_D_ARRAY:
      return prefix + "Texture1DArray<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE2_D:
      return prefix + "Texture2D<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE2_D_ARRAY:
      return prefix + "Texture2DArray<" + elem + ">";
    case dxbc::ResourceDim::TEXTURE3_D:
      return prefix + "Texture3D<" + elem + ">";
    default:
      return prefix + "Texture2D<" + elem + ">";
  }
}

std::string FormatSigType(const analysis::SigField& f) {
  if (f.sys_val == dxbc::SystemValue::IS_FRONT_FACE) return "bool";
  if (f.is_scalar_sys_val || f.lane_count == 1) return ScalarTypeName(f.type);
  return VectorTypeName(f.type, f.lane_count);
}

bool HasSysValInput(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& phase : shader.phases) {
    for (const auto& d : phase.decls) {
      if (d.num_operands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

}  // namespace

void EmitTempDecls(EmitContext& ctx, std::string& out, const char* prefix,
                   const char* indent_str) {
  const auto& pt = ctx.PhaseTypes();
  static constexpr StorageBank BANKS[7] = {
      StorageBank::FLOAT32, StorageBank::UINT32, StorageBank::SINT32,
      StorageBank::BOOL, StorageBank::MIN16_FLOAT, StorageBank::MIN16_INT,
      StorageBank::MIN16_UINT};
  for (uint32_t r = 0; r < pt.temp_bank_used.size(); ++r) {
    if (ctx.mode == Mode::READABLE) continue;
    for (StorageBank b : BANKS) {
      if (!pt.IsTempBankUsed(r, b)) continue;
      out += indent_str;
      out += prefix;
      if (pt.IsTempBankPrecise(r, b)) out += "precise ";
      const std::string vt = VectorTypeName(BankToValueType(b), 4);
      out += vt;
      out.push_back(' ');
      out += TempName(r, b);
      out += " = (";
      out += vt;
      out += ")0;\n";
    }
  }
  if (ctx.mode == Mode::READABLE) {
    constexpr size_t k_per_line = 8;
    for (StorageBank b : BANKS) {
      const std::string vt = VectorTypeName(BankToValueType(b), 4);
      const char* zero = (b == StorageBank::BOOL) ? "false" : "0";
      auto emit_group = [&](bool want_precise) {
        std::vector<std::pair<uint32_t, std::string>> vars;
        for (uint32_t r = 0; r < pt.temp_bank_used.size(); ++r) {
          if (!pt.IsTempBankUsed(r, b)) continue;
          if (pt.IsTempBankPrecise(r, b) != want_precise) continue;
          vars.push_back({r, TempName(r, b)});
        }
        for (size_t i = 0; i < vars.size(); i += k_per_line) {
          out += indent_str;
          out += prefix;
          if (want_precise) out += "precise ";
          out += vt + " ";
          const size_t end = std::min(vars.size(), i + k_per_line);
          for (size_t j = i; j < end; ++j) {
            if (j > i) out += ", ";
            out += vars[j].second;
            if (pt.IsTempBankNeedsInit(vars[j].first, b)) {
              out += " = ";
              out += zero;
            }
          }
          out += ";\n";
        }
      };
      emit_group(false);
      emit_group(true);
    }
  }
  for (const auto& xt : ctx.layout.indexable_temps) {
    if (xt.phase_idx != ctx.phase_idx) continue;
    const std::string t =
        VectorTypeName(xt.storage_type, static_cast<uint8_t>(xt.components));
    const std::string cnt = std::to_string(xt.count);
    out += indent_str;
    out += prefix;
    out += t;
    out += " x";
    out += std::to_string(xt.reg);
    out.push_back('[');
    out += cnt;
    out += "] = (";
    out += t;
    out.push_back('[');
    out += cnt;
    out += "])0;\n";
  }
}

void EmitResourceDeclsOnly(EmitContext& ctx, std::string& out) {
  const bool is_sm51 = ctx.shader.IsSm51();
  size_t decl_reserve = 2048;
  for (const auto& cb : ctx.layout.cbuffers) {
    decl_reserve += cb.decl_items.size() * 48u;
  }
  out.reserve(out.size() + decl_reserve);

  // 0. Optional debug metadata header from SDBG/SPDB when requested
  if (ctx.emit_debug_names && (ctx.mode == Mode::READABLE || ctx.emit_comments) && ctx.debug_info && ctx.debug_info->valid) {
    bool emitted_header = false;
    if (!ctx.debug_info->source_file.empty()) {
      out += "// Source: " + ctx.debug_info->source_file + "\n";
      emitted_header = true;
    }
    if (!ctx.debug_info->entry_point.empty()) {
      out += "// Entry: " + ctx.debug_info->entry_point;
      if (!ctx.debug_info->profile.empty()) {
        out += " (" + ctx.debug_info->profile + ")";
      }
      out.push_back('\n');
      emitted_header = true;
    }
    if (!ctx.debug_info->compiler_info.empty()) {
      out += "// Compiler: " + ctx.debug_info->compiler_info + "\n";
      emitted_header = true;
    }
    if (emitted_header) out.push_back('\n');
  }

  // 1. Conditional helper macros and functions
  if (ctx.need_as_float_bits) {
    out += "#define asfloatbits(value) asfloat((asuint(value) * 3u) * 0xaaaaaaabu)\n";
  }
  if (ctx.need_umul_hi) {
    out +=
        "uint dxbc_umul_hi(uint a, uint b) {\n"
        "  uint a0 = a & 0xffffu, a1 = a >> 16;\n"
        "  uint b0 = b & 0xffffu, b1 = b >> 16;\n"
        "  uint t = a1 * b0 + ((a0 * b0) >> 16);\n"
        "  return a1 * b1 + (t >> 16) + (((a0 * b1) + (t & 0xffffu)) >> 16);\n"
        "}\n";
  }
  if (ctx.need_imul_hi) {
    out +=
        "int dxbc_imul_hi(int a, int b) {\n"
        "  uint a0 = (uint)a & 0xffffu, a1 = (uint)a >> 16;\n"
        "  uint b0 = (uint)b & 0xffffu, b1 = (uint)b >> 16;\n"
        "  uint t = a1 * b0 + ((a0 * b0) >> 16);\n"
        "  uint hi = a1 * b1 + (t >> 16) + (((a0 * b1) + (t & 0xffffu)) >> 16);\n"
        "  if (a < 0) hi -= (uint)b;\n"
        "  if (b < 0) hi -= (uint)a;\n"
        "  return (int)hi;\n"
        "}\n";
  }
  if (ctx.need_bfi) {
    out +=
        "uint dxbc_bfi(uint w, uint o, uint src, uint dst) {\n"
        "  uint wm = w & 31u;\n"
        "  uint om = o & 31u;\n"
        "  uint mask = wm == 0u ? 0u : ((0xffffffffu >> (32u - wm)) << om);\n"
        "  return ((src << om) & mask) | (dst & ~mask);\n"
        "}\n";
  }
  if (ctx.need_ubfe) {
    out +=
        "uint dxbc_ubfe(uint w, uint o, uint src) {\n"
        "  uint wm = w & 31u;\n"
        "  uint om = o & 31u;\n"
        "  if (wm == 0u) return 0u;\n"
        "  if (wm + om >= 32u) return src >> om;\n"
        "  uint r = src << (32u - wm - om);\n"
        "  return r >> (32u - wm);\n"
        "}\n";
  }
  if (ctx.need_ibfe) {
    out +=
        "int dxbc_ibfe(uint w, uint o, int src) {\n"
        "  uint wm = w & 31u;\n"
        "  uint om = o & 31u;\n"
        "  if (wm == 0u) return 0;\n"
        "  if (wm + om >= 32u) return src >> om;\n"
        "  int r = src << (32u - wm - om);\n"
        "  return r >> (32u - wm);\n"
        "}\n";
  }
  if (ctx.need_first_bit_hi) {
    out +=
        "int dxbc_firstbit_hi(uint x) {\n"
        "  return x == 0u ? -1 : (31 - firstbithigh(x));\n"
        "}\n";
  }
  if (ctx.need_first_bit_s_hi) {
    out +=
        "int dxbc_firstbit_shi(int x) {\n"
        "  return (x == 0 || x == -1) ? -1 : (31 - firstbithigh(x));\n"
        "}\n";
  }
  if (ctx.need_as_float_bits || ctx.need_umul_hi || ctx.need_imul_hi || ctx.need_bfi || ctx.need_ubfe || ctx.need_ibfe || ctx.need_first_bit_hi || ctx.need_first_bit_s_hi) {
    out.push_back('\n');
  }

  auto ensure_blank_line = [](std::string& s) {
    if (!s.empty() && !s.ends_with("\n\n")) s.push_back('\n');
  };

  // 2. Structured buffer element structs
  bool any_elem_struct = false;
  constexpr uint64_t k_max_struct_dwords = 16384ull;
  for (const auto& s : ctx.layout.srvs) {
    if (!s.is_structured) continue;
    any_elem_struct = true;
    const uint64_t raw_dwords = (static_cast<uint64_t>(s.stride) + 3ull) / 4ull;
    const uint32_t dwords = static_cast<uint32_t>(std::clamp<uint64_t>(raw_dwords, 1ull, k_max_struct_dwords));
    out += "struct " + s.elem_type_name + " {\n  uint d[" + std::to_string(dwords) + "];\n};\n";
  }
  for (const auto& u : ctx.layout.uavs) {
    if (!u.is_structured) continue;
    any_elem_struct = true;
    const uint64_t raw_dwords = (static_cast<uint64_t>(u.stride) + 3ull) / 4ull;
    const uint32_t dwords = static_cast<uint32_t>(std::clamp<uint64_t>(raw_dwords, 1ull, k_max_struct_dwords));
    if (u.has_signed_atomic) {
      const uint32_t field_count = u.signed_dword_slots.empty()
                                       ? dwords
                                       : std::min<uint32_t>(dwords, static_cast<uint32_t>(u.signed_dword_slots.size()));
      out += "struct " + u.elem_type_name + " {\n";
      for (uint32_t d = 0; d < field_count; ++d) {
        const bool is_int =
            d < u.signed_dword_slots.size() && u.signed_dword_slots[d];
        out += "  " + std::string(is_int ? "int" : "uint") + " f" + std::to_string(d) + ";\n";
      }
      out += "};\n";
    } else {
      out += "struct " + u.elem_type_name + " {\n  uint d[" + std::to_string(dwords) + "];\n};\n";
    }
  }
  if (any_elem_struct) ensure_blank_line(out);

  // 3. Constant buffers (hoisted structs paired directly above first using
  //    cbuffer; named packoffset members in Mode::Readable; raw float4 array
  //    with in-cbuffer RDEF layout comment placed before the array otherwise)
  std::unordered_set<std::string> emitted_hoisted_structs;
  for (const auto& cb : ctx.layout.cbuffers) {
    ensure_blank_line(out);
    if (is_sm51 && cb.upper_bound != cb.lower_bound) {
      out += "struct " + cb.name + "_t {\n  float4 d[" + std::to_string(cb.vec4_size) + "];\n};\n";
      out += "ConstantBuffer<" + cb.name + "_t> " + cb.name + ArraySuffix(cb.lower_bound, cb.upper_bound, true) + RegisterDecl('b', cb.bind_slot, cb.space, cb.lower_bound, cb.upper_bound, true) + ";\n";
    } else if (ctx.mode == Mode::READABLE && cb.can_use_named_members) {
      for (const auto& item : cb.decl_items) {
        if (!item.is_struct || emitted_hoisted_structs.count(item.struct_type_name) > 0) {
          continue;
        }
        for (const auto& st : ctx.layout.hoisted_c_buffer_structs) {
          if (st.type_name == item.struct_type_name) {
            emitted_hoisted_structs.insert(st.type_name);
            out += "struct " + st.type_name + " {\n";
            for (const auto& f : st.fields) {
              out += "  " + VectorTypeName(f.type, f.cols) + " " + f.name;
              if (f.array_len > 0) {
                out += "[" + std::to_string(f.array_len) + "]";
              }
              out += ";\n";
            }
            out += "};\n";
            break;
          }
        }
      }
      const std::string& blk_name =
          cb.decl_buffer_name.empty() ? cb.name : cb.decl_buffer_name;
      out += "cbuffer " + blk_name + RegisterDecl('b', cb.bind_slot, cb.space, cb.lower_bound, cb.upper_bound, is_sm51) + " {\n";
      for (const auto& item : cb.decl_items) {
        const uint32_t row = item.start_offset / 16u;
        const uint8_t comp =
            static_cast<uint8_t>((item.start_offset % 16u) / 4u);
        if (item.is_struct) {
          out += "  " + item.struct_type_name + " " + item.var_name;
          if (item.array_len > 0) {
            out += "[" + std::to_string(item.array_len) + "]";
          }
          out += " : packoffset(c" + std::to_string(row) + ");\n";
        } else {
          out += "  " + VectorTypeName(item.type, item.cols) + " " + item.var_name;
          if (item.array_len > 0) {
            out += "[" + std::to_string(item.array_len) + "]";
          }
          out += " : packoffset(c" + std::to_string(row);
          if (comp > 0) {
            out.push_back('.');
            out.push_back(LaneChar(comp));
          }
          out += ");\n";
        }
      }
      out += "};\n";
    } else {
      out += "cbuffer " + cb.name + "_cb" + RegisterDecl('b', cb.bind_slot, cb.space, cb.lower_bound, cb.upper_bound, is_sm51) + " {\n";
      if (ctx.mode == Mode::READABLE && cb.rdef && !cb.rdef->vars.empty()) {
        int emitted = 0;
        std::string comment = "  // RDEF layout:\n";
        auto emit_var = [&](auto& self, const dxbc::ReflectionVarType& t,
                            const std::string& path, uint32_t off,
                            int depth) -> void {
          if (depth > 8) return;
          if (!t.members.empty() && t.elements == 0) {
            for (const auto& m : t.members) {
              self(self, m, path.empty() ? m.name : (path + "." + m.name),
                   off + m.offset, depth + 1);
            }
            return;
          }
          comment += "  //   c" + std::to_string(off / 16u);
          const uint32_t comp = (off % 16u) / 4u;
          if (comp > 0) {
            comment.push_back('.');
            comment.push_back(LaneChar(static_cast<uint8_t>(comp)));
          }
          comment += ": " + path;
          if (t.elements > 0) comment += "[" + std::to_string(t.elements) + "]";
          comment.push_back('\n');
          ++emitted;
        };
        for (const auto& v : cb.rdef->vars) {
          emit_var(emit_var, v.type, v.name, v.start_offset, 0);
        }
        if (emitted > 0) out += comment;
      }
      out += "  float4 " + cb.name + "[" + std::to_string(cb.vec4_size) + "];\n};\n";
    }
  }

  // 4. Immediate constant buffer
  if (!ctx.shader.icb.empty()) {
    ensure_blank_line(out);
    const std::string t =
        ctx.layout.icb_storage_type == ValueType::UINT32 ? "uint4" : "float4";
    out += "static const " + t + " icb[" + std::to_string(ctx.shader.icb.size()) + "] = {\n";
    for (size_t i = 0; i < ctx.shader.icb.size(); ++i) {
      const auto& v = ctx.shader.icb[i];
      out += "  " + t + "(";
      for (int c = 0; c < 4; ++c) {
        if (c > 0) out += ", ";
        if (ctx.layout.icb_storage_type == ValueType::UINT32) {
          out += HexU32(v[c]);
        } else {
          out += FormatFloat32(v[c], ctx);
        }
      }
      out += "),\n";
    }
    out += "};\n";
  }

  // 5. SRVs, Samplers, UAVs
  if (!ctx.layout.srvs.empty()) {
    ensure_blank_line(out);
    for (const auto& s : ctx.layout.srvs) {
      out += SrvTypeName(s) + " " + s.name + ArraySuffix(s.bind_slot, s.upper_bound, is_sm51) + RegisterDecl('t', s.bind_slot, s.space, s.bind_slot, s.upper_bound, is_sm51) + ";\n";
    }
  }
  if (!ctx.layout.samplers.empty()) {
    ensure_blank_line(out);
    for (const auto& s : ctx.layout.samplers) {
      const char* st = (s.mode == dxbc::SamplerMode::COMPARISON)
                           ? "SamplerComparisonState"
                           : "SamplerState";
      out += std::string(st) + " " + s.name + ArraySuffix(s.bind_slot, s.upper_bound, is_sm51) + RegisterDecl('s', s.bind_slot, s.space, s.bind_slot, s.upper_bound, is_sm51) + ";\n";
    }
  }
  if (!ctx.layout.uavs.empty()) {
    ensure_blank_line(out);
    for (const auto& u : ctx.layout.uavs) {
      if (u.globally_coherent) out += "globallycoherent ";
      out += UavTypeName(u) + " " + u.name + ArraySuffix(u.bind_slot, u.upper_bound, is_sm51) + RegisterDecl('u', u.bind_slot, u.space, u.bind_slot, u.upper_bound, is_sm51) + ";\n";
    }
  }

  // 6. TGSM (groupshared)
  if (!ctx.layout.tgsm.empty()) ensure_blank_line(out);
  for (const auto& g : ctx.layout.tgsm) {
    const uint32_t dwords = g.is_structured
                                ? std::max(1u, (g.stride + 3u) / 4u)
                                : std::max(1u, (g.stride * g.count + 3u) / 4u);
    switch (g.mode) {
      case analysis::TgsmMode::STRUCT_TYPED_FIELDS:
        out += "struct " + g.name + "_t {\n";
        for (uint32_t d = 0; d < dwords; ++d) {
          const bool is_int =
              d < g.signed_dword_slots.size() && g.signed_dword_slots[d];
          out += "  " + std::string(is_int ? "int" : "uint") + " f" + std::to_string(d) + ";\n";
        }
        out += "};\n";
        out += "groupshared " + g.name + "_t " + g.name + "[" + std::to_string(g.count) + "];\n";
        break;
      case analysis::TgsmMode::STRUCT_UINT_ARRAY:
        out += "struct " + g.name + "_t {\n  uint d[" + std::to_string(dwords) + "];\n};\n";
        out += "groupshared " + g.name + "_t " + g.name + "[" + std::to_string(g.count) + "];\n";
        break;
      case analysis::TgsmMode::RAW_MIXED_STRUCT:
        out += "struct " + g.name + "_t {\n";
        for (uint32_t d = 0; d < dwords; ++d) {
          const bool is_int =
              d < g.signed_dword_slots.size() && g.signed_dword_slots[d];
          out += "  " + std::string(is_int ? "int" : "uint") + " f" + std::to_string(d) + ";\n";
        }
        out += "};\n";
        out += "groupshared " + g.name + "_t " + g.name + ";\n";
        break;
      case analysis::TgsmMode::RAW_SINT_ARRAY:
        out += "groupshared int " + g.name + "[" + std::to_string(dwords) + "];\n";
        break;
      case analysis::TgsmMode::RAW_UINT_ARRAY:
      default:
        out += "groupshared uint " + g.name + "[" + std::to_string(dwords) + "];\n";
        break;
    }
  }

  ensure_blank_line(out);
}

void EmitDecls(EmitContext& ctx, std::string& out) {
  EmitResourceDeclsOnly(ctx, out);

  // 7. Entry point output struct (for VS/PS/DS/etc.)
  const bool is_cs = (ctx.shader.stage == dxbc::ShaderStage::COMPUTE);
  const std::string out_struct = OutStructName(ctx.shader.stage);
  if (ctx.returns_struct && !is_cs && !ctx.sigs.outputs.empty()) {
    out += "struct " + out_struct + " {\n";
    for (const auto& f : ctx.sigs.outputs) {
      out += std::string("  ") + (f.interp == dxbc::InterpolationMode::CONSTANT ? "nointerpolation " : "") + FormatSigType(f) + " " + f.field_name + (f.is_array1 ? "[1]" : "") + " : " + f.semantic + ";\n";
    }
    out += "};\n\n";
  }

  // Emit static globals + subroutine forward decls if the phase has Label/Call.
  if (ctx.has_subroutines) {
    if (ctx.returns_struct) out += "static " + out_struct + " o;\n";
    if (!is_cs) {
      for (const auto& f : ctx.sigs.inputs) {
        out += "static " + FormatSigType(f) + " " + f.field_name + (f.is_array1 ? "[1]" : "") + ";\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_PRIMITIVE_ID)) {
        out += "static uint vPrim;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_COVERAGE_MASK)) {
        out += "static uint vCoverage;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::INNER_COVERAGE)) {
        out += "static uint vInnerCoverage;\n";
      }
    } else {
      if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID)) {
        out += "static uint3 vThreadID;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_THREAD_GROUP_ID)) {
        out += "static uint3 vThreadGroupID;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP)) {
        out += "static uint3 vThreadIDInGroup;\n";
      }
      if (HasSysValInput(ctx.shader,
                         dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED)) {
        out += "static uint vThreadIDInGroupFlattened;\n";
      }
    }
    EmitTempDecls(ctx, out, "static ", "");
    for (const auto& inst : ctx.shader.phases[ctx.phase_idx].insts) {
      if (inst.opcode == dxbc::Opcode::LABEL && inst.num_operands > 0) {
        out += "void sub_l" + std::to_string(inst.operands[0].Reg()) + "();\n";
      }
    }
    out.push_back('\n');
    return;
  }

  // 8. Entry point attributes & signature
  if (is_cs) {
    out += "[numthreads(" + std::to_string(ctx.shader.thread_group_size[0]) + ", " + std::to_string(ctx.shader.thread_group_size[1]) + ", " + std::to_string(ctx.shader.thread_group_size[2]) + ")]\n";
  }
  if ((ctx.shader.global_flags & dxbc::global_flags::FORCE_EARLY_DEPTH_STENCIL) != 0) {
    out += "[earlydepthstencil]\n";
  }

  std::string sig_header;
  if (ctx.returns_struct) {
    sig_header = out_struct + " main(";
  } else if (ctx.single_return_output) {
    sig_header = FormatSigType(ctx.sigs.outputs[0]) + " main(";
  } else {
    sig_header = "void main(";
  }
  out += sig_header;
  const std::string param_cont = ",\n" + std::string(sig_header.size(), ' ');

  bool first_param = true;
  auto add_param = [&](const std::string& p) {
    if (!first_param) out += param_cont;
    first_param = false;
    out += p;
  };

  if (!is_cs) {
    for (const auto& f : ctx.sigs.inputs) {
      std::string p;
      if (ctx.shader.stage == dxbc::ShaderStage::PIXEL && !f.is_post_interp_sys_val) {
        p += analysis::InterpolationQualifier(f.interp);
      }
      p += FormatSigType(f) + " " + f.field_name + (f.is_array1 ? "[1]" : "") + ": " + f.semantic;
      add_param(p);
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_PRIMITIVE_ID) && !ctx.sigs.FindInput(0xFFFFFFFFu, 0)) {
      bool already = false;
      for (const auto& f : ctx.sigs.inputs) {
        if (f.sys_val == dxbc::SystemValue::PRIMITIVE_ID) already = true;
      }
      if (!already) add_param("uint vPrim: SV_PrimitiveID");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_COVERAGE_MASK)) {
      bool already = false;
      for (const auto& f : ctx.sigs.inputs) {
        if (f.sys_val == dxbc::SystemValue::COVERAGE) already = true;
      }
      if (!already) add_param("uint vCoverage: SV_Coverage");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::INNER_COVERAGE)) {
      bool already = false;
      for (const auto& f : ctx.sigs.inputs) {
        if (f.sys_val == dxbc::SystemValue::INNER_COVERAGE) already = true;
      }
      if (!already) add_param("uint vInnerCoverage: SV_InnerCoverage");
    }
  } else {
    if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID)) {
      add_param("uint3 vThreadID: SV_DispatchThreadID");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_THREAD_GROUP_ID)) {
      add_param("uint3 vThreadGroupID: SV_GroupID");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP)) {
      add_param("uint3 vThreadIDInGroup: SV_GroupThreadID");
    }
    if (HasSysValInput(ctx.shader,
                       dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED)) {
      add_param("uint vThreadIDInGroupFlattened: SV_GroupIndex");
    }
  }
  out += ")";
  if (ctx.single_return_output) {
    out += " : " + ctx.sigs.outputs[0].semantic;
  }
  out += " {\n";

  const size_t locals_start = out.size();
  const bool need_out_init =
      (ctx.mode != Mode::READABLE || ctx.PhaseTypes().output_needs_init);
  if (ctx.returns_struct) {
    out += "  " + out_struct + " o";
    if (need_out_init) out += " = (" + out_struct + ")0";
    out += ";\n";
  } else if (ctx.single_return_output) {
    const auto& f = ctx.sigs.outputs[0];
    const char* zero = (f.type == ValueType::BOOL) ? "false" : "0";
    out += "  " + FormatSigType(f) + " " + f.field_name;
    if (need_out_init) {
      out += " = ";
      out += zero;
    }
    out += ";\n";
  }

  // 9. Local typed temp declarations + 10. Indexable temps (xN)
  EmitTempDecls(ctx, out, "", "  ");
  if (ctx.mode == Mode::READABLE && out.size() > locals_start && !ctx.body.empty()) {
    out.push_back('\n');
  }
}

}  // namespace dxbc2hlsl::emit

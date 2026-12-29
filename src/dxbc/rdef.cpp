// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/rdef.h"

#include "dxbc/container.h"

#include <algorithm>

namespace dxbc2hlsl::dxbc {

namespace {

uint32_t ScalarByteSize(ShaderVarType t) {
  switch (t) {
    case ShaderVarType::DOUBLE:
      return 8;
    default:
      return 4;
  }
}

void ReadVarType(std::span<const uint8_t> chunk, uint32_t offset,
                 bool is_rd11, ReflectionVarType& out, int depth) {
  if (depth > 16 || offset > chunk.size() || chunk.size() - offset < 16) return;
  out.var_class = static_cast<ShaderVarClass>(ReadU16(chunk, offset));
  out.var_type = static_cast<ShaderVarType>(ReadU16(chunk, offset + 2));
  out.rows = ReadU16(chunk, offset + 4);
  out.cols = ReadU16(chunk, offset + 6);
  out.elements = ReadU16(chunk, offset + 8);
  const uint16_t member_count = ReadU16(chunk, offset + 10);
  const uint32_t member_offset = ReadU32(chunk, offset + 12);
  if (is_rd11 && chunk.size() - offset >= 36) {
    const uint32_t type_name_off = ReadU32(chunk, offset + 32);
    if (type_name_off != 0 && type_name_off < chunk.size()) {
      out.type_name = ReadCString(chunk, type_name_off);
    }
  }
  if (member_count == 0 || member_offset == 0 || member_offset > chunk.size()) return;
  const size_t avail = chunk.size() - member_offset;
  const uint32_t count = static_cast<uint32_t>(
      std::min<size_t>(member_count, avail / 12u));
  out.members.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    const size_t mp = static_cast<size_t>(member_offset) + static_cast<size_t>(i) * 12u;
    const uint32_t name_off = ReadU32(chunk, mp);
    const uint32_t type_off = ReadU32(chunk, mp + 4);
    const uint32_t mem_byte_off = ReadU32(chunk, mp + 8);
    out.members[i].name = ReadCString(chunk, name_off);
    out.members[i].offset = mem_byte_off;
    ReadVarType(chunk, type_off, is_rd11, out.members[i], depth + 1);
  }
}

std::string StripArraySuffix(const std::string& name) {
  const size_t pos = name.find('[');
  return pos == std::string::npos ? name : name.substr(0, pos);
}

}  // namespace

uint32_t ComputeVarTypeByteSize(const ReflectionVarType& t) {
  uint32_t single = 0;
  if (t.var_class == ShaderVarClass::STRUCT || !t.members.empty()) {
    uint32_t max_end = 0;
    for (const auto& m : t.members) {
      const uint32_t end = m.offset + ComputeVarTypeByteSize(m);
      if (end > max_end) max_end = end;
    }
    single = max_end;
  } else {
    const uint32_t elem = ScalarByteSize(t.var_type);
    const uint32_t rows = t.rows ? t.rows : 1u;
    const uint32_t cols = t.cols ? t.cols : 1u;
    if (t.var_class == ShaderVarClass::MATRIX_ROWS) {
      single = (rows > 0 ? (rows - 1u) * 16u : 0u) + cols * elem;
    } else if (t.var_class == ShaderVarClass::MATRIX_COLUMNS) {
      single = (cols > 0 ? (cols - 1u) * 16u : 0u) + rows * elem;
    } else {
      single = rows * cols * elem;
    }
  }
  if (t.elements > 1) {
    // HLSL cbuffer arrays are padded to 16-byte stride between elements.
    const uint32_t stride = (single + 15u) & ~15u;
    return (t.elements - 1u) * stride + single;
  }
  return single;
}

bool ParseRdef(std::span<const uint8_t> chunk, ReflectionInfo& out,
               std::string& error) {
  out = {};
  if (chunk.empty()) return true;
  if (chunk.size() < 28) {
    error = "RDEF chunk smaller than header";
    return false;
  }

  const uint32_t cb_count = ReadU32(chunk, 0);
  const uint32_t cb_offset = ReadU32(chunk, 4);
  const uint32_t res_count = ReadU32(chunk, 8);
  const uint32_t res_offset = ReadU32(chunk, 12);
  const uint32_t version = ReadU32(chunk, 16);
  out.compile_flags = ReadU32(chunk, 20);
  out.major_version = (version >> 8) & 0xFFu;
  out.minor_version = version & 0xFFu;

  const bool is_rd11 = (chunk.size() >= 32 && ReadU32(chunk, 28) == FOURCC_RD11);
  const bool is_sm51 = (out.major_version == 5 && out.minor_version == 1);
  const bool has_tex_samp_fields = (out.major_version >= 5 || is_rd11);

  // Resource bindings
  const size_t res_stride = is_sm51 ? 40u : 32u;
  if (res_count > 0) {
    if (res_offset > chunk.size() || res_count > (chunk.size() - res_offset) / res_stride) {
      error = "RDEF resource binding table out of bounds";
      return false;
    }
    out.resources.resize(res_count);
    for (uint32_t i = 0; i < res_count; ++i) {
      const size_t p = static_cast<size_t>(res_offset) + static_cast<size_t>(i) * res_stride;
      auto& r = out.resources[i];
      r.name = ReadCString(chunk, ReadU32(chunk, p));
      r.type = static_cast<ShaderInputType>(ReadU32(chunk, p + 4));
      r.return_type = static_cast<ReturnType>(ReadU32(chunk, p + 8));
      r.dimension = ReadU32(chunk, p + 12);
      r.num_samples = ReadU32(chunk, p + 16);
      r.bind_point = ReadU32(chunk, p + 20);
      r.bind_count = ReadU32(chunk, p + 24);
      r.flags = ReadU32(chunk, p + 28);
      if (is_sm51) {
        r.space = ReadU32(chunk, p + 32);
        r.range_id = ReadU32(chunk, p + 36);
      } else {
        r.space = 0;
        r.range_id = r.bind_point;
      }
    }
  }

  // Constant buffers
  const size_t cb_stride = 24u;
  const size_t var_stride = has_tex_samp_fields ? 40u : 24u;
  if (cb_count > 0) {
    if (cb_offset > chunk.size() || cb_count > (chunk.size() - cb_offset) / cb_stride) {
      error = "RDEF cbuffer table out of bounds";
      return false;
    }
    out.cbuffers.resize(cb_count);
    for (uint32_t i = 0; i < cb_count; ++i) {
      const size_t p = static_cast<size_t>(cb_offset) + static_cast<size_t>(i) * cb_stride;
      auto& cb = out.cbuffers[i];
      cb.name = ReadCString(chunk, ReadU32(chunk, p));
      const uint32_t var_count = ReadU32(chunk, p + 4);
      const uint32_t var_offset = ReadU32(chunk, p + 8);
      cb.size_in_bytes = ReadU32(chunk, p + 12);
      cb.flags = ReadU32(chunk, p + 16);
      cb.buffer_type = ReadU32(chunk, p + 20);

      if (var_count > 0) {
        if (var_offset > chunk.size() || var_count > (chunk.size() - var_offset) / var_stride) {
          error = "RDEF variable table out of bounds";
          return false;
        }
        cb.vars.resize(var_count);
        for (uint32_t v = 0; v < var_count; ++v) {
          const size_t vp = static_cast<size_t>(var_offset) + static_cast<size_t>(v) * var_stride;
          auto& var = cb.vars[v];
          var.name = ReadCString(chunk, ReadU32(chunk, vp));
          var.start_offset = ReadU32(chunk, vp + 4);
          var.size = ReadU32(chunk, vp + 8);
          var.flags = ReadU32(chunk, vp + 12);
          const uint32_t type_offset = ReadU32(chunk, vp + 16);
          const uint32_t def_val_offset = ReadU32(chunk, vp + 20);
          var.type.name = var.name;
          var.type.offset = 0;
          ReadVarType(chunk, type_offset, is_rd11, var.type, 0);
          if (def_val_offset != 0 && var.size >= 4 && def_val_offset <= chunk.size() && var.size <= chunk.size() - def_val_offset) {
            const uint32_t dwords = var.size / 4u;
            var.default_values.resize(dwords);
            for (uint32_t d = 0; d < dwords; ++d) {
              var.default_values[d] = ReadU32(chunk, static_cast<size_t>(def_val_offset) + static_cast<size_t>(d) * 4u);
            }
          }
        }
      }
    }
  }

  // Link resources to their matching constant buffer (stripping "[0]" suffix for SB arrays).
  for (auto& r : out.resources) {
    for (size_t c = 0; c < out.cbuffers.size(); ++c) {
      const auto& cb_name = out.cbuffers[c].name;
      if (cb_name == r.name || StripArraySuffix(cb_name) == r.name) {
        r.cbuffer_index = static_cast<int32_t>(c);
        break;
      }
    }
  }

  out.valid = true;
  return true;
}

}  // namespace dxbc2hlsl::dxbc

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/ifce.h"

#include "dxbc/container.h"

namespace dxbc2hlsl::dxbc {

bool ParseIfce(std::span<const uint8_t> chunk, IfceInfo& out,
               std::string& error) {
  out = {};
  if (chunk.empty()) return true;
  if (chunk.size() < 28) {
    error = "IFCE chunk smaller than header";
    return false;
  }

  const uint32_t class_inst_count = ReadU32(chunk, 0);
  const uint32_t class_type_count = ReadU32(chunk, 4);
  const uint32_t slot_record_count = ReadU32(chunk, 8);
  const uint32_t class_inst_offset = ReadU32(chunk, 16);
  const uint32_t class_type_offset = ReadU32(chunk, 20);
  const uint32_t slot_offset = ReadU32(chunk, 24);

  // Class types: 12 bytes each (nameOff u32, id u16, cbStride u16, tex u16, samp u16)
  if (class_type_count > 0) {
    if (class_type_offset > chunk.size() || class_type_count > (chunk.size() - class_type_offset) / 12u) {
      error = "IFCE class type table out of bounds";
      return false;
    }
    out.class_types.resize(class_type_count);
    for (uint32_t i = 0; i < class_type_count; ++i) {
      const size_t p = static_cast<size_t>(class_type_offset) + static_cast<size_t>(i) * 12u;
      auto& ct = out.class_types[i];
      ct.name = ReadCString(chunk, ReadU32(chunk, p));
      ct.id = static_cast<uint16_t>(i);
      ct.cb_stride = ReadU16(chunk, p + 6);
      ct.texture = ReadU16(chunk, p + 8);
      ct.sampler = ReadU16(chunk, p + 10);
    }
  }

  // Class instances: 16 bytes each (nameOff u32, id u16, flags u16, cb u16, cbOff u16, tex u16, samp u16)
  if (class_inst_count > 0) {
    if (class_inst_offset > chunk.size() || class_inst_count > (chunk.size() - class_inst_offset) / 16u) {
      error = "IFCE class instance table out of bounds";
      return false;
    }
    out.class_instances.resize(class_inst_count);
    for (uint32_t i = 0; i < class_inst_count; ++i) {
      const size_t p = static_cast<size_t>(class_inst_offset) + static_cast<size_t>(i) * 16u;
      auto& ci = out.class_instances[i];
      ci.name = ReadCString(chunk, ReadU32(chunk, p));
      ci.id = ReadU16(chunk, p + 4);
      ci.const_buf = ReadU16(chunk, p + 8);
      ci.const_buf_offset = ReadU16(chunk, p + 10);
      ci.texture = ReadU16(chunk, p + 12);
      ci.sampler = ReadU16(chunk, p + 14);
    }
  }

  // Interface slot records: 16 bytes each (span u32, count u32, typeIdsOff u32, tableIdsOff u32)
  if (slot_record_count > 0) {
    if (slot_offset > chunk.size() || slot_record_count > (chunk.size() - slot_offset) / 16u) {
      error = "IFCE interface slot table out of bounds";
      return false;
    }
    for (uint32_t i = 0; i < slot_record_count; ++i) {
      const size_t p = static_cast<size_t>(slot_offset) + static_cast<size_t>(i) * 16u;
      const uint32_t count = ReadU32(chunk, p + 4);
      const uint32_t type_ids_off = ReadU32(chunk, p + 8);
      const uint32_t table_ids_off = ReadU32(chunk, p + 12);
      if (type_ids_off > chunk.size() || count > (chunk.size() - type_ids_off) / 2u || table_ids_off > chunk.size() || count > (chunk.size() - table_ids_off) / 4u) {
        continue;
      }
      for (uint32_t k = 0; k < count; ++k) {
        const uint16_t type_id = ReadU16(chunk, static_cast<size_t>(type_ids_off) + static_cast<size_t>(k) * 2u);
        const uint32_t table_id = ReadU32(chunk, static_cast<size_t>(table_ids_off) + static_cast<size_t>(k) * 4u);
        out.table_id_to_type_id[table_id] = type_id;
      }
    }
  }

  out.valid = true;
  return true;
}

}  // namespace dxbc2hlsl::dxbc

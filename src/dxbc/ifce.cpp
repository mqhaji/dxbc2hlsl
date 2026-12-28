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

  const uint32_t classInstCount = ReadU32(chunk, 0);
  const uint32_t classTypeCount = ReadU32(chunk, 4);
  const uint32_t slotRecordCount = ReadU32(chunk, 8);
  const uint32_t classInstOffset = ReadU32(chunk, 16);
  const uint32_t classTypeOffset = ReadU32(chunk, 20);
  const uint32_t slotOffset = ReadU32(chunk, 24);

  // Class types: 12 bytes each (nameOff u32, id u16, cbStride u16, tex u16, samp u16)
  if (classTypeCount > 0) {
    if (classTypeOffset > chunk.size() ||
        classTypeCount > (chunk.size() - classTypeOffset) / 12u) {
      error = "IFCE class type table out of bounds";
      return false;
    }
    out.classTypes.resize(classTypeCount);
    for (uint32_t i = 0; i < classTypeCount; ++i) {
      const size_t p = static_cast<size_t>(classTypeOffset) + i * 12u;
      auto& ct = out.classTypes[i];
      ct.name = ReadCString(chunk, ReadU32(chunk, p));
      ct.id = static_cast<uint16_t>(i);
      ct.cbStride = ReadU16(chunk, p + 6);
      ct.texture = ReadU16(chunk, p + 8);
      ct.sampler = ReadU16(chunk, p + 10);
    }
  }

  // Class instances: 16 bytes each (nameOff u32, id u16, flags u16, cb u16, cbOff u16, tex u16, samp u16)
  if (classInstCount > 0) {
    if (classInstOffset > chunk.size() ||
        classInstCount > (chunk.size() - classInstOffset) / 16u) {
      error = "IFCE class instance table out of bounds";
      return false;
    }
    out.classInstances.resize(classInstCount);
    for (uint32_t i = 0; i < classInstCount; ++i) {
      const size_t p = static_cast<size_t>(classInstOffset) + i * 16u;
      auto& ci = out.classInstances[i];
      ci.name = ReadCString(chunk, ReadU32(chunk, p));
      ci.id = ReadU16(chunk, p + 4);
      ci.constBuf = ReadU16(chunk, p + 8);
      ci.constBufOffset = ReadU16(chunk, p + 10);
      ci.texture = ReadU16(chunk, p + 12);
      ci.sampler = ReadU16(chunk, p + 14);
    }
  }

  // Interface slot records: 16 bytes each (span u32, count u32, typeIdsOff u32, tableIdsOff u32)
  if (slotRecordCount > 0) {
    if (slotOffset > chunk.size() ||
        slotRecordCount > (chunk.size() - slotOffset) / 16u) {
      error = "IFCE interface slot table out of bounds";
      return false;
    }
    for (uint32_t i = 0; i < slotRecordCount; ++i) {
      const size_t p = static_cast<size_t>(slotOffset) + i * 16u;
      const uint32_t count = ReadU32(chunk, p + 4);
      const uint32_t typeIdsOff = ReadU32(chunk, p + 8);
      const uint32_t tableIdsOff = ReadU32(chunk, p + 12);
      if (typeIdsOff > chunk.size() || count > (chunk.size() - typeIdsOff) / 2u ||
          tableIdsOff > chunk.size() || count > (chunk.size() - tableIdsOff) / 4u) {
        continue;
      }
      for (uint32_t k = 0; k < count; ++k) {
        const uint16_t typeId = ReadU16(chunk, typeIdsOff + k * 2u);
        const uint32_t tableId = ReadU32(chunk, tableIdsOff + k * 4u);
        out.tableIdToTypeId[tableId] = typeId;
      }
    }
  }

  out.valid = true;
  return true;
}

}  // namespace dxbc2hlsl::dxbc

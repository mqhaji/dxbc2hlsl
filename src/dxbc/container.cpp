// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/container.h"

#include <cstring>

namespace dxbc2hlsl::dxbc {

std::string ReadCString(std::span<const uint8_t> chunk, uint32_t offset) {
  if (offset >= chunk.size()) return {};
  size_t end = offset;
  while (end < chunk.size() && chunk[end] != 0) ++end;
  return std::string(reinterpret_cast<const char*>(chunk.data() + offset),
                     end - offset);
}

bool ParseContainer(std::span<const uint8_t> bytes, Container& out,
                    std::string& error) {
  out = {};
  if (bytes.size() >= 4) {
    const uint32_t magic = ReadU32(bytes, 0);
    if (magic != FOURCC_DXBC) {
      const uint16_t hi = static_cast<uint16_t>(magic >> 16);
      const uint8_t major = static_cast<uint8_t>((magic >> 8) & 0xFFu);
      const uint8_t minor = static_cast<uint8_t>(magic & 0xFFu);
      if ((hi == 0xFFFEu || hi == 0xFFFFu) && major >= 1u && major <= 3u && minor <= 4u && (bytes.size() % 4u) == 0u) {
        error = "Unsupported DX9 (Shader Model 1.x-3.0) shader; only DXBC (SM 4.0-5.1) is supported";
        return false;
      }
    }
  }
  if (bytes.size() < 32) {
    error = "DXBC container smaller than 32-byte header";
    return false;
  }
  if (ReadU32(bytes, 0) != FOURCC_DXBC) {
    error = "Invalid DXBC magic header";
    return false;
  }
  const uint32_t total_size = ReadU32(bytes, 24);
  const uint32_t chunk_count = ReadU32(bytes, 28);
  if (total_size < 32 || total_size > bytes.size()) {
    error = "DXBC totalSize out of bounds";
    return false;
  }
  if (chunk_count > (bytes.size() - 32) / 4) {
    error = "DXBC chunkCount out of bounds";
    return false;
  }

  bool has_dxil = false;
  for (uint32_t i = 0; i < chunk_count; ++i) {
    const uint32_t chunk_offset = ReadU32(bytes, 32 + static_cast<size_t>(i) * 4);
    if (chunk_offset > total_size || total_size - chunk_offset < 8) {
      error = "DXBC chunk header out of bounds";
      return false;
    }
    const uint32_t fourcc = ReadU32(bytes, chunk_offset);
    const uint32_t size = ReadU32(bytes, chunk_offset + 4);
    if (size > total_size - (chunk_offset + 8)) {
      error = "DXBC chunk payload out of bounds";
      return false;
    }
    const auto payload = bytes.subspan(static_cast<size_t>(chunk_offset) + 8, size);

    switch (fourcc) {
      case FOURCC_SHDR:
      case FOURCC_SHEX:
        out.shdr = payload;
        break;
      case FOURCC_RDEF:
        out.rdef = payload;
        break;
      case FOURCC_ISGN:
        out.isgn = payload;
        out.isgn_has_stream = false;
        out.isgn_has_min_prec = false;
        break;
      case FOURCC_ISG1:
        out.isgn = payload;
        out.isgn_has_stream = true;
        out.isgn_has_min_prec = true;
        break;
      case FOURCC_OSGN:
        out.osgn = payload;
        out.osgn_has_stream = false;
        out.osgn_has_min_prec = false;
        break;
      case FOURCC_OSG5:
        out.osgn = payload;
        out.osgn_has_stream = true;
        out.osgn_has_min_prec = false;
        break;
      case FOURCC_OSG1:
        out.osgn = payload;
        out.osgn_has_stream = true;
        out.osgn_has_min_prec = true;
        break;
      case FOURCC_PCSG:
        out.pcsg = payload;
        out.pcsg_has_stream = false;
        out.pcsg_has_min_prec = false;
        break;
      case FOURCC_PSG1:
        out.pcsg = payload;
        out.pcsg_has_stream = true;
        out.pcsg_has_min_prec = true;
        break;
      case FOURCC_STAT:
        out.stat = payload;
        break;
      case FOURCC_IFCE:
        out.ifce = payload;
        break;
      case FOURCC_SPDB:
      case FOURCC_SDBG:
        out.spdb = payload;
        out.spdb_four_cc = fourcc;
        break;
      case FOURCC_DXIL:
        has_dxil = true;
        break;
      default:
        break;
    }
  }

  if (out.shdr.empty()) {
    if (has_dxil) {
      error = "Unsupported DXIL (Shader Model 6.0+) shader; only DXBC (SM 4.0-5.1) is supported";
    } else {
      error = "DXBC container missing SHDR/SHEX chunk";
    }
    return false;
  }
  return true;
}

bool ParseSignatureChunk(std::span<const uint8_t> chunk, bool has_stream,
                         bool has_min_prec, std::vector<SignatureElement>& out,
                         std::string& error) {
  out.clear();
  if (chunk.empty()) return true;
  if (chunk.size() < 8) {
    error = "Signature chunk too small";
    return false;
  }
  const uint32_t count = ReadU32(chunk, 0);
  const size_t stride = 24u + (has_stream ? 4u : 0u) + (has_min_prec ? 4u : 0u);
  if (count > (chunk.size() - 8) / stride) {
    error = "Signature element count exceeds chunk size";
    return false;
  }
  out.reserve(count);
  size_t pos = 8;
  for (uint32_t i = 0; i < count; ++i) {
    SignatureElement el;
    if (has_stream) {
      el.stream = ReadU32(chunk, pos);
      pos += 4;
    }
    const uint32_t name_offset = ReadU32(chunk, pos);
    pos += 4;
    el.semantic_index = ReadU32(chunk, pos);
    pos += 4;
    el.system_value = static_cast<SystemValue>(ReadU32(chunk, pos));
    pos += 4;
    el.component_type = static_cast<RegisterComponentType>(ReadU32(chunk, pos));
    pos += 4;
    el.reg = ReadU32(chunk, pos);
    pos += 4;
    const uint32_t masks = ReadU32(chunk, pos);
    pos += 4;
    el.mask = static_cast<uint8_t>(masks & 0xFu);
    el.read_write_mask = static_cast<uint8_t>((masks >> 8) & 0xFu);
    if (has_min_prec) {
      el.min_precision = static_cast<MinPrecision>(ReadU32(chunk, pos));
      pos += 4;
    }
    el.semantic_name = ReadCString(chunk, name_offset);
    out.push_back(std::move(el));
  }
  return true;
}

}  // namespace dxbc2hlsl::dxbc

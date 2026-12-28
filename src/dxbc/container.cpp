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
  if (bytes.size() < 32) {
    error = "DXBC container smaller than 32-byte header";
    return false;
  }
  if (ReadU32(bytes, 0) != kFourCC_DXBC) {
    error = "Invalid DXBC magic header";
    return false;
  }
  const uint32_t totalSize = ReadU32(bytes, 24);
  const uint32_t chunkCount = ReadU32(bytes, 28);
  if (totalSize > bytes.size()) {
    error = "DXBC totalSize exceeds input buffer";
    return false;
  }
  if (chunkCount > (bytes.size() - 32) / 4) {
    error = "DXBC chunkCount out of bounds";
    return false;
  }

  for (uint32_t i = 0; i < chunkCount; ++i) {
    const uint32_t chunkOffset = ReadU32(bytes, 32 + static_cast<size_t>(i) * 4);
    if (chunkOffset > totalSize || totalSize - chunkOffset < 8) {
      error = "DXBC chunk header out of bounds";
      return false;
    }
    const uint32_t fourcc = ReadU32(bytes, chunkOffset);
    const uint32_t size = ReadU32(bytes, chunkOffset + 4);
    if (size > totalSize - (chunkOffset + 8)) {
      error = "DXBC chunk payload out of bounds";
      return false;
    }
    const auto payload = bytes.subspan(static_cast<size_t>(chunkOffset) + 8, size);

    switch (fourcc) {
      case kFourCC_SHDR:
      case kFourCC_SHEX:
        out.shdr = payload;
        break;
      case kFourCC_RDEF:
        out.rdef = payload;
        break;
      case kFourCC_ISGN:
        out.isgn = payload;
        out.isgnHasStream = false;
        out.isgnHasMinPrec = false;
        break;
      case kFourCC_ISG1:
        out.isgn = payload;
        out.isgnHasStream = true;
        out.isgnHasMinPrec = true;
        break;
      case kFourCC_OSGN:
        out.osgn = payload;
        out.osgnHasStream = false;
        out.osgnHasMinPrec = false;
        break;
      case kFourCC_OSG5:
        out.osgn = payload;
        out.osgnHasStream = true;
        out.osgnHasMinPrec = false;
        break;
      case kFourCC_OSG1:
        out.osgn = payload;
        out.osgnHasStream = true;
        out.osgnHasMinPrec = true;
        break;
      case kFourCC_PCSG:
        out.pcsg = payload;
        out.pcsgHasStream = false;
        out.pcsgHasMinPrec = false;
        break;
      case kFourCC_PSG1:
        out.pcsg = payload;
        out.pcsgHasStream = true;
        out.pcsgHasMinPrec = true;
        break;
      case kFourCC_STAT:
        out.stat = payload;
        break;
      case kFourCC_IFCE:
        out.ifce = payload;
        break;
      case kFourCC_SPDB:
      case kFourCC_SDBG:
        out.spdb = payload;
        out.spdbFourCC = fourcc;
        break;
      default:
        break;
    }
  }

  if (out.shdr.empty()) {
    error = "DXBC container missing SHDR/SHEX chunk";
    return false;
  }
  return true;
}

bool ParseSignatureChunk(std::span<const uint8_t> chunk, bool hasStream,
                         bool hasMinPrec, std::vector<SignatureElement>& out,
                         std::string& error) {
  out.clear();
  if (chunk.empty()) return true;
  if (chunk.size() < 8) {
    error = "Signature chunk too small";
    return false;
  }
  const uint32_t count = ReadU32(chunk, 0);
  const size_t stride = 24u + (hasStream ? 4u : 0u) + (hasMinPrec ? 4u : 0u);
  if (count > (chunk.size() - 8) / stride) {
    error = "Signature element count exceeds chunk size";
    return false;
  }
  out.reserve(count);
  size_t pos = 8;
  for (uint32_t i = 0; i < count; ++i) {
    SignatureElement el;
    if (hasStream) {
      el.stream = ReadU32(chunk, pos);
      pos += 4;
    }
    const uint32_t nameOffset = ReadU32(chunk, pos);
    pos += 4;
    el.semanticIndex = ReadU32(chunk, pos);
    pos += 4;
    el.systemValue = static_cast<SystemValue>(ReadU32(chunk, pos));
    pos += 4;
    el.componentType = static_cast<RegisterComponentType>(ReadU32(chunk, pos));
    pos += 4;
    el.reg = ReadU32(chunk, pos);
    pos += 4;
    const uint32_t masks = ReadU32(chunk, pos);
    pos += 4;
    el.mask = static_cast<uint8_t>(masks & 0xFu);
    el.readWriteMask = static_cast<uint8_t>((masks >> 8) & 0xFu);
    if (hasMinPrec) {
      el.minPrecision = static_cast<MinPrecision>(ReadU32(chunk, pos));
      pos += 4;
    }
    el.semanticName = ReadCString(chunk, nameOffset);
    out.push_back(std::move(el));
  }
  return true;
}

}  // namespace dxbc2hlsl::dxbc

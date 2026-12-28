// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/rdef.h"

#include "dxbc/container.h"

#include <algorithm>

namespace dxbc2hlsl::dxbc {

namespace {

uint32_t ScalarByteSize(ShaderVarType t) {
  switch (t) {
    case ShaderVarType::Double:
      return 8;
    default:
      return 4;
  }
}

void ReadVarType(std::span<const uint8_t> chunk, uint32_t offset,
                 bool isRd11, ReflectionVarType& out, int depth) {
  if (depth > 16 || offset > chunk.size() || chunk.size() - offset < 16) return;
  out.varClass = static_cast<ShaderVarClass>(ReadU16(chunk, offset));
  out.varType = static_cast<ShaderVarType>(ReadU16(chunk, offset + 2));
  out.rows = ReadU16(chunk, offset + 4);
  out.cols = ReadU16(chunk, offset + 6);
  out.elements = ReadU16(chunk, offset + 8);
  const uint16_t memberCount = ReadU16(chunk, offset + 10);
  const uint32_t memberOffset = ReadU32(chunk, offset + 12);
  if (isRd11 && chunk.size() - offset >= 36) {
    const uint32_t typeNameOff = ReadU32(chunk, offset + 32);
    if (typeNameOff != 0 && typeNameOff < chunk.size()) {
      out.typeName = ReadCString(chunk, typeNameOff);
    }
  }
  if (memberCount == 0 || memberOffset == 0 || memberOffset > chunk.size()) return;
  const size_t avail = chunk.size() - memberOffset;
  const uint32_t count = static_cast<uint32_t>(
      std::min<size_t>(memberCount, avail / 12u));
  out.members.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    const size_t mp = static_cast<size_t>(memberOffset) + static_cast<size_t>(i) * 12u;
    const uint32_t nameOff = ReadU32(chunk, mp);
    const uint32_t typeOff = ReadU32(chunk, mp + 4);
    const uint32_t memByteOff = ReadU32(chunk, mp + 8);
    out.members[i].name = ReadCString(chunk, nameOff);
    out.members[i].offset = memByteOff;
    ReadVarType(chunk, typeOff, isRd11, out.members[i], depth + 1);
  }
}

std::string StripArraySuffix(const std::string& name) {
  const size_t pos = name.find('[');
  return pos == std::string::npos ? name : name.substr(0, pos);
}

}  // namespace

uint32_t ComputeVarTypeByteSize(const ReflectionVarType& t) {
  uint32_t single = 0;
  if (t.varClass == ShaderVarClass::Struct || !t.members.empty()) {
    uint32_t maxEnd = 0;
    for (const auto& m : t.members) {
      const uint32_t end = m.offset + ComputeVarTypeByteSize(m);
      if (end > maxEnd) maxEnd = end;
    }
    single = maxEnd;
  } else {
    const uint32_t elem = ScalarByteSize(t.varType);
    const uint32_t rows = t.rows ? t.rows : 1u;
    const uint32_t cols = t.cols ? t.cols : 1u;
    if (t.varClass == ShaderVarClass::MatrixRows) {
      single = (rows > 0 ? (rows - 1u) * 16u : 0u) + cols * elem;
    } else if (t.varClass == ShaderVarClass::MatrixColumns) {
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

  const uint32_t cbCount = ReadU32(chunk, 0);
  const uint32_t cbOffset = ReadU32(chunk, 4);
  const uint32_t resCount = ReadU32(chunk, 8);
  const uint32_t resOffset = ReadU32(chunk, 12);
  const uint32_t version = ReadU32(chunk, 16);
  out.compileFlags = ReadU32(chunk, 20);
  out.majorVersion = (version >> 8) & 0xFFu;
  out.minorVersion = version & 0xFFu;

  const bool isRd11 = (chunk.size() >= 32 && ReadU32(chunk, 28) == kFourCC_RD11);
  const bool isSm51 = (out.majorVersion == 5 && out.minorVersion == 1);
  const bool hasTexSampFields = (out.majorVersion >= 5 || isRd11);

  // Resource bindings
  const size_t resStride = isSm51 ? 40u : 32u;
  if (resCount > 0) {
    if (resOffset > chunk.size() || resCount > (chunk.size() - resOffset) / resStride) {
      error = "RDEF resource binding table out of bounds";
      return false;
    }
    out.resources.resize(resCount);
    for (uint32_t i = 0; i < resCount; ++i) {
      const size_t p = static_cast<size_t>(resOffset) + static_cast<size_t>(i) * resStride;
      auto& r = out.resources[i];
      r.name = ReadCString(chunk, ReadU32(chunk, p));
      r.type = static_cast<ShaderInputType>(ReadU32(chunk, p + 4));
      r.returnType = static_cast<ReturnType>(ReadU32(chunk, p + 8));
      r.dimension = ReadU32(chunk, p + 12);
      r.numSamples = ReadU32(chunk, p + 16);
      r.bindPoint = ReadU32(chunk, p + 20);
      r.bindCount = ReadU32(chunk, p + 24);
      r.flags = ReadU32(chunk, p + 28);
      if (isSm51) {
        r.space = ReadU32(chunk, p + 32);
        r.rangeId = ReadU32(chunk, p + 36);
      } else {
        r.space = 0;
        r.rangeId = r.bindPoint;
      }
    }
  }

  // Constant buffers
  const size_t cbStride = 24u;
  const size_t varStride = hasTexSampFields ? 40u : 24u;
  if (cbCount > 0) {
    if (cbOffset > chunk.size() || cbCount > (chunk.size() - cbOffset) / cbStride) {
      error = "RDEF cbuffer table out of bounds";
      return false;
    }
    out.cbuffers.resize(cbCount);
    for (uint32_t i = 0; i < cbCount; ++i) {
      const size_t p = static_cast<size_t>(cbOffset) + static_cast<size_t>(i) * cbStride;
      auto& cb = out.cbuffers[i];
      cb.name = ReadCString(chunk, ReadU32(chunk, p));
      const uint32_t varCount = ReadU32(chunk, p + 4);
      const uint32_t varOffset = ReadU32(chunk, p + 8);
      cb.sizeInBytes = ReadU32(chunk, p + 12);
      cb.flags = ReadU32(chunk, p + 16);
      cb.bufferType = ReadU32(chunk, p + 20);

      if (varCount > 0) {
        if (varOffset > chunk.size() || varCount > (chunk.size() - varOffset) / varStride) {
          error = "RDEF variable table out of bounds";
          return false;
        }
        cb.vars.resize(varCount);
        for (uint32_t v = 0; v < varCount; ++v) {
          const size_t vp = static_cast<size_t>(varOffset) + static_cast<size_t>(v) * varStride;
          auto& var = cb.vars[v];
          var.name = ReadCString(chunk, ReadU32(chunk, vp));
          var.startOffset = ReadU32(chunk, vp + 4);
          var.size = ReadU32(chunk, vp + 8);
          var.flags = ReadU32(chunk, vp + 12);
          const uint32_t typeOffset = ReadU32(chunk, vp + 16);
          const uint32_t defValOffset = ReadU32(chunk, vp + 20);
          var.type.name = var.name;
          var.type.offset = 0;
          ReadVarType(chunk, typeOffset, isRd11, var.type, 0);
          if (defValOffset != 0 && var.size >= 4 && defValOffset <= chunk.size() &&
              var.size <= chunk.size() - defValOffset) {
            const uint32_t dwords = var.size / 4u;
            var.defaultValues.resize(dwords);
            for (uint32_t d = 0; d < dwords; ++d) {
              var.defaultValues[d] = ReadU32(chunk, defValOffset + d * 4u);
            }
          }
        }
      }
    }
  }

  // Link resources to their matching constant buffer (stripping "[0]" suffix for SB arrays).
  for (auto& r : out.resources) {
    for (size_t c = 0; c < out.cbuffers.size(); ++c) {
      const auto& cbName = out.cbuffers[c].name;
      if (cbName == r.name || StripArraySuffix(cbName) == r.name) {
        r.cbufferIndex = static_cast<int32_t>(c);
        break;
      }
    }
  }

  out.valid = true;
  return true;
}

}  // namespace dxbc2hlsl::dxbc

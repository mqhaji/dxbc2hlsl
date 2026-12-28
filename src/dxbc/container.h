// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// DXBC container and signature chunk reader.

#include "dxbc/tokens.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace dxbc2hlsl::dxbc {

struct Container {
  std::span<const uint8_t> shdr;
  std::span<const uint8_t> rdef;
  std::span<const uint8_t> isgn;
  std::span<const uint8_t> osgn;
  std::span<const uint8_t> pcsg;
  std::span<const uint8_t> stat;
  std::span<const uint8_t> ifce;
  std::span<const uint8_t> spdb;
  uint32_t spdbFourCC = 0;

  bool isgnHasStream = false;
  bool isgnHasMinPrec = false;
  bool osgnHasStream = false;
  bool osgnHasMinPrec = false;
  bool pcsgHasStream = false;
  bool pcsgHasMinPrec = false;
};

struct SignatureElement {
  std::string semanticName;
  uint32_t semanticIndex = 0;
  SystemValue systemValue = SystemValue::Undefined;
  RegisterComponentType componentType = RegisterComponentType::Unknown;
  uint32_t reg = 0;
  uint8_t mask = 0;
  uint8_t readWriteMask = 0;
  uint32_t stream = 0;
  MinPrecision minPrecision = MinPrecision::Default;
};

inline uint32_t ReadU32(std::span<const uint8_t> data, size_t offset) {
  return static_cast<uint32_t>(data[offset]) |
         (static_cast<uint32_t>(data[offset + 1]) << 8) |
         (static_cast<uint32_t>(data[offset + 2]) << 16) |
         (static_cast<uint32_t>(data[offset + 3]) << 24);
}

inline uint16_t ReadU16(std::span<const uint8_t> data, size_t offset) {
  return static_cast<uint16_t>(
      static_cast<uint16_t>(data[offset]) |
      static_cast<uint16_t>(static_cast<uint16_t>(data[offset + 1]) << 8));
}

std::string ReadCString(std::span<const uint8_t> chunk, uint32_t offset);

bool ParseContainer(std::span<const uint8_t> bytes, Container& out,
                    std::string& error);

bool ParseSignatureChunk(std::span<const uint8_t> chunk, bool hasStream,
                         bool hasMinPrec, std::vector<SignatureElement>& out,
                         std::string& error);

}  // namespace dxbc2hlsl::dxbc

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/decoder.h"

#include "dxbc/container.h"

#include <cstring>

namespace dxbc2hlsl::dxbc {

namespace {

bool IsDeclarationOpcode(Opcode op) {
  switch (op) {
    case Opcode::DclResource:
    case Opcode::DclConstantBuffer:
    case Opcode::DclSampler:
    case Opcode::DclIndexRange:
    case Opcode::DclGsOutputPrimitiveTopology:
    case Opcode::DclGsInputPrimitive:
    case Opcode::DclMaxOutputVertexCount:
    case Opcode::DclInput:
    case Opcode::DclInputSgv:
    case Opcode::DclInputSiv:
    case Opcode::DclInputPs:
    case Opcode::DclInputPsSgv:
    case Opcode::DclInputPsSiv:
    case Opcode::DclOutput:
    case Opcode::DclOutputSgv:
    case Opcode::DclOutputSiv:
    case Opcode::DclTemps:
    case Opcode::DclIndexableTemp:
    case Opcode::DclGlobalFlags:
    case Opcode::DclStream:
    case Opcode::DclFunctionBody:
    case Opcode::DclFunctionTable:
    case Opcode::DclInterface:
    case Opcode::DclInputControlPointCount:
    case Opcode::DclOutputControlPointCount:
    case Opcode::DclTessDomain:
    case Opcode::DclTessPartitioning:
    case Opcode::DclTessOutputPrimitive:
    case Opcode::DclHsMaxTessFactor:
    case Opcode::DclHsForkPhaseInstanceCount:
    case Opcode::DclHsJoinPhaseInstanceCount:
    case Opcode::DclThreadGroup:
    case Opcode::DclUavTyped:
    case Opcode::DclUavRaw:
    case Opcode::DclUavStructured:
    case Opcode::DclTgsmRaw:
    case Opcode::DclTgsmStructured:
    case Opcode::DclResourceRaw:
    case Opcode::DclResourceStructured:
    case Opcode::DclGsInstanceCount:
    case Opcode::CustomData:
      return true;
    default:
      return false;
  }
}

bool DecodeOperandToken(const uint32_t* tokens, size_t maxTokens, size_t& pos,
                        Operand& op, std::vector<Operand>& relOps,
                        std::string& error) {
  if (pos >= maxTokens) {
    error = "Unexpected end of stream reading operand token";
    return false;
  }
  const uint32_t tok = tokens[pos++];
  op = {};
  op.type = DecodeOperandType(tok);
  const auto numComp = DecodeOperandNumComponents(tok);
  if (numComp == OperandNumComponents::Comp1) {
    op.numComponents = 1;
  } else if (numComp == OperandNumComponents::Comp4) {
    op.numComponents = 4;
  } else {
    op.numComponents = 0;
  }
  if (op.numComponents == 4) {
    op.selMode = DecodeOperandSelMode(tok);
    if (op.selMode == OperandSelectionMode::Mask) {
      op.writeMask = DecodeOperandMask(tok);
    } else if (op.selMode == OperandSelectionMode::Swizzle) {
      for (uint32_t c = 0; c < 4; ++c) {
        op.swizzle[c] = DecodeOperandSwizzleComp(tok, c);
      }
    } else if (op.selMode == OperandSelectionMode::Select1) {
      const uint8_t s = DecodeOperandSelect1(tok);
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = s;
    }
  }
  op.indexDims = static_cast<uint8_t>(DecodeOperandIndexDims(tok));

  bool ext = DecodeIsExtended(tok);
  while (ext) {
    if (pos >= maxTokens) {
      error = "Unexpected end of stream reading extended operand token";
      return false;
    }
    const uint32_t extTok = tokens[pos++];
    if (DecodeExtendedOperandType(extTok) == ExtendedOperandType::Modifier) {
      op.modifier = DecodeOperandModifier(extTok);
      op.minPrecision = DecodeOperandMinPrecision(extTok);
      op.nonUniform = DecodeOperandNonUniform(extTok);
    }
    ext = DecodeIsExtended(extTok);
  }

  if (op.type == OperandType::Immediate32) {
    const uint32_t count = op.numComponents == 0 ? 1u : op.numComponents;
    if (pos + count > maxTokens) {
      error = "Immediate32 operand out of bounds";
      return false;
    }
    for (uint32_t i = 0; i < count && i < 4; ++i) {
      op.imm32[i] = tokens[pos++];
    }
    if (count == 1) {
      op.imm32[1] = op.imm32[2] = op.imm32[3] = op.imm32[0];
    }
  } else if (op.type == OperandType::Immediate64) {
    const uint32_t count = op.numComponents == 0 ? 1u : (op.numComponents / 2u);
    const uint32_t pairs = count == 0 ? 1u : count;
    if (pos + pairs * 2u > maxTokens) {
      error = "Immediate64 operand out of bounds";
      return false;
    }
    for (uint32_t i = 0; i < pairs && i < 2; ++i) {
      const uint64_t lo = tokens[pos++];
      const uint64_t hi = tokens[pos++];
      op.imm64[i] = lo | (hi << 32);
    }
  }

  for (uint32_t d = 0; d < op.indexDims && d < 3; ++d) {
    const IndexRep rep = DecodeIndexRep(d, tok);
    op.indices[d].rep = rep;
    switch (rep) {
      case IndexRep::Imm32:
        if (pos >= maxTokens) {
          error = "Operand imm32 index out of bounds";
          return false;
        }
        op.indices[d].imm = tokens[pos++];
        break;
      case IndexRep::Imm64:
        if (pos + 2 > maxTokens) {
          error = "Operand imm64 index out of bounds";
          return false;
        }
        op.indices[d].imm = static_cast<uint64_t>(tokens[pos]) |
                            (static_cast<uint64_t>(tokens[pos + 1]) << 32);
        pos += 2;
        break;
      case IndexRep::Relative: {
        Operand rel;
        if (!DecodeOperandToken(tokens, maxTokens, pos, rel, relOps, error)) {
          return false;
        }
        const int32_t idx = static_cast<int32_t>(relOps.size());
        relOps.push_back(rel);
        op.indices[d].relOperandIdx = idx;
        break;
      }
      case IndexRep::Imm32PlusRelative: {
        if (pos >= maxTokens) {
          error = "Operand imm32+rel index out of bounds";
          return false;
        }
        op.indices[d].imm = tokens[pos++];
        Operand rel;
        if (!DecodeOperandToken(tokens, maxTokens, pos, rel, relOps, error)) {
          return false;
        }
        const int32_t idx = static_cast<int32_t>(relOps.size());
        relOps.push_back(rel);
        op.indices[d].relOperandIdx = idx;
        break;
      }
      case IndexRep::Imm64PlusRelative: {
        if (pos + 2 > maxTokens) {
          error = "Operand imm64+rel index out of bounds";
          return false;
        }
        op.indices[d].imm = static_cast<uint64_t>(tokens[pos]) |
                            (static_cast<uint64_t>(tokens[pos + 1]) << 32);
        pos += 2;
        Operand rel;
        if (!DecodeOperandToken(tokens, maxTokens, pos, rel, relOps, error)) {
          return false;
        }
        const int32_t idx = static_cast<int32_t>(relOps.size());
        relOps.push_back(rel);
        op.indices[d].relOperandIdx = idx;
        break;
      }
    }
  }
  return true;
}

bool DecodeDecl(const uint32_t* tokens, size_t instLen, bool isSm51,
                DecodedShader& shader, Phase& phase, Declaration& decl,
                std::string& error) {
  const uint32_t tok0 = tokens[0];
  decl = {};
  decl.opcode = DecodeOpcode(tok0);
  decl.rawToken = tok0;

  size_t pos = 1;
  if (decl.opcode == Opcode::CustomData) {
    if (instLen < 2) return true;
    const auto cls = DecodeCustomDataClass(tok0);
    if (cls == CustomDataClass::DclImmediateConstantBuffer) {
      const size_t dataWords = instLen - 2;
      const size_t vec4Count = dataWords / 4;
      shader.icb.reserve(shader.icb.size() + vec4Count);
      for (size_t i = 0; i < vec4Count; ++i) {
        const size_t base = 2 + i * 4;
        shader.icb.push_back(
            {tokens[base], tokens[base + 1], tokens[base + 2], tokens[base + 3]});
      }
    }
    return true;
  }

  bool ext = DecodeIsExtended(tok0);
  while (ext && pos < instLen) {
    ext = DecodeIsExtended(tokens[pos++]);
  }

  auto readOp = [&](uint32_t slot) -> bool {
    if (pos >= instLen) return false;
    decl.numOperands = slot + 1;
    return DecodeOperandToken(tokens, instLen, pos, decl.operands[slot],
                              shader.relativeOperands, error);
  };

  switch (decl.opcode) {
    case Opcode::DclGlobalFlags:
      decl.globalFlags = DecodeGlobalFlags(tok0);
      shader.globalFlags |= decl.globalFlags;
      break;
    case Opcode::DclTemps:
      if (pos < instLen) {
        decl.tempCount = tokens[pos++];
        if (decl.tempCount > 4096u) {
          error = "dcl_temps exceeds SM 4.0-5.1 limit (4096)";
          return false;
        }
        phase.tempCount = decl.tempCount;
        if (decl.tempCount > shader.tempCount) shader.tempCount = decl.tempCount;
      }
      break;
    case Opcode::DclIndexableTemp:
      if (pos + 2 < instLen) {
        decl.indexableTempReg = tokens[pos++];
        decl.indexableTempCount = tokens[pos++];
        decl.indexableTempComponents = tokens[pos++];
      }
      break;
    case Opcode::DclThreadGroup:
      if (pos + 2 < instLen) {
        decl.threadGroupSize[0] = tokens[pos++];
        decl.threadGroupSize[1] = tokens[pos++];
        decl.threadGroupSize[2] = tokens[pos++];
        shader.threadGroupSize[0] = decl.threadGroupSize[0];
        shader.threadGroupSize[1] = decl.threadGroupSize[1];
        shader.threadGroupSize[2] = decl.threadGroupSize[2];
      }
      break;
    case Opcode::DclConstantBuffer:
      decl.cbAccessPattern = DecodeCbAccessPattern(tok0);
      if (!readOp(0)) return false;
      if (isSm51 && pos + 1 < instLen) {
        decl.cbVec4Size = tokens[pos++];
        decl.space = tokens[pos++];
        decl.upperBound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      } else {
        decl.cbVec4Size = static_cast<uint32_t>(decl.operands[0].indices[1].imm);
      }
      break;
    case Opcode::DclResource:
      decl.resourceDim = DecodeResourceDim(tok0);
      decl.sampleCount = DecodeRawSampleCount(tok0);
      if (!readOp(0)) return false;
      if (pos < instLen) {
        const uint32_t rt = tokens[pos++];
        for (uint32_t c = 0; c < 4; ++c) {
          decl.returnType[c] = DecodeResourceReturnType(c, rt);
        }
      }
      if (isSm51 && pos < instLen) {
        decl.space = tokens[pos++];
        decl.upperBound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DclSampler:
      decl.samplerMode = DecodeSamplerMode(tok0);
      if (!readOp(0)) return false;
      if (isSm51 && pos < instLen) {
        decl.space = tokens[pos++];
        decl.upperBound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DclUavTyped:
      decl.resourceDim = DecodeResourceDim(tok0);
      decl.uavGloballyCoherent = DecodeUavGloballyCoherent(tok0);
      decl.uavRov = DecodeUavRov(tok0);
      if (!readOp(0)) return false;
      if (pos < instLen) {
        const uint32_t rt = tokens[pos++];
        for (uint32_t c = 0; c < 4; ++c) {
          decl.returnType[c] = DecodeResourceReturnType(c, rt);
        }
      }
      if (isSm51 && pos < instLen) {
        decl.space = tokens[pos++];
        decl.upperBound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DclUavRaw:
    case Opcode::DclResourceRaw:
      decl.uavGloballyCoherent = DecodeUavGloballyCoherent(tok0);
      decl.uavRov = DecodeUavRov(tok0);
      if (!readOp(0)) return false;
      if (isSm51 && pos < instLen) {
        decl.space = tokens[pos++];
        decl.upperBound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DclUavStructured:
    case Opcode::DclResourceStructured:
      decl.uavGloballyCoherent = DecodeUavGloballyCoherent(tok0);
      decl.uavRov = DecodeUavRov(tok0);
      decl.uavHasCounter = DecodeSbHasCounter(tok0);
      if (!readOp(0)) return false;
      if (pos < instLen) decl.stride = tokens[pos++];
      if (isSm51 && pos < instLen) {
        decl.space = tokens[pos++];
        decl.upperBound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DclTgsmRaw:
      if (!readOp(0)) return false;
      decl.stride = 4;
      if (pos < instLen) decl.elemCount = tokens[pos++];
      break;
    case Opcode::DclTgsmStructured:
      if (!readOp(0)) return false;
      if (pos + 1 < instLen) {
        decl.stride = tokens[pos++];
        decl.elemCount = tokens[pos++];
      }
      break;
    case Opcode::DclInput:
    case Opcode::DclOutput:
    case Opcode::DclStream:
      if (!readOp(0)) return false;
      break;
    case Opcode::DclInputPs:
      decl.interpolation = DecodeInterpolationMode(tok0);
      if (!readOp(0)) return false;
      break;
    case Opcode::DclInputSgv:
    case Opcode::DclInputSiv:
    case Opcode::DclOutputSgv:
    case Opcode::DclOutputSiv:
      if (!readOp(0)) return false;
      if (pos < instLen) {
        decl.specialName = static_cast<SystemValue>(tokens[pos++] & 0xFFFFu);
        decl.operands[0].specialName = decl.specialName;
      }
      break;
    case Opcode::DclInputPsSgv:
    case Opcode::DclInputPsSiv:
      decl.interpolation = DecodeInterpolationMode(tok0);
      if (!readOp(0)) return false;
      if (pos < instLen) {
        decl.specialName = static_cast<SystemValue>(tokens[pos++] & 0xFFFFu);
        decl.operands[0].specialName = decl.specialName;
      }
      break;
    case Opcode::DclIndexRange:
      if (!readOp(0)) return false;
      if (pos < instLen) decl.indexRange = tokens[pos++];
      break;
    case Opcode::DclGsInputPrimitive:
      decl.gsInputPrim = DecodeGsInputPrimitive(tok0);
      break;
    case Opcode::DclGsOutputPrimitiveTopology:
      decl.gsOutputTopo = DecodeGsOutputTopology(tok0);
      break;
    case Opcode::DclMaxOutputVertexCount:
      if (pos < instLen) decl.gsMaxVertexCount = tokens[pos++];
      break;
    case Opcode::DclGsInstanceCount:
      if (pos < instLen) decl.gsInstanceCount = tokens[pos++];
      break;
    case Opcode::DclTessDomain:
      decl.tessDomain = DecodeTessDomain(tok0);
      break;
    case Opcode::DclTessPartitioning:
      decl.tessPartitioning = DecodeTessPartitioning(tok0);
      break;
    case Opcode::DclTessOutputPrimitive:
      decl.tessOutputPrim = DecodeTessOutputPrimitive(tok0);
      break;
    case Opcode::DclInputControlPointCount:
    case Opcode::DclOutputControlPointCount:
      decl.controlPointCount = DecodeControlPointCount(tok0);
      break;
    case Opcode::DclHsMaxTessFactor:
      if (pos < instLen) {
        std::memcpy(&decl.maxTessFactor, &tokens[pos++], sizeof(float));
      }
      break;
    case Opcode::DclHsForkPhaseInstanceCount:
    case Opcode::DclHsJoinPhaseInstanceCount:
      if (pos < instLen) {
        decl.hsInstanceCount = tokens[pos++];
        phase.instanceCount = decl.hsInstanceCount;
      }
      break;
    case Opcode::DclFunctionBody:
      if (pos < instLen) decl.funcBodyId = tokens[pos++];
      break;
    case Opcode::DclFunctionTable:
      if (pos + 1 < instLen) {
        decl.funcTableId = tokens[pos++];
        const uint32_t len = tokens[pos++];
        decl.tableEntries.reserve(len);
        for (uint32_t i = 0; i < len && pos < instLen; ++i) {
          decl.tableEntries.push_back(tokens[pos++]);
        }
      }
      break;
    case Opcode::DclInterface:
      if (pos + 2 < instLen) {
        decl.interfaceId = tokens[pos++];
        decl.interfaceTableLength = tokens[pos++];
        const uint32_t packed = tokens[pos++];
        const uint32_t numTables = DecodeInterfaceTableLength(packed);
        decl.interfaceArrayLength = DecodeInterfaceArrayLength(packed);
        if (decl.interfaceArrayLength == 0) decl.interfaceArrayLength = 1;
        decl.tableEntries.reserve(numTables);
        for (uint32_t i = 0; i < numTables && pos < instLen; ++i) {
          decl.tableEntries.push_back(tokens[pos++]);
        }
      }
      break;
    default:
      break;
  }
  return true;
}

bool DecodeInst(const uint32_t* tokens, size_t instLen, DecodedShader& shader,
                Instruction& inst, std::string& error) {
  const uint32_t tok0 = tokens[0];
  inst = {};
  inst.opcode = DecodeOpcode(tok0);
  inst.rawToken = tok0;
  inst.saturate = DecodeSaturate(tok0);
  inst.testNonZero = DecodeTestNonZero(tok0);
  inst.preciseMask = DecodePreciseMask(tok0);
  if (inst.opcode == Opcode::Sync) {
    inst.syncFlags = DecodeSyncFlags(tok0);
    return true;
  }
  if (inst.opcode == Opcode::ResInfo) {
    inst.resInfoReturn = DecodeResInfoReturnType(tok0);
  }

  size_t pos = 1;
  bool ext = DecodeIsExtended(tok0);
  while (ext && pos < instLen) {
    const uint32_t et = tokens[pos++];
    const auto etype = DecodeExtendedOpcodeType(et);
    if (etype == ExtendedOpcodeType::SampleControls) {
      inst.hasSampleOffset = true;
      inst.sampleOffset[0] = DecodeSampleOffset(0, et);
      inst.sampleOffset[1] = DecodeSampleOffset(1, et);
      inst.sampleOffset[2] = DecodeSampleOffset(2, et);
    } else if (etype == ExtendedOpcodeType::ResourceDim) {
      inst.extResDim = DecodeExtendedResourceDim(et);
    } else if (etype == ExtendedOpcodeType::ResourceReturnType) {
      for (uint32_t c = 0; c < 4; ++c) {
        inst.extReturnType[c] = DecodeExtendedReturnType(c, et);
      }
    }
    ext = DecodeIsExtended(et);
  }

  if (inst.opcode == Opcode::InterfaceCall && pos < instLen) {
    inst.funcIndex = tokens[pos++];
  }

  while (pos < instLen && inst.numOperands < inst.operands.size()) {
    if (!DecodeOperandToken(tokens, instLen, pos, inst.operands[inst.numOperands],
                            shader.relativeOperands, error)) {
      return false;
    }
    ++inst.numOperands;
  }
  return true;
}

}  // namespace

std::string DecodedShader::ProfileString() const {
  const char* prefix = "xx";
  switch (stage) {
    case ShaderStage::Pixel:
      prefix = "ps";
      break;
    case ShaderStage::Vertex:
      prefix = "vs";
      break;
    case ShaderStage::Geometry:
      prefix = "gs";
      break;
    case ShaderStage::Hull:
      prefix = "hs";
      break;
    case ShaderStage::Domain:
      prefix = "ds";
      break;
    case ShaderStage::Compute:
      prefix = "cs";
      break;
    default:
      break;
  }
  return std::string(prefix) + "_" + std::to_string(major) + "_" +
         std::to_string(minor);
}

bool DecodeShader(std::span<const uint8_t> shdrChunk, DecodedShader& out,
                  std::string& error) {
  out = {};
  if (shdrChunk.size() < 8 || (shdrChunk.size() & 3u) != 0) {
    error = "SHDR/SHEX chunk invalid size";
    return false;
  }
  const uint32_t totalDwords = static_cast<uint32_t>(shdrChunk.size() / 4);
  const auto* tokens = reinterpret_cast<const uint32_t*>(shdrChunk.data());

  const uint32_t versionTok = tokens[0];
  out.stage = DecodeShaderStage(versionTok);
  out.major = DecodeMajorVersion(versionTok);
  out.minor = DecodeMinorVersion(versionTok);
  const uint32_t declaredLen = tokens[1];
  if (declaredLen < 2 || declaredLen > totalDwords) {
    error = "SHDR/SHEX declared DWORD length out of bounds";
    return false;
  }

  const bool isSm51 = out.IsSm51();
  Phase currentPhase;
  currentPhase.kind = (out.stage == ShaderStage::Hull) ? PhaseKind::HsDecls
                                                       : PhaseKind::Main;

  auto flushPhase = [&]() {
    if (!currentPhase.decls.empty() || !currentPhase.insts.empty() ||
        currentPhase.kind == PhaseKind::Main) {
      out.phases.push_back(std::move(currentPhase));
    }
    currentPhase = {};
  };

  size_t pos = 2;
  while (pos < declaredLen) {
    const uint32_t tok0 = tokens[pos];
    const Opcode op = DecodeOpcode(tok0);
    size_t instLen = 0;
    if (op == Opcode::CustomData) {
      if (pos + 1 >= declaredLen) {
        error = "Truncated CUSTOMDATA token";
        return false;
      }
      instLen = tokens[pos + 1];
      if (instLen < 2 || pos + instLen > declaredLen) {
        error = "CUSTOMDATA length out of bounds";
        return false;
      }
    } else {
      instLen = DecodeInstLength(tok0);
      if (instLen == 0) {
        error = "Zero-length instruction token";
        return false;
      }
      if (pos + instLen > declaredLen) {
        error = "Instruction length exceeds shader stream";
        return false;
      }
    }

    if (op == Opcode::HsDecls || op == Opcode::HsControlPointPhase ||
        op == Opcode::HsForkPhase || op == Opcode::HsJoinPhase) {
      flushPhase();
      if (op == Opcode::HsDecls) {
        currentPhase.kind = PhaseKind::HsDecls;
      } else if (op == Opcode::HsControlPointPhase) {
        currentPhase.kind = PhaseKind::HsControlPoint;
      } else if (op == Opcode::HsForkPhase) {
        currentPhase.kind = PhaseKind::HsFork;
      } else {
        currentPhase.kind = PhaseKind::HsJoin;
      }
      pos += instLen;
      continue;
    }

    if (IsDeclarationOpcode(op)) {
      Declaration decl;
      if (!DecodeDecl(tokens + pos, instLen, isSm51, out, currentPhase, decl,
                      error)) {
        return false;
      }
      if (op != Opcode::CustomData) {
        currentPhase.decls.push_back(std::move(decl));
      }
    } else {
      Instruction inst;
      if (!DecodeInst(tokens + pos, instLen, out, inst, error)) {
        return false;
      }
      currentPhase.insts.push_back(std::move(inst));
    }
    pos += instLen;
  }

  flushPhase();
  return true;
}

}  // namespace dxbc2hlsl::dxbc

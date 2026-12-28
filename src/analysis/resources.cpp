#include "analysis/resources.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace dxbc2hlsl::analysis {

namespace {

const dxbc::ReflectionResource* FindRdefResource(
    const dxbc::ReflectionInfo& rdef, bool isSm51, dxbc::ShaderInputType group,
    uint32_t rangeOrSlot, uint32_t space) {
  if (!rdef.valid) return nullptr;
  auto matchesGroup = [group](dxbc::ShaderInputType t) {
    switch (group) {
      case dxbc::ShaderInputType::CBuffer:
        return t == dxbc::ShaderInputType::CBuffer;
      case dxbc::ShaderInputType::Sampler:
        return t == dxbc::ShaderInputType::Sampler;
      case dxbc::ShaderInputType::Texture:
        return t == dxbc::ShaderInputType::TBuffer ||
               t == dxbc::ShaderInputType::Texture ||
               t == dxbc::ShaderInputType::Structured ||
               t == dxbc::ShaderInputType::ByteAddress;
      case dxbc::ShaderInputType::UavRWTyped:
        return t == dxbc::ShaderInputType::UavRWTyped ||
               t == dxbc::ShaderInputType::UavRWStructured ||
               t == dxbc::ShaderInputType::UavRWByteAddress ||
               t == dxbc::ShaderInputType::UavAppendStructured ||
               t == dxbc::ShaderInputType::UavConsumeStructured ||
               t == dxbc::ShaderInputType::UavRWStructuredWithCounter;
      default:
        return false;
    }
  };
  for (const auto& r : rdef.resources) {
    if (!matchesGroup(r.type)) continue;
    if (isSm51) {
      if (r.rangeId == rangeOrSlot) return &r;
    } else {
      if (r.bindPoint == rangeOrSlot && r.space == space) return &r;
    }
  }
  return nullptr;
}

void FindBoolOffsetsRecursive(const dxbc::ReflectionVarType& t,
                              uint32_t baseOff,
                              std::vector<uint32_t>& out) {
  if (!t.members.empty()) {
    const uint32_t count = t.elements > 0 ? t.elements : 1u;
    const uint32_t single = dxbc::ComputeVarTypeByteSize(t);
    const uint32_t stride =
        count > 1 ? ((single / count + 15u) & ~15u) : 0u;
    for (uint32_t e = 0; e < count; ++e) {
      for (const auto& m : t.members) {
        FindBoolOffsetsRecursive(m, baseOff + e * stride + m.offset, out);
      }
    }
    return;
  }
  if (t.varType == dxbc::ShaderVarType::Bool) {
    out.push_back(baseOff);
  }
}

bool MatchTypeAtOffset(const dxbc::ReflectionVarType& t,
                       const dxbc::ReflectionVar* rootVar,
                       const std::string& path, uint32_t baseByteOffset,
                       uint32_t targetByteOffset, CBufferMemberRef& out) {
  if (t.elements > 0) {
    dxbc::ReflectionVarType singleType = t;
    singleType.elements = 0;
    const uint32_t singleSize = dxbc::ComputeVarTypeByteSize(singleType);
    const uint32_t elemStride = (singleSize + 15u) & ~15u;
    if (targetByteOffset < baseByteOffset) return false;
    const uint32_t rel = targetByteOffset - baseByteOffset;
    const uint32_t idx = elemStride ? (rel / elemStride) : 0u;
    if (idx < t.elements) {
      const std::string elemPath = path + "[" + std::to_string(idx) + "]";
      if (MatchTypeAtOffset(singleType, rootVar, elemPath,
                            baseByteOffset + idx * elemStride,
                            targetByteOffset, out)) {
        return true;
      }
    }
    return false;
  }

  if (!t.members.empty()) {
    for (const auto& m : t.members) {
      const std::string mPath = path + "." + m.name;
      if (MatchTypeAtOffset(m, rootVar, mPath, baseByteOffset + m.offset,
                            targetByteOffset, out)) {
        return true;
      }
    }
    return false;
  }

  const uint32_t size = dxbc::ComputeVarTypeByteSize(t);
  if (targetByteOffset >= baseByteOffset &&
      targetByteOffset < baseByteOffset + size) {
    out.var = rootVar;
    out.type = &t;
    out.expr = path;
    out.byteOffset = baseByteOffset;
    out.baseType = ReflectionScalarToValueType(t.varType);
    out.rows = t.rows ? t.rows : 1u;
    out.cols = t.cols ? t.cols : 1u;
    out.elements = t.elements;
    out.isBool = (t.varType == dxbc::ShaderVarType::Bool);
    out.isRowMajor = (t.varClass == dxbc::ShaderVarClass::MatrixRows);
    out.isColMajor = (t.varClass == dxbc::ShaderVarClass::MatrixColumns);
    out.isMatrix = out.isRowMajor || out.isColMajor;
    return true;
  }
  return false;
}

bool IsReservedGeneratedName(const std::string& name) {
  if (name == "o" || name == "icb" || name == "PSOut" || name == "VSOut" ||
      name == "GSIn" || name == "GSOut" || name == "HSOut" || name == "DSOut" ||
      name == "PCOut" || name == "vicp" || name == "vocp" || name == "vpc" ||
      name == "vDomain" || name == "oPC" || name == "oRaw" ||
      name == "vThreadID" || name == "vThreadGroupID" ||
      name == "vThreadIDInGroup" || name == "vThreadIDInGroupFlattened" ||
      name == "vPrim" || name == "vCoverage" || name == "vInnerCoverage" ||
      name == "vOutputControlPointID" || name == "vForkInstanceID" ||
      name == "vJoinInstanceID" || name == "vGSInstanceID" ||
      name == "oDepth" || name == "oDepthGE" || name == "oDepthLE" ||
      name == "oMask" || name == "oStencilRef") {
    return true;
  }
  auto matchesPrefixDigits = [&](std::string_view p) {
    if (!name.starts_with(p) || name.size() == p.size()) return false;
    for (size_t i = p.size(); i < name.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
    }
    return true;
  };
  return matchesPrefixDigits("r") || matchesPrefixDigits("v") ||
         matchesPrefixDigits("o") || matchesPrefixDigits("cb") ||
         matchesPrefixDigits("t") || matchesPrefixDigits("u") ||
         matchesPrefixDigits("s") || matchesPrefixDigits("g") ||
         matchesPrefixDigits("x") || matchesPrefixDigits("pc") ||
         matchesPrefixDigits("fp");
}

void AnalyzeCBufferDynamicIndexingAndNamedMembers(
    const dxbc::DecodedShader& shader, ShaderLayout& layout) {
  const bool isSm51 = shader.IsSm51();
  bool hasInterfaces = false;
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DclInterface) hasInterfaces = true;
    }
  }

  for (const auto& ph : shader.phases) {
    for (const auto& inst : ph.insts) {
      for (uint32_t oi = 0; oi < inst.numOperands; ++oi) {
        const auto& op = inst.operands[oi];
        if (op.type != dxbc::OperandType::ConstantBuffer) continue;
        auto* cb = const_cast<CBufferLayout*>(layout.FindCBuffer(op.Reg()));
        if (!cb) continue;
        const uint32_t rowDim = isSm51 ? 2u : 1u;
        if (op.indexDims > rowDim) {
          const auto rep = op.indices[rowDim].rep;
          if (rep != dxbc::IndexRep::Imm32 && rep != dxbc::IndexRep::Imm64) {
            cb->hasDynamicIndex = true;
          }
        }
        if (isSm51 && op.indexDims >= 2) {
          const auto rep = op.indices[1].rep;
          if (rep != dxbc::IndexRep::Imm32 && rep != dxbc::IndexRep::Imm64) {
            cb->hasDynamicIndex = true;
          }
        }
      }
    }
  }

  if (hasInterfaces) return;

  // Build global set of resource names to prevent any collision.
  std::unordered_set<std::string> globalNames;
  for (const auto& c : layout.cbuffers) globalNames.insert(c.name);
  for (const auto& s : layout.srvs) globalNames.insert(s.name);
  for (const auto& u : layout.uavs) globalNames.insert(u.name);
  for (const auto& s : layout.samplers) globalNames.insert(s.name);
  for (const auto& g : layout.tgsm) globalNames.insert(g.name);

  // Track candidate variable names across all cbuffers to ensure uniqueness.
  std::unordered_set<std::string> usedMemberNames = globalNames;

  for (auto& cb : layout.cbuffers) {
    if (!cb.rdef || cb.rdef->vars.empty()) continue;
    if (cb.hasDynamicIndex || cb.upperBound != cb.lowerBound) continue;

    std::vector<NamedCBufferVar> candidates;
    std::unordered_set<std::string> localNames;
    bool ok = true;

    auto pickName = [&](const std::string& leaf, const std::string& full) -> std::string {
      auto usable = [&](const std::string& s) {
        return IsValidHlslIdentifier(s) && !IsReservedGeneratedName(s) &&
               usedMemberNames.count(s) == 0 && localNames.count(s) == 0;
      };
      if (usable(leaf)) return leaf;
      if (usable(full)) return full;
      return {};
    };

    auto mapScalarType = [](dxbc::ShaderVarType st, ValueType& out) -> bool {
      switch (st) {
        case dxbc::ShaderVarType::Float: out = ValueType::Float32; return true;
        case dxbc::ShaderVarType::Int:   out = ValueType::Sint32;  return true;
        case dxbc::ShaderVarType::Uint:  out = ValueType::Uint32;  return true;
        case dxbc::ShaderVarType::Bool:  out = ValueType::Uint32;  return true;
        default: return false;
      }
    };

    auto flatten = [&](auto& self, const dxbc::ReflectionVarType& t,
                       const std::string& leafName, const std::string& fullPath,
                       uint32_t baseOff, int depth) -> void {
      if (depth > 8) return;
      if (!t.members.empty()) {
        if (t.elements == 0) {
          for (const auto& m : t.members) {
            self(self, m, m.name, fullPath + "_" + m.name,
                 baseOff + m.offset, depth + 1);
          }
          return;
        }
        if (t.elements > 32) return;
        dxbc::ReflectionVarType single = t;
        single.elements = 0;
        const uint32_t singleSize = dxbc::ComputeVarTypeByteSize(single);
        const uint32_t stride = (singleSize + 15u) & ~15u;
        for (uint16_t e = 0; e < t.elements; ++e) {
          const std::string ep = fullPath + "_" + std::to_string(e);
          const uint32_t eOff = baseOff + static_cast<uint32_t>(e) * stride;
          for (const auto& m : t.members) {
            self(self, m, m.name + "_" + std::to_string(e),
                 ep + "_" + m.name, eOff + m.offset, depth + 1);
          }
        }
        return;
      }

      ValueType vt = ValueType::Unknown;
      if (!mapScalarType(t.varType, vt)) return;

      if (t.varClass == dxbc::ShaderVarClass::MatrixRows ||
          t.varClass == dxbc::ShaderVarClass::MatrixColumns) {
        if ((baseOff % 16u) != 0) return;
        const uint16_t regRows =
            (t.varClass == dxbc::ShaderVarClass::MatrixRows) ? t.rows : t.cols;
        const uint16_t vecCols =
            (t.varClass == dxbc::ShaderVarClass::MatrixRows) ? t.cols : t.rows;
        if (regRows < 1 || vecCols < 1 || vecCols > 4) return;
        const uint32_t totalRows =
            t.elements > 0 ? (static_cast<uint32_t>(t.elements) * regRows) : regRows;
        if (totalRows > 4096u) return;
        const std::string chosen = pickName(leafName, fullPath);
        if (chosen.empty()) return;
        NamedCBufferVar nv;
        nv.name = chosen;
        nv.startOffset = baseOff;
        nv.type = vt;
        nv.cols = static_cast<uint8_t>(vecCols);
        nv.arrayLen = static_cast<uint16_t>(totalRows);
        candidates.push_back(std::move(nv));
        localNames.insert(chosen);
        return;
      }

      if (t.varClass != dxbc::ShaderVarClass::Scalar &&
          t.varClass != dxbc::ShaderVarClass::Vector) {
        return;
      }
      if (t.rows != 1 || t.cols < 1 || t.cols > 4 || (baseOff % 4u) != 0) {
        return;
      }
      if (t.elements == 0) {
        const uint32_t endByte = baseOff + static_cast<uint32_t>(t.cols) * 4u - 1u;
        if ((baseOff / 16u) != (endByte / 16u)) return;
      } else {
        if ((baseOff % 16u) != 0 || t.elements > 4096u) return;
      }
      const std::string chosen = pickName(leafName, fullPath);
      if (chosen.empty()) return;
      NamedCBufferVar nv;
      nv.name = chosen;
      nv.startOffset = baseOff;
      nv.type = vt;
      nv.cols = static_cast<uint8_t>(t.cols);
      nv.arrayLen = t.elements;
      candidates.push_back(std::move(nv));
      localNames.insert(chosen);
    };

    for (const auto& v : cb.rdef->vars) {
      flatten(flatten, v.type, v.name, v.name, v.startOffset, 0);
    }
    if (candidates.empty()) continue;

    // Sort and keep non-overlapping byte ranges (preferring earlier offsets).
    std::sort(candidates.begin(), candidates.end(),
              [](const NamedCBufferVar& a, const NamedCBufferVar& b) {
                return a.startOffset < b.startOffset;
              });
    std::vector<NamedCBufferVar> nonOverlap;
    nonOverlap.reserve(candidates.size());
    uint32_t lastEnd = 0;
    for (auto& nv : candidates) {
      if (!nonOverlap.empty() && nv.startOffset < lastEnd) continue;
      lastEnd =
          nv.arrayLen > 0
              ? (nv.startOffset + (static_cast<uint32_t>(nv.arrayLen) - 1u) * 16u +
                 static_cast<uint32_t>(nv.cols) * 4u)
              : (nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u);
      nonOverlap.push_back(std::move(nv));
    }
    candidates = std::move(nonOverlap);

    // Verify every static lane read of this cbuffer hits a declared var, and
    // record which candidate vars are actually referenced.
    std::vector<uint8_t> candUsed(candidates.size(), 0);
    auto findInCandidates = [&](uint32_t byteOff) -> bool {
      auto it = std::upper_bound(
          candidates.begin(), candidates.end(), byteOff,
          [](uint32_t off, const NamedCBufferVar& nv) {
            return off < nv.startOffset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = *it;
      bool hit = false;
      if (nv.arrayLen == 0) {
        hit = (byteOff >= nv.startOffset &&
               byteOff < nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u);
      } else if (byteOff >= nv.startOffset) {
        const uint32_t rel = byteOff - nv.startOffset;
        const uint32_t elem = rel / 16u;
        const uint32_t inRow = rel % 16u;
        hit = (elem < nv.arrayLen &&
               inRow < static_cast<uint32_t>(nv.cols) * 4u);
      }
      if (hit) candUsed[static_cast<size_t>(it - candidates.begin())] = 1;
      return hit;
    };
    const uint32_t rowDim = isSm51 ? 2u : 1u;
    for (const auto& ph : shader.phases) {
      for (const auto& inst : ph.insts) {
        for (uint32_t oi = 0; oi < inst.numOperands && ok; ++oi) {
          const auto& op = inst.operands[oi];
          if (op.type != dxbc::OperandType::ConstantBuffer ||
              op.Reg() != cb.rangeId) {
            continue;
          }
          if (op.indexDims <= rowDim) {
            ok = false;
            break;
          }
          const uint32_t row = static_cast<uint32_t>(op.indices[rowDim].imm);
          // Check all referenced lanes (conservative: check all 4 if Swizzle/Select1).
          if (op.selMode == dxbc::OperandSelectionMode::Select1 ||
              op.numComponents == 1) {
            const uint8_t l = op.numComponents == 1 ? 0 : op.swizzle[0];
            if (!findInCandidates(row * 16u + static_cast<uint32_t>(l) * 4u)) {
              ok = false;
            }
          } else {
            uint8_t readMask = 0xFu;
            if (inst.numOperands > 0 &&
                inst.operands[0].type == dxbc::OperandType::Temp &&
                oi > 0 &&
                inst.opcode != dxbc::Opcode::Dp2 &&
                inst.opcode != dxbc::Opcode::Dp3 &&
                inst.opcode != dxbc::Opcode::Dp4) {
              readMask = inst.operands[0].writeMask & 0xFu;
            }
            if (readMask == 0) readMask = 0xFu;
            for (uint8_t c = 0; c < 4 && ok; ++c) {
              if ((readMask & (1u << c)) == 0) continue;
              const uint8_t sl = op.SourceLane(c);
              if (!findInCandidates(row * 16u + static_cast<uint32_t>(sl) * 4u)) {
                ok = false;
              }
            }
          }
        }
      }
    }
    if (!ok) continue;

    // For very large struct-array cbuffers, emit only referenced members to
    // keep generated HLSL concise and fast to compile.
    if (candidates.size() > 128) {
      std::vector<NamedCBufferVar> filtered;
      filtered.reserve(candidates.size());
      for (size_t i = 0; i < candidates.size(); ++i) {
        if (candUsed[i]) filtered.push_back(std::move(candidates[i]));
      }
      if (filtered.empty()) continue;
      candidates = std::move(filtered);
    }

    cb.canUseNamedMembers = true;
    cb.namedVars = std::move(candidates);
    for (const auto& nv : cb.namedVars) usedMemberNames.insert(nv.name);
  }
}

}  // namespace

std::string StructTypeNameForResource(bool isUav, uint32_t rangeId) {
  return (isUav ? "u" : "t") + std::to_string(rangeId) + "_t";
}

ValueType ReflectionScalarToValueType(dxbc::ShaderVarType t) {
  switch (t) {
    case dxbc::ShaderVarType::Bool:
      return ValueType::Uint32;
    case dxbc::ShaderVarType::Int:
    case dxbc::ShaderVarType::Min12Int:
    case dxbc::ShaderVarType::Min16Int:
      return ValueType::Sint32;
    case dxbc::ShaderVarType::Uint:
    case dxbc::ShaderVarType::Uint8:
    case dxbc::ShaderVarType::Min16Uint:
      return ValueType::Uint32;
    case dxbc::ShaderVarType::Double:
      return ValueType::Double64;
    case dxbc::ShaderVarType::Min8Float:
    case dxbc::ShaderVarType::Min10Float:
    case dxbc::ShaderVarType::Min16Float:
    case dxbc::ShaderVarType::Float:
    default:
      return ValueType::Float32;
  }
}

bool IsValidHlslIdentifier(const std::string& name) {
  if (name.empty()) return false;
  if (!(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_')) {
    return false;
  }
  for (char c : name) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
      return false;
    }
  }
  static const char* const kKeywords[] = {
      "sample", "point", "line", "triangle", "linear", "centroid",
      "min",    "max",   "abs",  "bool",     "int",    "uint",
      "float",  "double","void", "struct",   "return", "if",
      "else",   "for",   "while","switch",   "case",   "default",
      "break",  "continue","discard","register","cbuffer","out",
      "in",     "inout", "static","const",   "uniform","main",
  };
  for (const char* kw : kKeywords) {
    if (name == kw) return false;
  }
  return true;
}

bool ResolveCBufferMemberAtByteOffset(const dxbc::ReflectionCBuffer& cb,
                                      uint32_t byteOffset,
                                      CBufferMemberRef& out) {
  for (const auto& v : cb.vars) {
    if (byteOffset < v.startOffset || byteOffset >= v.startOffset + v.size) {
      continue;
    }
    if (MatchTypeAtOffset(v.type, &v, v.name, v.startOffset, byteOffset, out)) {
      return true;
    }
  }
  return false;
}

const NamedCBufferVar* CBufferLayout::FindNamedVarAt(
    uint32_t byteOffset, uint32_t& outElemIdx, uint8_t& outLocalLane) const {
  if (namedVars.empty()) return nullptr;
  auto it = std::upper_bound(
      namedVars.begin(), namedVars.end(), byteOffset,
      [](uint32_t off, const NamedCBufferVar& nv) {
        return off < nv.startOffset;
      });
  if (it == namedVars.begin()) return nullptr;
  const auto& nv = *(it - 1);
  if (nv.arrayLen == 0) {
    if (byteOffset >= nv.startOffset &&
        byteOffset < nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u) {
      outElemIdx = 0;
      outLocalLane = static_cast<uint8_t>((byteOffset - nv.startOffset) / 4u);
      return &nv;
    }
  } else if (byteOffset >= nv.startOffset) {
    const uint32_t rel = byteOffset - nv.startOffset;
    const uint32_t elem = rel / 16u;
    const uint32_t inRow = rel % 16u;
    if (elem < nv.arrayLen && inRow < static_cast<uint32_t>(nv.cols) * 4u) {
      outElemIdx = elem;
      outLocalLane = static_cast<uint8_t>(inRow / 4u);
      return &nv;
    }
  }
  return nullptr;
}

const CBufferLayout* ShaderLayout::FindCBuffer(uint32_t rangeId) const {
  if (rangeId < cbufferIdx.size()) {
    const int32_t idx = cbufferIdx[rangeId];
    return idx >= 0 ? &cbuffers[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& c : cbuffers) {
    if (c.rangeId == rangeId) return &c;
  }
  return nullptr;
}
const SrvLayout* ShaderLayout::FindSrv(uint32_t rangeId) const {
  if (rangeId < srvIdx.size()) {
    const int32_t idx = srvIdx[rangeId];
    return idx >= 0 ? &srvs[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& s : srvs) {
    if (s.rangeId == rangeId) return &s;
  }
  return nullptr;
}
const UavLayout* ShaderLayout::FindUav(uint32_t rangeId) const {
  if (rangeId < uavIdx.size()) {
    const int32_t idx = uavIdx[rangeId];
    return idx >= 0 ? &uavs[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& u : uavs) {
    if (u.rangeId == rangeId) return &u;
  }
  return nullptr;
}
const SamplerLayout* ShaderLayout::FindSampler(uint32_t rangeId) const {
  if (rangeId < samplerIdx.size()) {
    const int32_t idx = samplerIdx[rangeId];
    return idx >= 0 ? &samplers[static_cast<size_t>(idx)] : nullptr;
  }
  for (const auto& s : samplers) {
    if (s.rangeId == rangeId) return &s;
  }
  return nullptr;
}
const TgsmLayout* ShaderLayout::FindTgsm(uint32_t reg) const {
  for (const auto& g : tgsm) {
    if (g.reg == reg) return &g;
  }
  return nullptr;
}
const IndexableTempLayout* ShaderLayout::FindIndexableTemp(
    uint32_t reg, size_t phaseIdx) const {
  for (const auto& x : indexableTemps) {
    if (x.reg == reg && x.phaseIdx == phaseIdx) return &x;
  }
  for (const auto& x : indexableTemps) {
    if (x.reg == reg) return &x;
  }
  return nullptr;
}

bool ShaderLayout::TryGetConstAddrOffset(size_t phaseIdx, uint32_t instIdx,
                                         uint32_t opIdx, uint8_t lane,
                                         uint32_t& outByteOff) const {
  const uint64_t key = (static_cast<uint64_t>(phaseIdx) << 32) |
                       (static_cast<uint64_t>(instIdx) << 8) |
                       (static_cast<uint64_t>(opIdx & 0xFu) << 2) |
                       static_cast<uint64_t>(lane & 3u);
  const auto it = constAddrOffsets.find(key);
  if (it == constAddrOffsets.end()) return false;
  outByteOff = it->second;
  return true;
}

ShaderLayout BuildShaderLayout(const dxbc::DecodedShader& shader,
                               const dxbc::ReflectionInfo& rdef) {
  ShaderLayout layout;
  const bool isSm51 = shader.IsSm51();

  for (size_t pIdx = 0; pIdx < shader.phases.size(); ++pIdx) {
    const auto& phase = shader.phases[pIdx];
    for (const auto& decl : phase.decls) {
      switch (decl.opcode) {
        case dxbc::Opcode::DclConstantBuffer: {
          CBufferLayout cb;
          const auto& op = decl.operands[0];
          cb.rangeId = op.Reg();
          cb.space = decl.space;
          if (isSm51) {
            cb.lowerBound = static_cast<uint32_t>(op.indices[1].imm);
            cb.upperBound = decl.upperBound;
            cb.bindSlot = cb.lowerBound;
            cb.vec4Size = decl.cbVec4Size;
          } else {
            cb.bindSlot = cb.rangeId;
            cb.lowerBound = cb.rangeId;
            cb.upperBound = cb.rangeId;
            cb.vec4Size = decl.cbVec4Size;
          }
          cb.name = "cb" + std::to_string(cb.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::CBuffer, cb.rangeId, cb.space);
          if (rr && rr->cbufferIndex >= 0 &&
              static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
            cb.rdef = &rdef.cbuffers[rr->cbufferIndex];
            if (IsValidHlslIdentifier(rr->name)) cb.name = rr->name;
            if (cb.vec4Size == 0) {
              cb.vec4Size = (cb.rdef->sizeInBytes + 15u) / 16u;
            }
            for (const auto& v : cb.rdef->vars) {
              FindBoolOffsetsRecursive(v.type, v.startOffset, cb.boolOffsets);
            }
          }
          cb.useRawArray = true;
          if (cb.vec4Size == 0) cb.vec4Size = 1;
          layout.cbuffers.push_back(std::move(cb));
          break;
        }
        case dxbc::Opcode::DclResource:
        case dxbc::Opcode::DclResourceRaw:
        case dxbc::Opcode::DclResourceStructured: {
          SrvLayout srv;
          const auto& op = decl.operands[0];
          srv.rangeId = op.Reg();
          srv.space = decl.space;
          srv.bindSlot = isSm51 ? static_cast<uint32_t>(op.indices[1].imm) : srv.rangeId;
          srv.upperBound = isSm51 ? decl.upperBound : srv.bindSlot;
          srv.isRaw = (decl.opcode == dxbc::Opcode::DclResourceRaw);
          srv.isStructured = (decl.opcode == dxbc::Opcode::DclResourceStructured);
          srv.stride = decl.stride;
          srv.dim = srv.isRaw ? dxbc::ResourceDim::RawBuffer
                    : srv.isStructured ? dxbc::ResourceDim::StructuredBuffer
                                       : decl.resourceDim;
          srv.returnType = decl.returnType[0];
          srv.sampleCount = decl.sampleCount;
          srv.name = "t" + std::to_string(srv.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::Texture, srv.rangeId, srv.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) srv.name = rr->name;
            if (srv.sampleCount == 0 && rr->numSamples > 0) {
              srv.sampleCount = rr->numSamples;
            }
            if (srv.isStructured && rr->cbufferIndex >= 0 &&
                static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
              srv.rdefStruct = &rdef.cbuffers[rr->cbufferIndex];
            }
          }
          if (srv.isStructured) {
            srv.elemTypeName = StructTypeNameForResource(false, srv.rangeId);
          }
          layout.srvs.push_back(std::move(srv));
          break;
        }
        case dxbc::Opcode::DclUavTyped:
        case dxbc::Opcode::DclUavRaw:
        case dxbc::Opcode::DclUavStructured: {
          UavLayout uav;
          const auto& op = decl.operands[0];
          uav.rangeId = op.Reg();
          uav.space = decl.space;
          uav.bindSlot = isSm51 ? static_cast<uint32_t>(op.indices[1].imm) : uav.rangeId;
          uav.upperBound = isSm51 ? decl.upperBound : uav.bindSlot;
          uav.isRaw = (decl.opcode == dxbc::Opcode::DclUavRaw);
          uav.isStructured = (decl.opcode == dxbc::Opcode::DclUavStructured);
          uav.stride = decl.stride;
          uav.hasCounter = decl.uavHasCounter;
          uav.globallyCoherent = decl.uavGloballyCoherent;
          uav.isRov = decl.uavRov;
          uav.dim = uav.isRaw ? dxbc::ResourceDim::RawBuffer
                    : uav.isStructured ? dxbc::ResourceDim::StructuredBuffer
                                       : decl.resourceDim;
          uav.returnType = decl.returnType[0];
          uav.name = "u" + std::to_string(uav.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::UavRWTyped, uav.rangeId, uav.space);
          if (rr) {
            if (IsValidHlslIdentifier(rr->name)) uav.name = rr->name;
            if (rr->type == dxbc::ShaderInputType::UavAppendStructured) {
              uav.isAppend = true;
              uav.hasCounter = true;
            } else if (rr->type == dxbc::ShaderInputType::UavConsumeStructured) {
              uav.isConsume = true;
              uav.hasCounter = true;
            } else if (rr->type == dxbc::ShaderInputType::UavRWStructuredWithCounter) {
              uav.hasCounter = true;
            }
            if (uav.isStructured && rr->cbufferIndex >= 0 &&
                static_cast<size_t>(rr->cbufferIndex) < rdef.cbuffers.size()) {
              uav.rdefStruct = &rdef.cbuffers[rr->cbufferIndex];
            }
          }
          if (uav.isStructured) {
            uav.elemTypeName = StructTypeNameForResource(true, uav.rangeId);
          }
          layout.uavs.push_back(std::move(uav));
          break;
        }
        case dxbc::Opcode::DclSampler: {
          SamplerLayout s;
          const auto& op = decl.operands[0];
          s.rangeId = op.Reg();
          s.space = decl.space;
          s.bindSlot = isSm51 ? static_cast<uint32_t>(op.indices[1].imm) : s.rangeId;
          s.upperBound = isSm51 ? decl.upperBound : s.bindSlot;
          s.mode = decl.samplerMode;
          s.name = "s" + std::to_string(s.rangeId);
          const auto* rr = FindRdefResource(
              rdef, isSm51, dxbc::ShaderInputType::Sampler, s.rangeId, s.space);
          if (rr && IsValidHlslIdentifier(rr->name)) s.name = rr->name;
          layout.samplers.push_back(std::move(s));
          break;
        }
        case dxbc::Opcode::DclTgsmRaw:
        case dxbc::Opcode::DclTgsmStructured: {
          TgsmLayout g;
          g.reg = decl.operands[0].Reg();
          g.name = "g" + std::to_string(g.reg);
          g.isStructured = (decl.opcode == dxbc::Opcode::DclTgsmStructured);
          g.stride = decl.stride ? decl.stride : 4u;
          g.count = decl.elemCount ? decl.elemCount : 1u;
          layout.tgsm.push_back(std::move(g));
          break;
        }
        case dxbc::Opcode::DclIndexableTemp: {
          IndexableTempLayout x;
          x.phaseIdx = pIdx;
          x.reg = decl.indexableTempReg;
          x.count = decl.indexableTempCount;
          x.components = decl.indexableTempComponents ? decl.indexableTempComponents : 4u;
          x.storageType = ValueType::Float32;
          layout.indexableTemps.push_back(std::move(x));
          break;
        }
        default:
          break;
      }
    }
  }

  auto dedupByRange = [](auto& vec) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = i + 1; j < vec.size();) {
        if (vec[j].rangeId == vec[i].rangeId) {
          vec.erase(vec.begin() + static_cast<ptrdiff_t>(j));
        } else {
          ++j;
        }
      }
    }
  };
  dedupByRange(layout.cbuffers);
  dedupByRange(layout.srvs);
  dedupByRange(layout.uavs);
  dedupByRange(layout.samplers);

  auto fillLookup = [](const auto& vec, std::array<int32_t, 64>& lut) {
    lut.fill(-1);
    for (size_t i = 0; i < vec.size(); ++i) {
      if (vec[i].rangeId < lut.size()) {
        lut[vec[i].rangeId] = static_cast<int32_t>(i);
      }
    }
  };
  fillLookup(layout.cbuffers, layout.cbufferIdx);
  fillLookup(layout.srvs, layout.srvIdx);
  fillLookup(layout.uavs, layout.uavIdx);
  fillLookup(layout.samplers, layout.samplerIdx);

  auto uniquifyNames = [](auto& vec, const char* prefix) {
    for (size_t i = 0; i < vec.size(); ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (vec[j].name == vec[i].name) {
          vec[i].name = std::string(prefix) + std::to_string(vec[i].rangeId);
          break;
        }
      }
    }
  };
  uniquifyNames(layout.cbuffers, "cb");
  uniquifyNames(layout.srvs, "t");
  uniquifyNames(layout.uavs, "u");
  uniquifyNames(layout.samplers, "s");

  std::vector<std::string> usedNames;
  auto ensureUniqueAcross = [&](auto& vec, const char* prefix) {
    for (auto& item : vec) {
      if (std::find(usedNames.begin(), usedNames.end(), item.name) != usedNames.end()) {
        item.name = std::string(prefix) + std::to_string(item.rangeId);
      }
      if (std::find(usedNames.begin(), usedNames.end(), item.name) != usedNames.end()) {
        item.name += "_res";
      }
      usedNames.push_back(item.name);
    }
  };
  ensureUniqueAcross(layout.cbuffers, "cb");
  ensureUniqueAcross(layout.srvs, "t");
  ensureUniqueAcross(layout.uavs, "u");
  ensureUniqueAcross(layout.samplers, "s");

  MarkShadowSamplers(shader, layout);
  AnalyzeUavAndTgsmAtomics(shader, layout);
  AnalyzeIcbAndIndexableTemps(shader, layout);
  AnalyzeCBufferDynamicIndexingAndNamedMembers(shader, layout);
  return layout;
}

}  // namespace dxbc2hlsl::analysis

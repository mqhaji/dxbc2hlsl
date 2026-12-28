// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/resources.h"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace dxbc2hlsl::analysis {

namespace {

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

}  // namespace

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

  std::unordered_set<std::string> globalNames;
  for (const auto& c : layout.cbuffers) globalNames.insert(c.name);
  for (const auto& s : layout.srvs) globalNames.insert(s.name);
  for (const auto& u : layout.uavs) globalNames.insert(u.name);
  for (const auto& s : layout.samplers) globalNames.insert(s.name);
  for (const auto& g : layout.tgsm) globalNames.insert(g.name);

  std::unordered_set<std::string> usedMemberNames = globalNames;
  std::unordered_set<std::string> usedStructTypeNames = globalNames;
  for (const auto& s : layout.srvs) {
    if (s.isStructured && !s.elemTypeName.empty()) {
      usedStructTypeNames.insert(s.elemTypeName);
    }
  }
  for (const auto& u : layout.uavs) {
    if (u.isStructured && !u.elemTypeName.empty()) {
      usedStructTypeNames.insert(u.elemTypeName);
    }
  }

  auto makeStructSig = [](const std::vector<NamedCBufferVar>& fields) {
    std::string sig;
    for (const auto& f : fields) {
      sig += std::to_string(static_cast<int>(f.type)) + ":" +
             std::to_string(f.cols) + ":" + std::to_string(f.arrayLen) + ":" +
             f.name + ";";
    }
    return sig;
  };
  std::unordered_map<std::string, std::string> hoistedSigToName;
  std::vector<HoistedCBufferStruct> pendingStructs;

  for (auto& cb : layout.cbuffers) {
    if (!cb.rdef || cb.rdef->vars.empty()) continue;
    if (cb.upperBound != cb.lowerBound) continue;

    struct CandEntry {
      NamedCBufferVar var;
      size_t itemIdx = 0;
    };
    std::vector<CandEntry> candidates;
    std::vector<CBufferDeclItem> declItems;
    std::vector<size_t> itemPendingStructIdx;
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

    auto tryHoistStruct = [&](const dxbc::ReflectionVar& v) -> bool {
      if (v.type.members.empty() || v.type.elements > 512u) return false;
      if ((v.startOffset % 16u) != 0) return false;
      if (!IsValidHlslIdentifier(v.name) || IsReservedGeneratedName(v.name) ||
          usedMemberNames.count(v.name) > 0 || localNames.count(v.name) > 0) {
        return false;
      }
      std::vector<const dxbc::ReflectionVarType*> sorted;
      sorted.reserve(v.type.members.size());
      for (const auto& m : v.type.members) sorted.push_back(&m);
      std::sort(sorted.begin(), sorted.end(),
                [](const dxbc::ReflectionVarType* a,
                   const dxbc::ReflectionVarType* b) {
                  return a->offset < b->offset;
                });

      std::vector<NamedCBufferVar> fields;
      fields.reserve(sorted.size());
      std::unordered_set<std::string> fieldNames;
      uint32_t curByte = 0;
      for (const auto* m : sorted) {
        if (!m->members.empty()) return false;
        if (!IsValidHlslIdentifier(m->name) ||
            fieldNames.count(m->name) > 0) {
          return false;
        }
        ValueType vt = ValueType::Unknown;
        if (!mapScalarType(m->varType, vt)) return false;

        NamedCBufferVar fld;
        fld.name = m->name;
        fld.startOffset = m->offset;
        fld.type = vt;
        if (m->varClass == dxbc::ShaderVarClass::MatrixRows ||
            m->varClass == dxbc::ShaderVarClass::MatrixColumns) {
          const uint16_t regRows =
              (m->varClass == dxbc::ShaderVarClass::MatrixRows) ? m->rows
                                                                : m->cols;
          const uint16_t vecCols =
              (m->varClass == dxbc::ShaderVarClass::MatrixRows) ? m->cols
                                                                : m->rows;
          if (regRows < 1 || vecCols < 1 || vecCols > 4) return false;
          const uint32_t totalRows =
              m->elements > 0 ? (static_cast<uint32_t>(m->elements) * regRows)
                              : regRows;
          if (totalRows > 4096u) return false;
          curByte = (curByte + 15u) & ~15u;
          if (m->offset != curByte) return false;
          fld.cols = static_cast<uint8_t>(vecCols);
          fld.arrayLen = static_cast<uint16_t>(totalRows);
          curByte += totalRows * 16u;
        } else if (m->varClass == dxbc::ShaderVarClass::Scalar ||
                   m->varClass == dxbc::ShaderVarClass::Vector) {
          if (m->rows != 1 || m->cols < 1 || m->cols > 4) return false;
          fld.cols = static_cast<uint8_t>(m->cols);
          fld.arrayLen = m->elements;
          if (m->elements > 0) {
            if (m->elements > 4096u) return false;
            curByte = (curByte + 15u) & ~15u;
            if (m->offset != curByte) return false;
            curByte += static_cast<uint32_t>(m->elements) * 16u;
          } else {
            const uint32_t sz = static_cast<uint32_t>(m->cols) * 4u;
            if ((curByte % 16u) + sz > 16u) {
              curByte = (curByte + 15u) & ~15u;
            }
            if (m->offset != curByte) return false;
            curByte += sz;
          }
        } else {
          return false;
        }
        fieldNames.insert(fld.name);
        fields.push_back(std::move(fld));
      }
      if (fields.empty()) return false;
      uint32_t naturalStride = 0;
      if (v.type.elements > 0) {
        naturalStride = (curByte + 15u) & ~15u;
        dxbc::ReflectionVarType single = v.type;
        single.elements = 0;
        const uint32_t rdefStride =
            (dxbc::ComputeVarTypeByteSize(single) + 15u) & ~15u;
        if (naturalStride == 0 || rdefStride != naturalStride) return false;
        const uint32_t minSize =
            (static_cast<uint32_t>(v.type.elements) - 1u) * naturalStride +
            curByte;
        const uint32_t maxSize =
            static_cast<uint32_t>(v.type.elements) * naturalStride;
        if (v.size < minSize || v.size > maxSize) return false;
      }

      const std::string sig = makeStructSig(fields);
      std::string stName;
      size_t pendIdx = static_cast<size_t>(-1);
      auto it = hoistedSigToName.find(sig);
      if (it != hoistedSigToName.end()) {
        stName = it->second;
      } else {
        std::string base = (!v.type.typeName.empty() &&
                            IsValidHlslIdentifier(v.type.typeName) &&
                            !IsReservedGeneratedName(v.type.typeName))
                               ? v.type.typeName
                               : (v.name + "_t");
        stName = base;
        int suffix = 1;
        while (usedStructTypeNames.count(stName) > 0 ||
               usedMemberNames.count(stName) > 0) {
          stName = base + "_" + std::to_string(suffix++);
        }
        usedStructTypeNames.insert(stName);
        hoistedSigToName[sig] = stName;
        pendIdx = pendingStructs.size();
        pendingStructs.push_back({stName, fields});
      }

      const size_t itemIdx = declItems.size();
      CBufferDeclItem item;
      item.isStruct = true;
      item.structTypeName = stName;
      item.varName = v.name;
      item.startOffset = v.startOffset;
      item.arrayLen = v.type.elements;
      declItems.push_back(std::move(item));
      itemPendingStructIdx.push_back(pendIdx);
      localNames.insert(v.name);
      if (v.type.elements == 0) {
        for (const auto& f : fields) {
          NamedCBufferVar nv;
          nv.name = v.name + "." + f.name;
          nv.startOffset = v.startOffset + f.startOffset;
          nv.type = f.type;
          nv.cols = f.cols;
          nv.arrayLen = f.arrayLen;
          candidates.push_back({std::move(nv), itemIdx});
        }
      } else {
        for (uint32_t e = 0; e < v.type.elements; ++e) {
          const std::string ep = v.name + "[" + std::to_string(e) + "].";
          const uint32_t eOff = v.startOffset + e * naturalStride;
          for (const auto& f : fields) {
            NamedCBufferVar nv;
            nv.name = ep + f.name;
            nv.startOffset = eOff + f.startOffset;
            nv.type = f.type;
            nv.cols = f.cols;
            nv.arrayLen = f.arrayLen;
            candidates.push_back({std::move(nv), itemIdx});
          }
        }
      }
      return true;
    };

    auto pushFlat = [&](NamedCBufferVar nv) {
      const size_t itemIdx = declItems.size();
      CBufferDeclItem item;
      item.isStruct = false;
      item.varName = nv.name;
      item.startOffset = nv.startOffset;
      item.type = nv.type;
      item.cols = nv.cols;
      item.arrayLen = nv.arrayLen;
      declItems.push_back(std::move(item));
      itemPendingStructIdx.push_back(static_cast<size_t>(-1));
      localNames.insert(nv.name);
      candidates.push_back({std::move(nv), itemIdx});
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
        pushFlat(std::move(nv));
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
      pushFlat(std::move(nv));
    };

    for (const auto& v : cb.rdef->vars) {
      if (!tryHoistStruct(v)) {
        flatten(flatten, v.type, v.name, v.name, v.startOffset, 0);
      }
    }
    if (candidates.empty()) continue;

    std::sort(candidates.begin(), candidates.end(),
              [](const CandEntry& a, const CandEntry& b) {
                return a.var.startOffset < b.var.startOffset;
              });
    std::vector<CandEntry> nonOverlap;
    nonOverlap.reserve(candidates.size());
    std::vector<uint8_t> droppedItems(declItems.size(), 0);
    uint32_t lastEnd = 0;
    for (auto& ce : candidates) {
      if (!nonOverlap.empty() && ce.var.startOffset < lastEnd) {
        droppedItems[ce.itemIdx] = 1;
        continue;
      }
      const auto& nv = ce.var;
      lastEnd =
          nv.arrayLen > 0
              ? (nv.startOffset + (static_cast<uint32_t>(nv.arrayLen) - 1u) * 16u +
                 static_cast<uint32_t>(nv.cols) * 4u)
              : (nv.startOffset + static_cast<uint32_t>(nv.cols) * 4u);
      nonOverlap.push_back(std::move(ce));
    }
    candidates = std::move(nonOverlap);

    std::vector<uint8_t> candUsed(candidates.size(), 0);
    auto findInCandidates = [&](uint32_t byteOff) -> bool {
      auto it = std::upper_bound(
          candidates.begin(), candidates.end(), byteOff,
          [](uint32_t off, const CandEntry& ce) {
            return off < ce.var.startOffset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = it->var;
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
    auto findDynamicArrayInCandidates = [&](uint32_t baseRow, uint8_t readMask,
                                            const dxbc::Operand& op,
                                            uint32_t& outEndRow) -> bool {
      const uint32_t byteOff = baseRow * 16u;
      auto it = std::upper_bound(
          candidates.begin(), candidates.end(), byteOff,
          [](uint32_t off, const CandEntry& ce) {
            return off < ce.var.startOffset;
          });
      if (it == candidates.begin()) return false;
      --it;
      const auto& nv = it->var;
      if (nv.arrayLen == 0 || nv.startOffset != byteOff) return false;
      const uint32_t endRow = baseRow + static_cast<uint32_t>(nv.arrayLen);
      if (endRow > cb.vec4Size) return false;
      if (op.selMode == dxbc::OperandSelectionMode::Select1 ||
          op.numComponents == 1) {
        const uint8_t l = op.numComponents == 1 ? 0 : op.swizzle[0];
        if (l >= nv.cols) return false;
      } else {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((readMask & (1u << c)) == 0) continue;
          if (op.SourceLane(c) >= nv.cols) return false;
        }
      }
      candUsed[static_cast<size_t>(it - candidates.begin())] = 1;
      outEndRow = endRow;
      return true;
    };
    const uint32_t rowDim = isSm51 ? 2u : 1u;
    uint32_t maxLiveEndRow = 0;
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
          if (isSm51 && op.indexDims >= 2) {
            const auto dRep = op.indices[1].rep;
            if (dRep != dxbc::IndexRep::Imm32 &&
                dRep != dxbc::IndexRep::Imm64) {
              ok = false;
              break;
            }
          }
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
          const auto& rowIdx = op.indices[rowDim];
          const bool isStaticRow =
              (rowIdx.rep == dxbc::IndexRep::Imm32 ||
               rowIdx.rep == dxbc::IndexRep::Imm64);
          if (!isStaticRow) {
            const uint32_t baseRow =
                (rowIdx.rep == dxbc::IndexRep::Relative)
                    ? 0u
                    : static_cast<uint32_t>(rowIdx.imm);
            uint32_t dynEndRow = 0;
            if (!findDynamicArrayInCandidates(baseRow, readMask, op,
                                              dynEndRow)) {
              ok = false;
            } else {
              maxLiveEndRow = std::max(maxLiveEndRow, dynEndRow);
            }
            continue;
          }
          const uint32_t row = static_cast<uint32_t>(rowIdx.imm);
          maxLiveEndRow = std::max(maxLiveEndRow, row + 1u);
          if (op.selMode == dxbc::OperandSelectionMode::Select1 ||
              op.numComponents == 1) {
            const uint8_t l = op.numComponents == 1 ? 0 : op.swizzle[0];
            if (!findInCandidates(row * 16u + static_cast<uint32_t>(l) * 4u)) {
              ok = false;
            }
          } else {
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
    if (cb.hasDynamicIndex && maxLiveEndRow < cb.vec4Size) ok = false;
    if (!ok) continue;

    std::vector<uint8_t> keepItem(declItems.size(), 1);
    for (size_t i = 0; i < declItems.size(); ++i) {
      if (droppedItems[i]) keepItem[i] = 0;
    }

    std::vector<NamedCBufferVar> finalVars;
    finalVars.reserve(candidates.size());
    for (auto& ce : candidates) {
      if (keepItem[ce.itemIdx]) finalVars.push_back(std::move(ce.var));
    }
    std::vector<CBufferDeclItem> finalItems;
    finalItems.reserve(declItems.size());
    for (size_t i = 0; i < declItems.size(); ++i) {
      if (!keepItem[i]) continue;
      finalItems.push_back(std::move(declItems[i]));
    }
    if (finalVars.empty() || finalItems.empty()) continue;

    std::sort(finalItems.begin(), finalItems.end(),
              [](const CBufferDeclItem& a, const CBufferDeclItem& b) {
                return a.startOffset < b.startOffset;
              });

    bool nameCollision = !IsValidHlslIdentifier(cb.name);
    for (const auto& item : finalItems) {
      if (item.varName == cb.name) nameCollision = true;
      usedMemberNames.insert(item.varName);
    }
    cb.declBufferName = nameCollision ? (cb.name + "_cb") : cb.name;
    cb.canUseNamedMembers = true;
    cb.namedVars = std::move(finalVars);
    cb.declItems = std::move(finalItems);
  }

  // Emit only hoisted structs actually referenced by kept cbuffer declItems.
  std::unordered_set<std::string> emittedStructTypes;
  for (const auto& cb : layout.cbuffers) {
    if (!cb.canUseNamedMembers) continue;
    for (const auto& item : cb.declItems) {
      if (!item.isStruct || emittedStructTypes.count(item.structTypeName) > 0) {
        continue;
      }
      for (auto& ps : pendingStructs) {
        if (ps.typeName == item.structTypeName) {
          emittedStructTypes.insert(ps.typeName);
          layout.hoistedCBufferStructs.push_back(std::move(ps));
          break;
        }
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis

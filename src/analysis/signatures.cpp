// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/signatures.h"

#include <algorithm>
#include <bitset>
#include <cctype>
#include <map>
#include <set>
#include <string_view>
#include <unordered_set>

namespace dxbc2hlsl::analysis {

namespace {

bool IEquals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

bool IStartsWith(std::string_view s, std::string_view prefix) {
  if (s.size() < prefix.size()) return false;
  return IEquals(s.substr(0, prefix.size()), prefix);
}

uint8_t LowestBit(uint8_t mask) {
  for (uint8_t i = 0; i < 4; ++i) {
    if ((mask >> i) & 1u) return i;
  }
  return 0;
}

uint8_t PopCount4(uint8_t mask) {
  return static_cast<uint8_t>(std::bitset<4>(mask & 0xFu).count());
}

bool IsPostInterpPsSysVal(dxbc::SystemValue sv) {
  switch (sv) {
    case dxbc::SystemValue::IsFrontFace:
    case dxbc::SystemValue::SampleIndex:
    case dxbc::SystemValue::PrimitiveId:
    case dxbc::SystemValue::Coverage:
    case dxbc::SystemValue::InnerCoverage:
      return true;
    default:
      return false;
  }
}

bool IsScalarSysVal(dxbc::SystemValue sv) {
  switch (sv) {
    case dxbc::SystemValue::IsFrontFace:
    case dxbc::SystemValue::SampleIndex:
    case dxbc::SystemValue::PrimitiveId:
    case dxbc::SystemValue::Coverage:
    case dxbc::SystemValue::InnerCoverage:
    case dxbc::SystemValue::VertexId:
    case dxbc::SystemValue::InstanceId:
    case dxbc::SystemValue::RenderTargetArrayIndex:
    case dxbc::SystemValue::ViewportArrayIndex:
    case dxbc::SystemValue::Depth:
    case dxbc::SystemValue::DepthGreaterEqual:
    case dxbc::SystemValue::DepthLessEqual:
    case dxbc::SystemValue::StencilRef:
      return true;
    default:
      return false;
  }
}

std::pair<std::set<size_t>, std::set<size_t>> ComputeSeparateFields(
    const std::vector<dxbc::SignatureElement>& sig) {
  std::set<size_t> separateArray;
  std::set<size_t> separateNoInterp;
  std::map<uint32_t, uint8_t> regMasks;
  std::map<uint32_t, uint32_t> regCounts;
  for (const auto& s : sig) {
    if (s.reg != 0xFFFFFFFFu) {
      regMasks[s.reg] |= s.mask;
      regCounts[s.reg]++;
    }
  }
  for (size_t i = 0; i < sig.size(); ++i) {
    const auto& a = sig[i];
    if (a.reg == 0xFFFFFFFFu) continue;
    if (a.mask == 0xFu || (a.mask & 1u) == 0 ||
        a.systemValue != dxbc::SystemValue::Undefined) {
      continue;
    }
    for (size_t j = 0; j < i; ++j) {
      const auto& b = sig[j];
      if (b.reg == 0xFFFFFFFFu || b.reg == a.reg ||
          b.stream != a.stream ||
          a.componentType != b.componentType ||
          b.systemValue != dxbc::SystemValue::Undefined) {
        continue;
      }
      if (PopCount4(a.mask) + PopCount4(regMasks[b.reg]) <= 4) {
        if (regCounts[a.reg] > 1) {
          // Siblings share a.reg; mark the whole register nointerpolation so
          // it won't pack upward into b.reg while still packing together!
          for (size_t k = 0; k < sig.size(); ++k) {
            if (sig[k].reg == a.reg && sig[k].stream == a.stream) {
              separateNoInterp.insert(k);
            }
          }
        } else {
          separateArray.insert(i);
        }
        break;
      }
    }
  }
  return {separateArray, separateNoInterp};
}

dxbc::InterpolationMode FindInputInterp(const dxbc::DecodedShader& shader,
                                        uint32_t reg) {
  for (const auto& phase : shader.phases) {
    for (const auto& decl : phase.decls) {
      if (decl.opcode == dxbc::Opcode::DclInputPs ||
          decl.opcode == dxbc::Opcode::DclInputPsSiv ||
          decl.opcode == dxbc::Opcode::DclInputPsSgv) {
        if (decl.numOperands > 0 && decl.operands[0].Reg() == reg) {
          return decl.interpolation;
        }
      }
    }
  }
  return dxbc::InterpolationMode::Undefined;
}

}  // namespace

const char* InterpolationQualifier(dxbc::InterpolationMode mode) {
  switch (mode) {
    case dxbc::InterpolationMode::Constant:
      return "nointerpolation ";
    case dxbc::InterpolationMode::LinearCentroid:
      return "centroid ";
    case dxbc::InterpolationMode::LinearNoPerspective:
      return "noperspective ";
    case dxbc::InterpolationMode::LinearNoPerspectiveCentroid:
      return "noperspective centroid ";
    case dxbc::InterpolationMode::LinearSample:
      return "sample ";
    case dxbc::InterpolationMode::LinearNoPerspectiveSample:
      return "noperspective sample ";
    case dxbc::InterpolationMode::Linear:
    case dxbc::InterpolationMode::Undefined:
    default:
      return "";
  }
}

std::string FormatSemantic(const dxbc::SignatureElement& el) {
  if (IEquals(el.semanticName, "SV_Position")) return el.semanticName;
  if (IEquals(el.semanticName, "SV_Target") ||
      IEquals(el.semanticName, "SV_ClipDistance") ||
      IEquals(el.semanticName, "SV_CullDistance") ||
      IEquals(el.semanticName, "SV_TessFactor") ||
      IEquals(el.semanticName, "SV_InsideTessFactor")) {
    return el.semanticName + std::to_string(el.semanticIndex);
  }
  if (IStartsWith(el.semanticName, "SV_")) {
    return el.semanticName;
  }
  return el.semanticName + std::to_string(el.semanticIndex);
}

ValueType ComponentTypeToValueType(dxbc::RegisterComponentType ct,
                                   dxbc::MinPrecision mp) {
  switch (mp) {
    case dxbc::MinPrecision::Float16:
    case dxbc::MinPrecision::Float2_8:
      return ValueType::Min16Float;
    case dxbc::MinPrecision::Sint16:
      return ValueType::Min16Int;
    case dxbc::MinPrecision::Uint16:
      return ValueType::Min16Uint;
    default:
      break;
  }
  switch (ct) {
    case dxbc::RegisterComponentType::Uint32:
      return ValueType::Uint32;
    case dxbc::RegisterComponentType::Sint32:
      return ValueType::Sint32;
    case dxbc::RegisterComponentType::Float32:
    default:
      return ValueType::Float32;
  }
}

const SigField* SignatureLayout::FindInput(uint32_t reg, uint8_t lane) const {
  const uint8_t bit = static_cast<uint8_t>(1u << (lane & 3u));
  for (const auto& f : inputs) {
    if (f.reg == reg && (f.mask & bit) != 0) return &f;
  }
  return nullptr;
}

const SigField* SignatureLayout::FindOutput(uint32_t reg, uint8_t lane) const {
  const uint8_t bit = static_cast<uint8_t>(1u << (lane & 3u));
  for (const auto& f : outputs) {
    if (f.reg == reg && (f.mask & bit) != 0) return &f;
  }
  return nullptr;
}

const SigField* SignatureLayout::FindOutputBySysVal(
    dxbc::SystemValue sv) const {
  for (const auto& f : outputs) {
    if (f.sysVal == sv) return &f;
  }
  return nullptr;
}

std::string UpperCopy(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return out;
}

bool IsHlslKeywordOrReserved(std::string_view name) {
  static constexpr std::string_view kReserved[] = {
      "o",        "v",        "in",        "out",      "inout",    "uniform",
      "static",   "const",    "extern",    "shared",   "volatile", "inline",
      "if",       "else",     "for",       "while",    "do",       "switch",
      "case",     "default",  "break",     "continue", "return",   "discard",
      "struct",   "cbuffer",  "tbuffer",   "void",     "bool",     "int",
      "uint",     "dword",    "half",      "float",    "double",   "min16float",
      "min16int", "min16uint","true",      "false",    "matrix",   "vector",
      "texture",  "sampler",  "register",  "packoffset","point",   "line",
      "triangle", "linear",   "centroid",  "sample",   "noperspective",
      "nointerpolation",
  };
  for (std::string_view kw : kReserved) {
    if (IEquals(name, kw)) return true;
  }
  return false;
}

std::string MakeSemanticFieldName(const dxbc::SignatureElement& el,
                                  const char* prefix, size_t fallbackIdx,
                                  bool includeZeroIndex,
                                  std::unordered_set<std::string>& usedNames) {
  std::string base;
  if (IEquals(el.semanticName, "SV_Position")) {
    base = std::string(prefix) + "pos";
  } else if (IEquals(el.semanticName, "SV_IsFrontFace")) {
    base = std::string(prefix) + "frontFace";
  } else if (IEquals(el.semanticName, "SV_Target")) {
    base = std::string(prefix) + "target" + std::to_string(el.semanticIndex);
  } else if (IEquals(el.semanticName, "SV_ClipDistance")) {
    base = std::string(prefix) + "clip" + std::to_string(el.semanticIndex);
  } else if (IEquals(el.semanticName, "SV_CullDistance")) {
    base = std::string(prefix) + "cull" + std::to_string(el.semanticIndex);
  } else if (IEquals(el.semanticName, "SV_VertexID")) {
    base = std::string(prefix) + "vertexId";
  } else if (IEquals(el.semanticName, "SV_InstanceID")) {
    base = std::string(prefix) + "instanceId";
  } else if (IEquals(el.semanticName, "SV_PrimitiveID")) {
    base = std::string(prefix) + "primId";
  } else if (IEquals(el.semanticName, "SV_SampleIndex")) {
    base = std::string(prefix) + "sampleIdx";
  } else if (IEquals(el.semanticName, "SV_RenderTargetArrayIndex")) {
    base = std::string(prefix) + "rtIndex";
  } else if (IEquals(el.semanticName, "SV_ViewportArrayIndex")) {
    base = std::string(prefix) + "vpIndex";
  } else if (IEquals(el.semanticName, "SV_Coverage")) {
    base = std::string(prefix) + "coverage";
  } else if (IEquals(el.semanticName, "SV_InnerCoverage")) {
    base = std::string(prefix) + "innerCoverage";
  } else {
    base = prefix;
    for (char ch : el.semanticName) {
      if (base.size() >= 30) break;
      const unsigned char uc = static_cast<unsigned char>(ch);
      base.push_back(std::isalnum(uc) ? static_cast<char>(std::tolower(uc)) : '_');
    }
    if (base.size() == std::string_view(prefix).size()) {
      base += std::to_string(fallbackIdx);
    } else if (el.semanticIndex > 0 || includeZeroIndex) {
      base += std::to_string(el.semanticIndex);
    }
  }
  if (prefix[0] == '\0' && IsHlslKeywordOrReserved(base)) {
    base = "o_" + base;
  }
  std::string cand = base;
  int suffix = 1;
  while (usedNames.count(cand) > 0) {
    cand = base + "_" + std::to_string(suffix++);
  }
  usedNames.insert(cand);
  return cand;
}

SignatureLayout BuildSignatureLayout(
    const dxbc::DecodedShader& shader,
    const std::vector<dxbc::SignatureElement>& isgn,
    const std::vector<dxbc::SignatureElement>& osgn,
    const std::vector<dxbc::SignatureElement>& pcsg,
    Mode mode,
    const ShaderLayout* resLayout) {
  SignatureLayout layout;
  const bool isPs = (shader.stage == dxbc::ShaderStage::Pixel);
  std::unordered_set<std::string> usedFieldNames;
  if (mode == Mode::Readable && resLayout) {
    for (const auto& c : resLayout->cbuffers) {
      usedFieldNames.insert(c.name);
      for (const auto& nv : c.namedVars) usedFieldNames.insert(nv.name);
    }
    for (const auto& s : resLayout->srvs) usedFieldNames.insert(s.name);
    for (const auto& u : resLayout->uavs) usedFieldNames.insert(u.name);
    for (const auto& s : resLayout->samplers) usedFieldNames.insert(s.name);
    for (const auto& g : resLayout->tgsm) usedFieldNames.insert(g.name);
  }

  // Inputs
  {
    auto sorted = isgn;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) {
                       const bool ap = a.reg == 0xFFFFFFFFu;
                       const bool bp = b.reg == 0xFFFFFFFFu;
                       if (ap != bp) return !ap;
                       if (a.stream != b.stream) return a.stream < b.stream;
                       if (a.reg != b.reg) return a.reg < b.reg;
                       return LowestBit(a.mask) < LowestBit(b.mask);
                     });
    std::map<std::string, uint32_t> inSemCounts;
    for (const auto& el : sorted) inSemCounts[UpperCopy(el.semanticName)]++;
    const auto sepPair =
        isPs ? ComputeSeparateFields(sorted)
             : std::pair<std::set<size_t>, std::set<size_t>>{};
    const auto& sep = sepPair.first;

    for (size_t i = 0; i < sorted.size(); ++i) {
      const auto& el = sorted[i];
      SigField f;
      f.reg = el.reg;
      f.stream = el.stream;
      f.mask = el.mask;
      f.firstLane = LowestBit(el.mask);
      f.laneCount = PopCount4(el.mask);
      f.sysVal = el.systemValue;
      f.semantic = FormatSemantic(el);
      f.type = ComponentTypeToValueType(el.componentType, el.minPrecision);
      f.isScalarSysVal = IsScalarSysVal(el.systemValue) ||
                         IEquals(el.semanticName, "SV_Coverage") ||
                         IEquals(el.semanticName, "SV_InnerCoverage") ||
                         IEquals(el.semanticName, "SV_IsFrontFace") ||
                         IEquals(el.semanticName, "SV_SampleIndex") ||
                         IEquals(el.semanticName, "SV_PrimitiveID") ||
                         IEquals(el.semanticName, "SV_VertexID") ||
                         IEquals(el.semanticName, "SV_InstanceID");
      if (el.systemValue == dxbc::SystemValue::IsFrontFace ||
          IEquals(el.semanticName, "SV_IsFrontFace")) {
        f.type = ValueType::Uint32;
      }
      if (IEquals(el.semanticName, "SV_Coverage") ||
          IEquals(el.semanticName, "SV_InnerCoverage") ||
          IEquals(el.semanticName, "SV_SampleIndex") ||
          IEquals(el.semanticName, "SV_PrimitiveID") ||
          IEquals(el.semanticName, "SV_ViewportArrayIndex") ||
          IEquals(el.semanticName, "SV_RenderTargetArrayIndex")) {
        f.type = ValueType::Uint32;
        if (IEquals(el.semanticName, "SV_Coverage")) {
          f.sysVal = dxbc::SystemValue::Coverage;
        } else if (IEquals(el.semanticName, "SV_InnerCoverage")) {
          f.sysVal = dxbc::SystemValue::InnerCoverage;
        } else if (IEquals(el.semanticName, "SV_ViewportArrayIndex")) {
          f.sysVal = dxbc::SystemValue::ViewportArrayIndex;
        } else if (IEquals(el.semanticName, "SV_RenderTargetArrayIndex")) {
          f.sysVal = dxbc::SystemValue::RenderTargetArrayIndex;
        }
      }
      if (isPs) {
        f.interp = FindInputInterp(shader, el.reg);
        f.isPostInterpSysVal =
            IsPostInterpPsSysVal(f.sysVal) ||
            IEquals(el.semanticName, "SV_Coverage") ||
            IEquals(el.semanticName, "SV_InnerCoverage");
        f.isArray1 = sep.count(i) > 0 && !f.isPostInterpSysVal;
      }
      f.fieldName = (mode == Mode::Readable)
                        ? MakeSemanticFieldName(
                              el, "v_", i,
                              inSemCounts[UpperCopy(el.semanticName)] > 1,
                              usedFieldNames)
                        : ("v" + std::to_string(i));
      layout.inputs.push_back(std::move(f));
    }

    // Ensure regular PS interpolants appear before rasterizer-generated sysvals.
    if (isPs) {
      std::stable_sort(layout.inputs.begin(), layout.inputs.end(),
                       [](const auto& a, const auto& b) {
                         return a.isPostInterpSysVal < b.isPostInterpSysVal;
                       });
    }
  }

  // Outputs
  {
    auto sorted = osgn;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) {
                       const bool ap = a.reg == 0xFFFFFFFFu;
                       const bool bp = b.reg == 0xFFFFFFFFu;
                       if (ap != bp) return !ap;
                       if (a.stream != b.stream) return a.stream < b.stream;
                       if (a.reg != b.reg) return a.reg < b.reg;
                       return LowestBit(a.mask) < LowestBit(b.mask);
                     });
    const bool separateOut =
        (shader.stage == dxbc::ShaderStage::Vertex ||
         shader.stage == dxbc::ShaderStage::Geometry ||
         shader.stage == dxbc::ShaderStage::Domain);
    const auto sepPair =
        separateOut ? ComputeSeparateFields(sorted)
                    : std::pair<std::set<size_t>, std::set<size_t>>{};
    const auto& sep = sepPair.first;
    const auto& sepNoInterp = sepPair.second;

    std::map<std::string, uint32_t> outSemCounts;
    for (const auto& el : sorted) outSemCounts[UpperCopy(el.semanticName)]++;
    std::unordered_set<std::string> usedOutStructNames;
    const bool singleLocalOut =
        (mode == Mode::Readable && sorted.size() == 1 &&
         (shader.stage == dxbc::ShaderStage::Vertex ||
          shader.stage == dxbc::ShaderStage::Pixel));

    for (size_t i = 0; i < sorted.size(); ++i) {
      const auto& el = sorted[i];
      SigField f;
      f.reg = el.reg;
      f.stream = el.stream;
      f.mask = el.mask;
      f.firstLane = LowestBit(el.mask);
      f.laneCount = PopCount4(el.mask);
      f.sysVal = el.systemValue;
      f.semantic = FormatSemantic(el);
      f.type = ComponentTypeToValueType(el.componentType, el.minPrecision);
      f.isArray1 = sep.count(i) > 0;
      if (sepNoInterp.count(i) > 0) {
        f.interp = dxbc::InterpolationMode::Constant;
      }
      f.isScalarSysVal = IsScalarSysVal(el.systemValue) ||
                         IEquals(el.semanticName, "SV_Depth") ||
                         IEquals(el.semanticName, "SV_DepthGreaterEqual") ||
                         IEquals(el.semanticName, "SV_DepthLessEqual") ||
                         IEquals(el.semanticName, "SV_Coverage") ||
                         IEquals(el.semanticName, "SV_StencilRef");
      if (IEquals(el.semanticName, "SV_Depth")) {
        f.sysVal = dxbc::SystemValue::Depth;
        f.fieldName = "oDepth";
        f.type = ValueType::Float32;
        layout.hasOutputDepth = true;
        layout.outputDepthType = dxbc::OperandType::OutputDepth;
      } else if (IEquals(el.semanticName, "SV_DepthGreaterEqual")) {
        f.sysVal = dxbc::SystemValue::DepthGreaterEqual;
        f.fieldName = "oDepthGE";
        f.type = ValueType::Float32;
        layout.hasOutputDepth = true;
        layout.outputDepthType = dxbc::OperandType::OutputDepthGreaterEqual;
      } else if (IEquals(el.semanticName, "SV_DepthLessEqual")) {
        f.sysVal = dxbc::SystemValue::DepthLessEqual;
        f.fieldName = "oDepthLE";
        f.type = ValueType::Float32;
        layout.hasOutputDepth = true;
        layout.outputDepthType = dxbc::OperandType::OutputDepthLessEqual;
      } else if (IEquals(el.semanticName, "SV_Coverage")) {
        f.sysVal = dxbc::SystemValue::Coverage;
        f.fieldName = "oMask";
        f.type = ValueType::Uint32;
        layout.hasOutputCoverage = true;
      } else if (IEquals(el.semanticName, "SV_StencilRef")) {
        f.sysVal = dxbc::SystemValue::StencilRef;
        f.fieldName = "oStencilRef";
        f.type = ValueType::Uint32;
        layout.hasOutputStencilRef = true;
      } else if (singleLocalOut) {
        std::string cand = "o0";
        int suffix = 1;
        while (usedFieldNames.count(cand) > 0) {
          cand = "o0_" + std::to_string(suffix++);
        }
        usedFieldNames.insert(cand);
        f.fieldName = std::move(cand);
      } else {
        f.fieldName = (mode == Mode::Readable)
                          ? MakeSemanticFieldName(
                                el, "", i,
                                outSemCounts[UpperCopy(el.semanticName)] > 1,
                                usedOutStructNames)
                          : ("o" + std::to_string(i));
      }
      layout.outputs.push_back(std::move(f));
    }
  }

  // Patch constants (for HS/DS PCSG/PSG1)
  if (!pcsg.empty()) {
    auto sorted = pcsg;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) {
                       if (a.reg != b.reg) return a.reg < b.reg;
                       return LowestBit(a.mask) < LowestBit(b.mask);
                     });
    std::vector<dxbc::SignatureElement> userPatches;
    for (const auto& el : sorted) {
      if (el.systemValue == dxbc::SystemValue::Undefined &&
          !IStartsWith(el.semanticName, "SV_")) {
        userPatches.push_back(el);
      }
    }
    const auto sepPair = ComputeSeparateFields(userPatches);
    std::set<size_t> sepPC = sepPair.first;
    // SeparatePatchConstants: prevent user patch constants from packing into
    // SV_TessFactor / SV_InsideTessFactor registers!
    for (size_t i = 0; i < userPatches.size(); ++i) {
      const auto& p = userPatches[i];
      if (p.mask == 0xFu || (p.mask & 1u) == 0) continue;
      bool sharesReg = false;
      for (const auto& other : sorted) {
        if (other.reg == p.reg &&
            (other.semanticName != p.semanticName ||
             other.semanticIndex != p.semanticIndex ||
             other.mask != p.mask)) {
          sharesReg = true;
          break;
        }
      }
      if (!sharesReg) sepPC.insert(i);
    }

    size_t userIdx = 0;
    for (size_t i = 0; i < sorted.size(); ++i) {
      const auto& el = sorted[i];
      SigField f;
      f.reg = el.reg;
      f.stream = el.stream;
      f.mask = el.mask;
      f.firstLane = LowestBit(el.mask);
      f.laneCount = PopCount4(el.mask);
      f.sysVal = el.systemValue;
      f.semantic = FormatSemantic(el);
      f.type = ComponentTypeToValueType(el.componentType, el.minPrecision);
      f.fieldName = "pc" + std::to_string(i);
      if (el.systemValue == dxbc::SystemValue::Undefined &&
          !IStartsWith(el.semanticName, "SV_")) {
        f.isArray1 = sepPC.count(userIdx) > 0;
        ++userIdx;
      }
      layout.patchConstants.push_back(std::move(f));
    }
  }
  return layout;
}

}  // namespace dxbc2hlsl::analysis

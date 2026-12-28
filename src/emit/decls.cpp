// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <sstream>
#include <unordered_set>

namespace dxbc2hlsl::emit {

namespace {

std::string RegisterDecl(char prefix, uint32_t slot, uint32_t space,
                         uint32_t lower, uint32_t upper, bool isSm51) {
  std::string s = " : register(";
  s.push_back(prefix);
  s += std::to_string(isSm51 ? lower : slot);
  if (isSm51 && space > 0) {
    s += ", space" + std::to_string(space);
  }
  s.push_back(')');
  (void)upper;
  return s;
}

std::string ArraySuffix(uint32_t lower, uint32_t upper, bool isSm51) {
  if (!isSm51 || upper == lower) return "";
  if (upper == 0xFFFFFFFFu) return "[]";
  return "[" + std::to_string(upper - lower + 1u) + "]";
}

std::string TextureElemType(dxbc::ReturnType rt) {
  switch (rt) {
    case dxbc::ReturnType::Uint:
      return "uint4";
    case dxbc::ReturnType::Sint:
      return "int4";
    default:
      return "float4";
  }
}

std::string SrvTypeName(const analysis::SrvLayout& s) {
  if (s.isRaw) return "ByteAddressBuffer";
  if (s.isStructured) return "StructuredBuffer<" + s.elemTypeName + ">";
  const std::string elem = TextureElemType(s.returnType);
  switch (s.dim) {
    case dxbc::ResourceDim::Buffer:
      return "Buffer<" + elem + ">";
    case dxbc::ResourceDim::Texture1D:
      return "Texture1D<" + elem + ">";
    case dxbc::ResourceDim::Texture1DArray:
      return "Texture1DArray<" + elem + ">";
    case dxbc::ResourceDim::Texture2D:
      return "Texture2D<" + elem + ">";
    case dxbc::ResourceDim::Texture2DArray:
      return "Texture2DArray<" + elem + ">";
    case dxbc::ResourceDim::Texture2DMS:
      return "Texture2DMS<" + elem + ", " +
             std::to_string(s.sampleCount ? s.sampleCount : 4u) + ">";
    case dxbc::ResourceDim::Texture2DMSArray:
      return "Texture2DMSArray<" + elem + ", " +
             std::to_string(s.sampleCount ? s.sampleCount : 4u) + ">";
    case dxbc::ResourceDim::Texture3D:
      return "Texture3D<" + elem + ">";
    case dxbc::ResourceDim::TextureCube:
      return "TextureCube<" + elem + ">";
    case dxbc::ResourceDim::TextureCubeArray:
      return "TextureCubeArray<" + elem + ">";
    default:
      return "Texture2D<" + elem + ">";
  }
}

std::string UavTypeName(const analysis::UavLayout& u) {
  const std::string prefix = u.isRov ? "RasterizerOrdered" : "RW";
  if (u.isRaw) return prefix + "ByteAddressBuffer";
  // Always use RWStructuredBuffer for Append/Consume/Counter so both
  // IncrementCounter()/DecrementCounter() AND direct [idx] access compile cleanly!
  if (u.isStructured) return prefix + "StructuredBuffer<" + u.elemTypeName + ">";
  std::string elem = TextureElemType(u.returnType);
  if (u.isScalar) {
    if (u.hasSignedAtomic || u.returnType == dxbc::ReturnType::Sint) {
      elem = "int";
    } else {
      elem = "uint";
    }
  }
  switch (u.dim) {
    case dxbc::ResourceDim::Buffer:
      return prefix + "Buffer<" + elem + ">";
    case dxbc::ResourceDim::Texture1D:
      return prefix + "Texture1D<" + elem + ">";
    case dxbc::ResourceDim::Texture1DArray:
      return prefix + "Texture1DArray<" + elem + ">";
    case dxbc::ResourceDim::Texture2D:
      return prefix + "Texture2D<" + elem + ">";
    case dxbc::ResourceDim::Texture2DArray:
      return prefix + "Texture2DArray<" + elem + ">";
    case dxbc::ResourceDim::Texture3D:
      return prefix + "Texture3D<" + elem + ">";
    default:
      return prefix + "Texture2D<" + elem + ">";
  }
}

std::string FormatSigType(const analysis::SigField& f) {
  if (f.sysVal == dxbc::SystemValue::IsFrontFace) return "bool";
  if (f.isScalarSysVal || f.laneCount == 1) return ScalarTypeName(f.type);
  return VectorTypeName(f.type, f.laneCount);
}

bool HasSysValInput(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& phase : shader.phases) {
    for (const auto& d : phase.decls) {
      if (d.numOperands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

std::string HexU32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%xu", v);
  return buf;
}

}  // namespace

void EmitTempDecls(EmitContext& ctx, std::string& out, const char* prefix,
                   const char* indentStr) {
  const auto& pt = ctx.PhaseTypes();
  static constexpr StorageBank kBanks[7] = {
      StorageBank::Float32,    StorageBank::Uint32,     StorageBank::Sint32,
      StorageBank::Bool,       StorageBank::Min16Float, StorageBank::Min16Int,
      StorageBank::Min16Uint};
  for (uint32_t r = 0; r < pt.tempBankUsed.size(); ++r) {
    if (ctx.mode == Mode::Readable) continue;
    for (StorageBank b : kBanks) {
      if (!pt.IsTempBankUsed(r, b)) continue;
      std::string decl = indentStr;
      decl += prefix;
      if (pt.IsTempBankPrecise(r, b)) decl += "precise ";
      const std::string vt = VectorTypeName(BankToValueType(b), 4);
      decl += vt + " " + TempName(r, b) + " = (" + vt + ")0;\n";
      out += decl;
    }
  }
  if (ctx.mode == Mode::Readable) {
    constexpr size_t kPerLine = 8;
    for (StorageBank b : kBanks) {
      const std::string vt = VectorTypeName(BankToValueType(b), 4);
      const char* zero = (b == StorageBank::Bool) ? "false" : "0";
      auto emitGroup = [&](bool wantPrecise) {
        std::vector<std::string> names;
        for (uint32_t r = 0; r < pt.tempBankUsed.size(); ++r) {
          if (!pt.IsTempBankUsed(r, b)) continue;
          if (pt.IsTempBankPrecise(r, b) != wantPrecise) continue;
          names.push_back(TempName(r, b));
        }
        for (size_t i = 0; i < names.size(); i += kPerLine) {
          out += indentStr;
          out += prefix;
          if (wantPrecise) out += "precise ";
          out += vt + " ";
          const size_t end = std::min(names.size(), i + kPerLine);
          for (size_t j = i; j < end; ++j) {
            if (j > i) out += ", ";
            out += names[j] + " = " + zero;
          }
          out += ";\n";
        }
      };
      emitGroup(false);
      emitGroup(true);
    }
  }
  for (const auto& xt : ctx.layout.indexableTemps) {
    if (xt.phaseIdx != ctx.phaseIdx) continue;
    const std::string t =
        VectorTypeName(xt.storageType, static_cast<uint8_t>(xt.components));
    out += std::string(indentStr) + prefix + t + " x" +
           std::to_string(xt.reg) + "[" + std::to_string(xt.count) +
           "] = (" + t + "[" + std::to_string(xt.count) + "])0;\n";
  }
}

void EmitResourceDeclsOnly(EmitContext& ctx, std::string& out) {
  const bool isSm51 = ctx.shader.IsSm51();

  // 0. Optional debug metadata header from SDBG/SPDB when requested
  if (ctx.emitDebugNames && (ctx.mode == Mode::Readable || ctx.emitComments) &&
      ctx.debugInfo && ctx.debugInfo->valid) {
    bool emittedHeader = false;
    if (!ctx.debugInfo->sourceFile.empty()) {
      out += "// Source: " + ctx.debugInfo->sourceFile + "\n";
      emittedHeader = true;
    }
    if (!ctx.debugInfo->entryPoint.empty()) {
      out += "// Entry: " + ctx.debugInfo->entryPoint;
      if (!ctx.debugInfo->profile.empty()) {
        out += " (" + ctx.debugInfo->profile + ")";
      }
      out.push_back('\n');
      emittedHeader = true;
    }
    if (!ctx.debugInfo->compilerInfo.empty()) {
      out += "// Compiler: " + ctx.debugInfo->compilerInfo + "\n";
      emittedHeader = true;
    }
    if (emittedHeader) out.push_back('\n');
  }

  // 1. Conditional helper macros/functions (ONLY emitted if used!)
  if (ctx.needAsFloatBits) {
    out += "#define asfloatbits(value) asfloat((asuint(value) * 3u) * 0xaaaaaaabu)\n";
  }
  if (ctx.needUmulHi) {
    out +=
        "uint dxbc_umul_hi(uint a, uint b) {\n"
        "  uint a0 = a & 0xffffu, a1 = a >> 16;\n"
        "  uint b0 = b & 0xffffu, b1 = b >> 16;\n"
        "  uint t = a1 * b0 + ((a0 * b0) >> 16);\n"
        "  return a1 * b1 + (t >> 16) + (((a0 * b1) + (t & 0xffffu)) >> 16);\n"
        "}\n";
  }
  if (ctx.needImulHi) {
    out +=
        "int dxbc_imul_hi(int a, int b) {\n"
        "  uint a0 = (uint)a & 0xffffu, a1 = (uint)a >> 16;\n"
        "  uint b0 = (uint)b & 0xffffu, b1 = (uint)b >> 16;\n"
        "  uint t = a1 * b0 + ((a0 * b0) >> 16);\n"
        "  uint hi = a1 * b1 + (t >> 16) + (((a0 * b1) + (t & 0xffffu)) >> 16);\n"
        "  if (a < 0) hi -= (uint)b;\n"
        "  if (b < 0) hi -= (uint)a;\n"
        "  return (int)hi;\n"
        "}\n";
  }
  if (ctx.needBfi) {
    out +=
        "uint dxbc_bfi(uint w, uint o, uint src, uint dst) {\n"
        "  uint wm = w & 31u;\n"
        "  uint om = o & 31u;\n"
        "  uint mask = wm == 0u ? 0u : ((0xffffffffu >> (32u - wm)) << om);\n"
        "  return ((src << om) & mask) | (dst & ~mask);\n"
        "}\n";
  }
  if (ctx.needUbfe) {
    out +=
        "uint dxbc_ubfe(uint w, uint o, uint src) {\n"
        "  uint wm = w & 31u;\n"
        "  uint om = o & 31u;\n"
        "  if (wm == 0u) return 0u;\n"
        "  uint r = src << (32u - wm - om);\n"
        "  return r >> (32u - wm);\n"
        "}\n";
  }
  if (ctx.needIbfe) {
    out +=
        "int dxbc_ibfe(uint w, uint o, int src) {\n"
        "  uint wm = w & 31u;\n"
        "  uint om = o & 31u;\n"
        "  if (wm == 0u) return 0;\n"
        "  int r = src << (32u - wm - om);\n"
        "  return r >> (32u - wm);\n"
        "}\n";
  }
  if (ctx.needFirstBitHi) {
    out +=
        "int dxbc_firstbit_hi(uint x) {\n"
        "  return x == 0u ? -1 : (31 - firstbithigh(x));\n"
        "}\n";
  }
  if (ctx.needFirstBitSHi) {
    out +=
        "int dxbc_firstbit_shi(int x) {\n"
        "  return (x == 0 || x == -1) ? -1 : (31 - firstbithigh(x));\n"
        "}\n";
  }
  if (ctx.needAsFloatBits || ctx.needUmulHi || ctx.needImulHi || ctx.needBfi ||
      ctx.needUbfe || ctx.needIbfe || ctx.needFirstBitHi ||
      ctx.needFirstBitSHi) {
    out.push_back('\n');
  }

  auto ensureBlankLine = [](std::string& s) {
    if (!s.empty() && !s.ends_with("\n\n")) s.push_back('\n');
  };

  // 2. Structured buffer element structs
  bool anyElemStruct = false;
  for (const auto& s : ctx.layout.srvs) {
    if (!s.isStructured) continue;
    anyElemStruct = true;
    const uint32_t dwords = std::max(1u, (s.stride + 3u) / 4u);
    out += "struct " + s.elemTypeName + " {\n  uint d[" +
           std::to_string(dwords) + "];\n};\n";
  }
  for (const auto& u : ctx.layout.uavs) {
    if (!u.isStructured) continue;
    anyElemStruct = true;
    const uint32_t dwords = std::max(1u, (u.stride + 3u) / 4u);
    if (u.hasSignedAtomic) {
      out += "struct " + u.elemTypeName + " {\n";
      for (uint32_t d = 0; d < dwords; ++d) {
        const bool isInt =
            d < u.signedDwordSlots.size() && u.signedDwordSlots[d];
        out += "  " + std::string(isInt ? "int" : "uint") + " f" +
               std::to_string(d) + ";\n";
      }
      out += "};\n";
    } else {
      out += "struct " + u.elemTypeName + " {\n  uint d[" +
             std::to_string(dwords) + "];\n};\n";
    }
  }
  if (anyElemStruct) ensureBlankLine(out);

  // 3. Constant buffers (hoisted structs paired directly above first using
  //    cbuffer; named packoffset members in Mode::Readable; raw float4 array
  //    with in-cbuffer RDEF layout comment placed before the array otherwise)
  std::unordered_set<std::string> emittedHoistedStructs;
  for (const auto& cb : ctx.layout.cbuffers) {
    ensureBlankLine(out);
    if (isSm51 && cb.upperBound != cb.lowerBound) {
      out += "struct " + cb.name + "_t {\n  float4 d[" +
             std::to_string(cb.vec4Size) + "];\n};\n";
      out += "ConstantBuffer<" + cb.name + "_t> " + cb.name +
             ArraySuffix(cb.lowerBound, cb.upperBound, true) +
             RegisterDecl('b', cb.bindSlot, cb.space, cb.lowerBound,
                          cb.upperBound, true) +
             ";\n";
    } else if (ctx.mode == Mode::Readable && cb.canUseNamedMembers) {
      for (const auto& item : cb.declItems) {
        if (!item.isStruct ||
            emittedHoistedStructs.count(item.structTypeName) > 0) {
          continue;
        }
        for (const auto& st : ctx.layout.hoistedCBufferStructs) {
          if (st.typeName == item.structTypeName) {
            emittedHoistedStructs.insert(st.typeName);
            out += "struct " + st.typeName + " {\n";
            for (const auto& f : st.fields) {
              out += "  " + VectorTypeName(f.type, f.cols) + " " + f.name;
              if (f.arrayLen > 0) {
                out += "[" + std::to_string(f.arrayLen) + "]";
              }
              out += ";\n";
            }
            out += "};\n";
            break;
          }
        }
      }
      const std::string& blkName =
          cb.declBufferName.empty() ? cb.name : cb.declBufferName;
      out += "cbuffer " + blkName +
             RegisterDecl('b', cb.bindSlot, cb.space, cb.lowerBound,
                          cb.upperBound, isSm51) +
             " {\n";
      for (const auto& item : cb.declItems) {
        const uint32_t row = item.startOffset / 16u;
        const uint8_t comp =
            static_cast<uint8_t>((item.startOffset % 16u) / 4u);
        if (item.isStruct) {
          out += "  " + item.structTypeName + " " + item.varName;
          if (item.arrayLen > 0) {
            out += "[" + std::to_string(item.arrayLen) + "]";
          }
          out += " : packoffset(c" + std::to_string(row) + ");\n";
        } else {
          out += "  " + VectorTypeName(item.type, item.cols) + " " +
                 item.varName;
          if (item.arrayLen > 0) {
            out += "[" + std::to_string(item.arrayLen) + "]";
          }
          out += " : packoffset(c" + std::to_string(row);
          if (comp > 0) {
            out.push_back('.');
            out.push_back(LaneChar(comp));
          }
          out += ");\n";
        }
      }
      out += "};\n";
    } else {
      out += "cbuffer " + cb.name + "_cb" +
             RegisterDecl('b', cb.bindSlot, cb.space, cb.lowerBound,
                          cb.upperBound, isSm51) +
             " {\n";
      if (ctx.mode == Mode::Readable && cb.rdef && !cb.rdef->vars.empty()) {
        int emitted = 0;
        std::string comment = "  // RDEF layout:\n";
        auto emitVar = [&](auto& self, const dxbc::ReflectionVarType& t,
                           const std::string& path, uint32_t off,
                           int depth) -> void {
          if (depth > 8) return;
          if (!t.members.empty() && t.elements == 0) {
            for (const auto& m : t.members) {
              self(self, m, path.empty() ? m.name : (path + "." + m.name),
                   off + m.offset, depth + 1);
            }
            return;
          }
          comment += "  //   c" + std::to_string(off / 16u);
          const uint32_t comp = (off % 16u) / 4u;
          if (comp > 0) {
            comment.push_back('.');
            comment.push_back(LaneChar(static_cast<uint8_t>(comp)));
          }
          comment += ": " + path;
          if (t.elements > 0) comment += "[" + std::to_string(t.elements) + "]";
          comment.push_back('\n');
          ++emitted;
        };
        for (const auto& v : cb.rdef->vars) {
          emitVar(emitVar, v.type, v.name, v.startOffset, 0);
        }
        if (emitted > 0) out += comment;
      }
      out += "  float4 " + cb.name + "[" + std::to_string(cb.vec4Size) +
             "];\n};\n";
    }
  }

  // 4. Immediate constant buffer
  if (!ctx.shader.icb.empty()) {
    ensureBlankLine(out);
    const std::string t =
        ctx.layout.icbStorageType == ValueType::Uint32 ? "uint4" : "float4";
    out += "static const " + t + " icb[" +
           std::to_string(ctx.shader.icb.size()) + "] = {\n";
    for (size_t i = 0; i < ctx.shader.icb.size(); ++i) {
      const auto& v = ctx.shader.icb[i];
      out += "  " + t + "(";
      for (int c = 0; c < 4; ++c) {
        if (c > 0) out += ", ";
        if (ctx.layout.icbStorageType == ValueType::Uint32) {
          out += HexU32(v[c]);
        } else {
          out += FormatFloat32(v[c], ctx);
        }
      }
      out += "),\n";
    }
    out += "};\n";
  }

  // 5. SRVs, Samplers, UAVs
  if (!ctx.layout.srvs.empty()) {
    ensureBlankLine(out);
    for (const auto& s : ctx.layout.srvs) {
      out += SrvTypeName(s) + " " + s.name +
             ArraySuffix(s.bindSlot, s.upperBound, isSm51) +
             RegisterDecl('t', s.bindSlot, s.space, s.bindSlot, s.upperBound,
                          isSm51) +
             ";\n";
    }
  }
  if (!ctx.layout.samplers.empty()) {
    ensureBlankLine(out);
    for (const auto& s : ctx.layout.samplers) {
      const char* st = (s.mode == dxbc::SamplerMode::Comparison)
                           ? "SamplerComparisonState"
                           : "SamplerState";
      out += std::string(st) + " " + s.name +
             ArraySuffix(s.bindSlot, s.upperBound, isSm51) +
             RegisterDecl('s', s.bindSlot, s.space, s.bindSlot, s.upperBound,
                          isSm51) +
             ";\n";
    }
  }
  if (!ctx.layout.uavs.empty()) {
    ensureBlankLine(out);
    for (const auto& u : ctx.layout.uavs) {
      if (u.globallyCoherent) out += "globallycoherent ";
      out += UavTypeName(u) + " " + u.name +
             ArraySuffix(u.bindSlot, u.upperBound, isSm51) +
             RegisterDecl('u', u.bindSlot, u.space, u.bindSlot, u.upperBound,
                          isSm51) +
             ";\n";
    }
  }

  // 6. TGSM (groupshared)
  if (!ctx.layout.tgsm.empty()) ensureBlankLine(out);
  for (const auto& g : ctx.layout.tgsm) {
    const uint32_t dwords = g.isStructured
                                ? std::max(1u, (g.stride + 3u) / 4u)
                                : std::max(1u, (g.stride * g.count + 3u) / 4u);
    switch (g.mode) {
      case analysis::TgsmMode::StructTypedFields:
        out += "struct " + g.name + "_t {\n";
        for (uint32_t d = 0; d < dwords; ++d) {
          const bool isInt =
              d < g.signedDwordSlots.size() && g.signedDwordSlots[d];
          out += "  " + std::string(isInt ? "int" : "uint") + " f" +
                 std::to_string(d) + ";\n";
        }
        out += "};\n";
        out += "groupshared " + g.name + "_t " + g.name + "[" +
               std::to_string(g.count) + "];\n";
        break;
      case analysis::TgsmMode::StructUintArray:
        out += "struct " + g.name + "_t {\n  uint d[" + std::to_string(dwords) +
               "];\n};\n";
        out += "groupshared " + g.name + "_t " + g.name + "[" +
               std::to_string(g.count) + "];\n";
        break;
      case analysis::TgsmMode::RawMixedStruct:
        out += "struct " + g.name + "_t {\n";
        for (uint32_t d = 0; d < dwords; ++d) {
          const bool isInt =
              d < g.signedDwordSlots.size() && g.signedDwordSlots[d];
          out += "  " + std::string(isInt ? "int" : "uint") + " f" +
                 std::to_string(d) + ";\n";
        }
        out += "};\n";
        out += "groupshared " + g.name + "_t " + g.name + ";\n";
        break;
      case analysis::TgsmMode::RawSintArray:
        out += "groupshared int " + g.name + "[" + std::to_string(dwords) +
               "];\n";
        break;
      case analysis::TgsmMode::RawUintArray:
      default:
        out += "groupshared uint " + g.name + "[" + std::to_string(dwords) +
               "];\n";
        break;
    }
  }

  ensureBlankLine(out);
}

void EmitDecls(EmitContext& ctx, std::string& out) {
  EmitResourceDeclsOnly(ctx, out);

  // 7. Entry point output struct (for VS/PS/DS/etc.)
  const bool isCs = (ctx.shader.stage == dxbc::ShaderStage::Compute);
  const std::string outStruct = OutStructName(ctx.shader.stage);
  if (ctx.returnsStruct && !isCs && !ctx.sigs.outputs.empty()) {
    out += "struct " + outStruct + " {\n";
    for (const auto& f : ctx.sigs.outputs) {
      out += std::string("  ") +
             (f.interp == dxbc::InterpolationMode::Constant ? "nointerpolation " : "") +
             FormatSigType(f) + " " + f.fieldName +
             (f.isArray1 ? "[1]" : "") + " : " + f.semantic + ";\n";
    }
    out += "};\n\n";
  }

  // Emit static globals + subroutine forward decls if the phase has Label/Call.
  if (ctx.hasSubroutines) {
    if (ctx.returnsStruct) out += "static " + outStruct + " o;\n";
    if (!isCs) {
      for (const auto& f : ctx.sigs.inputs) {
        out += "static " + FormatSigType(f) + " " + f.fieldName +
               (f.isArray1 ? "[1]" : "") + ";\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::InputPrimitiveId)) {
        out += "static uint vPrim;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::InputCoverageMask)) {
        out += "static uint vCoverage;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::InnerCoverage)) {
        out += "static uint vInnerCoverage;\n";
      }
    } else {
      if (HasSysValInput(ctx.shader, dxbc::OperandType::InputThreadId)) {
        out += "static uint3 vThreadID;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::InputThreadGroupId)) {
        out += "static uint3 vThreadGroupID;\n";
      }
      if (HasSysValInput(ctx.shader, dxbc::OperandType::InputThreadIdInGroup)) {
        out += "static uint3 vThreadIDInGroup;\n";
      }
      if (HasSysValInput(ctx.shader,
                         dxbc::OperandType::InputThreadIdInGroupFlattened)) {
        out += "static uint vThreadIDInGroupFlattened;\n";
      }
    }
    EmitTempDecls(ctx, out, "static ", "");
    for (const auto& inst : ctx.shader.phases[ctx.phaseIdx].insts) {
      if (inst.opcode == dxbc::Opcode::Label && inst.numOperands > 0) {
        out += "void sub_l" + std::to_string(inst.operands[0].Reg()) + "();\n";
      }
    }
    out.push_back('\n');
    return;
  }

  // 8. Entry point attributes & signature
  if (isCs) {
    out += "[numthreads(" + std::to_string(ctx.shader.threadGroupSize[0]) +
           ", " + std::to_string(ctx.shader.threadGroupSize[1]) + ", " +
           std::to_string(ctx.shader.threadGroupSize[2]) + ")]\n";
  }
  if ((ctx.shader.globalFlags & dxbc::GlobalFlags::kForceEarlyDepthStencil) != 0) {
    out += "[earlydepthstencil]\n";
  }

  std::string sigHeader;
  if (ctx.returnsStruct) {
    sigHeader = outStruct + " main(";
  } else if (ctx.singleReturnOutput) {
    sigHeader = FormatSigType(ctx.sigs.outputs[0]) + " main(";
  } else {
    sigHeader = "void main(";
  }
  out += sigHeader;
  const std::string paramCont = ",\n" + std::string(sigHeader.size(), ' ');

  bool firstParam = true;
  auto addParam = [&](const std::string& p) {
    if (!firstParam) out += paramCont;
    firstParam = false;
    out += p;
  };

  if (!isCs) {
    for (const auto& f : ctx.sigs.inputs) {
      std::string p;
      if (ctx.shader.stage == dxbc::ShaderStage::Pixel &&
          !f.isPostInterpSysVal) {
        p += analysis::InterpolationQualifier(f.interp);
      }
      p += FormatSigType(f) + " " + f.fieldName + (f.isArray1 ? "[1]" : "") +
           ": " + f.semantic;
      addParam(p);
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::InputPrimitiveId) &&
        !ctx.sigs.FindInput(0xFFFFFFFFu, 0)) {
      bool already = false;
      for (const auto& f : ctx.sigs.inputs) {
        if (f.sysVal == dxbc::SystemValue::PrimitiveId) already = true;
      }
      if (!already) addParam("uint vPrim: SV_PrimitiveID");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::InputCoverageMask)) {
      bool already = false;
      for (const auto& f : ctx.sigs.inputs) {
        if (f.sysVal == dxbc::SystemValue::Coverage) already = true;
      }
      if (!already) addParam("uint vCoverage: SV_Coverage");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::InnerCoverage)) {
      bool already = false;
      for (const auto& f : ctx.sigs.inputs) {
        if (f.sysVal == dxbc::SystemValue::InnerCoverage) already = true;
      }
      if (!already) addParam("uint vInnerCoverage: SV_InnerCoverage");
    }
  } else {
    if (HasSysValInput(ctx.shader, dxbc::OperandType::InputThreadId)) {
      addParam("uint3 vThreadID: SV_DispatchThreadID");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::InputThreadGroupId)) {
      addParam("uint3 vThreadGroupID: SV_GroupID");
    }
    if (HasSysValInput(ctx.shader, dxbc::OperandType::InputThreadIdInGroup)) {
      addParam("uint3 vThreadIDInGroup: SV_GroupThreadID");
    }
    if (HasSysValInput(ctx.shader,
                       dxbc::OperandType::InputThreadIdInGroupFlattened)) {
      addParam("uint vThreadIDInGroupFlattened: SV_GroupIndex");
    }
  }
  out += ")";
  if (ctx.singleReturnOutput) {
    out += " : " + ctx.sigs.outputs[0].semantic;
  }
  out += " {\n";

  const size_t localsStart = out.size();
  if (ctx.returnsStruct) {
    out += "  " + outStruct + " o = (" + outStruct + ")0;\n";
  } else if (ctx.singleReturnOutput) {
    const auto& f = ctx.sigs.outputs[0];
    const char* zero = (f.type == ValueType::Bool) ? "false" : "0";
    out += "  " + FormatSigType(f) + " " + f.fieldName + " = " + zero + ";\n";
  }

  // 9. Local typed temp declarations + 10. Indexable temps (xN)
  EmitTempDecls(ctx, out, "", "  ");
  if (ctx.mode == Mode::Readable && out.size() > localsStart &&
      !ctx.body.empty()) {
    out.push_back('\n');
  }
}

}  // namespace dxbc2hlsl::emit

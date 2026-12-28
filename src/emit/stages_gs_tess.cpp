// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>

namespace dxbc2hlsl::emit {

namespace {

std::string SigType(const analysis::SigField& f) {
  if (f.sysVal == dxbc::SystemValue::IsFrontFace) return "bool";
  if (f.isScalarSysVal || f.laneCount == 1) return ScalarTypeName(f.type);
  return VectorTypeName(f.type, f.laneCount);
}

std::string FieldSwiz(const analysis::SigField& f) {
  return MaskSuffix(f.mask);
}

void BuildRegTypeTable(const std::vector<analysis::SigField>& fields,
                       uint32_t& outSlots,
                       std::vector<ValueType>& outTypes) {
  outSlots = 0;
  for (const auto& f : fields) {
    if (f.reg != 0xFFFFFFFFu && f.reg + 1u > outSlots) outSlots = f.reg + 1u;
  }
  outTypes.assign(outSlots, ValueType::Float32);
  for (const auto& f : fields) {
    if (f.reg == 0xFFFFFFFFu) continue;
    if (f.type == ValueType::Uint32 || f.type == ValueType::Sint32 ||
        f.type == ValueType::Min16Uint || f.type == ValueType::Min16Int) {
      outTypes[f.reg] = ValueType::Uint32;
    }
  }
}

std::string EmitStructDecl(const char* name,
                           const std::vector<analysis::SigField>& fields,
                           uint32_t streamFilter = 0xFFFFFFFFu) {
  std::string out = std::string("struct ") + name + " {\n";
  for (const auto& f : fields) {
    if (streamFilter != 0xFFFFFFFFu && f.stream != streamFilter) continue;
    out += std::string("  ") +
           (f.interp == dxbc::InterpolationMode::Constant ? "nointerpolation " : "") +
           SigType(f) + " " + f.fieldName + (f.isArray1 ? "[1]" : "") +
           " : " + f.semantic + ";\n";
  }
  out += "};\n\n";
  return out;
}

bool PhaseUsesOperandType(const dxbc::Phase& phase, dxbc::OperandType t) {
  for (const auto& d : phase.decls) {
    if (d.numOperands > 0 && d.operands[0].type == t) return true;
  }
  for (const auto& inst : phase.insts) {
    for (uint32_t i = 0; i < inst.numOperands; ++i) {
      if (inst.operands[i].type == t) return true;
    }
  }
  return false;
}

bool PhaseHasRetC(const dxbc::Phase& phase) {
  for (const auto& inst : phase.insts) {
    if (inst.opcode == dxbc::Opcode::RetC) return true;
  }
  return false;
}

const char* GsInputPrimStr(dxbc::GsPrimitive p, uint32_t& outCount) {
  switch (p) {
    case dxbc::GsPrimitive::Point:       outCount = 1; return "point";
    case dxbc::GsPrimitive::Line:        outCount = 2; return "line";
    case dxbc::GsPrimitive::Triangle:    outCount = 3; return "triangle";
    case dxbc::GsPrimitive::LineAdj:     outCount = 4; return "lineadj";
    case dxbc::GsPrimitive::TriangleAdj: outCount = 6; return "triangleadj";
    default:                             outCount = 1; return "point";
  }
}

const char* GsOutputStreamType(dxbc::GsPrimitiveTopology topo) {
  switch (topo) {
    case dxbc::GsPrimitiveTopology::PointList:     return "PointStream";
    case dxbc::GsPrimitiveTopology::LineStrip:
    case dxbc::GsPrimitiveTopology::LineList:      return "LineStream";
    case dxbc::GsPrimitiveTopology::TriangleStrip:
    case dxbc::GsPrimitiveTopology::TriangleList:
    default:                                       return "TriangleStream";
  }
}

const char* TessDomainStr(dxbc::TessDomain d, uint32_t& outEdgeCount,
                          uint32_t& outInsideCount, uint32_t& outDomainDim) {
  switch (d) {
    case dxbc::TessDomain::Isoline:
      outEdgeCount = 2; outInsideCount = 0; outDomainDim = 2; return "isoline";
    case dxbc::TessDomain::Quad:
      outEdgeCount = 4; outInsideCount = 2; outDomainDim = 2; return "quad";
    case dxbc::TessDomain::Tri:
    default:
      outEdgeCount = 3; outInsideCount = 1; outDomainDim = 3; return "tri";
  }
}

const char* TessPartitionStr(dxbc::TessPartitioning p) {
  switch (p) {
    case dxbc::TessPartitioning::Pow2:           return "pow2";
    case dxbc::TessPartitioning::FractionalOdd:  return "fractional_odd";
    case dxbc::TessPartitioning::FractionalEven: return "fractional_even";
    case dxbc::TessPartitioning::Integer:
    default:                                     return "integer";
  }
}

const char* TessOutPrimStr(dxbc::TessOutputPrimitive p) {
  switch (p) {
    case dxbc::TessOutputPrimitive::Point:       return "point";
    case dxbc::TessOutputPrimitive::Line:        return "line";
    case dxbc::TessOutputPrimitive::TriangleCcw: return "triangle_ccw";
    case dxbc::TessOutputPrimitive::TriangleCw:
    default:                                     return "triangle_cw";
  }
}

void ClassifyPatchConstants(
    const std::vector<analysis::SigField>& all,
    std::vector<analysis::SigField>& edges,
    std::vector<analysis::SigField>& inside,
    std::vector<analysis::SigField>& user) {
  for (const auto& f : all) {
    if (f.sysVal == dxbc::SystemValue::FinalQuadEdgeTessFactor ||
        f.sysVal == dxbc::SystemValue::FinalTriEdgeTessFactor ||
        f.sysVal == dxbc::SystemValue::FinalLineDetailTessFactor ||
        f.sysVal == dxbc::SystemValue::FinalLineDensityTessFactor ||
        f.semantic.starts_with("SV_TessFactor")) {
      edges.push_back(f);
    } else if (f.sysVal == dxbc::SystemValue::FinalQuadInsideTessFactor ||
               f.sysVal == dxbc::SystemValue::FinalTriInsideTessFactor ||
               f.semantic.starts_with("SV_InsideTessFactor")) {
      inside.push_back(f);
    } else {
      user.push_back(f);
    }
  }
}

std::string EmitPatchStruct(
    const char* name,
    const std::vector<analysis::SigField>& edges,
    const std::vector<analysis::SigField>& inside,
    const std::vector<analysis::SigField>& user) {
  std::string out = std::string("struct ") + name + " {\n";
  if (!edges.empty()) {
    out += "  float edges[" + std::to_string(edges.size()) + "] : SV_TessFactor;\n";
  }
  if (inside.size() == 1) {
    out += "  float inside : SV_InsideTessFactor;\n";
  } else if (inside.size() > 1) {
    out += "  float inside[" + std::to_string(inside.size()) + "] : SV_InsideTessFactor;\n";
  }
  for (const auto& u : user) {
    out += "  " + SigType(u) + " " + u.fieldName + (u.isArray1 ? "[1]" : "") +
           " : " + u.semantic + ";\n";
  }
  out += "};\n\n";
  return out;
}

void EmitUnpackArray(const char* dstArr, const char* idxVar, uint32_t slots,
                     const std::vector<ValueType>& regTypes,
                     const std::vector<analysis::SigField>& fields,
                     const char* srcElem, std::string& out) {
  if (slots == 0) return;
  for (uint32_t r = 0; r < slots; ++r) {
    const std::string vt = VectorTypeName(regTypes[r], 4);
    out += std::string("    ") + dstArr + "[" + idxVar + "][" + std::to_string(r) + "] = (" + vt + ")0;\n";
  }
  for (const auto& f : fields) {
    if (f.reg == 0xFFFFFFFFu) continue;
    const ValueType rt = regTypes[f.reg];
    std::string val = std::string(srcElem) + "." + f.fieldName + (f.isArray1 ? "[0]" : "");
    if (rt != f.type) {
      if (rt == ValueType::Uint32) val = "asuint(" + val + ")";
      else if (rt == ValueType::Float32) val = "asfloat(" + val + ")";
    }
    out += "    " + std::string(dstArr) + "[" + idxVar + "][" +
           std::to_string(f.reg) + "]." + FieldSwiz(f) + " = " + val + ";\n";
  }
}

void EmitUnpack1D(const char* dstArr, const char* srcStruct,
                  const std::vector<ValueType>& regTypes,
                  const std::vector<analysis::SigField>& fields,
                  std::string& out) {
  for (const auto& f : fields) {
    if (f.reg == 0xFFFFFFFFu) continue;
    const ValueType rt = regTypes[f.reg];
    std::string val = std::string(srcStruct) + "." + f.fieldName + (f.isArray1 ? "[0]" : "");
    if (rt != f.type) {
      if (rt == ValueType::Uint32) val = "asuint(" + val + ")";
      else if (rt == ValueType::Float32) val = "asfloat(" + val + ")";
    }
    out += "  " + std::string(dstArr) + "[" + std::to_string(f.reg) + "]." +
           FieldSwiz(f) + " = " + val + ";\n";
  }
}

std::string PackStructFieldExpr(const char* srcArr, uint32_t reg,
                                const analysis::SigField& f,
                                const std::vector<ValueType>& regTypes) {
  std::string expr = std::string(srcArr) + "[" + std::to_string(reg) + "]." +
                     FieldSwiz(f);
  const ValueType rt = reg < regTypes.size() ? regTypes[reg] : ValueType::Float32;
  if (rt != f.type) {
    if (f.type == ValueType::Uint32) expr = "asuint(" + expr + ")";
    else if (f.type == ValueType::Sint32) expr = "asint(" + expr + ")";
    else if (f.type == ValueType::Float32) expr = "asfloat(" + expr + ")";
  }
  return expr;
}

void EmitDeclRawRegArrays(const char* name, uint32_t slots,
                          const std::vector<ValueType>& regTypes,
                          const char* indent, std::string& out) {
  for (uint32_t r = 0; r < slots; ++r) {
    const std::string vt = VectorTypeName(regTypes[r], 4);
    (void)vt;
  }
  // Homogeneous array per stage: uint4 if ANY register is uint/int, or per-slot?
  // Because ReadOperand/WriteOperand use `arr[dynIdx]`, all slots in one array must share one type!
  // We handle that cleanly below by promoting any array with mixed types to uint4 via BuildArrayType.
  (void)name;
  (void)indent;
  (void)out;
}

ValueType UnifyRegTypes(std::vector<ValueType>& regTypes) {
  bool anyInt = false;
  for (auto t : regTypes) {
    if (t == ValueType::Uint32 || t == ValueType::Sint32) anyInt = true;
  }
  const ValueType unified = anyInt ? ValueType::Uint32 : ValueType::Float32;
  for (auto& t : regTypes) t = unified;
  return unified;
}

}  // namespace

void EmitGsStreamEmit(uint32_t streamIdx, EmitContext& ctx) {
  const std::string sn = std::to_string(streamIdx);
  ctx.Line("{");
  ctx.indent++;
  ctx.Line("GSOut" + sn + " _go = (GSOut" + sn + ")0;");
  for (const auto& f : ctx.sigs.outputs) {
    if (f.stream != streamIdx || f.reg == 0xFFFFFFFFu) continue;
    const std::string lhs = "_go." + f.fieldName + (f.isArray1 ? "[0]" : "");
    ctx.Line(lhs + " = " +
             PackStructFieldExpr("oRaw", f.reg, f, ctx.outputRegTypes) + ";");
  }
  ctx.Line("stream" + sn + ".Append(_go);");
  ctx.indent--;
  ctx.Line("}");
}

void EmitGsStreamCut(uint32_t streamIdx, EmitContext& ctx) {
  ctx.Line("stream" + std::to_string(streamIdx) + ".RestartStrip();");
}

bool EmitGeometryShader(EmitContext& ctx, std::string& outHlsl,
                        std::string& error) {
  const auto& phase = ctx.shader.phases[0];
  dxbc::GsPrimitive inPrim = dxbc::GsPrimitive::Point;
  uint32_t maxVerts = 1;
  uint32_t gsInstances = 1;
  std::map<uint32_t, dxbc::GsPrimitiveTopology> streamTopos;
  uint32_t curStream = 0;

  for (const auto& d : phase.decls) {
    switch (d.opcode) {
      case dxbc::Opcode::DclGsInputPrimitive:
        inPrim = d.gsInputPrim;
        break;
      case dxbc::Opcode::DclMaxOutputVertexCount:
        maxVerts = d.gsMaxVertexCount;
        break;
      case dxbc::Opcode::DclGsInstanceCount:
        gsInstances = d.gsInstanceCount ? d.gsInstanceCount : 1u;
        break;
      case dxbc::Opcode::DclStream:
        if (d.numOperands > 0) curStream = d.operands[0].Reg();
        break;
      case dxbc::Opcode::DclGsOutputPrimitiveTopology:
        streamTopos[curStream] = d.gsOutputTopo;
        break;
      default:
        break;
    }
  }
  if (streamTopos.empty()) {
    streamTopos[0] = dxbc::GsPrimitiveTopology::TriangleStrip;
  }

  uint32_t inVertCount = 1;
  const char* inPrimStr = GsInputPrimStr(inPrim, inVertCount);
  uint32_t inSlots = 0, outSlots = 0;
  BuildRegTypeTable(ctx.sigs.inputs, inSlots, ctx.inputRegTypes);
  BuildRegTypeTable(ctx.sigs.outputs, outSlots, ctx.outputRegTypes);
  const ValueType inArrType = UnifyRegTypes(ctx.inputRegTypes);
  const ValueType outArrType = UnifyRegTypes(ctx.outputRegTypes);
  ctx.useRawRegArrays = true;
  ctx.returnsStruct = false;
  ctx.phaseIdx = 0;

  // Emit body first so conditional helpers (e.g. asfloatbits) are discovered!
  ctx.body.clear();
  ctx.indent = 1;
  const auto& pt = ctx.PhaseTypes();
  for (uint32_t i = 0; i < phase.insts.size(); ++i) {
    if (pt.IsDefSkipped(i)) continue;
    if (!EmitSingleInstAll(phase.insts[i], i, ctx, error)) return false;
  }

  EmitResourceDeclsOnly(ctx, outHlsl);
  std::vector<analysis::SigField> gsInFields;
  for (const auto& f : ctx.sigs.inputs) {
    if (f.sysVal == dxbc::SystemValue::PrimitiveId ||
        f.semantic == "SV_PrimitiveID") {
      continue;
    }
    gsInFields.push_back(f);
  }
  outHlsl += EmitStructDecl("GSIn", gsInFields);
  for (const auto& [sIdx, topo] : streamTopos) {
    (void)topo;
    const std::string sn = "GSOut" + std::to_string(sIdx);
    outHlsl += EmitStructDecl(sn.c_str(), ctx.sigs.outputs, sIdx);
  }

  if (gsInstances > 1) {
    outHlsl += "[instance(" + std::to_string(gsInstances) + ")]\n";
  }
  outHlsl += "[maxvertexcount(" + std::to_string(maxVerts) + ")]\n";
  outHlsl += "void main(" + std::string(inPrimStr) + " GSIn inp[" +
             std::to_string(inVertCount) + "]";
  if (PhaseUsesOperandType(phase, dxbc::OperandType::InputPrimitiveId)) {
    outHlsl += ",\n          uint vPrim: SV_PrimitiveID";
  }
  if (PhaseUsesOperandType(phase, dxbc::OperandType::InputGsInstanceId)) {
    outHlsl += ",\n          uint vGSInstanceID: SV_GSInstanceID";
  }
  for (const auto& [sIdx, topo] : streamTopos) {
    outHlsl += ",\n          inout " + std::string(GsOutputStreamType(topo)) +
               "<GSOut" + std::to_string(sIdx) + "> stream" +
               std::to_string(sIdx);
  }
  outHlsl += ") {\n";

  if (inSlots > 0) {
    const std::string it = VectorTypeName(inArrType, 4);
    outHlsl += "  " + it + " vicp[" + std::to_string(inVertCount) + "][" +
               std::to_string(inSlots) + "];\n";
    outHlsl += "  [unroll]\n  for (uint _v = 0u; _v < " +
               std::to_string(inVertCount) + "u; ++_v) {\n";
    EmitUnpackArray("vicp", "_v", inSlots, ctx.inputRegTypes, gsInFields,
                    "inp[_v]", outHlsl);
    outHlsl += "  }\n";
  }
  if (outSlots > 0) {
    const std::string ot = VectorTypeName(outArrType, 4);
    outHlsl += "  " + ot + " oRaw[" + std::to_string(outSlots) + "] = (" + ot +
               "[" + std::to_string(outSlots) + "])0;\n";
  }
  EmitTempDecls(ctx, outHlsl, "", "  ");
  outHlsl += ctx.body;
  outHlsl += "}\n";
  return true;
}

bool EmitDomainShader(EmitContext& ctx, std::string& outHlsl,
                      std::string& error) {
  const auto& phase = ctx.shader.phases[0];
  dxbc::TessDomain dom = dxbc::TessDomain::Tri;
  uint32_t inCP = 3;
  for (const auto& d : phase.decls) {
    if (d.opcode == dxbc::Opcode::DclTessDomain) dom = d.tessDomain;
    if (d.opcode == dxbc::Opcode::DclInputControlPointCount) {
      inCP = d.controlPointCount;
    }
  }
  uint32_t edgeN = 3, insideN = 1, domDim = 3;
  const char* domStr = TessDomainStr(dom, edgeN, insideN, domDim);

  std::vector<analysis::SigField> edges, inside, user;
  ClassifyPatchConstants(ctx.sigs.patchConstants, edges, inside, user);

  uint32_t inSlots = 0, patchSlots = 0;
  BuildRegTypeTable(ctx.sigs.inputs, inSlots, ctx.inputRegTypes);
  ctx.outputRegTypes = ctx.inputRegTypes;
  BuildRegTypeTable(ctx.sigs.patchConstants, patchSlots, ctx.patchRegTypes);
  const ValueType cpArrType = UnifyRegTypes(ctx.inputRegTypes);
  UnifyRegTypes(ctx.outputRegTypes);
  const ValueType pcArrType = UnifyRegTypes(ctx.patchRegTypes);
  const bool usesVicp =
      PhaseUsesOperandType(phase, dxbc::OperandType::InputControlPoint);
  const bool usesVocp =
      PhaseUsesOperandType(phase, dxbc::OperandType::OutputControlPoint);

  ctx.returnsStruct = !ctx.sigs.outputs.empty();
  ctx.useRawRegArrays = false;
  ctx.phaseIdx = 0;

  ctx.body.clear();
  ctx.indent = 1;
  const auto& pt = ctx.PhaseTypes();
  for (uint32_t i = 0; i < phase.insts.size(); ++i) {
    if (pt.IsDefSkipped(i)) continue;
    if (!EmitSingleInstAll(phase.insts[i], i, ctx, error)) return false;
  }

  EmitResourceDeclsOnly(ctx, outHlsl);
  outHlsl += EmitStructDecl("DSCP", ctx.sigs.inputs);
  outHlsl += EmitPatchStruct("DSPatch", edges, inside, user);
  outHlsl += EmitStructDecl("DSOut", ctx.sigs.outputs);

  outHlsl += "[domain(\"" + std::string(domStr) + "\")]\n";
  outHlsl += "DSOut main(DSPatch patch,\n";
  outHlsl += "           float" + std::to_string(domDim) + " vDomain: SV_DomainLocation,\n";
  outHlsl += "           const OutputPatch<DSCP, " + std::to_string(inCP) + "> op";
  if (PhaseUsesOperandType(phase, dxbc::OperandType::InputPrimitiveId)) {
    outHlsl += ",\n           uint vPrim: SV_PrimitiveID";
  }
  outHlsl += ") {\n";
  outHlsl += "  DSOut o = (DSOut)0;\n";

  if (inSlots > 0) {
    const std::string ct = VectorTypeName(cpArrType, 4);
    if (usesVicp || !usesVocp) {
      outHlsl += "  " + ct + " vicp[" + std::to_string(inCP) + "][" +
                 std::to_string(inSlots) + "];\n";
      outHlsl += "  [unroll]\n  for (uint _c = 0u; _c < " + std::to_string(inCP) +
                 "u; ++_c) {\n";
      EmitUnpackArray("vicp", "_c", inSlots, ctx.inputRegTypes, ctx.sigs.inputs,
                      "op[_c]", outHlsl);
      outHlsl += "  }\n";
    }
    if (usesVocp) {
      outHlsl += "  " + ct + " vocp[" + std::to_string(inCP) + "][" +
                 std::to_string(inSlots) + "];\n";
      outHlsl += "  [unroll]\n  for (uint _c = 0u; _c < " + std::to_string(inCP) +
                 "u; ++_c) {\n";
      EmitUnpackArray("vocp", "_c", inSlots, ctx.outputRegTypes, ctx.sigs.inputs,
                      "op[_c]", outHlsl);
      outHlsl += "  }\n";
    }
  }
  if (patchSlots > 0) {
    const std::string pct = VectorTypeName(pcArrType, 4);
    outHlsl += "  " + pct + " vpc[" + std::to_string(patchSlots) + "] = (" +
               pct + "[" + std::to_string(patchSlots) + "])0;\n";
    for (size_t i = 0; i < edges.size(); ++i) {
      const auto& f = edges[i];
      outHlsl += "  vpc[" + std::to_string(f.reg) + "]." + FieldSwiz(f) +
                 " = patch.edges[" + std::to_string(i) + "];\n";
    }
    for (size_t i = 0; i < inside.size(); ++i) {
      const auto& f = inside[i];
      const std::string rhs = inside.size() == 1
                                  ? "patch.inside"
                                  : ("patch.inside[" + std::to_string(i) + "]");
      outHlsl += "  vpc[" + std::to_string(f.reg) + "]." + FieldSwiz(f) +
                 " = " + rhs + ";\n";
    }
    EmitUnpack1D("vpc", "patch", ctx.patchRegTypes, user, outHlsl);
  }
  EmitTempDecls(ctx, outHlsl, "", "  ");
  outHlsl += ctx.body;
  outHlsl += "}\n";
  return true;
}

bool EmitHullShader(EmitContext& ctx, std::string& outHlsl,
                    std::string& error) {
  dxbc::TessDomain dom = dxbc::TessDomain::Tri;
  dxbc::TessPartitioning part = dxbc::TessPartitioning::Integer;
  dxbc::TessOutputPrimitive outPrim = dxbc::TessOutputPrimitive::TriangleCw;
  uint32_t inCP = 3, outCP = 3;
  bool hasMaxTess = false;
  float maxTess = 0.0f;

  size_t ctrlPhaseIdx = SIZE_MAX;
  std::vector<size_t> pcPhases;

  for (size_t pIdx = 0; pIdx < ctx.shader.phases.size(); ++pIdx) {
    const auto& ph = ctx.shader.phases[pIdx];
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DclTessDomain) dom = d.tessDomain;
      if (d.opcode == dxbc::Opcode::DclTessPartitioning) part = d.tessPartitioning;
      if (d.opcode == dxbc::Opcode::DclTessOutputPrimitive) outPrim = d.tessOutputPrim;
      if (d.opcode == dxbc::Opcode::DclInputControlPointCount) inCP = d.controlPointCount;
      if (d.opcode == dxbc::Opcode::DclOutputControlPointCount) outCP = d.controlPointCount;
      if (d.opcode == dxbc::Opcode::DclHsMaxTessFactor) {
        hasMaxTess = true;
        maxTess = d.maxTessFactor;
      }
    }
    if (ph.kind == dxbc::PhaseKind::HsControlPoint && !ph.insts.empty()) {
      ctrlPhaseIdx = pIdx;
    } else if (ph.kind == dxbc::PhaseKind::HsFork ||
               ph.kind == dxbc::PhaseKind::HsJoin) {
      pcPhases.push_back(pIdx);
    }
  }

  uint32_t edgeN = 3, insideN = 1, domDim = 3;
  const char* domStr = TessDomainStr(dom, edgeN, insideN, domDim);
  std::vector<analysis::SigField> edges, inside, user;
  ClassifyPatchConstants(ctx.sigs.patchConstants, edges, inside, user);

  uint32_t inSlots = 0, outSlots = 0, patchSlots = 0;
  BuildRegTypeTable(ctx.sigs.inputs, inSlots, ctx.inputRegTypes);
  BuildRegTypeTable(ctx.sigs.outputs, outSlots, ctx.outputRegTypes);
  BuildRegTypeTable(ctx.sigs.patchConstants, patchSlots, ctx.patchRegTypes);
  const ValueType inArrType = UnifyRegTypes(ctx.inputRegTypes);
  const ValueType outArrType = UnifyRegTypes(ctx.outputRegTypes);
  const ValueType pcArrType = UnifyRegTypes(ctx.patchRegTypes);

  bool pcUsesOutputCP = false;
  bool pcUsesPrimId = false;
  for (size_t pIdx : pcPhases) {
    const auto& ph = ctx.shader.phases[pIdx];
    if (PhaseUsesOperandType(ph, dxbc::OperandType::OutputControlPoint)) {
      pcUsesOutputCP = true;
    }
    if (PhaseUsesOperandType(ph, dxbc::OperandType::InputPrimitiveId)) {
      pcUsesPrimId = true;
    }
  }

  // Emit PatchConstantFunc bodies first (to catch any conditional helpers).
  std::string pcBodies;
  ctx.useRawRegArrays = true;
  ctx.inHullPatchFunc = true;
  for (size_t pIdx : pcPhases) {
    const auto& ph = ctx.shader.phases[pIdx];
    ctx.phaseIdx = pIdx;
    const bool isJoin = (ph.kind == dxbc::PhaseKind::HsJoin);
    const bool usesInst = PhaseUsesOperandType(
        ph, isJoin ? dxbc::OperandType::InputJoinInstanceId
                   : dxbc::OperandType::InputForkInstanceId);
    const bool isLoop = usesInst || ph.instanceCount > 1;
    const bool hasRetC = PhaseHasRetC(ph);
    ctx.hullPhaseIsLoop = isLoop;
    ctx.hullPhaseBreakOnRet = true;

    ctx.body.clear();
    ctx.indent = 2;
    const auto& pt = ctx.PhaseTypes();
    for (uint32_t i = 0; i < ph.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      // Skip final top-level Ret (doesn't need break/continue at end).
      if (i + 1 == ph.insts.size() && ph.insts[i].opcode == dxbc::Opcode::Ret) {
        continue;
      }
      if (!EmitSingleInstAll(ph.insts[i], i, ctx, error)) return false;
    }

    std::string block;
    if (isLoop) {
      const char* idName = isJoin ? "vJoinInstanceID" : "vForkInstanceID";
      block += "  [unroll]\n  for (uint " + std::string(idName) + " = 0u; " +
               idName + " < " + std::to_string(ph.instanceCount) + "u; ++" +
               idName + ") {\n";
      EmitTempDecls(ctx, block, "", "    ");
      block += ctx.body;
      block += "  }\n";
    } else if (hasRetC) {
      block += "  do {\n";
      EmitTempDecls(ctx, block, "", "    ");
      block += ctx.body;
      block += "  } while (false);\n";
    } else {
      block += "  {\n";
      EmitTempDecls(ctx, block, "", "    ");
      block += ctx.body;
      block += "  }\n";
    }
    pcBodies += block;
  }

  // Emit control point phase body if present.
  std::string cpBody;
  std::string cpTemps;
  ctx.inHullPatchFunc = false;
  ctx.hullPhaseBreakOnRet = false;
  ctx.hullPhaseIsLoop = false;
  if (ctrlPhaseIdx != SIZE_MAX) {
    const auto& ph = ctx.shader.phases[ctrlPhaseIdx];
    ctx.phaseIdx = ctrlPhaseIdx;
    ctx.returnsStruct = true;
    ctx.body.clear();
    ctx.indent = 1;
    const auto& pt = ctx.PhaseTypes();
    for (uint32_t i = 0; i < ph.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      if (ph.insts[i].opcode == dxbc::Opcode::Ret ||
          ph.insts[i].opcode == dxbc::Opcode::RetC) {
        // Pack oRaw -> HSOut o before returning!
        const std::string retCond =
            ph.insts[i].opcode == dxbc::Opcode::RetC
                ? (ph.insts[i].testNonZero
                       ? ReadOperandLane(ph.insts[i].operands[0], 0,
                                         ValueType::Bool, i, 0, ctx)
                             .code
                       : ("!(" +
                          WrapParens(ReadOperandLane(ph.insts[i].operands[0], 0,
                                                     ValueType::Bool, i, 0, ctx)) +
                          ")"))
                : "";
        if (!retCond.empty()) {
          ctx.Line("if (" + retCond + ") {");
          ctx.indent++;
        }
        ctx.Line("HSOut _ho = (HSOut)0;");
        for (const auto& f : ctx.sigs.outputs) {
          if (f.reg == 0xFFFFFFFFu) continue;
          ctx.Line("_ho." + f.fieldName + (f.isArray1 ? "[0]" : "") + " = " +
                   PackStructFieldExpr("oRaw", f.reg, f, ctx.outputRegTypes) + ";");
        }
        ctx.Line("return _ho;");
        if (!retCond.empty()) {
          ctx.indent--;
          ctx.Line("}");
        }
        continue;
      }
      if (!EmitSingleInstAll(ph.insts[i], i, ctx, error)) return false;
    }
    EmitTempDecls(ctx, cpTemps, "", "  ");
    cpBody = ctx.body;
  }

  // Assemble full HLSL output!
  EmitResourceDeclsOnly(ctx, outHlsl);
  outHlsl += EmitStructDecl("HSIn", ctx.sigs.inputs);
  outHlsl += EmitStructDecl("HSOut", ctx.sigs.outputs);
  outHlsl += EmitPatchStruct("HSPatch", edges, inside, user);

  const std::string pcSig = "HSPatch PatchConstantFunc(";
  const std::string pcCont = ",\n" + std::string(pcSig.size(), ' ');
  outHlsl += pcSig + "InputPatch<HSIn, " + std::to_string(inCP) + "> ip";
  if (pcUsesOutputCP) {
    outHlsl += pcCont + "OutputPatch<HSOut, " + std::to_string(outCP) + "> op";
  }
  if (pcUsesPrimId) {
    outHlsl += pcCont + "uint vPrim: SV_PrimitiveID";
  }
  outHlsl += ") {\n";
  if (inSlots > 0) {
    const std::string it = VectorTypeName(inArrType, 4);
    outHlsl += "  " + it + " vicp[" + std::to_string(inCP) + "][" +
               std::to_string(inSlots) + "];\n";
    outHlsl += "  [unroll]\n  for (uint _i = 0u; _i < " + std::to_string(inCP) +
               "u; ++_i) {\n";
    EmitUnpackArray("vicp", "_i", inSlots, ctx.inputRegTypes, ctx.sigs.inputs,
                    "ip[_i]", outHlsl);
    outHlsl += "  }\n";
  }
  if (pcUsesOutputCP && outSlots > 0) {
    const std::string ot = VectorTypeName(outArrType, 4);
    outHlsl += "  " + ot + " vocp[" + std::to_string(outCP) + "][" +
               std::to_string(outSlots) + "];\n";
    outHlsl += "  [unroll]\n  for (uint _j = 0u; _j < " + std::to_string(outCP) +
               "u; ++_j) {\n";
    EmitUnpackArray("vocp", "_j", outSlots, ctx.outputRegTypes, ctx.sigs.outputs,
                    "op[_j]", outHlsl);
    outHlsl += "  }\n";
  }
  if (patchSlots > 0) {
    const std::string pct = VectorTypeName(pcArrType, 4);
    outHlsl += "  " + pct + " oPC[" + std::to_string(patchSlots) + "] = (" +
               pct + "[" + std::to_string(patchSlots) + "])0;\n";
  }
  outHlsl += pcBodies;
  outHlsl += "  HSPatch _patch = (HSPatch)0;\n";
  for (size_t i = 0; i < edges.size(); ++i) {
    const auto& f = edges[i];
    outHlsl += "  _patch.edges[" + std::to_string(i) + "] = " +
               PackStructFieldExpr("oPC", f.reg, f, ctx.patchRegTypes) + ";\n";
  }
  for (size_t i = 0; i < inside.size(); ++i) {
    const auto& f = inside[i];
    const std::string dst = inside.size() == 1
                                ? "_patch.inside"
                                : ("_patch.inside[" + std::to_string(i) + "]");
    outHlsl += "  " + dst + " = " +
               PackStructFieldExpr("oPC", f.reg, f, ctx.patchRegTypes) + ";\n";
  }
  for (const auto& u : user) {
    outHlsl += "  _patch." + u.fieldName + (u.isArray1 ? "[0]" : "") + " = " +
               PackStructFieldExpr("oPC", u.reg, u, ctx.patchRegTypes) + ";\n";
  }
  outHlsl += "  return _patch;\n}\n\n";

  // Main HS entry point
  outHlsl += "[domain(\"" + std::string(domStr) + "\")]\n";
  outHlsl += "[partitioning(\"" + std::string(TessPartitionStr(part)) + "\")]\n";
  outHlsl += "[outputtopology(\"" + std::string(TessOutPrimStr(outPrim)) + "\")]\n";
  outHlsl += "[outputcontrolpoints(" + std::to_string(outCP) + ")]\n";
  outHlsl += "[patchconstantfunc(\"PatchConstantFunc\")]\n";
  if (hasMaxTess) {
    outHlsl += "[maxtessfactor(" +
               FormatFloat32([&] {
                 uint32_t b = 0;
                 std::memcpy(&b, &maxTess, sizeof(b));
                 return b;
               }(), ctx) + ")]\n";
  }
  outHlsl += "HSOut main(InputPatch<HSIn, " + std::to_string(inCP) + "> ip,\n";
  outHlsl += "           uint vOutputControlPointID: SV_OutputControlPointID";
  if (ctrlPhaseIdx != SIZE_MAX &&
      PhaseUsesOperandType(ctx.shader.phases[ctrlPhaseIdx],
                           dxbc::OperandType::InputPrimitiveId)) {
    outHlsl += ",\n           uint vPrim: SV_PrimitiveID";
  }
  outHlsl += ") {\n";
  if (ctrlPhaseIdx != SIZE_MAX) {
    if (inSlots > 0) {
      const std::string it = VectorTypeName(inArrType, 4);
      outHlsl += "  " + it + " vicp[" + std::to_string(inCP) + "][" +
                 std::to_string(inSlots) + "];\n";
      outHlsl += "  [unroll]\n  for (uint _i = 0u; _i < " + std::to_string(inCP) +
                 "u; ++_i) {\n";
      EmitUnpackArray("vicp", "_i", inSlots, ctx.inputRegTypes, ctx.sigs.inputs,
                      "ip[_i]", outHlsl);
      outHlsl += "  }\n";
    }
    if (outSlots > 0) {
      const std::string ot = VectorTypeName(outArrType, 4);
      outHlsl += "  " + ot + " oRaw[" + std::to_string(outSlots) + "] = (" +
                 ot + "[" + std::to_string(outSlots) + "])0;\n";
    }
    outHlsl += cpTemps;
    outHlsl += cpBody;
  } else {
    // Passthrough control point phase
    outHlsl += "  HSOut _ho = (HSOut)0;\n";
    for (const auto& f : ctx.sigs.outputs) {
      if (f.reg == 0xFFFFFFFFu) continue;
      for (const auto& inf : ctx.sigs.inputs) {
        if (inf.reg == f.reg && inf.mask == f.mask) {
          outHlsl += "  _ho." + f.fieldName + (f.isArray1 ? "[0]" : "") +
                     " = ip[vOutputControlPointID]." + inf.fieldName +
                     (inf.isArray1 ? "[0]" : "") + ";\n";
          break;
        }
      }
    }
    outHlsl += "  return _ho;\n";
  }
  outHlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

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
                       uint32_t& out_slots,
                       std::vector<ValueType>& out_types) {
  out_slots = 0;
  for (const auto& f : fields) {
    if (f.reg != 0xFFFFFFFFu && f.reg + 1u > out_slots) out_slots = f.reg + 1u;
  }
  out_types.assign(out_slots, ValueType::Float32);
  for (const auto& f : fields) {
    if (f.reg == 0xFFFFFFFFu) continue;
    if (f.type == ValueType::Uint32 || f.type == ValueType::Sint32 || f.type == ValueType::Min16Uint || f.type == ValueType::Min16Int) {
      out_types[f.reg] = ValueType::Uint32;
    }
  }
}

std::string EmitStructDecl(const char* name,
                           const std::vector<analysis::SigField>& fields,
                           uint32_t stream_filter = 0xFFFFFFFFu) {
  std::string out = std::string("struct ") + name + " {\n";
  for (const auto& f : fields) {
    if (stream_filter != 0xFFFFFFFFu && f.stream != stream_filter) continue;
    out += std::string("  ") + (f.interp == dxbc::InterpolationMode::Constant ? "nointerpolation " : "") + SigType(f) + " " + f.fieldName + (f.isArray1 ? "[1]" : "") + " : " + f.semantic + ";\n";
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

const char* GsInputPrimStr(dxbc::GsPrimitive p, uint32_t& out_count) {
  switch (p) {
    case dxbc::GsPrimitive::Point:       out_count = 1; return "point";
    case dxbc::GsPrimitive::Line:        out_count = 2; return "line";
    case dxbc::GsPrimitive::Triangle:    out_count = 3; return "triangle";
    case dxbc::GsPrimitive::LineAdj:     out_count = 4; return "lineadj";
    case dxbc::GsPrimitive::TriangleAdj: out_count = 6; return "triangleadj";
    default:                             out_count = 1; return "point";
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

const char* TessDomainStr(dxbc::TessDomain d, uint32_t& out_edge_count,
                          uint32_t& out_inside_count, uint32_t& out_domain_dim) {
  switch (d) {
    case dxbc::TessDomain::Isoline:
      out_edge_count = 2;
      out_inside_count = 0;
      out_domain_dim = 2;
      return "isoline";
    case dxbc::TessDomain::Quad:
      out_edge_count = 4;
      out_inside_count = 2;
      out_domain_dim = 2;
      return "quad";
    case dxbc::TessDomain::Tri:
    default:
      out_edge_count = 3;
      out_inside_count = 1;
      out_domain_dim = 3;
      return "tri";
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
    if (f.sysVal == dxbc::SystemValue::FinalQuadEdgeTessFactor || f.sysVal == dxbc::SystemValue::FinalTriEdgeTessFactor || f.sysVal == dxbc::SystemValue::FinalLineDetailTessFactor || f.sysVal == dxbc::SystemValue::FinalLineDensityTessFactor || f.semantic.starts_with("SV_TessFactor")) {
      edges.push_back(f);
    } else if (f.sysVal == dxbc::SystemValue::FinalQuadInsideTessFactor || f.sysVal == dxbc::SystemValue::FinalTriInsideTessFactor || f.semantic.starts_with("SV_InsideTessFactor")) {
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
    out += "  " + SigType(u) + " " + u.fieldName + (u.isArray1 ? "[1]" : "") + " : " + u.semantic + ";\n";
  }
  out += "};\n\n";
  return out;
}

void EmitUnpackArray(const char* dst_arr, const char* idx_var, uint32_t slots,
                     const std::vector<ValueType>& reg_types,
                     const std::vector<analysis::SigField>& fields,
                     const char* src_elem, std::string& out) {
  if (slots == 0) return;
  for (uint32_t r = 0; r < slots; ++r) {
    const std::string vt = VectorTypeName(reg_types[r], 4);
    out += std::string("    ") + dst_arr + "[" + idx_var + "][" + std::to_string(r) + "] = (" + vt + ")0;\n";
  }
  for (const auto& f : fields) {
    if (f.reg == 0xFFFFFFFFu) continue;
    const ValueType rt = reg_types[f.reg];
    std::string val = std::string(src_elem) + "." + f.fieldName + (f.isArray1 ? "[0]" : "");
    if (rt != f.type) {
      if (rt == ValueType::Uint32)
        val = "asuint(" + val + ")";
      else if (rt == ValueType::Float32)
        val = "asfloat(" + val + ")";
    }
    out += "    " + std::string(dst_arr) + "[" + idx_var + "][" + std::to_string(f.reg) + "]." + FieldSwiz(f) + " = " + val + ";\n";
  }
}

void EmitUnpack1D(const char* dst_arr, const char* src_struct,
                  const std::vector<ValueType>& reg_types,
                  const std::vector<analysis::SigField>& fields,
                  std::string& out) {
  for (const auto& f : fields) {
    if (f.reg == 0xFFFFFFFFu) continue;
    const ValueType rt = reg_types[f.reg];
    std::string val = std::string(src_struct) + "." + f.fieldName + (f.isArray1 ? "[0]" : "");
    if (rt != f.type) {
      if (rt == ValueType::Uint32)
        val = "asuint(" + val + ")";
      else if (rt == ValueType::Float32)
        val = "asfloat(" + val + ")";
    }
    out += "  " + std::string(dst_arr) + "[" + std::to_string(f.reg) + "]." + FieldSwiz(f) + " = " + val + ";\n";
  }
}

std::string PackStructFieldExpr(const char* src_arr, uint32_t reg,
                                const analysis::SigField& f,
                                const std::vector<ValueType>& reg_types) {
  std::string expr = std::string(src_arr) + "[" + std::to_string(reg) + "]." + FieldSwiz(f);
  const ValueType rt = reg < reg_types.size() ? reg_types[reg] : ValueType::Float32;
  if (rt != f.type) {
    if (f.type == ValueType::Uint32)
      expr = "asuint(" + expr + ")";
    else if (f.type == ValueType::Sint32)
      expr = "asint(" + expr + ")";
    else if (f.type == ValueType::Float32)
      expr = "asfloat(" + expr + ")";
  }
  return expr;
}

void EmitDeclRawRegArrays(const char* name, uint32_t slots,
                          const std::vector<ValueType>& reg_types,
                          const char* indent, std::string& out) {
  for (uint32_t r = 0; r < slots; ++r) {
    const std::string vt = VectorTypeName(reg_types[r], 4);
    (void)vt;
  }
  // Homogeneous array per stage: uint4 if ANY register is uint/int, or per-slot?
  // Because ReadOperand/WriteOperand use `arr[dynIdx]`, all slots in one array must share one type!
  // We handle that cleanly below by promoting any array with mixed types to uint4 via BuildArrayType.
  (void)name;
  (void)indent;
  (void)out;
}

ValueType UnifyRegTypes(std::vector<ValueType>& reg_types) {
  bool any_int = false;
  for (auto t : reg_types) {
    if (t == ValueType::Uint32 || t == ValueType::Sint32) any_int = true;
  }
  const ValueType unified = any_int ? ValueType::Uint32 : ValueType::Float32;
  for (auto& t : reg_types) t = unified;
  return unified;
}

}  // namespace

void EmitGsStreamEmit(uint32_t stream_idx, EmitContext& ctx) {
  const std::string sn = std::to_string(stream_idx);
  ctx.Line("{");
  ctx.indent++;
  ctx.Line("GSOut" + sn + " _go = (GSOut" + sn + ")0;");
  for (const auto& f : ctx.sigs.outputs) {
    if (f.stream != stream_idx || f.reg == 0xFFFFFFFFu) continue;
    const std::string lhs = "_go." + f.fieldName + (f.isArray1 ? "[0]" : "");
    ctx.Line(lhs + " = " + PackStructFieldExpr("oRaw", f.reg, f, ctx.outputRegTypes) + ";");
  }
  ctx.Line("stream" + sn + ".Append(_go);");
  ctx.indent--;
  ctx.Line("}");
}

void EmitGsStreamCut(uint32_t stream_idx, EmitContext& ctx) {
  ctx.Line("stream" + std::to_string(stream_idx) + ".RestartStrip();");
}

bool EmitGeometryShader(EmitContext& ctx, std::string& out_hlsl,
                        std::string& error) {
  const auto& phase = ctx.shader.phases[0];
  dxbc::GsPrimitive in_prim = dxbc::GsPrimitive::Point;
  uint32_t max_verts = 1;
  uint32_t gs_instances = 1;
  std::map<uint32_t, dxbc::GsPrimitiveTopology> stream_topos;
  uint32_t cur_stream = 0;

  for (const auto& d : phase.decls) {
    switch (d.opcode) {
      case dxbc::Opcode::DclGsInputPrimitive:
        in_prim = d.gsInputPrim;
        break;
      case dxbc::Opcode::DclMaxOutputVertexCount:
        max_verts = d.gsMaxVertexCount;
        break;
      case dxbc::Opcode::DclGsInstanceCount:
        gs_instances = d.gsInstanceCount ? d.gsInstanceCount : 1u;
        break;
      case dxbc::Opcode::DclStream:
        if (d.numOperands > 0) cur_stream = d.operands[0].Reg();
        break;
      case dxbc::Opcode::DclGsOutputPrimitiveTopology:
        stream_topos[cur_stream] = d.gsOutputTopo;
        break;
      default:
        break;
    }
  }
  if (stream_topos.empty()) {
    stream_topos[0] = dxbc::GsPrimitiveTopology::TriangleStrip;
  }

  uint32_t in_vert_count = 1;
  const char* in_prim_str = GsInputPrimStr(in_prim, in_vert_count);
  uint32_t in_slots = 0, out_slots = 0;
  BuildRegTypeTable(ctx.sigs.inputs, in_slots, ctx.inputRegTypes);
  BuildRegTypeTable(ctx.sigs.outputs, out_slots, ctx.outputRegTypes);
  const ValueType in_arr_type = UnifyRegTypes(ctx.inputRegTypes);
  const ValueType out_arr_type = UnifyRegTypes(ctx.outputRegTypes);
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

  EmitResourceDeclsOnly(ctx, out_hlsl);
  std::vector<analysis::SigField> gs_in_fields;
  for (const auto& f : ctx.sigs.inputs) {
    if (f.sysVal == dxbc::SystemValue::PrimitiveId || f.semantic == "SV_PrimitiveID") {
      continue;
    }
    gs_in_fields.push_back(f);
  }
  out_hlsl += EmitStructDecl("GSIn", gs_in_fields);
  for (const auto& [sIdx, topo] : stream_topos) {
    (void)topo;
    const std::string sn = "GSOut" + std::to_string(sIdx);
    out_hlsl += EmitStructDecl(sn.c_str(), ctx.sigs.outputs, sIdx);
  }

  if (gs_instances > 1) {
    out_hlsl += "[instance(" + std::to_string(gs_instances) + ")]\n";
  }
  out_hlsl += "[maxvertexcount(" + std::to_string(max_verts) + ")]\n";
  out_hlsl += "void main(" + std::string(in_prim_str) + " GSIn inp[" + std::to_string(in_vert_count) + "]";
  if (PhaseUsesOperandType(phase, dxbc::OperandType::InputPrimitiveId)) {
    out_hlsl += ",\n          uint vPrim: SV_PrimitiveID";
  }
  if (PhaseUsesOperandType(phase, dxbc::OperandType::InputGsInstanceId)) {
    out_hlsl += ",\n          uint vGSInstanceID: SV_GSInstanceID";
  }
  for (const auto& [sIdx, topo] : stream_topos) {
    out_hlsl += ",\n          inout " + std::string(GsOutputStreamType(topo)) + "<GSOut" + std::to_string(sIdx) + "> stream" + std::to_string(sIdx);
  }
  out_hlsl += ") {\n";

  if (in_slots > 0) {
    const std::string it = VectorTypeName(in_arr_type, 4);
    out_hlsl += "  " + it + " vicp[" + std::to_string(in_vert_count) + "][" + std::to_string(in_slots) + "];\n";
    out_hlsl += "  [unroll]\n  for (uint _v = 0u; _v < " + std::to_string(in_vert_count) + "u; ++_v) {\n";
    EmitUnpackArray("vicp", "_v", in_slots, ctx.inputRegTypes, gs_in_fields,
                    "inp[_v]", out_hlsl);
    out_hlsl += "  }\n";
  }
  if (out_slots > 0) {
    const std::string ot = VectorTypeName(out_arr_type, 4);
    out_hlsl += "  " + ot + " oRaw[" + std::to_string(out_slots) + "] = (" + ot + "[" + std::to_string(out_slots) + "])0;\n";
  }
  EmitTempDecls(ctx, out_hlsl, "", "  ");
  out_hlsl += ctx.body;
  out_hlsl += "}\n";
  return true;
}

bool EmitDomainShader(EmitContext& ctx, std::string& out_hlsl,
                      std::string& error) {
  const auto& phase = ctx.shader.phases[0];
  dxbc::TessDomain dom = dxbc::TessDomain::Tri;
  uint32_t in_cp = 3;
  for (const auto& d : phase.decls) {
    if (d.opcode == dxbc::Opcode::DclTessDomain) dom = d.tessDomain;
    if (d.opcode == dxbc::Opcode::DclInputControlPointCount) {
      in_cp = d.controlPointCount;
    }
  }
  uint32_t edge_n = 3, inside_n = 1, dom_dim = 3;
  const char* dom_str = TessDomainStr(dom, edge_n, inside_n, dom_dim);

  std::vector<analysis::SigField> edges, inside, user;
  ClassifyPatchConstants(ctx.sigs.patchConstants, edges, inside, user);

  uint32_t in_slots = 0, patch_slots = 0;
  BuildRegTypeTable(ctx.sigs.inputs, in_slots, ctx.inputRegTypes);
  ctx.outputRegTypes = ctx.inputRegTypes;
  BuildRegTypeTable(ctx.sigs.patchConstants, patch_slots, ctx.patchRegTypes);
  const ValueType cp_arr_type = UnifyRegTypes(ctx.inputRegTypes);
  UnifyRegTypes(ctx.outputRegTypes);
  const ValueType pc_arr_type = UnifyRegTypes(ctx.patchRegTypes);
  const bool uses_vicp =
      PhaseUsesOperandType(phase, dxbc::OperandType::InputControlPoint);
  const bool uses_vocp =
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

  EmitResourceDeclsOnly(ctx, out_hlsl);
  out_hlsl += EmitStructDecl("DSCP", ctx.sigs.inputs);
  out_hlsl += EmitPatchStruct("DSPatch", edges, inside, user);
  out_hlsl += EmitStructDecl("DSOut", ctx.sigs.outputs);

  out_hlsl += "[domain(\"" + std::string(dom_str) + "\")]\n";
  out_hlsl += "DSOut main(DSPatch patch,\n";
  out_hlsl += "           float" + std::to_string(dom_dim) + " vDomain: SV_DomainLocation,\n";
  out_hlsl += "           const OutputPatch<DSCP, " + std::to_string(in_cp) + "> op";
  if (PhaseUsesOperandType(phase, dxbc::OperandType::InputPrimitiveId)) {
    out_hlsl += ",\n           uint vPrim: SV_PrimitiveID";
  }
  out_hlsl += ") {\n";
  out_hlsl += "  DSOut o = (DSOut)0;\n";

  if (in_slots > 0) {
    const std::string ct = VectorTypeName(cp_arr_type, 4);
    if (uses_vicp || !uses_vocp) {
      out_hlsl += "  " + ct + " vicp[" + std::to_string(in_cp) + "][" + std::to_string(in_slots) + "];\n";
      out_hlsl += "  [unroll]\n  for (uint _c = 0u; _c < " + std::to_string(in_cp) + "u; ++_c) {\n";
      EmitUnpackArray("vicp", "_c", in_slots, ctx.inputRegTypes, ctx.sigs.inputs,
                      "op[_c]", out_hlsl);
      out_hlsl += "  }\n";
    }
    if (uses_vocp) {
      out_hlsl += "  " + ct + " vocp[" + std::to_string(in_cp) + "][" + std::to_string(in_slots) + "];\n";
      out_hlsl += "  [unroll]\n  for (uint _c = 0u; _c < " + std::to_string(in_cp) + "u; ++_c) {\n";
      EmitUnpackArray("vocp", "_c", in_slots, ctx.outputRegTypes, ctx.sigs.inputs,
                      "op[_c]", out_hlsl);
      out_hlsl += "  }\n";
    }
  }
  if (patch_slots > 0) {
    const std::string pct = VectorTypeName(pc_arr_type, 4);
    out_hlsl += "  " + pct + " vpc[" + std::to_string(patch_slots) + "] = (" + pct + "[" + std::to_string(patch_slots) + "])0;\n";
    for (size_t i = 0; i < edges.size(); ++i) {
      const auto& f = edges[i];
      out_hlsl += "  vpc[" + std::to_string(f.reg) + "]." + FieldSwiz(f) + " = patch.edges[" + std::to_string(i) + "];\n";
    }
    for (size_t i = 0; i < inside.size(); ++i) {
      const auto& f = inside[i];
      const std::string rhs = inside.size() == 1
                                  ? "patch.inside"
                                  : ("patch.inside[" + std::to_string(i) + "]");
      out_hlsl += "  vpc[" + std::to_string(f.reg) + "]." + FieldSwiz(f) + " = " + rhs + ";\n";
    }
    EmitUnpack1D("vpc", "patch", ctx.patchRegTypes, user, out_hlsl);
  }
  EmitTempDecls(ctx, out_hlsl, "", "  ");
  out_hlsl += ctx.body;
  out_hlsl += "}\n";
  return true;
}

bool EmitHullShader(EmitContext& ctx, std::string& out_hlsl,
                    std::string& error) {
  dxbc::TessDomain dom = dxbc::TessDomain::Tri;
  dxbc::TessPartitioning part = dxbc::TessPartitioning::Integer;
  dxbc::TessOutputPrimitive out_prim = dxbc::TessOutputPrimitive::TriangleCw;
  uint32_t in_cp = 3, out_cp = 3;
  bool has_max_tess = false;
  float max_tess = 0.0f;

  size_t ctrl_phase_idx = SIZE_MAX;
  std::vector<size_t> pc_phases;

  for (size_t p_idx = 0; p_idx < ctx.shader.phases.size(); ++p_idx) {
    const auto& ph = ctx.shader.phases[p_idx];
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DclTessDomain) dom = d.tessDomain;
      if (d.opcode == dxbc::Opcode::DclTessPartitioning) part = d.tessPartitioning;
      if (d.opcode == dxbc::Opcode::DclTessOutputPrimitive) out_prim = d.tessOutputPrim;
      if (d.opcode == dxbc::Opcode::DclInputControlPointCount) in_cp = d.controlPointCount;
      if (d.opcode == dxbc::Opcode::DclOutputControlPointCount) out_cp = d.controlPointCount;
      if (d.opcode == dxbc::Opcode::DclHsMaxTessFactor) {
        has_max_tess = true;
        max_tess = d.maxTessFactor;
      }
    }
    if (ph.kind == dxbc::PhaseKind::HsControlPoint && !ph.insts.empty()) {
      ctrl_phase_idx = p_idx;
    } else if (ph.kind == dxbc::PhaseKind::HsFork || ph.kind == dxbc::PhaseKind::HsJoin) {
      pc_phases.push_back(p_idx);
    }
  }

  uint32_t edge_n = 3, inside_n = 1, dom_dim = 3;
  const char* dom_str = TessDomainStr(dom, edge_n, inside_n, dom_dim);
  std::vector<analysis::SigField> edges, inside, user;
  ClassifyPatchConstants(ctx.sigs.patchConstants, edges, inside, user);

  uint32_t in_slots = 0, out_slots = 0, patch_slots = 0;
  BuildRegTypeTable(ctx.sigs.inputs, in_slots, ctx.inputRegTypes);
  BuildRegTypeTable(ctx.sigs.outputs, out_slots, ctx.outputRegTypes);
  BuildRegTypeTable(ctx.sigs.patchConstants, patch_slots, ctx.patchRegTypes);
  const ValueType in_arr_type = UnifyRegTypes(ctx.inputRegTypes);
  const ValueType out_arr_type = UnifyRegTypes(ctx.outputRegTypes);
  const ValueType pc_arr_type = UnifyRegTypes(ctx.patchRegTypes);

  bool pc_uses_output_cp = false;
  bool pc_uses_prim_id = false;
  for (size_t p_idx : pc_phases) {
    const auto& ph = ctx.shader.phases[p_idx];
    if (PhaseUsesOperandType(ph, dxbc::OperandType::OutputControlPoint)) {
      pc_uses_output_cp = true;
    }
    if (PhaseUsesOperandType(ph, dxbc::OperandType::InputPrimitiveId)) {
      pc_uses_prim_id = true;
    }
  }

  // Emit PatchConstantFunc bodies first (to catch any conditional helpers).
  std::string pc_bodies;
  ctx.useRawRegArrays = true;
  ctx.inHullPatchFunc = true;
  for (size_t p_idx : pc_phases) {
    const auto& ph = ctx.shader.phases[p_idx];
    ctx.phaseIdx = p_idx;
    const bool is_join = (ph.kind == dxbc::PhaseKind::HsJoin);
    const bool uses_inst = PhaseUsesOperandType(
        ph, is_join ? dxbc::OperandType::InputJoinInstanceId
                    : dxbc::OperandType::InputForkInstanceId);
    const bool is_loop = uses_inst || ph.instanceCount > 1;
    const bool has_ret_c = PhaseHasRetC(ph);
    ctx.hullPhaseIsLoop = is_loop;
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
    if (is_loop) {
      const char* id_name = is_join ? "vJoinInstanceID" : "vForkInstanceID";
      block += "  [unroll]\n  for (uint " + std::string(id_name) + " = 0u; " + id_name + " < " + std::to_string(ph.instanceCount) + "u; ++" + id_name + ") {\n";
      EmitTempDecls(ctx, block, "", "    ");
      block += ctx.body;
      block += "  }\n";
    } else if (has_ret_c) {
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
    pc_bodies += block;
  }

  // Emit control point phase body if present.
  std::string cp_body;
  std::string cp_temps;
  ctx.inHullPatchFunc = false;
  ctx.hullPhaseBreakOnRet = false;
  ctx.hullPhaseIsLoop = false;
  if (ctrl_phase_idx != SIZE_MAX) {
    const auto& ph = ctx.shader.phases[ctrl_phase_idx];
    ctx.phaseIdx = ctrl_phase_idx;
    ctx.returnsStruct = true;
    ctx.body.clear();
    ctx.indent = 1;
    const auto& pt = ctx.PhaseTypes();
    for (uint32_t i = 0; i < ph.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      if (ph.insts[i].opcode == dxbc::Opcode::Ret || ph.insts[i].opcode == dxbc::Opcode::RetC) {
        // Pack oRaw -> HSOut o before returning!
        const std::string ret_cond =
            ph.insts[i].opcode == dxbc::Opcode::RetC
                ? (ph.insts[i].testNonZero
                       ? ReadOperandLane(ph.insts[i].operands[0], 0,
                                         ValueType::Bool, i, 0, ctx)
                             .code
                       : ("!(" + WrapParens(ReadOperandLane(ph.insts[i].operands[0], 0, ValueType::Bool, i, 0, ctx)) + ")"))
                : "";
        if (!ret_cond.empty()) {
          ctx.Line("if (" + ret_cond + ") {");
          ctx.indent++;
        }
        ctx.Line("HSOut _ho = (HSOut)0;");
        for (const auto& f : ctx.sigs.outputs) {
          if (f.reg == 0xFFFFFFFFu) continue;
          ctx.Line("_ho." + f.fieldName + (f.isArray1 ? "[0]" : "") + " = " + PackStructFieldExpr("oRaw", f.reg, f, ctx.outputRegTypes) + ";");
        }
        ctx.Line("return _ho;");
        if (!ret_cond.empty()) {
          ctx.indent--;
          ctx.Line("}");
        }
        continue;
      }
      if (!EmitSingleInstAll(ph.insts[i], i, ctx, error)) return false;
    }
    EmitTempDecls(ctx, cp_temps, "", "  ");
    cp_body = ctx.body;
  }

  // Assemble full HLSL output!
  EmitResourceDeclsOnly(ctx, out_hlsl);
  out_hlsl += EmitStructDecl("HSIn", ctx.sigs.inputs);
  out_hlsl += EmitStructDecl("HSOut", ctx.sigs.outputs);
  out_hlsl += EmitPatchStruct("HSPatch", edges, inside, user);

  const std::string pc_sig = "HSPatch PatchConstantFunc(";
  const std::string pc_cont = ",\n" + std::string(pc_sig.size(), ' ');
  out_hlsl += pc_sig + "InputPatch<HSIn, " + std::to_string(in_cp) + "> ip";
  if (pc_uses_output_cp) {
    out_hlsl += pc_cont + "OutputPatch<HSOut, " + std::to_string(out_cp) + "> op";
  }
  if (pc_uses_prim_id) {
    out_hlsl += pc_cont + "uint vPrim: SV_PrimitiveID";
  }
  out_hlsl += ") {\n";
  if (in_slots > 0) {
    const std::string it = VectorTypeName(in_arr_type, 4);
    out_hlsl += "  " + it + " vicp[" + std::to_string(in_cp) + "][" + std::to_string(in_slots) + "];\n";
    out_hlsl += "  [unroll]\n  for (uint _i = 0u; _i < " + std::to_string(in_cp) + "u; ++_i) {\n";
    EmitUnpackArray("vicp", "_i", in_slots, ctx.inputRegTypes, ctx.sigs.inputs,
                    "ip[_i]", out_hlsl);
    out_hlsl += "  }\n";
  }
  if (pc_uses_output_cp && out_slots > 0) {
    const std::string ot = VectorTypeName(out_arr_type, 4);
    out_hlsl += "  " + ot + " vocp[" + std::to_string(out_cp) + "][" + std::to_string(out_slots) + "];\n";
    out_hlsl += "  [unroll]\n  for (uint _j = 0u; _j < " + std::to_string(out_cp) + "u; ++_j) {\n";
    EmitUnpackArray("vocp", "_j", out_slots, ctx.outputRegTypes, ctx.sigs.outputs,
                    "op[_j]", out_hlsl);
    out_hlsl += "  }\n";
  }
  if (patch_slots > 0) {
    const std::string pct = VectorTypeName(pc_arr_type, 4);
    out_hlsl += "  " + pct + " oPC[" + std::to_string(patch_slots) + "] = (" + pct + "[" + std::to_string(patch_slots) + "])0;\n";
  }
  out_hlsl += pc_bodies;
  out_hlsl += "  HSPatch _patch = (HSPatch)0;\n";
  for (size_t i = 0; i < edges.size(); ++i) {
    const auto& f = edges[i];
    out_hlsl += "  _patch.edges[" + std::to_string(i) + "] = " + PackStructFieldExpr("oPC", f.reg, f, ctx.patchRegTypes) + ";\n";
  }
  for (size_t i = 0; i < inside.size(); ++i) {
    const auto& f = inside[i];
    const std::string dst = inside.size() == 1
                                ? "_patch.inside"
                                : ("_patch.inside[" + std::to_string(i) + "]");
    out_hlsl += "  " + dst + " = " + PackStructFieldExpr("oPC", f.reg, f, ctx.patchRegTypes) + ";\n";
  }
  for (const auto& u : user) {
    out_hlsl += "  _patch." + u.fieldName + (u.isArray1 ? "[0]" : "") + " = " + PackStructFieldExpr("oPC", u.reg, u, ctx.patchRegTypes) + ";\n";
  }
  out_hlsl += "  return _patch;\n}\n\n";

  // Main HS entry point
  out_hlsl += "[domain(\"" + std::string(dom_str) + "\")]\n";
  out_hlsl += "[partitioning(\"" + std::string(TessPartitionStr(part)) + "\")]\n";
  out_hlsl += "[outputtopology(\"" + std::string(TessOutPrimStr(out_prim)) + "\")]\n";
  out_hlsl += "[outputcontrolpoints(" + std::to_string(out_cp) + ")]\n";
  out_hlsl += "[patchconstantfunc(\"PatchConstantFunc\")]\n";
  if (has_max_tess) {
    out_hlsl += "[maxtessfactor(" + FormatFloat32([&] {
                  uint32_t b = 0;
                  std::memcpy(&b, &max_tess, sizeof(b));
                  return b;
                }(),
                                                  ctx)
                + ")]\n";
  }
  out_hlsl += "HSOut main(InputPatch<HSIn, " + std::to_string(in_cp) + "> ip,\n";
  out_hlsl += "           uint vOutputControlPointID: SV_OutputControlPointID";
  if (ctrl_phase_idx != SIZE_MAX && PhaseUsesOperandType(ctx.shader.phases[ctrl_phase_idx], dxbc::OperandType::InputPrimitiveId)) {
    out_hlsl += ",\n           uint vPrim: SV_PrimitiveID";
  }
  out_hlsl += ") {\n";
  if (ctrl_phase_idx != SIZE_MAX) {
    if (in_slots > 0) {
      const std::string it = VectorTypeName(in_arr_type, 4);
      out_hlsl += "  " + it + " vicp[" + std::to_string(in_cp) + "][" + std::to_string(in_slots) + "];\n";
      out_hlsl += "  [unroll]\n  for (uint _i = 0u; _i < " + std::to_string(in_cp) + "u; ++_i) {\n";
      EmitUnpackArray("vicp", "_i", in_slots, ctx.inputRegTypes, ctx.sigs.inputs,
                      "ip[_i]", out_hlsl);
      out_hlsl += "  }\n";
    }
    if (out_slots > 0) {
      const std::string ot = VectorTypeName(out_arr_type, 4);
      out_hlsl += "  " + ot + " oRaw[" + std::to_string(out_slots) + "] = (" + ot + "[" + std::to_string(out_slots) + "])0;\n";
    }
    out_hlsl += cp_temps;
    out_hlsl += cp_body;
  } else {
    // Passthrough control point phase
    out_hlsl += "  HSOut _ho = (HSOut)0;\n";
    for (const auto& f : ctx.sigs.outputs) {
      if (f.reg == 0xFFFFFFFFu) continue;
      for (const auto& inf : ctx.sigs.inputs) {
        if (inf.reg == f.reg && inf.mask == f.mask) {
          out_hlsl += "  _ho." + f.fieldName + (f.isArray1 ? "[0]" : "") + " = ip[vOutputControlPointID]." + inf.fieldName + (inf.isArray1 ? "[0]" : "") + ";\n";
          break;
        }
      }
    }
    out_hlsl += "  return _ho;\n";
  }
  out_hlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

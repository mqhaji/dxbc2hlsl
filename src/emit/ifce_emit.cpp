// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <algorithm>
#include <map>

namespace dxbc2hlsl::emit {

namespace {

std::string SigTypeStr(const analysis::SigField& f) {
  if (f.sysVal == dxbc::SystemValue::IsFrontFace) return "bool";
  if (f.isScalarSysVal || f.laneCount == 1) return ScalarTypeName(f.type);
  return VectorTypeName(f.type, f.laneCount);
}

bool HasInputSysVal(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.numOperands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

}  // namespace

bool EmitInterfaceShader(EmitContext& ctx, std::string& outHlsl,
                         std::string& error) {
  const auto& phase = ctx.shader.phases[0];
  ctx.phaseIdx = 0;
  ctx.hasSubroutines = true;
  ctx.returnsStruct = (ctx.shader.stage != dxbc::ShaderStage::Compute &&
                       !ctx.sigs.outputs.empty());

  struct IfaceDecl {
    uint32_t id = 0;
    uint32_t numMethods = 0;
    uint32_t arraySize = 1;
    std::vector<uint32_t> tableIds;
  };
  std::vector<IfaceDecl> ifaces;
  std::map<uint32_t, std::vector<uint32_t>> funcTables;
  for (const auto& d : phase.decls) {
    if (d.opcode == dxbc::Opcode::DclInterface) {
      IfaceDecl id;
      id.id = d.interfaceId;
      id.numMethods = d.interfaceTableLength;
      id.arraySize = d.interfaceArrayLength ? d.interfaceArrayLength : 1u;
      id.tableIds = d.tableEntries;
      ifaces.push_back(id);
      ctx.ifaceArraySizes[id.id] = id.arraySize;
    } else if (d.opcode == dxbc::Opcode::DclFunctionTable) {
      funcTables[d.funcTableId] = d.tableEntries;
    }
  }

  // Split instructions into main vs Label blocks (function bodies and subroutines).
  size_t firstLabel = phase.insts.size();
  for (size_t i = 0; i < phase.insts.size(); ++i) {
    if (phase.insts[i].opcode == dxbc::Opcode::Label) {
      firstLabel = i;
      break;
    }
  }

  // Identify which label IDs belong to function bodies (interface methods).
  std::map<uint32_t, bool> isFuncBodyLabel;
  for (const auto& [ftId, bodies] : funcTables) {
    (void)ftId;
    for (uint32_t fbId : bodies) isFuncBodyLabel[fbId] = true;
  }

  // Track max _this_cb row accessed per function body.
  std::map<uint32_t, std::string> labelCode;
  std::map<uint32_t, uint32_t> bodyMaxThisCb;
  std::vector<uint32_t> regularSubLabels;

  ctx.inSubroutine = true;
  size_t idx = firstLabel;
  while (idx < phase.insts.size()) {
    if (phase.insts[idx].opcode != dxbc::Opcode::Label) {
      ++idx;
      continue;
    }
    const auto& lblOp = phase.insts[idx].operands[0];
    const uint32_t lblId = lblOp.Reg();
    const bool isBody = (lblOp.type == dxbc::OperandType::FunctionBody) ||
                        isFuncBodyLabel.count(lblId) > 0;
    ctx.inInterfaceBody = isBody;
    ctx.body.clear();
    ctx.indent = isBody ? 2 : 1;
    ++idx;
    uint32_t maxRow = 0;
    while (idx < phase.insts.size() &&
           phase.insts[idx].opcode != dxbc::Opcode::Label) {
      const auto& inst = phase.insts[idx];
      if (isBody) {
        for (uint32_t oi = 0; oi < inst.numOperands; ++oi) {
          const auto& op = inst.operands[oi];
          if (op.type == dxbc::OperandType::ConstantBuffer &&
              op.indexDims >= 2 &&
              op.indices[0].rep != dxbc::IndexRep::Imm32) {
            const uint32_t row = static_cast<uint32_t>(op.indices[1].imm);
            if (row + 1u > maxRow) maxRow = row + 1u;
          }
        }
      }
      if (!EmitSingleInstAll(inst, static_cast<uint32_t>(idx), ctx, error)) {
        return false;
      }
      ++idx;
    }
    labelCode[lblId] = ctx.body;
    bodyMaxThisCb[lblId] = maxRow;
    if (!isBody) regularSubLabels.push_back(lblId);
  }

  // Emit main body.
  ctx.inSubroutine = false;
  ctx.inInterfaceBody = false;
  ctx.body.clear();
  ctx.indent = 1;
  for (size_t k = 0; k < firstLabel; ++k) {
    if (!EmitSingleInstAll(phase.insts[k], static_cast<uint32_t>(k), ctx, error)) {
      return false;
    }
  }
  const std::string mainBody = ctx.body;

  // Assemble HLSL: resources, structs, static globals, interfaces, classes, subs, main.
  EmitResourceDeclsOnly(ctx, outHlsl);
  const std::string outStruct = OutStructName(ctx.shader.stage);
  if (ctx.returnsStruct) {
    outHlsl += "struct " + outStruct + " {\n";
    for (const auto& f : ctx.sigs.outputs) {
      outHlsl += "  " + SigTypeStr(f) + " " + f.fieldName +
                 (f.isArray1 ? "[1]" : "") + " : " + f.semantic + ";\n";
    }
    outHlsl += "};\n\nstatic " + outStruct + " o;\n";
  }
  for (const auto& f : ctx.sigs.inputs) {
    outHlsl += "static " + SigTypeStr(f) + " " + f.fieldName +
               (f.isArray1 ? "[1]" : "") + ";\n";
  }
  if (HasInputSysVal(ctx.shader, dxbc::OperandType::InputPrimitiveId)) {
    outHlsl += "static uint vPrim;\n";
  }
  if (HasInputSysVal(ctx.shader, dxbc::OperandType::InputCoverageMask)) {
    outHlsl += "static uint vCoverage;\n";
  }
  EmitTempDecls(ctx, outHlsl, "static ", "");
  for (uint32_t lbl : regularSubLabels) {
    outHlsl += "void sub_l" + std::to_string(lbl) + "();\n";
  }
  outHlsl.push_back('\n');

  // Interfaces & concrete class implementations
  for (const auto& id : ifaces) {
    outHlsl += "interface IFp" + std::to_string(id.id) + " {\n";
    for (uint32_t m = 0; m < id.numMethods; ++m) {
      outHlsl += "  void m" + std::to_string(m) + "();\n";
    }
    outHlsl += "};\n\n";
  }
  for (const auto& id : ifaces) {
    for (uint32_t ftId : id.tableIds) {
      uint32_t stride = 0;
      if (ctx.ifce && ctx.ifce->valid) {
        const auto tit = ctx.ifce->tableIdToTypeId.find(ftId);
        if (tit != ctx.ifce->tableIdToTypeId.end() &&
            tit->second < ctx.ifce->classTypes.size()) {
          stride = std::max(
              stride,
              static_cast<uint32_t>(ctx.ifce->classTypes[tit->second].cbStride));
        }
      }
      const auto fti = funcTables.find(ftId);
      if (fti != funcTables.end()) {
        for (uint32_t fbId : fti->second) {
          stride = std::max(stride, bodyMaxThisCb[fbId]);
        }
      }
      outHlsl += "class CFt" + std::to_string(ftId) + " : IFp" +
                 std::to_string(id.id) + " {\n";
      if (stride > 0) {
        outHlsl += "  float4 _this_cb[" + std::to_string(stride) + "];\n";
      }
      for (uint32_t m = 0; m < id.numMethods; ++m) {
        outHlsl += "  void m" + std::to_string(m) + "() {\n";
        if (fti != funcTables.end() && m < fti->second.size()) {
          outHlsl += labelCode[fti->second[m]];
        }
        outHlsl += "  }\n";
      }
      outHlsl += "};\n\n";
    }
  }
  for (const auto& id : ifaces) {
    outHlsl += "IFp" + std::to_string(id.id) + " fp" + std::to_string(id.id);
    if (id.arraySize > 1) {
      outHlsl += "[" + std::to_string(id.arraySize) + "]";
    }
    outHlsl += ";\n";
  }
  outHlsl.push_back('\n');

  for (uint32_t lbl : regularSubLabels) {
    outHlsl += "void sub_l" + std::to_string(lbl) + "() {\n" +
               labelCode[lbl] + "}\n\n";
  }

  // Entry point
  const std::string sigHeader =
      ctx.returnsStruct ? (outStruct + " main(") : "void main(";
  outHlsl += sigHeader;
  const std::string paramCont = ",\n" + std::string(sigHeader.size(), ' ');
  bool first = true;
  std::string copies;
  for (const auto& f : ctx.sigs.inputs) {
    if (!first) outHlsl += paramCont;
    first = false;
    if (ctx.shader.stage == dxbc::ShaderStage::Pixel && !f.isPostInterpSysVal) {
      outHlsl += analysis::InterpolationQualifier(f.interp);
    }
    const std::string pn = "_in_" + f.fieldName;
    outHlsl += SigTypeStr(f) + " " + pn + (f.isArray1 ? "[1]" : "") + " : " +
               f.semantic;
    copies += "  " + f.fieldName + (f.isArray1 ? "[0]" : "") + " = " + pn +
              (f.isArray1 ? "[0]" : "") + ";\n";
  }
  outHlsl += ") {\n";
  if (ctx.returnsStruct) outHlsl += "  o = (" + outStruct + ")0;\n";
  outHlsl += copies;
  outHlsl += mainBody;
  outHlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

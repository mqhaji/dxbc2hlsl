// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/emitter.h"

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

bool HasSysVal(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& phase : shader.phases) {
    for (const auto& d : phase.decls) {
      if (d.numOperands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

bool HasInterfaces(const dxbc::DecodedShader& shader) {
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DclInterface) return true;
    }
  }
  return false;
}

void AppendMainSignatureWithGlobals(EmitContext& ctx, std::string& out) {
  const bool is_cs = (ctx.shader.stage == dxbc::ShaderStage::Compute);
  if (is_cs) {
    out += "[numthreads(" + std::to_string(ctx.shader.threadGroupSize[0]) + ", " + std::to_string(ctx.shader.threadGroupSize[1]) + ", " + std::to_string(ctx.shader.threadGroupSize[2]) + ")]\n";
  }
  if ((ctx.shader.globalFlags & dxbc::GlobalFlags::kForceEarlyDepthStencil) != 0) {
    out += "[earlydepthstencil]\n";
  }
  const std::string out_struct = OutStructName(ctx.shader.stage);
  const std::string sig_header =
      ctx.returnsStruct ? (out_struct + " main(") : "void main(";
  out += sig_header;
  const std::string param_cont = ",\n" + std::string(sig_header.size(), ' ');
  bool first = true;
  std::string copies;
  auto add_param = [&](const std::string& p, const std::string& dst_global,
                       const std::string& src_param) {
    if (!first) out += param_cont;
    first = false;
    out += p;
    copies += "  " + dst_global + " = " + src_param + ";\n";
  };

  if (!is_cs) {
    for (const auto& f : ctx.sigs.inputs) {
      std::string type;
      if (f.sysVal == dxbc::SystemValue::IsFrontFace) {
        type = "bool";
      } else if (f.isScalarSysVal || f.laneCount == 1) {
        type = ScalarTypeName(f.type);
      } else {
        type = VectorTypeName(f.type, f.laneCount);
      }
      std::string p;
      if (ctx.shader.stage == dxbc::ShaderStage::Pixel && !f.isPostInterpSysVal) {
        p += analysis::InterpolationQualifier(f.interp);
      }
      const std::string pname = "_in_" + f.fieldName;
      p += type + " " + pname + (f.isArray1 ? "[1]" : "") + ": " + f.semantic;
      add_param(p, f.isArray1 ? (f.fieldName + "[0]") : f.fieldName,
                f.isArray1 ? (pname + "[0]") : pname);
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputPrimitiveId)) {
      add_param("uint _in_vPrim: SV_PrimitiveID", "vPrim", "_in_vPrim");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputCoverageMask)) {
      add_param("uint _in_vCoverage: SV_Coverage", "vCoverage", "_in_vCoverage");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InnerCoverage)) {
      add_param("uint _in_vInnerCoverage: SV_InnerCoverage", "vInnerCoverage",
                "_in_vInnerCoverage");
    }
  } else {
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputThreadId)) {
      add_param("uint3 _in_vThreadID: SV_DispatchThreadID", "vThreadID",
                "_in_vThreadID");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputThreadGroupId)) {
      add_param("uint3 _in_vThreadGroupID: SV_GroupID", "vThreadGroupID",
                "_in_vThreadGroupID");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::InputThreadIdInGroup)) {
      add_param("uint3 _in_vThreadIDInGroup: SV_GroupThreadID",
                "vThreadIDInGroup", "_in_vThreadIDInGroup");
    }
    if (HasSysVal(ctx.shader,
                  dxbc::OperandType::InputThreadIdInGroupFlattened)) {
      add_param("uint _in_vThreadIDInGroupFlattened: SV_GroupIndex",
                "vThreadIDInGroupFlattened", "_in_vThreadIDInGroupFlattened");
    }
  }
  out += ") {\n";
  if (ctx.returnsStruct) out += "  o = (" + out_struct + ")0;\n";
  out += copies;
}

}  // namespace

bool EmitSingleInstAll(const dxbc::Instruction& inst, uint32_t inst_idx,
                       EmitContext& ctx, std::string& error) {
  if (EmitCollapsedInst(inst_idx, ctx)) return true;
  if (EmitAluInst(inst, inst_idx, ctx)) return true;
  if (EmitDoubleInst(inst, inst_idx, ctx)) return true;
  if (EmitFlowInst(inst, inst_idx, ctx)) return true;
  if (EmitTexInst(inst, inst_idx, ctx)) return true;
  if (EmitMemInst(inst, inst_idx, ctx)) return true;
  error = "Unhandled opcode " + std::to_string(static_cast<uint32_t>(inst.opcode)) + " at inst " + std::to_string(inst_idx);
  return false;
}

bool EmitHlsl(const dxbc::DecodedShader& shader,
              const analysis::ShaderLayout& layout,
              const analysis::SignatureLayout& sigs,
              const analysis::ShaderTypeAnalysis& types,
              const dxbc::IfceInfo& ifce, const dxbc::DebugInfo& debug_info,
              const Options& options, std::string& out_hlsl,
              std::string& error) {
  out_hlsl.clear();
  const size_t est_insts = shader.phases.empty() ? 0 : shader.phases[0].insts.size();
  out_hlsl.reserve(est_insts * 64 + 2048);

  EmitContext ctx{shader, layout, sigs, types};
  ctx.ifce = &ifce;
  ctx.debugInfo = &debug_info;
  ctx.mode = options.mode;
  ctx.emitDebugNames = options.emitDebugNames;
  ctx.emitComments = options.emitComments;
  ctx.body.reserve(est_insts * 64 + 1024);
  ctx.returnsStruct = (shader.stage != dxbc::ShaderStage::Compute && !sigs.outputs.empty());
  ctx.phaseIdx = 0;

  if (shader.phases.empty()) {
    EmitDecls(ctx, out_hlsl);
    out_hlsl += "}\n";
    return true;
  }

  // Stage-specific dispatch (GS / DS / HS / IFCE)
  if (shader.stage == dxbc::ShaderStage::Geometry) {
    return EmitGeometryShader(ctx, out_hlsl, error);
  }
  if (shader.stage == dxbc::ShaderStage::Domain) {
    return EmitDomainShader(ctx, out_hlsl, error);
  }
  if (shader.stage == dxbc::ShaderStage::Hull) {
    return EmitHullShader(ctx, out_hlsl, error);
  }
  if (HasInterfaces(shader)) {
    return EmitInterfaceShader(ctx, out_hlsl, error);
  }

  const auto& phase = shader.phases[0];
  const auto& pt = ctx.PhaseTypes();
  ctx.hasSubroutines = pt.hasSubroutines;
  ctx.singleReturnOutput =
      (ctx.mode == Mode::Readable && (shader.stage == dxbc::ShaderStage::Vertex || shader.stage == dxbc::ShaderStage::Pixel) && !ctx.hasSubroutines && !HasInterfaces(shader) && sigs.outputs.size() == 1 && !sigs.outputs[0].isArray1 && sigs.outputs[0].interp != dxbc::InterpolationMode::Constant);
  ctx.returnsStruct = (!ctx.singleReturnOutput && shader.stage != dxbc::ShaderStage::Compute && !sigs.outputs.empty());

  if (ctx.mode == Mode::Readable) {
    const size_t n = phase.insts.size();
    ctx.isElseIfHead.assign(n, 0);
    ctx.skipEndIf.assign(n, 0);
    std::vector<size_t> match_end(n, n);
    std::vector<size_t> if_stack;
    for (size_t k = 0; k < n; ++k) {
      const auto op = phase.insts[k].opcode;
      if (op == dxbc::Opcode::If || op == dxbc::Opcode::Loop || op == dxbc::Opcode::Switch) {
        if_stack.push_back(k);
      } else if (op == dxbc::Opcode::EndIf || op == dxbc::Opcode::EndLoop || op == dxbc::Opcode::EndSwitch) {
        if (!if_stack.empty()) {
          match_end[if_stack.back()] = k;
          if_stack.pop_back();
        }
      }
    }
    auto next_live = [&](size_t idx) -> size_t {
      while (idx < n && pt.IsDefSkipped(static_cast<uint32_t>(idx))) ++idx;
      return idx;
    };
    std::vector<size_t> else_for_if(n, n);
    std::vector<size_t> stack2;
    for (size_t k = 0; k < n; ++k) {
      const auto op = phase.insts[k].opcode;
      if (op == dxbc::Opcode::If)
        stack2.push_back(k);
      else if (op == dxbc::Opcode::Else && !stack2.empty()) {
        else_for_if[stack2.back()] = k;
      } else if (op == dxbc::Opcode::EndIf && !stack2.empty()) {
        stack2.pop_back();
      }
    }
    for (size_t outer_if = 0; outer_if < n; ++outer_if) {
      const size_t e = else_for_if[outer_if];
      const size_t outer_end = match_end[outer_if];
      if (e >= n || outer_end >= n) continue;
      const size_t inner_if = next_live(e + 1);
      if (inner_if >= outer_end || phase.insts[inner_if].opcode != dxbc::Opcode::If) {
        continue;
      }
      const size_t inner_end = match_end[inner_if];
      if (inner_end >= outer_end) continue;
      if (next_live(inner_end + 1) == outer_end) {
        ctx.isElseIfHead[e] = 1;
        ctx.isElseIfHead[inner_if] = 2;
        ctx.skipEndIf[inner_end] = 1;
      }
    }
    ctx.loopHeaderBreak.assign(n, -1);
    ctx.skipInst.assign(n, 0);
    ctx.mergedIfConds.clear();
    for (size_t outer_if = 0; outer_if < n; ++outer_if) {
      if (phase.insts[outer_if].opcode != dxbc::Opcode::If) continue;
      if (ctx.skipInst[outer_if] != 0) continue;
      if (else_for_if[outer_if] < n) continue;
      const size_t outer_end = match_end[outer_if];
      if (outer_end >= n) continue;
      size_t cur_if = outer_if;
      size_t cur_end = outer_end;
      std::vector<uint32_t> chain;
      while (true) {
        const size_t inner = next_live(cur_if + 1);
        if (inner >= cur_end || phase.insts[inner].opcode != dxbc::Opcode::If) {
          break;
        }
        if (else_for_if[inner] < n) break;
        const size_t inner_end = match_end[inner];
        if (inner_end >= cur_end || next_live(inner_end + 1) != cur_end) break;
        chain.push_back(static_cast<uint32_t>(inner));
        ctx.skipInst[inner] = 1;
        ctx.skipEndIf[inner_end] = 1;
        cur_if = inner;
        cur_end = inner_end;
      }
      if (!chain.empty()) {
        ctx.mergedIfConds[static_cast<uint32_t>(outer_if)] = std::move(chain);
      }
    }
    ctx.loopForHeader.clear();
    for (size_t lp = 0; lp < n; ++lp) {
      if (phase.insts[lp].opcode != dxbc::Opcode::Loop) continue;
      const size_t end_lp = match_end[lp];
      if (end_lp >= n) continue;
      const size_t bc = next_live(lp + 1);
      if (bc >= end_lp || phase.insts[bc].opcode != dxbc::Opcode::BreakC) continue;
      ctx.loopHeaderBreak[lp] = static_cast<int32_t>(bc);
      ctx.skipInst[bc] = 1;

      // Conservative 100%-exact `[loop] for (init; cond; step) {` reconstruction:
      // Requires zero Continue/ContinueC targeting this loop (at loopNest==0,
      // including inside nested if/switch blocks) so moving the bottom step into
      // the for-header is strictly equivalent.
      bool has_continue_for_loop = false;
      int nest = 0;
      int loop_nest = 0;
      size_t last_live = n;
      for (size_t k = bc + 1; k < end_lp; ++k) {
        const auto op = phase.insts[k].opcode;
        if (op == dxbc::Opcode::If || op == dxbc::Opcode::Loop || op == dxbc::Opcode::Switch) {
          if (nest == 0 && !pt.IsDefSkipped(static_cast<uint32_t>(k)) && ctx.skipInst[k] == 0) {
            last_live = n;
          }
          ++nest;
          if (op == dxbc::Opcode::Loop) ++loop_nest;
          continue;
        }
        if (op == dxbc::Opcode::EndIf || op == dxbc::Opcode::EndLoop || op == dxbc::Opcode::EndSwitch) {
          --nest;
          if (op == dxbc::Opcode::EndLoop) --loop_nest;
          if (nest == 0) last_live = n;
          continue;
        }
        if (loop_nest == 0 && (op == dxbc::Opcode::Continue || op == dxbc::Opcode::ContinueC)) {
          has_continue_for_loop = true;
          break;
        }
        if (nest == 0 && !pt.IsDefSkipped(static_cast<uint32_t>(k)) && ctx.skipInst[k] == 0 && op != dxbc::Opcode::Nop) {
          last_live = k;
        }
      }
      if (has_continue_for_loop || last_live >= end_lp) continue;

      const auto& step_i = phase.insts[last_live];
      if (step_i.opcode != dxbc::Opcode::IAdd || step_i.saturate || step_i.numOperands < 3) {
        continue;
      }
      const uint32_t step_idx = static_cast<uint32_t>(last_live);
      if (step_idx < pt.hasCollapse.size() && pt.hasCollapse[step_idx]) continue;
      const auto& s_dst = step_i.operands[0];
      const auto& s_src1 = step_i.operands[1];
      const auto& s_src2 = step_i.operands[2];
      if (s_dst.type != dxbc::OperandType::Temp || s_src1.type != dxbc::OperandType::Temp || s_dst.Reg() != s_src1.Reg() || s_src1.modifier != dxbc::OperandModifier::None || s_src2.type != dxbc::OperandType::Immediate32 || s_src2.modifier != dxbc::OperandModifier::None) {
        continue;
      }
      const uint8_t wm = s_dst.writeMask & 0xFu;
      if (MaskLaneCount(wm) != 1) continue;
      uint8_t lane = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((wm & (1u << c)) != 0) lane = c;
      }
      if (s_src1.SourceLane(lane) != lane) continue;
      if (pt.GetFusedDefInst(step_idx, 1, lane) >= 0) continue;
      const StorageBank db = pt.GetDefBank(step_idx, 0, lane);
      const StorageBank ub = pt.GetUseBank(step_idx, 1, lane);
      if (db != ub || (db != StorageBank::Sint32 && db != StorageBank::Uint32)) {
        continue;
      }
      const ValueType vt = BankToValueType(db);
      const std::string lhs = TempName(s_dst.Reg(), db) + "." + LaneChar(lane);
      const uint32_t step_bits = s_src2.imm32[s_src2.SourceLane(lane)];
      std::string step_expr;
      if (vt == ValueType::Sint32) {
        const int32_t sv = static_cast<int32_t>(step_bits);
        if (sv == 1)
          step_expr = lhs + "++";
        else if (sv == -1)
          step_expr = lhs + "--";
        else
          step_expr = lhs + " += " + FormatSint32(step_bits);
      } else {
        if (step_bits == 1u)
          step_expr = lhs + "++";
        else
          step_expr = lhs + " += " + FormatUint32(step_bits);
      }

      // Optional safe init fold: immediately preceding live instruction is a
      // single-lane immediate Mov to the exact same (reg, lane, bank).
      std::string init_expr;
      size_t prev_live = n;
      for (size_t k = lp; k-- > 0;) {
        if (pt.IsDefSkipped(static_cast<uint32_t>(k)) || ctx.skipInst[k] != 0 || phase.insts[k].opcode == dxbc::Opcode::Nop) {
          continue;
        }
        prev_live = k;
        break;
      }
      if (prev_live < lp) {
        const auto& init_i = phase.insts[prev_live];
        const uint32_t init_idx = static_cast<uint32_t>(prev_live);
        if (init_i.opcode == dxbc::Opcode::Mov && !init_i.saturate && init_i.numOperands >= 2 && !(init_idx < pt.hasCollapse.size() && pt.hasCollapse[init_idx]) && init_i.operands[0].type == dxbc::OperandType::Temp && init_i.operands[0].Reg() == s_dst.Reg() && (init_i.operands[0].writeMask & 0xFu) == wm && init_i.operands[1].type == dxbc::OperandType::Immediate32 && init_i.operands[1].modifier == dxbc::OperandModifier::None && pt.GetDefBank(init_idx, 0, lane) == db) {
          const uint32_t init_bits =
              init_i.operands[1].imm32[init_i.operands[1].SourceLane(lane)];
          init_expr = lhs + " = " + (vt == ValueType::Sint32 ? FormatSint32(init_bits) : FormatUint32(init_bits));
          ctx.skipInst[init_idx] = 1;
        }
      }

      // Format condition via EmitFlowInst's exact helper by emitting a dummy call
      // into ctx.body, saving, and restoring ctx.body.
      const size_t saved_len = ctx.body.size();
      const int saved_indent = ctx.indent;
      ctx.indent = 0;
      EmitFlowInst(phase.insts[lp], static_cast<uint32_t>(lp), ctx);
      std::string while_line = ctx.body.substr(saved_len);
      ctx.body.resize(saved_len);
      ctx.indent = saved_indent;
      const std::string pfx = "[loop]\nwhile (";
      const size_t pos = while_line.find(pfx);
      if (pos != std::string::npos) {
        const size_t c_start = pos + pfx.size();
        const size_t c_end = while_line.rfind(") {");
        if (c_end != std::string::npos && c_end > c_start) {
          const std::string cond_expr = while_line.substr(c_start, c_end - c_start);
          ctx.loopForHeader[static_cast<uint32_t>(lp)] =
              "for (" + init_expr + "; " + cond_expr + "; " + step_expr + ") {";
          ctx.skipInst[step_idx] = 1;
        }
      }
    }
  }

  if (!ctx.hasSubroutines) {
    for (uint32_t i = 0; i < phase.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      if (i < ctx.skipInst.size() && ctx.skipInst[i] != 0) continue;
      if (!EmitSingleInstAll(phase.insts[i], i, ctx, error)) return false;
    }
    EmitDecls(ctx, out_hlsl);
    out_hlsl += ctx.body;
    out_hlsl += "}\n";
    return true;
  }

  // Subroutine path: split at first Label. Emit each sub_lK() before main().
  size_t first_label = phase.insts.size();
  for (size_t i = 0; i < phase.insts.size(); ++i) {
    if (phase.insts[i].opcode == dxbc::Opcode::Label) {
      first_label = i;
      break;
    }
  }

  std::string subs_code;
  ctx.inSubroutine = true;
  size_t i = first_label;
  while (i < phase.insts.size()) {
    if (phase.insts[i].opcode != dxbc::Opcode::Label) {
      ++i;
      continue;
    }
    const uint32_t lbl = phase.insts[i].operands[0].Reg();
    ctx.body.clear();
    ctx.indent = 1;
    ++i;
    while (i < phase.insts.size() && phase.insts[i].opcode != dxbc::Opcode::Label) {
      if (!EmitSingleInstAll(phase.insts[i], static_cast<uint32_t>(i), ctx, error)) {
        return false;
      }
      ++i;
    }
    subs_code += "void sub_l" + std::to_string(lbl) + "() {\n" + ctx.body + "}\n\n";
  }

  // Emit main() instructions before firstLabel.
  ctx.inSubroutine = false;
  ctx.body.clear();
  ctx.indent = 1;
  for (size_t k = 0; k < first_label; ++k) {
    if (pt.IsDefSkipped(static_cast<uint32_t>(k))) continue;
    if (!EmitSingleInstAll(phase.insts[k], static_cast<uint32_t>(k), ctx, error)) {
      return false;
    }
  }

  EmitDecls(ctx, out_hlsl);
  out_hlsl += subs_code;
  AppendMainSignatureWithGlobals(ctx, out_hlsl);
  out_hlsl += ctx.body;
  out_hlsl += "}\n";
  return true;
}

}  // namespace dxbc2hlsl::emit

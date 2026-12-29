// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/emitter.h"

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

bool HasSysVal(const dxbc::DecodedShader& shader, dxbc::OperandType t) {
  for (const auto& phase : shader.phases) {
    for (const auto& d : phase.decls) {
      if (d.num_operands > 0 && d.operands[0].type == t) return true;
    }
  }
  return false;
}

bool HasInterfaces(const dxbc::DecodedShader& shader) {
  for (const auto& ph : shader.phases) {
    for (const auto& d : ph.decls) {
      if (d.opcode == dxbc::Opcode::DCL_INTERFACE) return true;
    }
  }
  return false;
}

void AppendMainSignatureWithGlobals(EmitContext& ctx, std::string& out) {
  const bool is_cs = (ctx.shader.stage == dxbc::ShaderStage::COMPUTE);
  if (is_cs) {
    out += "[numthreads(" + std::to_string(ctx.shader.thread_group_size[0]) + ", " + std::to_string(ctx.shader.thread_group_size[1]) + ", " + std::to_string(ctx.shader.thread_group_size[2]) + ")]\n";
  }
  if ((ctx.shader.global_flags & dxbc::global_flags::FORCE_EARLY_DEPTH_STENCIL) != 0) {
    out += "[earlydepthstencil]\n";
  }
  const std::string out_struct = OutStructName(ctx.shader.stage);
  const std::string sig_header =
      ctx.returns_struct ? (out_struct + " main(") : "void main(";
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
      if (f.sys_val == dxbc::SystemValue::IS_FRONT_FACE) {
        type = "bool";
      } else if (f.is_scalar_sys_val || f.lane_count == 1) {
        type = ScalarTypeName(f.type);
      } else {
        type = VectorTypeName(f.type, f.lane_count);
      }
      std::string p;
      if (ctx.shader.stage == dxbc::ShaderStage::PIXEL && !f.is_post_interp_sys_val) {
        p += analysis::InterpolationQualifier(f.interp);
      }
      const std::string pname = "_in_" + f.field_name;
      p += type;
      p.push_back(' ');
      p += pname;
      if (f.is_array1) p += "[1]";
      p += ": ";
      p += f.semantic;
      add_param(p, f.is_array1 ? (f.field_name + "[0]") : f.field_name,
                f.is_array1 ? (pname + "[0]") : pname);
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::INPUT_PRIMITIVE_ID)) {
      add_param("uint _in_vPrim: SV_PrimitiveID", "vPrim", "_in_vPrim");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::INPUT_COVERAGE_MASK)) {
      add_param("uint _in_vCoverage: SV_Coverage", "vCoverage", "_in_vCoverage");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::INNER_COVERAGE)) {
      add_param("uint _in_vInnerCoverage: SV_InnerCoverage", "vInnerCoverage",
                "_in_vInnerCoverage");
    }
  } else {
    if (HasSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID)) {
      add_param("uint3 _in_vThreadID: SV_DispatchThreadID", "vThreadID",
                "_in_vThreadID");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_GROUP_ID)) {
      add_param("uint3 _in_vThreadGroupID: SV_GroupID", "vThreadGroupID",
                "_in_vThreadGroupID");
    }
    if (HasSysVal(ctx.shader, dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP)) {
      add_param("uint3 _in_vThreadIDInGroup: SV_GroupThreadID",
                "vThreadIDInGroup", "_in_vThreadIDInGroup");
    }
    if (HasSysVal(ctx.shader,
                  dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED)) {
      add_param("uint _in_vThreadIDInGroupFlattened: SV_GroupIndex",
                "vThreadIDInGroupFlattened", "_in_vThreadIDInGroupFlattened");
    }
  }
  out += ") {\n";
  if (ctx.returns_struct) out += "  o = (" + out_struct + ")0;\n";
  out += copies;
}

bool AllActiveUint32Def(const dxbc::Instruction& inst, uint32_t inst_idx,
                        const analysis::PhaseTypeInfo& pt) {
  const uint8_t mask = inst.operands[0].write_mask & 0xFu;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    if (pt.GetDefBank(inst_idx, 0, c) != StorageBank::UINT32) return false;
  }
  return mask != 0;
}

bool IsNoOpSelfInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                    const analysis::PhaseTypeInfo& pt) {
  using Op = dxbc::Opcode;
  if (inst.opcode == Op::MOV) {
    return IsNoOpSelfCopy(inst, inst_idx, 1, pt);
  }
  if (inst.num_operands < 3) return false;
  const uint8_t mask = inst.operands[0].write_mask & 0xFu;
  if (inst.opcode == Op::AND && AllActiveUint32Def(inst, inst_idx, pt)) {
    if (IsUniformImmBits(inst.operands[2], mask, 0xFFFFFFFFu)) {
      return IsNoOpSelfCopy(inst, inst_idx, 1, pt);
    }
    if (IsUniformImmBits(inst.operands[1], mask, 0xFFFFFFFFu)) {
      return IsNoOpSelfCopy(inst, inst_idx, 2, pt);
    }
    return false;
  }
  if ((inst.opcode == Op::OR || inst.opcode == Op::XOR) && AllActiveUint32Def(inst, inst_idx, pt)) {
    if (IsUniformImmBits(inst.operands[2], mask, 0u)) {
      return IsNoOpSelfCopy(inst, inst_idx, 1, pt);
    }
    if (IsUniformImmBits(inst.operands[1], mask, 0u)) {
      return IsNoOpSelfCopy(inst, inst_idx, 2, pt);
    }
    return false;
  }
  if (inst.opcode == Op::I_ADD && mask != 0) {
    bool all_int = true;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const auto db = pt.GetDefBank(inst_idx, 0, c);
      if (db != StorageBank::UINT32 && db != StorageBank::SINT32) {
        all_int = false;
        break;
      }
    }
    if (all_int) {
      const auto is_zero = [&](const dxbc::Operand& op) {
        return IsUniformImmBits(op, mask, 0u) || op.type == dxbc::OperandType::THIS_POINTER;
      };
      if (is_zero(inst.operands[2])) {
        return IsNoOpSelfCopy(inst, inst_idx, 1, pt);
      }
      if (is_zero(inst.operands[1])) {
        return IsNoOpSelfCopy(inst, inst_idx, 2, pt);
      }
    }
    return false;
  }
  if ((inst.opcode == Op::I_SHL || inst.opcode == Op::U_SHR || inst.opcode == Op::I_SHR) && mask != 0) {
    bool all_int = true;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const auto db = pt.GetDefBank(inst_idx, 0, c);
      if (db != StorageBank::UINT32 && db != StorageBank::SINT32) {
        all_int = false;
        break;
      }
    }
    if (all_int && inst.operands[2].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[2].modifier == dxbc::OperandModifier::NONE) {
      bool all_zero_shift = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) != 0 && (inst.operands[2].imm32[inst.operands[2].SourceLane(c)] & 31u) != 0u) {
          all_zero_shift = false;
          break;
        }
      }
      if (all_zero_shift) return IsNoOpSelfCopy(inst, inst_idx, 1, pt);
    }
    return false;
  }
  if ((inst.opcode == Op::I_MAD || inst.opcode == Op::U_MAD) && inst.num_operands >= 4 && mask != 0) {
    bool all_int = true;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const auto db = pt.GetDefBank(inst_idx, 0, c);
      if (db != StorageBank::UINT32 && db != StorageBank::SINT32) {
        all_int = false;
        break;
      }
    }
    if (all_int) {
      const auto is_zero = [&](const dxbc::Operand& op) {
        return IsUniformImmBits(op, mask, 0u) || op.type == dxbc::OperandType::THIS_POINTER;
      };
      if (is_zero(inst.operands[1]) || is_zero(inst.operands[2])) {
        return IsNoOpSelfCopy(inst, inst_idx, 3, pt);
      }
    }
    return false;
  }
  if (inst.opcode == Op::MOV_C && inst.num_operands >= 4 && inst.operands[1].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[1].modifier == dxbc::OperandModifier::NONE && mask != 0) {
    bool all_true = true;
    bool all_false = true;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const uint32_t bits = inst.operands[1].imm32[inst.operands[1].SourceLane(c)];
      if (bits == 0u)
        all_true = false;
      else
        all_false = false;
    }
    if (all_true) return IsNoOpSelfCopy(inst, inst_idx, 2, pt);
    if (all_false) return IsNoOpSelfCopy(inst, inst_idx, 3, pt);
  }
  return false;
}

bool TryEmitDebugFunctionComment(const dxbc::Instruction& inst,
                                 uint32_t inst_idx, EmitContext& ctx,
                                 uint32_t& out_fn_id) {
  if (!ctx.emit_debug_names || (ctx.mode != Mode::READABLE && !ctx.emit_comments)) {
    return false;
  }
  if (!ctx.debug_info || ctx.phase_idx != 0) return false;
  const auto& dbg = *ctx.debug_info;
  if (dbg.inst_function_ids.empty() || dbg.inst_function_ids.size() != ctx.shader.phases[0].insts.size() || inst_idx >= dbg.inst_function_ids.size()) {
    return false;
  }
  if (dbg.function_names.size() == 1 && dbg.function_names[0] == dbg.entry_point) {
    return false;
  }
  if (ctx.body.empty()) {
    ctx.last_emitted_fn_id = 0xFFFFFFFFu;
  }
  using Op = dxbc::Opcode;
  switch (inst.opcode) {
    case Op::NOP:
    case Op::ELSE:
    case Op::END_IF:
    case Op::END_LOOP:
    case Op::END_SWITCH:
    case Op::CASE:
    case Op::DEFAULT:
    case Op::LABEL:
      return false;
    case Op::IF:
      if (inst_idx < ctx.is_else_if_head.size() && ctx.is_else_if_head[inst_idx] == 2) {
        return false;
      }
      break;
    default:
      break;
  }
  const uint32_t fn_id = dbg.inst_function_ids[inst_idx];
  if (fn_id >= dbg.function_names.size() || fn_id == ctx.last_emitted_fn_id) {
    return false;
  }
  if (!ctx.body.empty() && !ctx.body.ends_with("{\n") && !ctx.body.ends_with(":\n") && !ctx.body.ends_with("\n\n")) {
    ctx.body.push_back('\n');
  }
  ctx.Line("// " + dbg.function_names[fn_id]);
  out_fn_id = fn_id;
  return true;
}

}  // namespace

bool IsNoOpSelfCopy(const dxbc::Instruction& inst, uint32_t inst_idx,
                    uint32_t src_op_idx, const analysis::PhaseTypeInfo& pt,
                    uint32_t dst_slot) {
  if (inst.saturate || inst.precise_mask != 0 || inst.num_operands <= src_op_idx || inst.num_operands <= dst_slot) {
    return false;
  }
  const auto& dst = inst.operands[dst_slot];
  const auto& src = inst.operands[src_op_idx];
  const uint8_t mask = dst.write_mask & 0xFu;
  if (dst.type != dxbc::OperandType::TEMP || src.type != dxbc::OperandType::TEMP || dst.Reg() != src.Reg() || src.modifier != dxbc::OperandModifier::NONE || dst.min_precision != dxbc::MinPrecision::DEFAULT || src.min_precision != dxbc::MinPrecision::DEFAULT || mask == 0) {
    return false;
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    if (src.SourceLane(c) != c || pt.GetFusedDefInst(inst_idx, src_op_idx, c) >= 0 || pt.GetDefBank(inst_idx, dst_slot, c) != pt.GetUseBank(inst_idx, src_op_idx, c)) {
      return false;
    }
  }
  return true;
}

bool EmitSingleInstAll(const dxbc::Instruction& inst, uint32_t inst_idx,
                       EmitContext& ctx, std::string& error) {
  const size_t body_before = ctx.body.size();
  uint32_t emitted_fn_id = ctx.last_emitted_fn_id;
  const bool emitted_comment =
      TryEmitDebugFunctionComment(inst, inst_idx, ctx, emitted_fn_id);
  const size_t body_after_comment = ctx.body.size();

  bool ok = EmitCollapsedInst(inst_idx, ctx) || EmitAluInst(inst, inst_idx, ctx) || EmitDoubleInst(inst, inst_idx, ctx) || EmitFlowInst(inst, inst_idx, ctx) || EmitTexInst(inst, inst_idx, ctx) || EmitMemInst(inst, inst_idx, ctx);
  if (emitted_comment) {
    if (!ok || ctx.body.size() == body_after_comment) {
      ctx.body.resize(body_before);
    } else {
      ctx.last_emitted_fn_id = emitted_fn_id;
    }
  }
  if (ok) return true;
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
  ctx.debug_info = &debug_info;
  ctx.mode = options.mode;
  ctx.emit_debug_names = options.emit_debug_names;
  ctx.emit_comments = options.emit_comments;
  ctx.body.reserve(est_insts * 64 + 1024);
  ctx.returns_struct = (shader.stage != dxbc::ShaderStage::COMPUTE && !sigs.outputs.empty());
  ctx.phase_idx = 0;

  if (shader.phases.empty()) {
    EmitDecls(ctx, out_hlsl);
    out_hlsl += "}\n";
    return true;
  }

  // Stage-specific dispatch (GS / DS / HS / IFCE)
  if (shader.stage == dxbc::ShaderStage::GEOMETRY) {
    return EmitGeometryShader(ctx, out_hlsl, error);
  }
  if (shader.stage == dxbc::ShaderStage::Domain) {
    return EmitDomainShader(ctx, out_hlsl, error);
  }
  if (shader.stage == dxbc::ShaderStage::HULL) {
    return EmitHullShader(ctx, out_hlsl, error);
  }
  if (HasInterfaces(shader)) {
    return EmitInterfaceShader(ctx, out_hlsl, error);
  }

  const auto& phase = shader.phases[0];
  const auto& pt = ctx.PhaseTypes();
  ctx.has_subroutines = pt.has_subroutines;
  ctx.single_return_output =
      (ctx.mode == Mode::READABLE && (shader.stage == dxbc::ShaderStage::VERTEX || shader.stage == dxbc::ShaderStage::PIXEL) && !ctx.has_subroutines && !HasInterfaces(shader) && sigs.outputs.size() == 1 && !sigs.outputs[0].is_array1 && sigs.outputs[0].interp != dxbc::InterpolationMode::CONSTANT);
  ctx.returns_struct = (!ctx.single_return_output && shader.stage != dxbc::ShaderStage::COMPUTE && !sigs.outputs.empty());

  if (ctx.mode == Mode::READABLE) {
    const size_t n = phase.insts.size();
    ctx.is_else_if_head.assign(n, 0);
    ctx.skip_end_if.assign(n, 0);
    ctx.skip_inst.assign(n, 0);
    for (size_t k = 0; k < n; ++k) {
      if (!pt.IsDefSkipped(static_cast<uint32_t>(k)) && IsNoOpSelfInst(phase.insts[k], static_cast<uint32_t>(k), pt)) {
        ctx.skip_inst[k] = 1;
      }
    }
    std::vector<size_t> match_end(n, n);
    std::vector<size_t> if_stack;
    for (size_t k = 0; k < n; ++k) {
      const auto op = phase.insts[k].opcode;
      if (op == dxbc::Opcode::IF || op == dxbc::Opcode::LOOP || op == dxbc::Opcode::SWITCH) {
        if_stack.push_back(k);
      } else if (op == dxbc::Opcode::END_IF || op == dxbc::Opcode::END_LOOP || op == dxbc::Opcode::END_SWITCH) {
        if (!if_stack.empty()) {
          match_end[if_stack.back()] = k;
          if_stack.pop_back();
        }
      }
    }
    auto next_live = [&](size_t idx) -> size_t {
      while (idx < n && (pt.IsDefSkipped(static_cast<uint32_t>(idx)) || ctx.skip_inst[idx] != 0 || phase.insts[idx].opcode == dxbc::Opcode::NOP)) {
        ++idx;
      }
      return idx;
    };
    std::vector<size_t> else_for_if(n, n);
    std::vector<size_t> stack2;
    for (size_t k = 0; k < n; ++k) {
      const auto op = phase.insts[k].opcode;
      if (op == dxbc::Opcode::IF)
        stack2.push_back(k);
      else if (op == dxbc::Opcode::ELSE && !stack2.empty()) {
        else_for_if[stack2.back()] = k;
      } else if (op == dxbc::Opcode::END_IF && !stack2.empty()) {
        stack2.pop_back();
      }
    }
    for (size_t outer_if = 0; outer_if < n; ++outer_if) {
      const size_t e = else_for_if[outer_if];
      const size_t outer_end = match_end[outer_if];
      if (e >= n || outer_end >= n) continue;
      const size_t inner_if = next_live(e + 1);
      if (inner_if >= outer_end || phase.insts[inner_if].opcode != dxbc::Opcode::IF) {
        continue;
      }
      const size_t inner_end = match_end[inner_if];
      if (inner_end >= outer_end) continue;
      if (next_live(inner_end + 1) == outer_end) {
        ctx.is_else_if_head[e] = 1;
        ctx.is_else_if_head[inner_if] = 2;
        ctx.skip_end_if[inner_end] = 1;
      }
    }
    // Omit empty `else {}` blocks (e.g. when the body was only skipped no-op self-MOVs).
    for (size_t outer_if = 0; outer_if < n; ++outer_if) {
      const size_t e = else_for_if[outer_if];
      const size_t outer_end = match_end[outer_if];
      if (e >= n || outer_end >= n) continue;
      if (ctx.is_else_if_head[e] == 0 && next_live(e + 1) == outer_end) {
        ctx.skip_inst[e] = 1;
      }
    }
    // Omit empty `if (...) {}` blocks (bottom-up so nested empty ifs collapse too).
    for (size_t outer_if = n; outer_if-- > 0;) {
      if (phase.insts[outer_if].opcode != dxbc::Opcode::IF) continue;
      if (ctx.skip_inst[outer_if] != 0 || ctx.is_else_if_head[outer_if] != 0) {
        continue;
      }
      const size_t e = else_for_if[outer_if];
      const size_t outer_end = match_end[outer_if];
      if (outer_end >= n) continue;
      if ((e >= n || ctx.skip_inst[e] != 0) && next_live(outer_if + 1) == outer_end) {
        ctx.skip_inst[outer_if] = 1;
        ctx.skip_end_if[outer_end] = 1;
      }
    }
    ctx.loop_header_break.assign(n, -1);
    ctx.merged_if_conds.clear();
    for (size_t outer_if = 0; outer_if < n; ++outer_if) {
      if (phase.insts[outer_if].opcode != dxbc::Opcode::IF) continue;
      if (ctx.skip_inst[outer_if] != 0) continue;
      if (else_for_if[outer_if] < n) continue;
      const size_t outer_end = match_end[outer_if];
      if (outer_end >= n) continue;
      size_t cur_if = outer_if;
      size_t cur_end = outer_end;
      std::vector<uint32_t> chain;
      while (true) {
        const size_t inner = next_live(cur_if + 1);
        if (inner >= cur_end || phase.insts[inner].opcode != dxbc::Opcode::IF) {
          break;
        }
        if (else_for_if[inner] < n) break;
        const size_t inner_end = match_end[inner];
        if (inner_end >= cur_end || next_live(inner_end + 1) != cur_end) break;
        chain.push_back(static_cast<uint32_t>(inner));
        ctx.skip_inst[inner] = 1;
        ctx.skip_end_if[inner_end] = 1;
        cur_if = inner;
        cur_end = inner_end;
      }
      if (!chain.empty()) {
        ctx.merged_if_conds[static_cast<uint32_t>(outer_if)] = std::move(chain);
      }
    }
    ctx.loop_for_header.clear();
    for (size_t lp = 0; lp < n; ++lp) {
      if (phase.insts[lp].opcode != dxbc::Opcode::LOOP) continue;
      const size_t end_lp = match_end[lp];
      if (end_lp >= n) continue;
      const size_t bc = next_live(lp + 1);
      if (bc >= end_lp || phase.insts[bc].opcode != dxbc::Opcode::BREAK_C) continue;
      ctx.loop_header_break[lp] = static_cast<int32_t>(bc);
      ctx.skip_inst[bc] = 1;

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
        if (op == dxbc::Opcode::IF || op == dxbc::Opcode::LOOP || op == dxbc::Opcode::SWITCH) {
          if (nest == 0 && !pt.IsDefSkipped(static_cast<uint32_t>(k)) && ctx.skip_inst[k] == 0) {
            last_live = n;
          }
          ++nest;
          if (op == dxbc::Opcode::LOOP) ++loop_nest;
          continue;
        }
        if (op == dxbc::Opcode::END_IF || op == dxbc::Opcode::END_LOOP || op == dxbc::Opcode::END_SWITCH) {
          --nest;
          if (op == dxbc::Opcode::END_LOOP) --loop_nest;
          if (nest == 0) last_live = n;
          continue;
        }
        if (loop_nest == 0 && (op == dxbc::Opcode::CONTINUE || op == dxbc::Opcode::CONTINUE_C)) {
          has_continue_for_loop = true;
          break;
        }
        if (nest == 0 && !pt.IsDefSkipped(static_cast<uint32_t>(k)) && ctx.skip_inst[k] == 0 && op != dxbc::Opcode::NOP) {
          last_live = k;
        }
      }
      if (has_continue_for_loop || last_live >= end_lp) continue;

      const auto& step_i = phase.insts[last_live];
      if (step_i.opcode != dxbc::Opcode::I_ADD || step_i.saturate || step_i.num_operands < 3) {
        continue;
      }
      const uint32_t step_idx = static_cast<uint32_t>(last_live);
      if (step_idx < pt.has_collapse.size() && pt.has_collapse[step_idx]) continue;
      const auto& s_dst = step_i.operands[0];
      const auto& s_src1 = step_i.operands[1];
      const auto& s_src2 = step_i.operands[2];
      if (s_dst.type != dxbc::OperandType::TEMP || s_src1.type != dxbc::OperandType::TEMP || s_dst.Reg() != s_src1.Reg() || s_src1.modifier != dxbc::OperandModifier::NONE || s_src2.type != dxbc::OperandType::IMMEDIATE32 || s_src2.modifier != dxbc::OperandModifier::NONE) {
        continue;
      }
      const uint8_t wm = s_dst.write_mask & 0xFu;
      if (MaskLaneCount(wm) != 1) continue;
      uint8_t lane = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((wm & (1u << c)) != 0) lane = c;
      }
      if (s_src1.SourceLane(lane) != lane) continue;
      if (pt.GetFusedDefInst(step_idx, 1, lane) >= 0) continue;
      const StorageBank db = pt.GetDefBank(step_idx, 0, lane);
      const StorageBank ub = pt.GetUseBank(step_idx, 1, lane);
      if (db != ub || (db != StorageBank::SINT32 && db != StorageBank::UINT32)) {
        continue;
      }
      const ValueType vt = BankToValueType(db);
      const std::string lhs = TempName(s_dst.Reg(), db) + "." + LaneChar(lane);
      const uint32_t step_bits = s_src2.imm32[s_src2.SourceLane(lane)];
      std::string step_expr;
      if (vt == ValueType::SINT32) {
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
      // single-lane Mov of a simple non-fused source to the exact same
      // (reg, lane, bank) within the same debug function scope.
      std::string init_expr;
      size_t folded_init_idx = n;
      size_t prev_live = n;
      for (size_t k = lp; k-- > 0;) {
        if (pt.IsDefSkipped(static_cast<uint32_t>(k)) || ctx.skip_inst[k] != 0 || phase.insts[k].opcode == dxbc::Opcode::NOP) {
          continue;
        }
        prev_live = k;
        break;
      }
      if (prev_live < lp) {
        const auto& init_i = phase.insts[prev_live];
        const uint32_t init_idx = static_cast<uint32_t>(prev_live);
        const bool same_debug_fn =
            !ctx.debug_info || ctx.debug_info->inst_function_ids.size() != n || ctx.debug_info->inst_function_ids[init_idx] == ctx.debug_info->inst_function_ids[lp];
        if (same_debug_fn && init_i.opcode == dxbc::Opcode::MOV && !init_i.saturate && init_i.precise_mask == 0 && init_i.num_operands >= 2 && !(init_idx < pt.has_collapse.size() && pt.has_collapse[init_idx]) && init_i.operands[0].type == dxbc::OperandType::TEMP && init_i.operands[0].Reg() == s_dst.Reg() && (init_i.operands[0].write_mask & 0xFu) == wm && init_i.operands[1].modifier == dxbc::OperandModifier::NONE && init_i.operands[1].min_precision == dxbc::MinPrecision::DEFAULT && pt.GetDefBank(init_idx, 0, lane) == db) {
          const auto& src_op = init_i.operands[1];
          const bool allowed_src =
              src_op.type == dxbc::OperandType::IMMEDIATE32 || src_op.type == dxbc::OperandType::INPUT || src_op.type == dxbc::OperandType::INPUT_THREAD_ID || src_op.type == dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP || src_op.type == dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED || src_op.type == dxbc::OperandType::INPUT_THREAD_GROUP_ID || src_op.type == dxbc::OperandType::CONSTANT_BUFFER || (src_op.type == dxbc::OperandType::TEMP && pt.GetFusedDefInst(init_idx, 1, src_op.SourceLane(lane)) < 0);
          if (allowed_src) {
            const auto rhs = ReadOperandLane(src_op, lane, vt, init_idx, 1, ctx);
            if (!rhs.code.empty() && rhs.code.size() <= 40 && rhs.code.find('\n') == std::string::npos) {
              init_expr = lhs + " = " + rhs.code;
              folded_init_idx = init_idx;
            }
          }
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
          std::string hdr = "for (";
          hdr += init_expr;
          hdr += "; ";
          hdr += cond_expr;
          hdr += "; ";
          hdr += step_expr;
          hdr += ") {";
          ctx.loop_for_header[static_cast<uint32_t>(lp)] = std::move(hdr);
          ctx.skip_inst[step_idx] = 1;
          if (folded_init_idx < n) ctx.skip_inst[folded_init_idx] = 1;
        }
      }
    }
  }

  if (!ctx.has_subroutines) {
    for (uint32_t i = 0; i < phase.insts.size(); ++i) {
      if (pt.IsDefSkipped(i)) continue;
      if (i < ctx.skip_inst.size() && ctx.skip_inst[i] != 0) continue;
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
    if (phase.insts[i].opcode == dxbc::Opcode::LABEL) {
      first_label = i;
      break;
    }
  }

  std::string subs_code;
  ctx.in_subroutine = true;
  size_t i = first_label;
  while (i < phase.insts.size()) {
    if (phase.insts[i].opcode != dxbc::Opcode::LABEL) {
      ++i;
      continue;
    }
    const uint32_t lbl = phase.insts[i].operands[0].Reg();
    ctx.body.clear();
    ctx.precise_mad_counter = 0;
    ctx.indent = 1;
    ++i;
    while (i < phase.insts.size() && phase.insts[i].opcode != dxbc::Opcode::LABEL) {
      if (!EmitSingleInstAll(phase.insts[i], static_cast<uint32_t>(i), ctx, error)) {
        return false;
      }
      ++i;
    }
    subs_code += "void sub_l" + std::to_string(lbl) + "() {\n" + ctx.body + "}\n\n";
  }

  // Emit main() instructions before firstLabel.
  ctx.in_subroutine = false;
  ctx.body.clear();
  ctx.precise_mad_counter = 0;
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

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

void TestInstructionCollapses() {
  using namespace dxbc2hlsl;
  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.swizzle[0] = s0;
      op.swizzle[1] = s1;
      op.swizzle[2] = s2;
      op.swizzle[3] = s3;
    } else {
      op.sel_mode = dxbc::OperandSelectionMode::MASK;
      op.write_mask = mask;
    }
    return op;
  };
  auto make_temp_s1 = [&](uint32_t reg, uint8_t lane) {
    auto op = make_temp(reg, 0, true, lane, lane, lane, lane);
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    return op;
  };
  auto make_cb = [](uint32_t row, uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::CONSTANT_BUFFER;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.swizzle[0] = s0;
    op.swizzle[1] = s1;
    op.swizzle[2] = s2;
    op.swizzle[3] = s3;
    op.index_dims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto make_out = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::OUTPUT;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto emit_from = [&](const std::vector<dxbc::Instruction>& insts, Mode mode,
                       uint32_t num_outs = 1, uint32_t num_temps = 8) {
    dxbc::DecodedShader sh;
    sh.stage = dxbc::ShaderStage::PIXEL;
    sh.major = 5;
    sh.minor = 0;
    sh.temp_count = num_temps;
    dxbc::Phase ph;
    ph.temp_count = num_temps;
    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
    dcb.cb_vec4_size = 8;
    dcb.num_operands = 1;
    dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
    dcb.operands[0].index_dims = 2;
    dcb.operands[0].indices[0].imm = 0;
    dcb.operands[0].indices[1].imm = 8;
    ph.decls.push_back(dcb);
    ph.insts = insts;
    sh.phases.push_back(ph);
    std::vector<dxbc::SignatureElement> osgn;
    for (uint32_t i = 0; i < num_outs; ++i) {
      dxbc::SignatureElement so;
      so.semantic_name = "SV_Target";
      so.semantic_index = i;
      so.system_value = dxbc::SystemValue::TARGET;
      so.component_type = dxbc::RegisterComponentType::FLOAT32;
      so.reg = i;
      so.mask = 0xF;
      osgn.push_back(so);
    }
    dxbc::ReflectionInfo rdef;
    const auto layout = analysis::BuildShaderLayout(sh, rdef);
    const auto sigs = analysis::BuildSignatureLayout(sh, {}, osgn, {}, mode, &layout);
    const auto types = analysis::AnalyzeTypes(sh, layout, sigs, mode);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = mode;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(sh, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    return hlsl;
  };

  // 1. Saturate (in-place max -> min)
  {
    dxbc::Instruction mx;
    mx.opcode = dxbc::Opcode::MAX;
    mx.num_operands = 3;
    mx.operands[0] = make_temp(0, 1);
    mx.operands[1] = make_cb(0, 0, 0, 0, 0);
    mx.operands[2] = make_imm(0u);
    dxbc::Instruction mn;
    mn.opcode = dxbc::Opcode::MIN;
    mn.num_operands = 3;
    mn.operands[0] = make_out(0, 1);
    mn.operands[1] = make_temp_s1(0, 0);
    mn.operands[2] = make_imm(0x3F800000u);
    const auto h = emit_from({mx, mn}, Mode::READABLE);
    CHECK(h.find("saturate(cb0[0].x)") != std::string::npos);
    // Negative test: Mode::Exact must NOT collapse
    const auto hex = emit_from({mx, mn}, Mode::EXACT);
    CHECK(hex.find("saturate(") == std::string::npos);
  }
  // 2. Negative test: max(min(x, 1.0), 0.0) must NOT collapse to saturate!
  {
    dxbc::Instruction mn;
    mn.opcode = dxbc::Opcode::MIN;
    mn.num_operands = 3;
    mn.operands[0] = make_temp(0, 1);
    mn.operands[1] = make_cb(0, 0, 0, 0, 0);
    mn.operands[2] = make_imm(0x3F800000u);
    dxbc::Instruction mx;
    mx.opcode = dxbc::Opcode::MAX;
    mx.num_operands = 3;
    mx.operands[0] = make_out(0, 1);
    mx.operands[1] = make_temp_s1(0, 0);
    mx.operands[2] = make_imm(0u);
    const auto h = emit_from({mn, mx}, Mode::READABLE);
    CHECK(h.find("saturate(") == std::string::npos && h.find("clamp(") == std::string::npos);
  }
  // 3. Clamp
  {
    dxbc::Instruction mx;
    mx.opcode = dxbc::Opcode::MAX;
    mx.num_operands = 3;
    mx.operands[0] = make_temp(0, 15);
    mx.operands[1] = make_cb(0);
    mx.operands[2] = make_cb(1);
    dxbc::Instruction mn;
    mn.opcode = dxbc::Opcode::MIN;
    mn.num_operands = 3;
    mn.operands[0] = make_out(0, 15);
    mn.operands[1] = make_temp(0, 0, true);
    mn.operands[2] = make_cb(2);
    const auto h = emit_from({mx, mn}, Mode::READABLE);
    CHECK(h.find("clamp(cb0[0], cb0[1], cb0[2])") != std::string::npos);
  }
  // 4. Pow
  {
    dxbc::Instruction lg;
    lg.opcode = dxbc::Opcode::LOG;
    lg.num_operands = 2;
    lg.operands[0] = make_temp(0, 7);
    lg.operands[1] = make_cb(0);
    dxbc::Instruction ml;
    ml.opcode = dxbc::Opcode::MUL;
    ml.num_operands = 3;
    ml.operands[0] = make_temp(0, 7);
    ml.operands[1] = make_temp(0, 0, true);
    ml.operands[2] = make_cb(1);
    dxbc::Instruction ex;
    ex.opcode = dxbc::Opcode::EXP;
    ex.num_operands = 2;
    ex.operands[0] = make_out(0, 7);
    ex.operands[1] = make_temp(0, 0, true);
    const auto h = emit_from({lg, ml, ex}, Mode::READABLE);
    CHECK(h.find("pow(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);

    // Negative tests: FXC special-cases constant exponents like 6.0 and 0.5
    // (mul chains / rsq+div instead of log; mul; exp), so they must not
    // collapse to pow().
    ml.operands[2] = make_imm(0x40C00000u);  // 6.0f
    const auto h6 = emit_from({lg, ml, ex}, Mode::READABLE);
    CHECK(h6.find("pow(") == std::string::npos);
    CHECK(h6.find("log2(") != std::string::npos && h6.find("exp2(") != std::string::npos);

    ml.operands[2] = make_imm(0x3F000000u);  // 0.5f
    const auto h05 = emit_from({lg, ml, ex}, Mode::READABLE);
    CHECK(h05.find("pow(") == std::string::npos);
    CHECK(h05.find("log2(") != std::string::npos && h05.find("exp2(") != std::string::npos);

    // Non-special-cased fractional constant exponent (2.2f) still collapses.
    ml.operands[2] = make_imm(0x400CCCCDu);  // 2.2f
    const auto h22 = emit_from({lg, ml, ex}, Mode::READABLE);
    CHECK(h22.find("pow(cb0[0].xyz, 2.2") != std::string::npos);
  }
  // 5. Lerp
  {
    dxbc::Instruction ad;
    ad.opcode = dxbc::Opcode::ADD;
    ad.num_operands = 3;
    ad.operands[0] = make_temp(0, 15);
    ad.operands[1] = make_cb(0);
    ad.operands[1].modifier = dxbc::OperandModifier::NEG;
    ad.operands[2] = make_cb(1);
    dxbc::Instruction md;
    md.opcode = dxbc::Opcode::MAD;
    md.num_operands = 4;
    md.operands[0] = make_out(0, 15);
    md.operands[1] = make_cb(2, 0, 0, 0, 0);
    md.operands[2] = make_temp(0, 0, true);
    md.operands[3] = make_cb(0);
    const auto h = emit_from({ad, md}, Mode::READABLE);
    CHECK(h.find("lerp(cb0[0], cb0[1], cb0[2].x)") != std::string::npos);
  }
  // 6. Negative test: lerp where c comes from Mul (MadNeedsPrecise) must NOT collapse
  {
    dxbc::Instruction mul_a;
    mul_a.opcode = dxbc::Opcode::MUL;
    mul_a.num_operands = 3;
    mul_a.operands[0] = make_temp(1, 1);
    mul_a.operands[1] = make_cb(0, 0, 0, 0, 0);
    mul_a.operands[2] = make_cb(1, 0, 0, 0, 0);
    dxbc::Instruction ad;
    ad.opcode = dxbc::Opcode::ADD;
    ad.num_operands = 3;
    ad.operands[0] = make_temp(0, 1);
    ad.operands[1] = make_temp_s1(1, 0);
    ad.operands[1].modifier = dxbc::OperandModifier::NEG;
    ad.operands[2] = make_cb(2, 0, 0, 0, 0);
    dxbc::Instruction md;
    md.opcode = dxbc::Opcode::MAD;
    md.num_operands = 4;
    md.operands[0] = make_out(0, 1);
    md.operands[1] = make_cb(3, 0, 0, 0, 0);
    md.operands[2] = make_temp_s1(0, 0);
    md.operands[3] = make_temp_s1(1, 0);
    const auto h = emit_from({mul_a, ad, md}, Mode::READABLE);
    CHECK(h.find("lerp(") == std::string::npos);
  }
  // 7. Length & Distance
  {
    dxbc::Instruction dp;
    dp.opcode = dxbc::Opcode::DP3;
    dp.num_operands = 3;
    dp.operands[0] = make_temp(0, 1);
    dp.operands[1] = make_cb(0);
    dp.operands[2] = make_cb(0);
    dxbc::Instruction sq;
    sq.opcode = dxbc::Opcode::SQRT;
    sq.num_operands = 2;
    sq.operands[0] = make_out(0, 1);
    sq.operands[1] = make_temp_s1(0, 0);
    const auto h = emit_from({dp, sq}, Mode::READABLE);
    CHECK(h.find("length(cb0[0].xyz)") != std::string::npos);

    dxbc::Instruction ad;
    ad.opcode = dxbc::Opcode::ADD;
    ad.num_operands = 3;
    ad.operands[0] = make_temp(1, 7);
    ad.operands[1] = make_cb(0);
    ad.operands[2] = make_cb(1);
    ad.operands[2].modifier = dxbc::OperandModifier::NEG;
    dp.operands[1] = make_temp(1, 0, true);
    dp.operands[2] = make_temp(1, 0, true);
    const auto hd = emit_from({ad, dp, sq}, Mode::READABLE);
    CHECK(hd.find("distance(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);
  }
  // 8. Normalize
  {
    dxbc::Instruction dp;
    dp.opcode = dxbc::Opcode::DP3;
    dp.num_operands = 3;
    dp.operands[0] = make_temp(0, 1);
    dp.operands[1] = make_cb(0);
    dp.operands[2] = make_cb(0);
    dxbc::Instruction rq;
    rq.opcode = dxbc::Opcode::RSQ;
    rq.num_operands = 2;
    rq.operands[0] = make_temp(0, 1);
    rq.operands[1] = make_temp_s1(0, 0);
    dxbc::Instruction ml;
    ml.opcode = dxbc::Opcode::MUL;
    ml.num_operands = 3;
    ml.operands[0] = make_out(0, 7);
    ml.operands[1] = make_temp_s1(0, 0);
    ml.operands[2] = make_cb(0);
    const auto h = emit_from({dp, rq, ml}, Mode::READABLE);
    CHECK(h.find("normalize(cb0[0].xyz)") != std::string::npos);
  }
  // 9. Step
  {
    dxbc::Instruction ge;
    ge.opcode = dxbc::Opcode::GE;
    ge.num_operands = 3;
    ge.operands[0] = make_temp(0, 15);
    ge.operands[1] = make_cb(1);
    ge.operands[2] = make_cb(0);
    dxbc::Instruction an;
    an.opcode = dxbc::Opcode::AND;
    an.num_operands = 3;
    an.operands[0] = make_out(0, 15);
    an.operands[1] = make_temp(0, 0, true);
    an.operands[2] = make_imm(0x3F800000u);
    const auto h = emit_from({ge, an}, Mode::READABLE);
    CHECK(h.find("step(cb0[0], cb0[1])") != std::string::npos);
  }
  // 10. Smoothstep (7-op FXC pattern)
  {
    dxbc::Instruction i0;
    i0.opcode = dxbc::Opcode::ADD;
    i0.num_operands = 3;
    i0.operands[0] = make_temp(0, 15);
    i0.operands[1] = make_cb(0);
    i0.operands[1].modifier = dxbc::OperandModifier::NEG;
    i0.operands[2] = make_cb(1);
    dxbc::Instruction i1;
    i1.opcode = dxbc::Opcode::DIV;
    i1.num_operands = 3;
    i1.operands[0] = make_temp(0, 15);
    i1.operands[1] = make_imm(0x3F800000u);
    i1.operands[2] = make_temp(0, 0, true);
    dxbc::Instruction i2;
    i2.opcode = dxbc::Opcode::ADD;
    i2.num_operands = 3;
    i2.operands[0] = make_temp(1, 15);
    i2.operands[1] = make_cb(0);
    i2.operands[1].modifier = dxbc::OperandModifier::NEG;
    i2.operands[2] = make_cb(2);
    dxbc::Instruction i3;
    i3.opcode = dxbc::Opcode::MUL;
    i3.saturate = true;
    i3.num_operands = 3;
    i3.operands[0] = make_temp(0, 15);
    i3.operands[1] = make_temp(0, 0, true);
    i3.operands[2] = make_temp(1, 0, true);
    dxbc::Instruction i4;
    i4.opcode = dxbc::Opcode::MAD;
    i4.num_operands = 4;
    i4.operands[0] = make_temp(1, 15);
    i4.operands[1] = make_temp(0, 0, true);
    i4.operands[2] = make_imm(0xC0000000u);
    i4.operands[3] = make_imm(0x40400000u);
    dxbc::Instruction i5;
    i5.opcode = dxbc::Opcode::MUL;
    i5.num_operands = 3;
    i5.operands[0] = make_temp(0, 15);
    i5.operands[1] = make_temp(0, 0, true);
    i5.operands[2] = make_temp(0, 0, true);
    dxbc::Instruction i6;
    i6.opcode = dxbc::Opcode::MUL;
    i6.num_operands = 3;
    i6.operands[0] = make_out(0, 15);
    i6.operands[1] = make_temp(0, 0, true);
    i6.operands[2] = make_temp(1, 0, true);
    const auto h = emit_from({i0, i1, i2, i3, i4, i5, i6}, Mode::READABLE);
    CHECK(h.find("smoothstep(cb0[0], cb0[1], cb0[2])") != std::string::npos);
  }
  // 11. Negative test: intermediate with extra live use must NOT collapse
  {
    dxbc::Instruction mx;
    mx.opcode = dxbc::Opcode::MAX;
    mx.num_operands = 3;
    mx.operands[0] = make_temp(0, 1);
    mx.operands[1] = make_cb(0, 0, 0, 0, 0);
    mx.operands[2] = make_imm(0u);
    dxbc::Instruction live;
    live.opcode = dxbc::Opcode::MOV;
    live.num_operands = 2;
    live.operands[0] = make_out(1, 1);
    live.operands[1] = make_temp_s1(0, 0);
    dxbc::Instruction mn;
    mn.opcode = dxbc::Opcode::MIN;
    mn.num_operands = 3;
    mn.operands[0] = make_out(0, 1);
    mn.operands[1] = make_temp_s1(0, 0);
    mn.operands[2] = make_imm(0x3F800000u);
    const auto h = emit_from({mx, live, mn}, Mode::READABLE, 2);
    CHECK(h.find("saturate(") == std::string::npos);
  }
}

void TestExtraCollapsesIfAndRdefComments() {
  using namespace dxbc2hlsl;
  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false,
                      uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.swizzle[0] = s0;
      op.swizzle[1] = s1;
      op.swizzle[2] = s2;
      op.swizzle[3] = s3;
    } else {
      op.sel_mode = dxbc::OperandSelectionMode::MASK;
      op.write_mask = mask;
    }
    return op;
  };
  auto make_temp_s1 = [&](uint32_t reg, uint8_t lane) {
    auto op = make_temp(reg, 0, true, lane, lane, lane, lane);
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    return op;
  };
  auto make_cb = [](uint32_t row, uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::CONSTANT_BUFFER;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.swizzle[0] = s0;
    op.swizzle[1] = s1;
    op.swizzle[2] = s2;
    op.swizzle[3] = s3;
    op.index_dims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto make_out = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::OUTPUT;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto emit_from = [&](const std::vector<dxbc::Instruction>& insts,
                       const dxbc::ReflectionInfo* rdef_ptr = nullptr) {
    dxbc::DecodedShader sh;
    sh.stage = dxbc::ShaderStage::PIXEL;
    sh.major = 5;
    sh.minor = 0;
    sh.temp_count = 6;
    dxbc::Phase ph;
    ph.temp_count = 6;
    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
    dcb.cb_vec4_size = 8;
    dcb.num_operands = 1;
    dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
    dcb.operands[0].index_dims = 2;
    dcb.operands[0].indices[0].imm = 0;
    dcb.operands[0].indices[1].imm = 8;
    ph.decls.push_back(dcb);
    ph.insts = insts;
    sh.phases.push_back(ph);
    std::vector<dxbc::SignatureElement> osgn;
    dxbc::SignatureElement so;
    so.semantic_name = "SV_Target";
    so.system_value = dxbc::SystemValue::TARGET;
    so.component_type = dxbc::RegisterComponentType::FLOAT32;
    so.reg = 0;
    so.mask = 0xF;
    osgn.push_back(so);
    dxbc::ReflectionInfo empty_rdef;
    const auto layout = analysis::BuildShaderLayout(sh, rdef_ptr ? *rdef_ptr : empty_rdef);
    const auto sigs = analysis::BuildSignatureLayout(sh, {}, osgn, {}, Mode::READABLE, &layout);
    const auto types = analysis::AnalyzeTypes(sh, layout, sigs, Mode::READABLE);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::READABLE;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(sh, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    return hlsl;
  };

  // 1. In-place pow: mov r0.w, cb0[0].w; log r0.w, r0.w; mul r0.w, r0.w, cb0[1].x; exp o0.w, r0.w
  {
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::MOV;
    mv.num_operands = 2;
    mv.operands[0] = make_temp(0, 8);
    mv.operands[1] = make_cb(0, 3, 3, 3, 3);
    dxbc::Instruction lg;
    lg.opcode = dxbc::Opcode::LOG;
    lg.num_operands = 2;
    lg.operands[0] = make_temp(0, 8);
    lg.operands[1] = make_temp_s1(0, 3);
    dxbc::Instruction ml;
    ml.opcode = dxbc::Opcode::MUL;
    ml.num_operands = 3;
    ml.operands[0] = make_temp(0, 8);
    ml.operands[1] = make_temp_s1(0, 3);
    ml.operands[2] = make_cb(1, 0, 0, 0, 0);
    dxbc::Instruction ex;
    ex.opcode = dxbc::Opcode::EXP;
    ex.num_operands = 2;
    ex.operands[0] = make_out(0, 8);
    ex.operands[1] = make_temp_s1(0, 3);
    CHECK(emit_from({mv, lg, ml, ex}).find("pow(r0.w, cb0[1].x)") != std::string::npos);
  }
  // 2. Cross is intentionally NOT collapsed (preserves exact mul->mad [precise] rounding)
  {
    dxbc::Instruction ml;
    ml.opcode = dxbc::Opcode::MUL;
    ml.num_operands = 3;
    ml.operands[0] = make_temp(0, 7);
    ml.operands[1] = make_cb(0, 2, 0, 1, 0);
    ml.operands[2] = make_cb(1, 1, 2, 0, 0);
    dxbc::Instruction md;
    md.opcode = dxbc::Opcode::MAD;
    md.num_operands = 4;
    md.operands[0] = make_out(0, 7);
    md.operands[1] = make_cb(0, 1, 2, 0, 0);
    md.operands[2] = make_cb(1, 2, 0, 1, 0);
    md.operands[3] = make_temp(0, 0, true);
    md.operands[3].modifier = dxbc::OperandModifier::NEG;
    CHECK(emit_from({ml, md}).find("cross(") == std::string::npos);
  }
  // 3. Reflect: dp3 r0.x, i, n; add r0.x, r0.x, r0.x; mad o0.xyz, n, -r0.x, i
  {
    dxbc::Instruction dp;
    dp.opcode = dxbc::Opcode::DP3;
    dp.num_operands = 3;
    dp.operands[0] = make_temp(0, 1);
    dp.operands[1] = make_cb(0);
    dp.operands[2] = make_cb(1);
    dxbc::Instruction ad;
    ad.opcode = dxbc::Opcode::ADD;
    ad.num_operands = 3;
    ad.operands[0] = make_temp(0, 1);
    ad.operands[1] = make_temp_s1(0, 0);
    ad.operands[2] = make_temp_s1(0, 0);
    dxbc::Instruction md;
    md.opcode = dxbc::Opcode::MAD;
    md.num_operands = 4;
    md.operands[0] = make_out(0, 7);
    md.operands[1] = make_cb(1);
    md.operands[2] = make_temp_s1(0, 0);
    md.operands[2].modifier = dxbc::OperandModifier::NEG;
    md.operands[3] = make_cb(0);
    CHECK(emit_from({dp, ad, md}).find("reflect(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);
  }
  // 4. Sign: lt r0, 0, x; lt r1, x, 0; iadd r0, -r0, r1; itof o0, r0
  {
    dxbc::Instruction l0;
    l0.opcode = dxbc::Opcode::LT;
    l0.num_operands = 3;
    l0.operands[0] = make_temp(0, 15);
    l0.operands[1] = make_imm(0u);
    l0.operands[2] = make_cb(0);
    dxbc::Instruction l1;
    l1.opcode = dxbc::Opcode::LT;
    l1.num_operands = 3;
    l1.operands[0] = make_temp(1, 15);
    l1.operands[1] = make_cb(0);
    l1.operands[2] = make_imm(0u);
    dxbc::Instruction ia;
    ia.opcode = dxbc::Opcode::I_ADD;
    ia.num_operands = 3;
    ia.operands[0] = make_temp(0, 15);
    ia.operands[1] = make_temp(0, 0, true);
    ia.operands[1].modifier = dxbc::OperandModifier::NEG;
    ia.operands[2] = make_temp(1, 0, true);
    dxbc::Instruction it;
    it.opcode = dxbc::Opcode::ITO_F;
    it.num_operands = 2;
    it.operands[0] = make_out(0, 15);
    it.operands[1] = make_temp(0, 0, true);
    CHECK(emit_from({l0, l1, ia, it}).find("sign(cb0[0])") != std::string::npos);
  }
  // 5. Exp & Log
  {
    dxbc::Instruction ml;
    ml.opcode = dxbc::Opcode::MUL;
    ml.num_operands = 3;
    ml.operands[0] = make_temp(0, 15);
    ml.operands[1] = make_cb(0);
    ml.operands[2] = make_imm(0x3FB8AA3Bu);
    dxbc::Instruction ex;
    ex.opcode = dxbc::Opcode::EXP;
    ex.num_operands = 2;
    ex.operands[0] = make_out(0, 15);
    ex.operands[1] = make_temp(0, 0, true);
    CHECK(emit_from({ml, ex}).find("exp(cb0[0])") != std::string::npos);

    dxbc::Instruction lg;
    lg.opcode = dxbc::Opcode::LOG;
    lg.num_operands = 2;
    lg.operands[0] = make_temp(0, 15);
    lg.operands[1] = make_cb(0);
    dxbc::Instruction m2;
    m2.opcode = dxbc::Opcode::MUL;
    m2.num_operands = 3;
    m2.operands[0] = make_out(0, 15);
    m2.operands[1] = make_temp(0, 0, true);
    m2.operands[2] = make_imm(0x3F317218u);
    CHECK(emit_from({lg, m2}).find("log(cb0[0])") != std::string::npos);
  }
  // 6. Faceforward
  {
    dxbc::Instruction dp;
    dp.opcode = dxbc::Opcode::DP3;
    dp.num_operands = 3;
    dp.operands[0] = make_temp(0, 1);
    dp.operands[1] = make_cb(1);
    dp.operands[2] = make_cb(2);
    dxbc::Instruction ge;
    ge.opcode = dxbc::Opcode::GE;
    ge.num_operands = 3;
    ge.operands[0] = make_temp(0, 1);
    ge.operands[1] = make_temp_s1(0, 0);
    ge.operands[2] = make_imm(0u);
    dxbc::Instruction mc;
    mc.opcode = dxbc::Opcode::MOV_C;
    mc.num_operands = 4;
    mc.operands[0] = make_out(0, 7);
    mc.operands[1] = make_temp_s1(0, 0);
    mc.operands[2] = make_cb(0);
    mc.operands[2].modifier = dxbc::OperandModifier::NEG;
    mc.operands[3] = make_cb(0);
    CHECK(emit_from({dp, ge, mc}).find("faceforward(cb0[0].xyz, cb0[1].xyz, cb0[2].xyz)") != std::string::npos);
  }
  // 7. Nested if (a) { if (b) { ... } } -> if (a && b) { ... }
  {
    dxbc::Instruction i0;
    i0.opcode = dxbc::Opcode::IF;
    i0.test_non_zero = true;
    i0.num_operands = 1;
    i0.operands[0] = make_cb(0, 0, 0, 0, 0);
    dxbc::Instruction i1;
    i1.opcode = dxbc::Opcode::IF;
    i1.test_non_zero = true;
    i1.num_operands = 1;
    i1.operands[0] = make_cb(1, 0, 0, 0, 0);
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::MOV;
    mv.num_operands = 2;
    mv.operands[0] = make_out(0, 1);
    mv.operands[1] = make_imm(0x3F800000u);
    dxbc::Instruction e1;
    e1.opcode = dxbc::Opcode::END_IF;
    dxbc::Instruction e0;
    e0.opcode = dxbc::Opcode::END_IF;
    CHECK(emit_from({i0, i1, mv, e1, e0}).find("&&") != std::string::npos);

    // Negative: inner else prevents merge
    dxbc::Instruction es;
    es.opcode = dxbc::Opcode::ELSE;
    dxbc::Instruction mv2 = mv;
    mv2.operands[1] = make_imm(0u);
    CHECK(emit_from({i0, i1, mv, es, mv2, e1, e0}).find("&&") == std::string::npos);
  }
  // 8. Raw dynamically-indexed cbuffer emits // RDEF layout comment
  {
    dxbc::ReflectionInfo rdef;
    rdef.valid = true;
    dxbc::ReflectionCBuffer cb;
    cb.name = "DynCB";
    cb.size_in_bytes = 32;
    dxbc::ReflectionVar v;
    v.name = "mTable";
    v.start_offset = 0;
    v.size = 32;
    v.type.var_class = dxbc::ShaderVarClass::VECTOR;
    v.type.var_type = dxbc::ShaderVarType::FLOAT;
    v.type.rows = 1;
    v.type.cols = 4;
    v.type.elements = 2;
    cb.vars.push_back(v);
    rdef.cbuffers.push_back(cb);
    dxbc::ReflectionResource rr;
    rr.name = "DynCB";
    rr.type = dxbc::ShaderInputType::C_BUFFER;
    rr.bind_point = 0;
    rr.cbuffer_index = 0;
    rdef.resources.push_back(rr);
    // Force raw fallback via unreadable offset (no matching var at c3)
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::MOV;
    mv.num_operands = 2;
    mv.operands[0] = make_out(0, 15);
    mv.operands[1] = make_cb(3);
    const std::string rdef_hlsl = emit_from({mv}, &rdef);
    CHECK(rdef_hlsl.find("cbuffer DynCB_cb : register(b0) {\n  // RDEF layout:\n  //   c0: mTable[2]\n  float4 DynCB[") != std::string::npos);
  }
  // 9. Mixed-bank immediate mov must NOT emit subnormal asfloatbits(0x1u)
  {
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::MOV;
    mv.num_operands = 2;
    mv.operands[0] = make_temp(0, 7);
    mv.operands[1].type = dxbc::OperandType::IMMEDIATE32;
    mv.operands[1].num_components = 4;
    mv.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    mv.operands[1].imm32[0] = 0u;
    mv.operands[1].imm32[1] = 0u;
    mv.operands[1].imm32[2] = 1u;
    dxbc::Instruction add_f;
    add_f.opcode = dxbc::Opcode::ADD;
    add_f.num_operands = 3;
    add_f.operands[0] = make_out(0, 3);
    add_f.operands[1] = make_temp(0, 0, true, 0, 1, 0, 0);
    add_f.operands[2] = make_cb(0, 0, 1, 0, 0);
    dxbc::Instruction i_add;
    i_add.opcode = dxbc::Opcode::I_ADD;
    i_add.num_operands = 3;
    i_add.operands[0] = make_temp(1, 1);
    i_add.operands[1] = make_temp_s1(0, 2);
    i_add.operands[2] = make_imm(1u);
    const std::string h = emit_from({mv, add_f, i_add});
    CHECK(h.find("asfloatbits") == std::string::npos);
    CHECK(h.find("r0_i.z = 1;") != std::string::npos);
  }
  // 10. Non-associative FP add-in-add must NOT fuse (FXC reassociates -> 2 ULP drift)
  {
    dxbc::Instruction a1;
    a1.opcode = dxbc::Opcode::ADD;
    a1.num_operands = 3;
    a1.operands[0] = make_temp(0, 1);
    a1.operands[1] = make_cb(0, 0, 1, 0, 0);
    a1.operands[2] = make_cb(0, 1, 1, 1, 1);
    dxbc::Instruction a2;
    a2.opcode = dxbc::Opcode::ADD;
    a2.num_operands = 3;
    a2.operands[0] = make_temp(0, 1);
    a2.operands[1] = make_cb(0, 2, 2, 2, 2);
    a2.operands[2] = make_temp_s1(0, 0);
    dxbc::Instruction dv;
    dv.opcode = dxbc::Opcode::DIV;
    dv.num_operands = 3;
    dv.operands[0] = make_out(0, 1);
    dv.operands[1] = make_imm(0x3F800000u);
    dv.operands[2] = make_temp_s1(0, 0);
    const std::string h = emit_from({a1, a2, dv});
    CHECK(h.find("1.0 / (") != std::string::npos);
    CHECK(h.find("r0.x = cb0[0].x + cb0[0].y;") != std::string::npos);
  }
  // 11. Unsigned IAdd/IMul (#1), scalar broadcast (#2), SelectZero + Float32 web
  //     promotion (#3), dynamic cbuffer lerp (#4), negated fused div parens (#5).
  {
    auto make_u_in = [&](uint32_t reg, uint8_t lane) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::INPUT_THREAD_ID;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
      (void)reg;
      return op;
    };
    auto emit_ps = [&](std::vector<dxbc::Instruction> insts,
                       std::vector<dxbc::Operand> rel_ops = {}) {
      dxbc::DecodedShader ps;
      ps.stage = dxbc::ShaderStage::PIXEL;
      ps.major = 5;
      ps.minor = 0;
      ps.temp_count = 8;
      ps.relative_operands = std::move(rel_ops);
      dxbc::Phase ph;
      ph.temp_count = 8;
      dxbc::Declaration dcb;
      dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
      dcb.cb_vec4_size = 8;
      dcb.num_operands = 1;
      dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
      dcb.operands[0].index_dims = 2;
      dcb.operands[0].indices[0].imm = 0;
      dcb.operands[0].indices[1].imm = 8;
      ph.decls.push_back(dcb);
      ph.insts = std::move(insts);
      ps.phases.push_back(ph);
      dxbc::ReflectionInfo rdef;
      const auto layout = analysis::BuildShaderLayout(ps, rdef);
      dxbc::SignatureElement oe;
      oe.semantic_name = "SV_Target";
      oe.semantic_index = 0;
      oe.system_value = dxbc::SystemValue::TARGET;
      oe.component_type = dxbc::RegisterComponentType::FLOAT32;
      oe.reg = 0;
      oe.mask = 0xF;
      const auto sigs = analysis::BuildSignatureLayout(ps, {}, {oe}, {}, Mode::READABLE, &layout);
      const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
      dxbc::IfceInfo ifce;
      dxbc::DebugInfo dbg;
      Options opts;
      opts.mode = Mode::READABLE;
      std::string hlsl, err;
      CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
      return hlsl;
    };

    // #1: unsigned iadd / imul low-32 (no asuint(asint(...)))
    {
      dxbc::Instruction a;
      a.opcode = dxbc::Opcode::I_ADD;
      a.num_operands = 3;
      a.operands[0] = make_temp(0, 1);
      a.operands[1] = make_u_in(0, 0);
      a.operands[2] = make_u_in(0, 1);
      dxbc::Instruction mask3;
      mask3.opcode = dxbc::Opcode::AND;
      mask3.num_operands = 3;
      mask3.operands[0] = make_temp(0, 8);
      mask3.operands[1] = make_temp_s1(0, 0);
      mask3.operands[2] = make_imm(3u);
      dxbc::Instruction m;
      m.opcode = dxbc::Opcode::I_MUL;
      m.num_operands = 4;
      m.operands[0].type = dxbc::OperandType::Null;
      m.operands[1] = make_temp(0, 2);
      m.operands[2] = make_temp_s1(0, 3);
      m.operands[3] = make_u_in(0, 2);
      dxbc::Instruction use_u;
      use_u.opcode = dxbc::Opcode::UTO_F;
      use_u.num_operands = 2;
      use_u.operands[0] = make_out(0, 2);
      use_u.operands[1] = make_temp_s1(0, 1);
      dxbc::Instruction neg;
      neg.opcode = dxbc::Opcode::I_ADD;
      neg.num_operands = 3;
      neg.operands[0] = make_temp(0, 4);
      neg.operands[1] = make_temp_s1(0, 3);
      neg.operands[2] = make_imm(0xFFFFFFFFu);  // -1 stays signed
      dxbc::Instruction o;
      o.opcode = dxbc::Opcode::UTO_F;
      o.num_operands = 2;
      o.operands[0] = make_out(0, 1);
      o.operands[1] = make_temp_s1(0, 2);
      const auto h = emit_ps({a, mask3, m, use_u, neg, o});
      CHECK(h.find("vThreadID.x + vThreadID.y") != std::string::npos);
      CHECK(h.find("r0_u.w * vThreadID.z") != std::string::npos);
      CHECK(h.find("asint(vThreadID.x)") == std::string::npos);
      CHECK(h.find("0xffffffffu") == std::string::npos);
    }

    // #2: scalar-broadcast vector mul and mad
    {
      dxbc::Instruction ml;
      ml.opcode = dxbc::Opcode::MUL;
      ml.num_operands = 3;
      ml.operands[0] = make_temp(0, 7);
      ml.operands[1] = make_cb(0, 0, 0, 0, 0);
      ml.operands[2] = make_cb(1, 0, 1, 2, 3);
      dxbc::Instruction md;
      md.opcode = dxbc::Opcode::MAD;
      md.num_operands = 4;
      md.operands[0] = make_out(0, 7);
      md.operands[1] = make_cb(2, 1, 1, 1, 1);
      md.operands[2] = make_cb(3, 0, 1, 2, 3);
      md.operands[3] = make_temp(0, 0, true);
      const auto h = emit_ps({ml, md});
      CHECK(h.find("cb0[0].x * cb0[1].xyz") != std::string::npos);
      CHECK(h.find("precise float3 _m0 = mad(cb0[2].y, cb0[3].xyz, r0.xyz);") != std::string::npos);
      CHECK(h.find("o0.xyz = _m0;") != std::string::npos);
      CHECK(h.find("dxbc_mad") == std::string::npos);
    }

    // #3: lt + sqrt + and -> SelectZero with Float32 web promotion
    {
      dxbc::Instruction lt;
      lt.opcode = dxbc::Opcode::LT;
      lt.num_operands = 3;
      lt.operands[0] = make_temp(1, 1);
      lt.operands[1] = make_imm(0u);
      lt.operands[2] = make_cb(0, 0, 0, 0, 0);
      dxbc::Instruction sq;
      sq.opcode = dxbc::Opcode::SQRT;
      sq.num_operands = 2;
      sq.operands[0] = make_temp(2, 1);
      sq.operands[1] = make_cb(0, 0, 0, 0, 0);
      dxbc::Instruction an;
      an.opcode = dxbc::Opcode::AND;
      an.num_operands = 3;
      an.operands[0] = make_temp(0, 1);
      an.operands[1] = make_temp_s1(2, 0);
      an.operands[2] = make_temp_s1(1, 0);
      dxbc::Instruction o;
      o.opcode = dxbc::Opcode::ADD;
      o.num_operands = 3;
      o.operands[0] = make_out(0, 1);
      o.operands[1] = make_temp_s1(0, 0);
      o.operands[2] = make_cb(1, 0, 0, 0, 0);
      const auto h = emit_ps({lt, sq, an, o});
      CHECK(h.find("r0.x = (cb0[0].x > 0.0) ? sqrt(cb0[0].x) : 0.0;") != std::string::npos);
      CHECK(h.find("asuint") == std::string::npos);
      CHECK(h.find("asfloat") == std::string::npos);
    }

    // #3 negative: clobbered comparison operand must NOT collapse
    {
      dxbc::Instruction mv0;
      mv0.opcode = dxbc::Opcode::MOV;
      mv0.num_operands = 2;
      mv0.operands[0] = make_temp(3, 1);
      mv0.operands[1] = make_cb(0, 0, 0, 0, 0);
      dxbc::Instruction lt;
      lt.opcode = dxbc::Opcode::LT;
      lt.num_operands = 3;
      lt.operands[0] = make_temp(1, 1);
      lt.operands[1] = make_imm(0u);
      lt.operands[2] = make_temp_s1(3, 0);
      dxbc::Instruction clob;
      clob.opcode = dxbc::Opcode::MOV;
      clob.num_operands = 2;
      clob.operands[0] = make_temp(3, 1);
      clob.operands[1] = make_cb(2, 0, 0, 0, 0);
      dxbc::Instruction sq;
      sq.opcode = dxbc::Opcode::SQRT;
      sq.num_operands = 2;
      sq.operands[0] = make_temp(2, 1);
      sq.operands[1] = make_temp_s1(3, 0);
      dxbc::Instruction an;
      an.opcode = dxbc::Opcode::AND;
      an.num_operands = 3;
      an.operands[0] = make_out(0, 1);
      an.operands[1] = make_temp_s1(2, 0);
      an.operands[2] = make_temp_s1(1, 0);
      const auto h = emit_ps({mv0, lt, clob, sq, an});
      // Must NOT inline the clobbered comparison operand past `r3.x = cb0[2].x;`.
      CHECK(h.find("cb0[2].x > 0.0") == std::string::npos);
      CHECK(h.find("0.0 < cb0[2].x") == std::string::npos);
      CHECK(h.find("r1_b.x = cb0[0].x > 0.0;") != std::string::npos);
      CHECK(h.find("r3.x = cb0[2].x;") != std::string::npos);
      CHECK(h.find("o0.x = r1_b.x ? sqrt(r3.x) : 0.0;") != std::string::npos);
    }

    // #4: lerp on dynamically-indexed cbuffer
    {
      dxbc::Operand rel0 = make_temp_s1(1, 0);
      dxbc::Operand dyn_a = make_cb(0, 3, 3, 3, 3);
      dyn_a.indices[1].rep = dxbc::IndexRep::IMM32_PLUS_RELATIVE;
      dyn_a.indices[1].imm = 0;
      dyn_a.indices[1].rel_operand_idx = 0;
      dxbc::Operand rel1 = make_temp_s1(1, 1);
      dxbc::Operand dyn_b = dyn_a;
      dyn_b.indices[1].rel_operand_idx = 1;
      dxbc::Instruction ad;
      ad.opcode = dxbc::Opcode::ADD;
      ad.num_operands = 3;
      ad.operands[0] = make_temp(0, 1);
      ad.operands[1] = dyn_a;
      ad.operands[1].modifier = dxbc::OperandModifier::NEG;
      ad.operands[2] = dyn_b;
      dxbc::Instruction md;
      md.opcode = dxbc::Opcode::MAD;
      md.num_operands = 4;
      md.operands[0] = make_out(0, 1);
      md.operands[1] = make_cb(2, 0, 0, 0, 0);
      md.operands[2] = make_temp_s1(0, 0);
      md.operands[3] = dyn_a;
      const auto h = emit_ps({ad, md}, {rel0, rel1});
      CHECK(h.find("lerp(cb0[asuint(r1.x)].w, cb0[asuint(r1.y)].w, cb0[2].x)") != std::string::npos);
    }

    // #5: 1.0 - (a + b) / c (no double parens around div), while 1.0 - (a + b) keeps parens
    {
      dxbc::Instruction ad;
      ad.opcode = dxbc::Opcode::ADD;
      ad.num_operands = 3;
      ad.operands[0] = make_temp(0, 1);
      ad.operands[1] = make_cb(0, 0, 0, 0, 0);
      ad.operands[2] = make_cb(1, 0, 0, 0, 0);
      dxbc::Instruction dv;
      dv.opcode = dxbc::Opcode::DIV;
      dv.num_operands = 3;
      dv.operands[0] = make_temp(1, 1);
      dv.operands[1] = make_temp_s1(0, 0);
      dv.operands[2] = make_cb(2, 0, 0, 0, 0);
      dxbc::Instruction sb;
      sb.opcode = dxbc::Opcode::ADD;
      sb.num_operands = 3;
      sb.operands[0] = make_out(0, 1);
      sb.operands[1] = make_imm(0x3F800000u);
      sb.operands[2] = make_temp_s1(1, 0);
      sb.operands[2].modifier = dxbc::OperandModifier::NEG;
      const auto h = emit_ps({ad, dv, sb});
      CHECK(h.find("1.0 - (cb0[0].x + cb0[1].x) / cb0[2].x") != std::string::npos);
      CHECK(h.find("1.0 - ((") == std::string::npos);

      dxbc::Instruction ad2;
      ad2.opcode = dxbc::Opcode::ADD;
      ad2.num_operands = 3;
      ad2.operands[0] = make_temp(0, 1);
      ad2.operands[1] = make_cb(0, 0, 0, 0, 0);
      ad2.operands[2] = make_cb(1, 0, 0, 0, 0);
      dxbc::Instruction sb2;
      sb2.opcode = dxbc::Opcode::ADD;
      sb2.num_operands = 3;
      sb2.operands[0] = make_out(0, 1);
      sb2.operands[1] = make_imm(0x3F800000u);
      sb2.operands[2] = make_temp_s1(0, 0);
      sb2.operands[2].modifier = dxbc::OperandModifier::NEG;
      const auto h2 = emit_ps({ad2, sb2});
      CHECK(h2.find("r0.x = cb0[0].x + cb0[1].x;") != std::string::npos);
      CHECK(h2.find("o0.x = 1.0 - r0.x;") != std::string::npos);
    }

    // #6: No-op integer bitmask folding (& 0xffffffffu, | 0u, ^ 0u)
    {
      dxbc::Instruction an;
      an.opcode = dxbc::Opcode::AND;
      an.num_operands = 3;
      an.operands[0] = make_temp(0, 1);
      an.operands[1] = make_cb(0, 0, 0, 0, 0);
      an.operands[2] = make_imm(0xFFFFFFFFu);
      dxbc::Instruction or_i;
      or_i.opcode = dxbc::Opcode::OR;
      or_i.num_operands = 3;
      or_i.operands[0] = make_temp(1, 1);
      or_i.operands[1] = make_temp_s1(0, 0);
      or_i.operands[2] = make_imm(0u);
      dxbc::Instruction xr;
      xr.opcode = dxbc::Opcode::XOR;
      xr.num_operands = 3;
      xr.operands[0] = make_out(0, 1);
      xr.operands[1] = make_temp_s1(1, 0);
      xr.operands[2] = make_imm(0u);
      const auto h = emit_ps({an, or_i, xr});
      CHECK(h.find("0xffffffffu") == std::string::npos);
      CHECK(h.find(" | 0u") == std::string::npos);
      CHECK(h.find(" ^ 0u") == std::string::npos);
    }

    // #7: Scalar & vector mov(-x) + add(1.0) -> 1.0 - x; mul -> mov(-x) -> add(1.0) must NOT contract
    {
      dxbc::Instruction mv;
      mv.opcode = dxbc::Opcode::MOV;
      mv.num_operands = 2;
      mv.operands[0] = make_temp(1, 2);  // r1.y
      mv.operands[1] = make_cb(0, 0, 0, 0, 0);
      mv.operands[1].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction ad;
      ad.opcode = dxbc::Opcode::ADD;
      ad.num_operands = 3;
      ad.operands[0] = make_out(0, 1);
      ad.operands[1] = make_temp_s1(1, 1);
      ad.operands[2] = make_imm(0x3F800000u);
      const auto h = emit_ps({mv, ad});
      CHECK(h.find("o0.x = 1.0 - cb0[0].x;") != std::string::npos);

      dxbc::Instruction mv_v;
      mv_v.opcode = dxbc::Opcode::MOV;
      mv_v.num_operands = 2;
      mv_v.operands[0] = make_temp(1, 7);  // r1.xyz
      mv_v.operands[1] = make_cb(0, 0, 1, 2, 0);
      mv_v.operands[1].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction ad_v;
      ad_v.opcode = dxbc::Opcode::ADD;
      ad_v.num_operands = 3;
      ad_v.operands[0] = make_out(0, 7);
      ad_v.operands[1] = make_temp(1, 0, true, 0, 1, 2, 3);
      ad_v.operands[2] = make_imm(0x3F800000u);
      const auto hv = emit_ps({mv_v, ad_v});
      CHECK(hv.find("o0.xyz = 1.0 - cb0[0].xyz;") != std::string::npos);

      // Negative: mul -> mov(-) -> add(1.0) must keep mul separate so FXC can't contract to mad
      dxbc::Instruction ml;
      ml.opcode = dxbc::Opcode::MUL;
      ml.num_operands = 3;
      ml.operands[0] = make_temp(0, 1);
      ml.operands[1] = make_cb(0, 0, 0, 0, 0);
      ml.operands[2] = make_cb(1, 0, 0, 0, 0);
      dxbc::Instruction mv2;
      mv2.opcode = dxbc::Opcode::MOV;
      mv2.num_operands = 2;
      mv2.operands[0] = make_temp(1, 1);
      mv2.operands[1] = make_temp_s1(0, 0);
      mv2.operands[1].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction ad2;
      ad2.opcode = dxbc::Opcode::ADD;
      ad2.num_operands = 3;
      ad2.operands[0] = make_out(0, 1);
      ad2.operands[1] = make_temp_s1(1, 0);
      ad2.operands[2] = make_imm(0x3F800000u);
      const auto hn = emit_ps({ml, mv2, ad2});
      CHECK(hn.find("1.0 - cb0[0].x * cb0[1].x") == std::string::npos);
      CHECK(hn.find("o0.x = 1.0 - r1.x;") == std::string::npos);
      CHECK(hn.find("r1.x = -(cb0[0].x * cb0[1].x);") != std::string::npos);
    }

    // #8: Vector mov forwarding (splat into *= and mov into normalize)
    {
      dxbc::Instruction mv;
      mv.opcode = dxbc::Opcode::MOV;
      mv.num_operands = 2;
      mv.operands[0] = make_temp(4, 7);  // r4.xyz
      mv.operands[1] = make_cb(2, 0, 0, 0, 0);
      dxbc::Instruction ml;
      ml.opcode = dxbc::Opcode::MUL;
      ml.num_operands = 3;
      ml.operands[0] = make_temp(3, 7);
      ml.operands[1] = make_cb(0, 0, 1, 2, 0);
      ml.operands[2] = make_temp(4, 0, true, 0, 1, 2, 3);
      dxbc::Instruction out_mv;
      out_mv.opcode = dxbc::Opcode::MOV;
      out_mv.num_operands = 2;
      out_mv.operands[0] = make_out(0, 7);
      out_mv.operands[1] = make_temp(3, 0, true, 0, 1, 2, 3);
      const auto h = emit_ps({mv, ml, out_mv});
      CHECK(h.find("cb0[0].xyz * cb0[2].x") != std::string::npos);
      CHECK(h.find("r4") == std::string::npos);

      dxbc::Instruction mv_n;
      mv_n.opcode = dxbc::Opcode::MOV;
      mv_n.num_operands = 2;
      mv_n.operands[0] = make_temp(3, 7);
      mv_n.operands[1] = make_cb(0, 0, 1, 2, 0);
      dxbc::Instruction dp;
      dp.opcode = dxbc::Opcode::DP3;
      dp.num_operands = 3;
      dp.operands[0] = make_temp(0, 8);
      dp.operands[1] = make_temp(3, 0, true, 0, 1, 2, 3);
      dp.operands[2] = make_temp(3, 0, true, 0, 1, 2, 3);
      dxbc::Instruction rsq;
      rsq.opcode = dxbc::Opcode::RSQ;
      rsq.num_operands = 2;
      rsq.operands[0] = make_temp(0, 8);
      rsq.operands[1] = make_temp_s1(0, 3);
      dxbc::Instruction nm;
      nm.opcode = dxbc::Opcode::MUL;
      nm.num_operands = 3;
      nm.operands[0] = make_out(0, 7);
      nm.operands[1] = make_temp_s1(0, 3);
      nm.operands[2] = make_temp(3, 0, true, 0, 1, 2, 3);
      const auto hn = emit_ps({mv_n, dp, rsq, nm});
      CHECK(hn.find("normalize(cb0[0].xyz)") != std::string::npos);
      CHECK(hn.find("r3") == std::string::npos);
    }

    // #9: ge + movc(..., 1.0, 0.0) -> step(); lt + movc(..., 1.0, 0.0) -> fused bool4-free ?:
    {
      dxbc::Instruction ge;
      ge.opcode = dxbc::Opcode::GE;
      ge.num_operands = 3;
      ge.operands[0] = make_temp(7, 7);
      ge.operands[1] = make_cb(0, 0, 1, 2, 0);
      ge.operands[2] = make_cb(1, 0, 1, 2, 0);
      dxbc::Instruction mc;
      mc.opcode = dxbc::Opcode::MOV_C;
      mc.num_operands = 4;
      mc.operands[0] = make_out(0, 7);
      mc.operands[1] = make_temp(7, 0, true, 0, 1, 2, 3);
      mc.operands[2] = make_imm(0x3F800000u);
      mc.operands[3] = make_imm(0u);
      const auto h = emit_ps({ge, mc});
      CHECK(h.find("o0.xyz = step(cb0[1].xyz, cb0[0].xyz);") != std::string::npos);
      CHECK(h.find("bool4") == std::string::npos);

      dxbc::Instruction lt = ge;
      lt.opcode = dxbc::Opcode::LT;
      const auto h_lt = emit_ps({lt, mc});
      CHECK(h_lt.find("o0.xyz = (cb0[0].xyz < cb0[1].xyz) ? 1.0 : 0.0;") != std::string::npos);
      CHECK(h_lt.find("bool4") == std::string::npos);
    }

    // #10: any(cmp) (2-lane + trailing & 0xffffffffu) and all(cmp) (4-lane tree)
    {
      dxbc::Instruction lt;
      lt.opcode = dxbc::Opcode::LT;
      lt.num_operands = 3;
      lt.operands[0] = make_temp(0, 3);  // r0.xy
      lt.operands[1] = make_cb(0, 0, 1, 0, 0);
      lt.operands[2] = make_imm(0u);
      dxbc::Instruction or_i;
      or_i.opcode = dxbc::Opcode::OR;
      or_i.num_operands = 3;
      or_i.operands[0] = make_temp(0, 1);  // r0.x
      or_i.operands[1] = make_temp_s1(0, 1);
      or_i.operands[2] = make_temp_s1(0, 0);
      dxbc::Instruction an;
      an.opcode = dxbc::Opcode::AND;
      an.num_operands = 3;
      an.operands[0] = make_temp(0, 1);
      an.operands[1] = make_temp_s1(0, 0);
      an.operands[2] = make_imm(0xFFFFFFFFu);
      dxbc::Instruction disc;
      disc.opcode = dxbc::Opcode::DISCARD;
      disc.test_non_zero = true;
      disc.num_operands = 1;
      disc.operands[0] = make_temp_s1(0, 0);
      const auto h = emit_ps({lt, or_i, an, disc});
      CHECK(h.find("if (any(cb0[0].xy < 0.0)) discard;") != std::string::npos);

      dxbc::Instruction ge;
      ge.opcode = dxbc::Opcode::GE;
      ge.num_operands = 3;
      ge.operands[0] = make_temp(0, 15);  // r0.xyzw
      ge.operands[1] = make_cb(0, 0, 1, 2, 3);
      ge.operands[2] = make_imm(0u);
      dxbc::Instruction a1;
      a1.opcode = dxbc::Opcode::AND;
      a1.num_operands = 3;
      a1.operands[0] = make_temp(1, 3);  // r1.xy = r0.xz & r0.yw
      a1.operands[1] = make_temp(0, 15);
      a1.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      a1.operands[1].swizzle[0] = 0;
      a1.operands[1].swizzle[1] = 1;
      a1.operands[1].swizzle[2] = 0;
      a1.operands[1].swizzle[3] = 1;
      a1.operands[2] = make_temp(0, 15);
      a1.operands[2].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      a1.operands[2].swizzle[0] = 2;
      a1.operands[2].swizzle[1] = 3;
      a1.operands[2].swizzle[2] = 2;
      a1.operands[2].swizzle[3] = 3;
      dxbc::Instruction a2;
      a2.opcode = dxbc::Opcode::AND;
      a2.num_operands = 3;
      a2.operands[0] = make_temp(1, 1);  // r1.x = r1.x & r1.y
      a2.operands[1] = make_temp_s1(1, 0);
      a2.operands[2] = make_temp_s1(1, 1);
      dxbc::Instruction disc2;
      disc2.opcode = dxbc::Opcode::DISCARD;
      disc2.test_non_zero = true;
      disc2.num_operands = 1;
      disc2.operands[0] = make_temp_s1(1, 0);
      const auto h2 = emit_ps({ge, a1, a2, disc2});
      CHECK(h2.find("if (all(cb0[0] >= 0.0)) discard;") != std::string::npos);
    }

    // #11: bool cmp fuses into `if`, !var drops redundant parens, and empty `else {}` omitted
    {
      dxbc::Instruction lt;
      lt.opcode = dxbc::Opcode::LT;
      lt.num_operands = 3;
      lt.operands[0] = make_temp(0, 1);
      lt.operands[1] = make_cb(0, 0, 0, 0, 0);
      lt.operands[2] = make_imm(0u);
      dxbc::Instruction if_i;
      if_i.opcode = dxbc::Opcode::IF;
      if_i.test_non_zero = true;
      if_i.num_operands = 1;
      if_i.operands[0] = make_temp_s1(0, 0);
      dxbc::Instruction mv_o;
      mv_o.opcode = dxbc::Opcode::MOV;
      mv_o.num_operands = 2;
      mv_o.operands[0] = make_out(0, 1);
      mv_o.operands[1] = make_imm(0x3F800000u);
      dxbc::Instruction el;
      el.opcode = dxbc::Opcode::ELSE;
      dxbc::Instruction noop;
      noop.opcode = dxbc::Opcode::MOV;
      noop.num_operands = 2;
      noop.operands[0] = make_temp(1, 1);
      noop.operands[1] = make_temp_s1(1, 0);
      dxbc::Instruction ei;
      ei.opcode = dxbc::Opcode::END_IF;
      const auto h = emit_ps({lt, if_i, mv_o, el, noop, ei});
      CHECK(h.find("if (cb0[0].x < 0.0) {") != std::string::npos);
      CHECK(h.find("else") == std::string::npos);
      CHECK(h.find("bool4") == std::string::npos);
    }

    // #12: Scalar lane-mismatched pow(a, b) (log .y -> mul .y -> exp .z)
    {
      dxbc::Instruction lg;
      lg.opcode = dxbc::Opcode::LOG;
      lg.num_operands = 2;
      lg.operands[0] = make_temp(0, 2);  // .y
      lg.operands[1] = make_cb(0, 1, 1, 1, 1);
      dxbc::Instruction ml;
      ml.opcode = dxbc::Opcode::MUL;
      ml.num_operands = 3;
      ml.operands[0] = make_temp(0, 2);  // .y
      ml.operands[1] = make_temp_s1(0, 1);
      ml.operands[2] = make_cb(0, 2, 2, 2, 2);
      dxbc::Instruction ex;
      ex.opcode = dxbc::Opcode::EXP;
      ex.num_operands = 2;
      ex.operands[0] = make_out(0, 4);  // .z
      ex.operands[1] = make_temp_s1(0, 1);
      const auto h = emit_ps({lg, ml, ex});
      CHECK(h.find("pow(cb0[0].y, cb0[0].z)") != std::string::npos);
    }

    // #13: BOOL_AND in while loop, float-one mask, SELECT_ZERO div, and unconditional discard
    {
      dxbc::Instruction mv0;
      mv0.opcode = dxbc::Opcode::MOV;
      mv0.num_operands = 2;
      mv0.operands[0] = make_temp(0, 1);
      mv0.operands[1] = make_imm(0u);
      dxbc::Instruction lp;
      lp.opcode = dxbc::Opcode::LOOP;
      dxbc::Instruction c1;
      c1.opcode = dxbc::Opcode::U_LT;
      c1.num_operands = 3;
      c1.operands[0] = make_temp(1, 1);
      c1.operands[1] = make_temp_s1(0, 0);
      c1.operands[2] = make_imm(8u);
      dxbc::Instruction c2;
      c2.opcode = dxbc::Opcode::U_LT;
      c2.num_operands = 3;
      c2.operands[0] = make_temp(1, 2);
      c2.operands[1] = make_temp_s1(0, 0);
      c2.operands[2] = make_imm(4u);
      dxbc::Instruction band;
      band.opcode = dxbc::Opcode::AND;
      band.num_operands = 3;
      band.operands[0] = make_temp(1, 1);
      band.operands[1] = make_temp_s1(1, 0);
      band.operands[2] = make_temp_s1(1, 1);
      dxbc::Instruction brk;
      brk.opcode = dxbc::Opcode::BREAK_C;
      brk.test_non_zero = false;
      brk.num_operands = 1;
      brk.operands[0] = make_temp_s1(1, 0);
      dxbc::Instruction inc;
      inc.opcode = dxbc::Opcode::I_ADD;
      inc.num_operands = 3;
      inc.operands[0] = make_temp(0, 1);
      inc.operands[1] = make_temp_s1(0, 0);
      inc.operands[2] = make_imm(1u);
      dxbc::Instruction elp;
      elp.opcode = dxbc::Opcode::END_LOOP;
      const auto h_w = emit_ps({mv0, lp, c1, c2, band, brk, inc, elp});
      CHECK(h_w.find("r0_u.x < 8u && r0_u.x < 4u") != std::string::npos);
      CHECK(h_w.find("while (true)") == std::string::npos);

      // Float-one mask: (c1 & c2) & 0x3f800000u -> (c1 && c2) ? 1.0 : 0.0
      dxbc::Instruction band_f = band;
      band_f.operands[0] = make_temp(1, 4);
      dxbc::Instruction to_one;
      to_one.opcode = dxbc::Opcode::AND;
      to_one.num_operands = 3;
      to_one.operands[0] = make_out(0, 1);
      to_one.operands[1] = make_temp_s1(1, 2);
      to_one.operands[2] = make_imm(0x3F800000u);
      const auto h_f = emit_ps({c1, c2, band_f, to_one});
      CHECK(h_f.find("? 1.0 : 0.0;") != std::string::npos);
      CHECK(h_f.find("0x3f800000u") == std::string::npos);

      // SELECT_ZERO with binary DIV
      dxbc::Instruction cmp;
      cmp.opcode = dxbc::Opcode::LT;
      cmp.num_operands = 3;
      cmp.operands[0] = make_temp(0, 1);
      cmp.operands[1] = make_imm(0u);
      cmp.operands[2] = make_cb(0, 1, 1, 1, 1);
      dxbc::Instruction dv;
      dv.opcode = dxbc::Opcode::DIV;
      dv.num_operands = 3;
      dv.operands[0] = make_temp(0, 2);
      dv.operands[1] = make_cb(0, 0, 0, 0, 0);
      dv.operands[2] = make_cb(0, 1, 1, 1, 1);
      dxbc::Instruction sel;
      sel.opcode = dxbc::Opcode::AND;
      sel.num_operands = 3;
      sel.operands[0] = make_out(0, 1);
      sel.operands[1] = make_temp_s1(0, 1);
      sel.operands[2] = make_temp_s1(0, 0);
      const auto h_d = emit_ps({cmp, dv, sel});
      CHECK(h_d.find("cb0[0].y > 0.0") != std::string::npos);
      CHECK(h_d.find("cb0[0].x / cb0[0].y : 0.0;") != std::string::npos);

      // Unconditional discard_nz l(-1) -> discard;
      dxbc::Instruction d_uncond;
      d_uncond.opcode = dxbc::Opcode::DISCARD;
      d_uncond.test_non_zero = true;
      d_uncond.num_operands = 1;
      d_uncond.operands[0] = make_imm(0xFFFFFFFFu);
      const auto h_disc = emit_ps({d_uncond});
      CHECK(h_disc.find("  discard;\n") != std::string::npos);
      CHECK(h_disc.find("if (true)") == std::string::npos);
    }

    // #14: Unsigned iadd with -1 (`-= 1u;`) and signed -6..6 loop counter
    {
      dxbc::Instruction s_init;
      s_init.opcode = dxbc::Opcode::MOV;
      s_init.num_operands = 2;
      s_init.operands[0] = make_temp(0, 1);
      s_init.operands[1] = make_imm(0xFFFFFFFAu);  // -6
      dxbc::Instruction lp;
      lp.opcode = dxbc::Opcode::LOOP;
      dxbc::Instruction ge;
      ge.opcode = dxbc::Opcode::I_GE;
      ge.num_operands = 3;
      ge.operands[0] = make_temp(0, 2);
      ge.operands[1] = make_imm(6u);
      ge.operands[2] = make_temp_s1(0, 0);
      dxbc::Instruction brk;
      brk.opcode = dxbc::Opcode::BREAK_C;
      brk.test_non_zero = false;
      brk.num_operands = 1;
      brk.operands[0] = make_temp_s1(0, 1);
      dxbc::Instruction inc;
      inc.opcode = dxbc::Opcode::I_ADD;
      inc.num_operands = 3;
      inc.operands[0] = make_temp(0, 1);
      inc.operands[1] = make_temp_s1(0, 0);
      inc.operands[2] = make_imm(1u);
      dxbc::Instruction elp;
      elp.opcode = dxbc::Opcode::END_LOOP;
      const auto h_s = emit_ps({s_init, lp, ge, brk, inc, elp});
      CHECK(h_s.find("for (r0_i.x = -6;") != std::string::npos);
      CHECK(h_s.find("0xfffffffau") == std::string::npos);
    }

    // #15: Indexed x#[r_u] float load does not get poisoned to asuint/asfloat, and
    //      unsigned iadd with -1 emits `-= 1u;`
    {
      dxbc::DecodedShader cs;
      cs.stage = dxbc::ShaderStage::COMPUTE;
      cs.major = 5;
      cs.minor = 0;
      cs.temp_count = 2;
      cs.thread_group_size[0] = cs.thread_group_size[1] = cs.thread_group_size[2] = 1;
      dxbc::Phase ph;
      ph.temp_count = 2;
      dxbc::Declaration dx;
      dx.opcode = dxbc::Opcode::DCL_INDEXABLE_TEMP;
      dx.operands[0].type = dxbc::OperandType::INDEXABLE_TEMP;
      dx.operands[0].index_dims = 1;
      dx.operands[0].indices[0].imm = 0;
      dx.indexable_temp_reg = 0;
      dx.indexable_temp_count = 4;
      dx.indexable_temp_components = 4;
      dx.num_operands = 1;
      ph.decls.push_back(dx);

      dxbc::Instruction mv_idx;
      mv_idx.opcode = dxbc::Opcode::MOV;
      mv_idx.num_operands = 2;
      mv_idx.operands[0] = make_temp(0, 1);
      mv_idx.operands[1].type = dxbc::OperandType::INPUT_THREAD_ID;
      mv_idx.operands[1].num_components = 4;
      mv_idx.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
      mv_idx.operands[1].swizzle[0] = 0;

      dxbc::Instruction sub1;
      sub1.opcode = dxbc::Opcode::I_ADD;
      sub1.num_operands = 3;
      sub1.operands[0] = make_temp(0, 1);
      sub1.operands[1] = make_temp_s1(0, 0);
      sub1.operands[2] = make_imm(0xFFFFFFFFu);

      dxbc::Operand xop;
      xop.type = dxbc::OperandType::INDEXABLE_TEMP;
      xop.num_components = 4;
      xop.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      xop.swizzle[0] = 0;
      xop.index_dims = 2;
      xop.indices[0].rep = dxbc::IndexRep::IMM32;
      xop.indices[0].imm = 0;
      xop.indices[1].rep = dxbc::IndexRep::RELATIVE;
      xop.indices[1].rel_operand_idx = 0;
      cs.relative_operands.push_back(make_temp_s1(0, 0));

      dxbc::Instruction ld_x;
      ld_x.opcode = dxbc::Opcode::MOV;
      ld_x.num_operands = 2;
      ld_x.operands[0] = make_temp(1, 1);
      ld_x.operands[1] = xop;

      dxbc::Instruction use_f;
      use_f.opcode = dxbc::Opcode::ADD;
      use_f.num_operands = 3;
      use_f.operands[0] = make_temp(1, 2);
      use_f.operands[1] = make_temp_s1(1, 0);
      use_f.operands[2] = make_imm(0x3F800000u);

      ph.insts = {mv_idx, sub1, ld_x, use_f};
      cs.phases.push_back(ph);
      dxbc::ReflectionInfo empty_rdef;
      const auto lay = analysis::BuildShaderLayout(cs, empty_rdef);
      analysis::SignatureLayout sigs;
      const auto ty = analysis::AnalyzeTypes(cs, lay, sigs, Mode::READABLE);
      dxbc::IfceInfo ifce;
      dxbc::DebugInfo dbg;
      Options opts;
      opts.mode = Mode::READABLE;
      std::string hlsl, err;
      CHECK(emit::EmitHlsl(cs, lay, sigs, ty, ifce, dbg, opts, hlsl, err));
      CHECK(hlsl.find("r0_u.x -= 1u;") != std::string::npos);
      CHECK(hlsl.find("asuint(x0[") == std::string::npos);
      CHECK(hlsl.find("asfloat(") == std::string::npos);
    }

    // #16: Vector constructor merging (`r2.xyz`, `v_texcoord0.xxx`)
    {
      dxbc::DecodedShader ps;
      ps.stage = dxbc::ShaderStage::PIXEL;
      ps.major = 5;
      ps.minor = 0;
      ps.temp_count = 3;
      dxbc::Phase ph;
      ph.temp_count = 3;
      dxbc::Instruction mv1;
      mv1.opcode = dxbc::Opcode::MOV;
      mv1.num_operands = 2;
      mv1.operands[0] = make_temp(2, 7);
      mv1.operands[1] = make_cb(0, 0, 1, 2, 0);
      dxbc::Instruction mv2;
      mv2.opcode = dxbc::Opcode::MOV;
      mv2.num_operands = 2;
      mv2.operands[0] = make_out(0, 15);
      mv2.operands[1].type = dxbc::OperandType::TEMP;
      mv2.operands[1].num_components = 4;
      mv2.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      mv2.operands[1].swizzle[0] = 0;
      mv2.operands[1].swizzle[1] = 1;
      mv2.operands[1].swizzle[2] = 2;
      mv2.operands[1].swizzle[3] = 3;
      mv2.operands[1].index_dims = 1;
      mv2.operands[1].indices[0].imm = 2;
      // Mixed bank on lane w to force general vector constructor fallback.
      dxbc::Instruction mw;
      mw.opcode = dxbc::Opcode::I_ADD;
      mw.num_operands = 3;
      mw.operands[0] = make_temp(2, 8);
      mw.operands[1] = make_imm(1u);
      mw.operands[2] = make_imm(2u);
      ph.insts = {mv1, mw, mv2};
      ps.phases.push_back(ph);
      std::vector<dxbc::SignatureElement> osgn;
      dxbc::SignatureElement st;
      st.semantic_name = "SV_Target";
      st.semantic_index = 0;
      st.system_value = dxbc::SystemValue::TARGET;
      st.component_type = dxbc::RegisterComponentType::FLOAT32;
      st.reg = 0;
      st.mask = 0xF;
      osgn.push_back(st);
      dxbc::ReflectionInfo empty_rdef;
      const auto lay = analysis::BuildShaderLayout(ps, empty_rdef);
      const auto sigs = analysis::BuildSignatureLayout(ps, {}, osgn, {}, Mode::READABLE, &lay);
      const auto ty = analysis::AnalyzeTypes(ps, lay, sigs, Mode::READABLE);
      dxbc::IfceInfo ifce;
      dxbc::DebugInfo dbg;
      Options opts;
      opts.mode = Mode::READABLE;
      std::string hlsl, err;
      CHECK(emit::EmitHlsl(ps, lay, sigs, ty, ifce, dbg, opts, hlsl, err));
      CHECK(hlsl.find("float4(r2.xyz,") != std::string::npos);
    }

    // #17: reflect variant with negated `add -d, -d` feeding `mad dst, n, t2, i`
    {
      dxbc::Instruction dp;
      dp.opcode = dxbc::Opcode::DP3;
      dp.num_operands = 3;
      dp.operands[0] = make_temp(0, 8);
      dp.operands[1] = make_cb(0, 0, 1, 2, 0);  // i
      dp.operands[2] = make_cb(1, 0, 1, 2, 0);  // n
      dxbc::Instruction dbl;
      dbl.opcode = dxbc::Opcode::ADD;
      dbl.num_operands = 3;
      dbl.operands[0] = make_temp(0, 8);
      dbl.operands[1] = make_temp_s1(0, 3);
      dbl.operands[1].modifier = dxbc::OperandModifier::NEG;
      dbl.operands[2] = make_temp_s1(0, 3);
      dbl.operands[2].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction md;
      md.opcode = dxbc::Opcode::MAD;
      md.num_operands = 4;
      md.operands[0] = make_out(0, 7);
      md.operands[1] = make_cb(1, 0, 1, 2, 0);
      md.operands[2] = make_temp_s1(0, 3);
      md.operands[3] = make_cb(0, 0, 1, 2, 0);
      const auto h = emit_ps({dp, dbl, md});
      CHECK(h.find("reflect(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);
    }

    // #18: groupshared STORE_STRUCTURED omits _sv/_si/_so when simple, keeps _sv for mixed/fused
    {
      dxbc::DecodedShader cs;
      cs.stage = dxbc::ShaderStage::COMPUTE;
      cs.major = 5;
      cs.minor = 0;
      cs.temp_count = 2;
      cs.thread_group_size[0] = cs.thread_group_size[1] = cs.thread_group_size[2] = 1;
      dxbc::Phase ph;
      ph.temp_count = 2;
      dxbc::Declaration dg;
      dg.opcode = dxbc::Opcode::DCL_TGSM_STRUCTURED;
      dg.num_operands = 1;
      dg.operands[0].type = dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY;
      dg.operands[0].index_dims = 1;
      dg.operands[0].indices[0].imm = 0;
      dg.stride = 16;
      dg.elem_count = 8;
      ph.decls.push_back(dg);

      dxbc::Instruction ld;
      ld.opcode = dxbc::Opcode::I_ADD;
      ld.num_operands = 3;
      ld.operands[0] = make_temp(0, 15);
      ld.operands[1] = make_imm(1u);
      ld.operands[2] = make_imm(2u);

      dxbc::Instruction st;
      st.opcode = dxbc::Opcode::STORE_STRUCTURED;
      st.num_operands = 4;
      st.operands[0].type = dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY;
      st.operands[0].num_components = 4;
      st.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
      st.operands[0].write_mask = 15;
      st.operands[0].index_dims = 1;
      st.operands[0].indices[0].imm = 0;
      st.operands[1].type = dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP;
      st.operands[1].num_components = 4;
      st.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
      st.operands[1].swizzle[0] = 0;
      st.operands[2] = make_imm(0u);
      st.operands[3] = make_temp(0, 0, true, 0, 1, 2, 3);

      // Force a second store with a non-temp operand (cb0) so _sv is kept.
      dxbc::Instruction st_f = st;
      st_f.operands[3] = make_cb(0, 0, 1, 2, 3);

      ph.insts = {ld, st, st_f};
      cs.phases.push_back(ph);
      dxbc::ReflectionInfo empty_rdef;
      const auto lay = analysis::BuildShaderLayout(cs, empty_rdef);
      analysis::SignatureLayout sigs;
      const auto ty = analysis::AnalyzeTypes(cs, lay, sigs, Mode::READABLE);
      dxbc::IfceInfo ifce;
      dxbc::DebugInfo dbg;
      Options opts;
      opts.mode = Mode::READABLE;
      std::string hlsl, err;
      CHECK(emit::EmitHlsl(cs, lay, sigs, ty, ifce, dbg, opts, hlsl, err));
      CHECK(hlsl.find("g0[vThreadIDInGroup.x].d[0u] = r0_u.x;") != std::string::npos);
      CHECK(hlsl.find("uint _si =") == std::string::npos);
      CHECK(hlsl.find("uint _so =") == std::string::npos);
      CHECK(hlsl.find("uint4 _sv =") != std::string::npos);
    }

    // #19: saturate((-x)) -> saturate(-x) and split-bank _w ternary without outer parens
    {
      dxbc::Instruction mv_sat;
      mv_sat.opcode = dxbc::Opcode::MOV;
      mv_sat.saturate = true;
      mv_sat.num_operands = 2;
      mv_sat.operands[0] = make_out(0, 1);
      mv_sat.operands[1] = make_cb(0, 0, 0, 0, 0);
      mv_sat.operands[1].modifier = dxbc::OperandModifier::NEG;
      const auto hs = emit_ps({mv_sat});
      CHECK(hs.find("saturate(-cb0[0].x)") != std::string::npos);

      dxbc::Instruction cmp;
      cmp.opcode = dxbc::Opcode::GE;
      cmp.num_operands = 3;
      cmp.operands[0] = make_temp(0, 3);
      cmp.operands[1] = make_cb(0, 0, 1, 0, 0);
      cmp.operands[2] = make_imm(0u);
      dxbc::Instruction use_b;
      use_b.opcode = dxbc::Opcode::IF;
      use_b.test_non_zero = true;
      use_b.num_operands = 1;
      use_b.operands[0] = make_temp_s1(0, 0);
      dxbc::Instruction ei;
      ei.opcode = dxbc::Opcode::END_IF;
      dxbc::Instruction use_u;
      use_u.opcode = dxbc::Opcode::I_ADD;
      use_u.num_operands = 3;
      use_u.operands[0] = make_temp(1, 1);
      use_u.operands[1] = make_temp_s1(0, 1);
      use_u.operands[2] = make_imm(1u);
      const auto hw = emit_ps({cmp, use_b, ei, use_u});
      CHECK(hw.find("= (_w.y ?") == std::string::npos);
      CHECK(hw.find("= _w.y ?") != std::string::npos);
    }

    // #20: Tier B — float-collapse web promotion (mixed BOOL_AND + ADD),
    // hybrid BOOL_AND, SELECT_ZERO with ADD & multi-use cmp, fused unsigned iadd.
    {
      // Float-collapse web promotion: BOOL_AND(select_one_float) + ADD on same lane
      dxbc::Instruction c1;
      c1.opcode = dxbc::Opcode::LT;
      c1.num_operands = 3;
      c1.operands[0] = make_temp(0, 1);
      c1.operands[1] = make_cb(0, 0, 0, 0, 0);
      c1.operands[2] = make_cb(0, 1, 0, 0, 0);
      dxbc::Instruction c2 = c1;
      c2.operands[0] = make_temp(0, 2);
      c2.operands[1] = make_cb(0, 0, 1, 1, 1);
      dxbc::Instruction band;
      band.opcode = dxbc::Opcode::AND;
      band.num_operands = 3;
      band.operands[0] = make_temp(0, 4);
      band.operands[1] = make_temp_s1(0, 0);
      band.operands[2] = make_temp_s1(0, 1);
      dxbc::Instruction to_one;
      to_one.opcode = dxbc::Opcode::AND;
      to_one.num_operands = 3;
      to_one.operands[0] = make_temp(1, 1);
      to_one.operands[1] = make_temp_s1(0, 2);
      to_one.operands[2] = make_imm(0x3F800000u);
      dxbc::Instruction acc;
      acc.opcode = dxbc::Opcode::ADD;
      acc.num_operands = 3;
      acc.operands[0] = make_temp(1, 1);
      acc.operands[1] = make_temp_s1(1, 0);
      acc.operands[2] = make_cb(0, 2, 0, 0, 0);
      dxbc::Instruction out_acc;
      out_acc.opcode = dxbc::Opcode::MOV;
      out_acc.num_operands = 2;
      out_acc.operands[0] = make_out(0, 1);
      out_acc.operands[1] = make_temp_s1(1, 0);
      const auto h_web = emit_ps({c1, c2, band, to_one, acc, out_acc});
      CHECK(h_web.find("r1.x = (") != std::string::npos);
      CHECK(h_web.find("asuint(") == std::string::npos);
      CHECK(h_web.find("asfloat(") == std::string::npos);

      // Hybrid BOOL_AND: single-use cmp & existing uint mask feeding `if`
      dxbc::Instruction ld_m;
      ld_m.opcode = dxbc::Opcode::MOV;
      ld_m.num_operands = 2;
      ld_m.operands[0] = make_temp(2, 1);
      ld_m.operands[1] = make_cb(0, 0, 3, 3, 3);
      dxbc::Instruction cmp_h;
      cmp_h.opcode = dxbc::Opcode::LT;
      cmp_h.num_operands = 3;
      cmp_h.operands[0] = make_temp(0, 1);
      cmp_h.operands[1] = make_imm(0u);
      cmp_h.operands[2] = make_cb(0, 0, 0, 0, 0);
      dxbc::Instruction and_h;
      and_h.opcode = dxbc::Opcode::AND;
      and_h.num_operands = 3;
      and_h.operands[0] = make_temp(0, 2);
      and_h.operands[1] = make_temp_s1(0, 0);
      and_h.operands[2] = make_temp_s1(2, 0);
      dxbc::Instruction if_h;
      if_h.opcode = dxbc::Opcode::IF;
      if_h.test_non_zero = true;
      if_h.num_operands = 1;
      if_h.operands[0] = make_temp_s1(0, 1);
      dxbc::Instruction bo_h;
      bo_h.opcode = dxbc::Opcode::MOV;
      bo_h.num_operands = 2;
      bo_h.operands[0] = make_out(0, 1);
      bo_h.operands[1] = make_imm(0x3F800000u);
      dxbc::Instruction ei_h;
      ei_h.opcode = dxbc::Opcode::END_IF;
      const auto h_hyb = emit_ps({ld_m, cmp_h, and_h, if_h, bo_h, ei_h});
      CHECK(h_hyb.find("&& r2_u.x != 0u") != std::string::npos);

      // SELECT_ZERO with ADD
      dxbc::Instruction cmp_s;
      cmp_s.opcode = dxbc::Opcode::LT;
      cmp_s.num_operands = 3;
      cmp_s.operands[0] = make_temp(0, 1);
      cmp_s.operands[1] = make_imm(0u);
      cmp_s.operands[2] = make_cb(0, 0, 0, 0, 0);
      dxbc::Instruction add_s;
      add_s.opcode = dxbc::Opcode::ADD;
      add_s.num_operands = 3;
      add_s.operands[0] = make_temp(0, 2);
      add_s.operands[1] = make_cb(0, 0, 1, 1, 1);
      add_s.operands[2] = make_imm(0xBF800000u);  // -1.0
      dxbc::Instruction sel_s;
      sel_s.opcode = dxbc::Opcode::AND;
      sel_s.num_operands = 3;
      sel_s.operands[0] = make_out(0, 1);
      sel_s.operands[1] = make_temp_s1(0, 1);
      sel_s.operands[2] = make_temp_s1(0, 0);
      const auto h_sel = emit_ps({cmp_s, add_s, sel_s});
      CHECK(h_sel.find("cb0[0].x > 0.0") != std::string::npos);
      CHECK(h_sel.find("? cb0[0].y - 1.0 : 0.0;") != std::string::npos);

      // Fused unsigned iadd inside movc: `- 3u` without asuint(asint(...))
      dxbc::Instruction u_src;
      u_src.opcode = dxbc::Opcode::U_SHR;
      u_src.num_operands = 3;
      u_src.operands[0] = make_temp(0, 1);
      u_src.operands[1] = make_cb(0, 0, 0, 0, 0);
      u_src.operands[2] = make_imm(2u);
      dxbc::Instruction use_u_src;
      use_u_src.opcode = dxbc::Opcode::MOV;
      use_u_src.num_operands = 2;
      use_u_src.operands[0] = make_out(0, 2);
      use_u_src.operands[1] = make_temp_s1(0, 0);
      dxbc::Instruction i_sub;
      i_sub.opcode = dxbc::Opcode::I_ADD;
      i_sub.num_operands = 3;
      i_sub.operands[0] = make_temp(1, 1);
      i_sub.operands[1] = make_temp_s1(0, 0);
      i_sub.operands[2] = make_imm(0xFFFFFFFDu);  // -3
      dxbc::Instruction mc_u;
      mc_u.opcode = dxbc::Opcode::MOV_C;
      mc_u.num_operands = 4;
      mc_u.operands[0] = make_temp(2, 1);
      mc_u.operands[1] = make_cb(0, 0, 1, 1, 1);
      mc_u.operands[2] = make_imm(0u);
      mc_u.operands[3] = make_temp_s1(1, 0);
      dxbc::Instruction use_mc_u;
      use_mc_u.opcode = dxbc::Opcode::U_SHR;
      use_mc_u.num_operands = 3;
      use_mc_u.operands[0] = make_out(0, 1);
      use_mc_u.operands[1] = make_temp_s1(2, 0);
      use_mc_u.operands[2] = make_imm(1u);
      const auto h_iu = emit_ps({u_src, use_u_src, i_sub, mc_u, use_mc_u});
      CHECK(h_iu.find("asuint(asint(") == std::string::npos);
      CHECK(h_iu.find("r0_u.x - 3u") != std::string::npos);
    }
  }
}

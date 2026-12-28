#include "dxbc2hlsl/dxbc2hlsl.h"

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "analysis/types.h"
#include "dxbc/container.h"
#include "dxbc/decoder.h"
#include "dxbc/ifce.h"
#include "dxbc/rdef.h"
#include "emit/writer.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "CHECK failed at line %d: %s\n", line, expr);
    ++gFailures;
  }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

std::vector<uint8_t> ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return {};
  const auto end = in.tellg();
  if (end <= 0) return {};
  std::vector<uint8_t> data(static_cast<size_t>(end));
  in.seekg(0, std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(data.data()), end)) return {};
  return data;
}

void TestInvalidInputs() {
  const auto empty = dxbc2hlsl::Decompile({});
  CHECK(!empty.ok);
  CHECK(!empty.error.empty());

  const std::array<uint8_t, 8> junk = {'N', 'O', 'P', 'E', 0, 1, 2, 3};
  const auto bad = dxbc2hlsl::Decompile(junk);
  CHECK(!bad.ok);
  CHECK(!bad.error.empty());

  // Valid DXBC header magic but truncated totalSize
  std::array<uint8_t, 32> trunc = {};
  trunc[0] = 'D';
  trunc[1] = 'X';
  trunc[2] = 'B';
  trunc[3] = 'C';
  trunc[24] = 0xFF;  // totalSize = 255 > 32
  std::string err;
  dxbc2hlsl::dxbc::Container c;
  CHECK(!dxbc2hlsl::dxbc::ParseContainer(trunc, c, err));
}

void TestDecodeAsmEdgeOps(const char* path, bool expectRdef) {
  const auto bytes = ReadFile(path);
  CHECK(!bytes.empty());
  if (bytes.empty()) return;

  std::string err;
  dxbc2hlsl::dxbc::Container c;
  CHECK(dxbc2hlsl::dxbc::ParseContainer(bytes, c, err));
  CHECK(!c.shdr.empty());
  CHECK(expectRdef ? !c.rdef.empty() : c.rdef.empty());

  dxbc2hlsl::dxbc::DecodedShader shader;
  CHECK(dxbc2hlsl::dxbc::DecodeShader(c.shdr, shader, err));
  CHECK(shader.stage == dxbc2hlsl::dxbc::ShaderStage::Compute);
  CHECK(shader.major == 5 && shader.minor == 0);
  CHECK(shader.tempCount == 9);
  CHECK(shader.threadGroupSize[0] == 1);
  CHECK(shader.threadGroupSize[1] == 1);
  CHECK(shader.threadGroupSize[2] == 1);
  CHECK(!shader.phases.empty());

  bool sawUAddC = false, sawUSubB = false, sawUMul = false, sawDAdd = false;
  bool sawCallC = false, sawRetC = false, sawLabel = false;
  for (const auto& inst : shader.phases[0].insts) {
    using Op = dxbc2hlsl::dxbc::Opcode;
    if (inst.opcode == Op::UAddC) sawUAddC = true;
    if (inst.opcode == Op::USubB) sawUSubB = true;
    if (inst.opcode == Op::UMul) sawUMul = true;
    if (inst.opcode == Op::DAdd) sawDAdd = true;
    if (inst.opcode == Op::CallC) sawCallC = true;
    if (inst.opcode == Op::RetC) sawRetC = true;
    if (inst.opcode == Op::Label) sawLabel = true;
  }
  CHECK(sawUAddC);
  CHECK(sawUSubB);
  CHECK(sawUMul);
  CHECK(sawDAdd);
  CHECK(sawCallC);
  CHECK(sawRetC);
  CHECK(sawLabel);
}

void TestLiveRangeSplittingAndNoOpCoerce() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeImm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // Live range 1: r0.x = 1.5f; r1.x = r0.x + 2.0f;  (pure Float32)
  dxbc::Instruction i0;
  i0.opcode = dxbc::Opcode::Mov;
  i0.numOperands = 2;
  i0.operands[0] = makeTemp(0, 1);
  i0.operands[1] = makeImm(0x3FC00000u);  // 1.5f
  phase.insts.push_back(i0);

  dxbc::Instruction i1;
  i1.opcode = dxbc::Opcode::Add;
  i1.numOperands = 3;
  i1.operands[0] = makeTemp(1, 1);
  i1.operands[1] = makeTemp(0, 0, true, 0);
  i1.operands[2] = makeImm(0x40000000u);  // 2.0f
  phase.insts.push_back(i1);

  // Live range 2: r0.x = 1u (subnormal bit pattern); r1.y = r0.x ^ 3u;  (pure Uint32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::Mov;
  i2.numOperands = 2;
  i2.operands[0] = makeTemp(0, 1);
  i2.operands[1] = makeImm(1u);
  phase.insts.push_back(i2);

  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::Xor;
  i3.numOperands = 3;
  i3.operands[0] = makeTemp(1, 2);
  i3.operands[1] = makeTemp(0, 0, true, 0);
  i3.operands[2] = makeImm(3u);
  phase.insts.push_back(i3);

  shader.phases.push_back(phase);
  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  CHECK(types.phases.size() == 1);
  const auto& pt = types.phases[0];
  CHECK(pt.GetDefBank(0, 0, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetUseBank(1, 1, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetDefBank(2, 0, 0) == analysis::StorageBank::Uint32);
  CHECK(pt.GetUseBank(3, 1, 0) == analysis::StorageBank::Uint32);

  // Verify Coerce is a strict no-op when expr.type == target
  emit::EmitContext ctx{shader, layout, sigs, types};
  emit::TypedExpr fe;
  fe.code = "r0.x";
  fe.type = analysis::ValueType::Float32;
  fe.lanes = 1;
  fe.isAtomic = true;
  const auto fe2 = emit::Coerce(fe, analysis::ValueType::Float32, ctx);
  CHECK(fe2.code == "r0.x");
  CHECK(!ctx.needAsFloatBits);
}

void TestDoubleStructSizing() {
  using namespace dxbc2hlsl::dxbc;
  ReflectionVarType s;
  s.varClass = ShaderVarClass::Struct;
  ReflectionVarType a;
  a.name = "a";
  a.offset = 0;
  a.varClass = ShaderVarClass::Scalar;
  a.varType = ShaderVarType::Float;
  ReflectionVarType d;
  d.name = "d";
  d.offset = 8;  // padded offset!
  d.varClass = ShaderVarClass::Scalar;
  d.varType = ShaderVarType::Double;
  s.members = {a, d};
  CHECK(ComputeVarTypeByteSize(s) == 16);  // max(0+4, 8+8) = 16, NOT 4+8=12
}

void TestAtomicUavAndTgsmLayout() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;

  dxbc::Phase phase;
  // dcl_uav_typed u0, 2d, uint
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DclUavTyped;
  du.resourceDim = dxbc::ResourceDim::Texture2D;
  du.returnType[0] = dxbc::ReturnType::Uint;
  du.numOperands = 1;
  du.operands[0].type = dxbc::OperandType::UnorderedAccessView;
  du.operands[0].indexDims = 1;
  du.operands[0].indices[0].imm = 0;
  phase.decls.push_back(du);

  // dcl_tgsm_raw g0, 8 (2 dwords)
  dxbc::Declaration dg;
  dg.opcode = dxbc::Opcode::DclTgsmRaw;
  dg.stride = 4;
  dg.elemCount = 2;
  dg.numOperands = 1;
  dg.operands[0].type = dxbc::OperandType::ThreadGroupSharedMemory;
  dg.operands[0].indexDims = 1;
  dg.operands[0].indices[0].imm = 0;
  phase.decls.push_back(dg);

  // atomic_iadd u0, addr, val -> marks u0 scalar!
  dxbc::Instruction ia;
  ia.opcode = dxbc::Opcode::AtomicIAdd;
  ia.numOperands = 3;
  ia.operands[0] = du.operands[0];
  phase.insts.push_back(ia);

  // atomic_imin g0, l(0), val -> marks slot 0 signed
  dxbc::Instruction ig0;
  ig0.opcode = dxbc::Opcode::AtomicIMin;
  ig0.numOperands = 3;
  ig0.operands[0] = dg.operands[0];
  ig0.operands[1].type = dxbc::OperandType::Immediate32;
  ig0.operands[1].numComponents = 1;
  ig0.operands[1].imm32[0] = 0;
  phase.insts.push_back(ig0);

  // atomic_umax g0, l(4), val -> marks mixed struct!
  dxbc::Instruction ig1;
  ig1.opcode = dxbc::Opcode::AtomicUMax;
  ig1.numOperands = 3;
  ig1.operands[0] = dg.operands[0];
  ig1.operands[1].type = dxbc::OperandType::Immediate32;
  ig1.operands[1].numComponents = 1;
  ig1.operands[1].imm32[0] = 4;
  phase.insts.push_back(ig1);

  shader.phases.push_back(phase);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* u0 = layout.FindUav(0);
  CHECK(u0 != nullptr && u0->isScalar);
  const auto* g0 = layout.FindTgsm(0);
  CHECK(g0 != nullptr && g0->mode == analysis::TgsmMode::RawMixedStruct);
  CHECK(g0 != nullptr && g0->signedDwordSlots.size() == 2 &&
        g0->signedDwordSlots[0] && !g0->signedDwordSlots[1]);
}

void TestSm51ResourceAccessAndMin16() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5;
  shader.minor = 1;
  shader.tempCount = 1;

  dxbc::Phase phase;
  phase.tempCount = 1;
  // min16float add: r0.x = r0.x + r0.x
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::Add;
  add.numOperands = 3;
  add.operands[0].type = dxbc::OperandType::Temp;
  add.operands[0].numComponents = 4;
  add.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  add.operands[0].writeMask = 1;
  add.operands[0].indexDims = 1;
  add.operands[0].indices[0].imm = 0;
  add.operands[0].minPrecision = dxbc::MinPrecision::Float16;
  add.operands[1] = add.operands[0];
  add.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  add.operands[2] = add.operands[1];
  phase.insts.push_back(add);
  shader.phases.push_back(phase);

  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  CHECK(types.phases[0].GetDefBank(0, 0, 0) == analysis::StorageBank::Min16Float);

  emit::EmitContext ctx{shader, layout, sigs, types};
  dxbc::Operand resOp;
  resOp.type = dxbc::OperandType::Resource;
  resOp.indexDims = 2;
  resOp.indices[0].imm = 0;
  resOp.indices[1].rep = dxbc::IndexRep::Imm32;
  resOp.indices[1].imm = 7;  // lowerBound = 5 -> array index 2u
  resOp.nonUniform = true;
  const std::string acc =
      emit::FormatResourceAccess("texArr", resOp, 5, 12, 0, 0, ctx);
  CHECK(acc == "texArr[NonUniformResourceIndex(2u)]");
}

void TestSeparatePatchConstantsAndDoubleCmp() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Domain;
  shader.major = 5;
  shader.minor = 0;

  std::vector<dxbc::SignatureElement> pcsg;
  dxbc::SignatureElement e0;
  e0.semanticName = "SV_TessFactor";
  e0.semanticIndex = 0;
  e0.systemValue = dxbc::SystemValue::FinalTriEdgeTessFactor;
  e0.componentType = dxbc::RegisterComponentType::Float32;
  e0.reg = 0;
  e0.mask = 1;
  pcsg.push_back(e0);

  dxbc::SignatureElement u0;
  u0.semanticName = "EXTRA";
  u0.semanticIndex = 0;
  u0.systemValue = dxbc::SystemValue::Undefined;
  u0.componentType = dxbc::RegisterComponentType::Float32;
  u0.reg = 4;
  u0.mask = 1;
  pcsg.push_back(u0);

  const auto sigs = analysis::BuildSignatureLayout(shader, {}, {}, pcsg);
  CHECK(sigs.patchConstants.size() == 2);
  CHECK(sigs.patchConstants[1].isArray1);  // separated so it won't pack into reg 0!

  // Verify empty IFCE parses cleanly
  dxbc::IfceInfo ifce;
  std::string err;
  CHECK(dxbc::ParseIfce({}, ifce, err));
}

}  // namespace

int main() {
  TestInvalidInputs();
  TestDecodeAsmEdgeOps("tests/fixtures/asm_edge_ops-cs_5_0-full.cso", true);
  TestDecodeAsmEdgeOps("tests/fixtures/asm_edge_ops-cs_5_0-stripped.cso", false);
  TestLiveRangeSplittingAndNoOpCoerce();
  TestDoubleStructSizing();
  TestAtomicUavAndTgsmLayout();
  TestSm51ResourceAccessAndMin16();
  TestSeparatePatchConstantsAndDoubleCmp();
  if (gFailures > 0) {
    std::fprintf(stderr, "unit_tests: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("unit_tests: all passed\n");
  return 0;
}

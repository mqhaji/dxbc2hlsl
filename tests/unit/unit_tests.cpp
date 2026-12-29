// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

int g_failures = 0;

int main() {
  TestInvalidInputs();
  TestDecodeAsmEdgeOps("tests/fixtures/asm_edge_ops-cs_5_0-full.cso", true);
  TestDecodeAsmEdgeOps("tests/fixtures/asm_edge_ops-cs_5_0-stripped.cso", false);
  TestLiveRangeSplittingAndNoOpCoerce();
  TestDoubleStructSizing();
  TestAtomicUavAndTgsmLayout();
  TestSm51ResourceAccessAndMin16();
  TestSeparatePatchConstantsAndDoubleCmp();
  TestCaseInsensitiveSemantics();
  TestSdbgParser();
  TestReadableModeNamedCBufferAndFolding();
  TestBitsetReachingDefsLoop();
  TestCfgLoopBreakBeforeElse();
  TestLdStructuredSwizzle();
  TestMixedBankMovUsesUintCarrier();
  TestStructMatrixCBufferAndFormatting();
  TestMadPreciseAndWhileLoop();
  TestSdbgExtractInspectAndCAbi();
  TestLookupTablesAndFormatting();
  TestBroadcastCoordAndPartialRdef();
  TestInstructionCollapses();
  TestMovAbsOnUintTemp();
  TestReadabilityFormatting();
  TestDp4ClobberBlocksFusion();
  TestDynamicNamedCBufferAndRenoDxFormatting();
  TestExtraCollapsesIfAndRdefComments();
  TestSharedLibraryDllExports();
  TestSpdbLargeChunkSourceScan();
  TestFuzzDecoderAndCAbi();
  if (g_failures > 0) {
    std::fprintf(stderr, "unit_tests: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("unit_tests: all passed\n");
  return 0;
}

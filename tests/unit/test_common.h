// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include "dxbc2hlsl/dxbc2hlsl.h"
#include "dxbc2hlsl/dxbc2hlsl_c.h"

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "analysis/types.h"
#include "dxbc/container.h"
#include "dxbc/decoder.h"
#include "dxbc/ifce.h"
#include "dxbc/rdef.h"
#include "dxbc/spdb.h"
#include "emit/emitter.h"
#include "emit/writer.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

extern int g_failures;

inline void Check(bool cond, const char* expr, const char* file, int line) {
  if (!cond) {
    std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", file, line, expr);
    ++g_failures;
  }
}

#define CHECK(expr) Check((expr), #expr, __FILE__, __LINE__)

inline std::vector<uint8_t> ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return {};
  const auto end = in.tellg();
  if (end <= 0) return {};
  std::vector<uint8_t> data(static_cast<size_t>(end));
  in.seekg(0, std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(data.data()), end)) return {};
  return data;
}

// test_decoder.cpp
void TestInvalidInputs();
void TestDecodeAsmEdgeOps(const char* path, bool expect_rdef);
void TestSdbgParser();
void TestSdbgExtractInspectAndCAbi();
void TestSharedLibraryDllExports();
void TestSpdbLargeChunkSourceScan();

// test_types.cpp
void TestLiveRangeSplittingAndNoOpCoerce();
void TestDoubleStructSizing();
void TestAtomicUavAndTgsmLayout();
void TestSm51ResourceAccessAndMin16();
void TestSeparatePatchConstantsAndDoubleCmp();
void TestCaseInsensitiveSemantics();
void TestBitsetReachingDefsLoop();
void TestCfgLoopBreakBeforeElse();
void TestLdStructuredSwizzle();
void TestMixedBankMovUsesUintCarrier();

// test_readable.cpp
void TestReadableModeNamedCBufferAndFolding();
void TestStructMatrixCBufferAndFormatting();
void TestMadPreciseAndWhileLoop();
void TestLookupTablesAndFormatting();
void TestBroadcastCoordAndPartialRdef();
void TestMovAbsOnUintTemp();
void TestReadabilityFormatting();
void TestDp4ClobberBlocksFusion();
void TestDynamicNamedCBufferAndRenoDxFormatting();

// test_collapse.cpp
void TestInstructionCollapses();
void TestExtraCollapsesIfAndRdefComments();

// test_fuzz.cpp
void TestFuzzDecoderAndCAbi();

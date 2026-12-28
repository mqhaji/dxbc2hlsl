// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Top-level HLSL emission entry point.

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "analysis/types.h"
#include "dxbc/decoder.h"
#include "dxbc/ifce.h"
#include "dxbc/spdb.h"
#include "dxbc2hlsl/dxbc2hlsl.h"

#include <string>

namespace dxbc2hlsl::emit {

bool EmitHlsl(const dxbc::DecodedShader& shader,
              const analysis::ShaderLayout& layout,
              const analysis::SignatureLayout& sigs,
              const analysis::ShaderTypeAnalysis& types,
              const dxbc::IfceInfo& ifce, const dxbc::DebugInfo& debug_info,
              const Options& options, std::string& out_hlsl, std::string& error);

}  // namespace dxbc2hlsl::emit

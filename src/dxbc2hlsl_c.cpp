// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc2hlsl/dxbc2hlsl_c.h"

#include "dxbc2hlsl/dxbc2hlsl.h"

#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

char* DupString(const std::string& s) {
  char* buf = static_cast<char*>(std::malloc(s.size() + 1));
  if (!buf) return nullptr;
  if (!s.empty()) std::memcpy(buf, s.data(), s.size());
  buf[s.size()] = '\0';
  return buf;
}

char** DupStringArray(const std::vector<std::string>& src, size_t& out_count) {
  out_count = 0;
  if (src.empty()) return nullptr;
  char** arr = static_cast<char**>(std::calloc(src.size(), sizeof(char*)));
  if (!arr) return nullptr;
  for (size_t i = 0; i < src.size(); ++i) {
    arr[i] = DupString(src[i]);
  }
  out_count = src.size();
  return arr;
}

}  // namespace

extern "C" {

dxbc2hlsl_options_t dxbc2hlsl_default_options(void) {  // NOLINT(readability-identifier-naming)
  dxbc2hlsl_options_t opts;
  opts.mode = DXBC2HLSL_MODE_READABLE;
  opts.emit_debug_names = 1;
  opts.emit_comments = 0;
  return opts;
}

int dxbc2hlsl_decompile(const uint8_t* data, size_t size,  // NOLINT(readability-identifier-naming)
                        const dxbc2hlsl_options_t* options,
                        dxbc2hlsl_result_t* out_result) {
  if (!out_result) return 0;
  std::memset(out_result, 0, sizeof(*out_result));
  if (!data || size == 0) {
    out_result->error = DupString("Null or empty DXBC buffer");
    return 0;
  }

  try {
    dxbc2hlsl::Options cpp_opts;
    if (options) {
      cpp_opts.mode = (options->mode == DXBC2HLSL_MODE_EXACT)
                          ? dxbc2hlsl::Mode::EXACT
                          : dxbc2hlsl::Mode::READABLE;
      cpp_opts.emit_debug_names = (options->emit_debug_names != 0);
      cpp_opts.emit_comments = (options->emit_comments != 0);
    }

    const dxbc2hlsl::Result res =
        dxbc2hlsl::Decompile(std::span<const uint8_t>(data, size), cpp_opts);
    out_result->ok = res.ok ? 1 : 0;
    out_result->hlsl = DupString(res.hlsl);
    out_result->hlsl_len = res.hlsl.size();
    out_result->entry_point = DupString(res.entry_point);
    out_result->target_profile = DupString(res.target_profile);
    if (!res.error.empty()) {
      out_result->error = DupString(res.error);
    }
    return out_result->ok;
  } catch (const std::exception& e) {
    out_result->error = DupString(e.what());
    return 0;
  } catch (...) {
    out_result->error = DupString("Unhandled exception in dxbc2hlsl_decompile");
    return 0;
  }
}

void dxbc2hlsl_free_result(dxbc2hlsl_result_t* result) {  // NOLINT(readability-identifier-naming)
  if (!result) return;
  std::free(result->hlsl);
  std::free(result->entry_point);
  std::free(result->target_profile);
  std::free(result->error);
  std::memset(result, 0, sizeof(*result));
}

int dxbc2hlsl_inspect(const uint8_t* data, size_t size,  // NOLINT(readability-identifier-naming)
                      dxbc2hlsl_inspect_info_t* out_info) {
  if (!out_info) return 0;
  std::memset(out_info, 0, sizeof(*out_info));
  if (!data || size == 0) {
    out_info->error = DupString("Null or empty DXBC buffer");
    return 0;
  }

  try {
    const dxbc2hlsl::InspectInfo info =
        dxbc2hlsl::Inspect(std::span<const uint8_t>(data, size));
    out_info->ok = info.ok ? 1 : 0;
    out_info->target_profile = DupString(info.target_profile);
    out_info->stage = DupString(info.stage);
    out_info->has_rdef = info.has_rdef ? 1 : 0;
    out_info->has_debug_info = info.has_debug_info ? 1 : 0;
    out_info->source_file = DupString(info.source_file);
    out_info->entry_point = DupString(info.entry_point);
    out_info->compiler_info = DupString(info.compiler_info);
    out_info->debug_source_file_count = info.debug_source_file_count;
    out_info->instruction_count = info.instruction_count;
    out_info->temp_count = info.temp_count;
    out_info->input_count = info.input_count;
    out_info->output_count = info.output_count;
    out_info->cbuffer_count = info.cbuffer_count;
    out_info->srv_count = info.srv_count;
    out_info->uav_count = info.uav_count;
    out_info->sampler_count = info.sampler_count;
    out_info->tgsm_count = info.tgsm_count;
    out_info->input_semantics =
        DupStringArray(info.input_semantics, out_info->input_semantic_count);
    out_info->output_semantics =
        DupStringArray(info.output_semantics, out_info->output_semantic_count);
    if (!info.resources.empty()) {
      auto* res_arr = static_cast<dxbc2hlsl_resource_t*>(
          std::calloc(info.resources.size(), sizeof(dxbc2hlsl_resource_t)));
      if (res_arr) {
        for (size_t i = 0; i < info.resources.size(); ++i) {
          res_arr[i].bind_slot = info.resources[i].bind_slot;
          res_arr[i].space = info.resources[i].space;
          res_arr[i].range_id = info.resources[i].range_id;
          res_arr[i].name = DupString(info.resources[i].name);
          res_arr[i].kind = DupString(info.resources[i].kind);
        }
        out_info->resources = res_arr;
        out_info->resource_count = info.resources.size();
      }
    }
    if (!info.error.empty()) {
      out_info->error = DupString(info.error);
    }
    return out_info->ok;
  } catch (const std::exception& e) {
    dxbc2hlsl_free_inspect_info(out_info);
    out_info->error = DupString(e.what());
    return 0;
  } catch (...) {
    dxbc2hlsl_free_inspect_info(out_info);
    out_info->error = DupString("Unhandled exception in dxbc2hlsl_inspect");
    return 0;
  }
}

void dxbc2hlsl_free_inspect_info(dxbc2hlsl_inspect_info_t* info) {  // NOLINT(readability-identifier-naming)
  if (!info) return;
  std::free(info->target_profile);
  std::free(info->stage);
  std::free(info->source_file);
  std::free(info->entry_point);
  std::free(info->compiler_info);
  if (info->input_semantics) {
    for (size_t i = 0; i < info->input_semantic_count; ++i) {
      std::free(info->input_semantics[i]);
    }
    std::free(static_cast<void*>(info->input_semantics));
  }
  if (info->output_semantics) {
    for (size_t i = 0; i < info->output_semantic_count; ++i) {
      std::free(info->output_semantics[i]);
    }
    std::free(static_cast<void*>(info->output_semantics));
  }
  if (info->resources) {
    for (size_t i = 0; i < info->resource_count; ++i) {
      std::free(info->resources[i].name);
      std::free(info->resources[i].kind);
    }
    std::free(info->resources);
  }
  std::free(info->error);
  std::memset(info, 0, sizeof(*info));
}

char* dxbc2hlsl_extract_source(const uint8_t* data, size_t size,  // NOLINT(readability-identifier-naming)
                               size_t* out_len, char** out_filename) {
  if (out_len) *out_len = 0;
  if (out_filename) *out_filename = nullptr;
  if (!data || size == 0) return nullptr;
  try {
    const auto files =
        dxbc2hlsl::ExtractDebugSources(std::span<const uint8_t>(data, size));
    if (files.empty()) return nullptr;
    char* content = DupString(files[0].content);
    if (!content) return nullptr;
    if (out_len) *out_len = files[0].content.size();
    if (out_filename) *out_filename = DupString(files[0].filename);
    return content;
  } catch (...) {
    return nullptr;
  }
}

void dxbc2hlsl_free_string(char* str) {  // NOLINT(readability-identifier-naming)
  std::free(str);
}

}  // extern "C"

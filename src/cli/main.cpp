// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc2hlsl/dxbc2hlsl.h"

#ifdef _WIN32
#include <d3dcompiler.h>
#include <io.h>
#include <windows.h>
#include <wrl/client.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#ifndef DXBC2HLSL_VERSION
#define DXBC2HLSL_VERSION "1.0.0"
#endif

namespace {

namespace fs = std::filesystem;

bool IsExplorerDropLaunch() {
#ifdef _WIN32
  if (!_isatty(_fileno(stdout))) return false;
  DWORD pids[2] = {};
  return GetConsoleProcessList(pids, 2) == 1;
#else
  return false;
#endif
}

void PauseIfExplorerDrop(bool explorer_drop) {
  if (explorer_drop) {
    std::fputs("Press Enter to exit...", stderr);
    std::fflush(stderr);
    std::getchar();
  }
}

std::string ToLower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::unordered_set<std::string> ParseStageFilter(std::string_view csv) {
  std::unordered_set<std::string> stages;
  size_t pos = 0;
  while (pos < csv.size()) {
    const size_t comma = csv.find(',', pos);
    const size_t len = (comma == std::string_view::npos) ? (csv.size() - pos)
                                                         : (comma - pos);
    const std::string item = ToLower(csv.substr(pos, len));
    if (!item.empty()) stages.insert(item);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return stages;
}

std::string_view PeekShaderStage(std::span<const uint8_t> bytes) {
  auto read_u32 = [&](size_t off) -> uint32_t {
    return static_cast<uint32_t>(bytes[off]) | (static_cast<uint32_t>(bytes[off + 1]) << 8) | (static_cast<uint32_t>(bytes[off + 2]) << 16) | (static_cast<uint32_t>(bytes[off + 3]) << 24);
  };
  constexpr uint32_t k_dxbc = 0x43425844u;  // "DXBC"
  constexpr uint32_t k_shdr = 0x52444853u;  // "SHDR"
  constexpr uint32_t k_shex = 0x58454853u;  // "SHEX"
  if (bytes.size() < 32 || read_u32(0) != k_dxbc) return {};
  const uint32_t total_size = read_u32(24);
  const uint32_t chunk_count = read_u32(28);
  if (total_size > bytes.size() || chunk_count > (bytes.size() - 32) / 4) {
    return {};
  }
  for (uint32_t i = 0; i < chunk_count; ++i) {
    const uint32_t off = read_u32(32 + static_cast<size_t>(i) * 4);
    if (off > total_size || total_size - off < 8) return {};
    const uint32_t fourcc = read_u32(off);
    const uint32_t size = read_u32(off + 4);
    if (size > total_size - (off + 8)) return {};
    if ((fourcc == k_shdr || fourcc == k_shex) && size >= 4) {
      switch (read_u32(off + 8) >> 16) {
        case 0:  return "ps";
        case 1:  return "vs";
        case 2:  return "gs";
        case 3:  return "hs";
        case 4:  return "ds";
        case 5:  return "cs";
        default: return {};
      }
    }
  }
  return {};
}

bool MatchesStageFilter(const std::vector<uint8_t>& bytes,
                        const std::unordered_set<std::string>& filter) {
  if (filter.empty()) return true;
  const std::string_view stage = PeekShaderStage(bytes);
  return !stage.empty() && filter.count(std::string(stage)) > 0;
}

std::FILE* OpenFile(const fs::path& path, bool write) {
#ifdef _WIN32
  std::FILE* fp = nullptr;
  if (_wfopen_s(&fp, path.c_str(), write ? L"wb" : L"rb") != 0) return nullptr;
  return fp;
#else
  return std::fopen(path.c_str(), write ? "wb" : "rb");
#endif
}

std::vector<uint8_t> ReadFileBytes(const fs::path& path) {
  std::FILE* fp = OpenFile(path, false);
  if (!fp) return {};
  if (std::fseek(fp, 0, SEEK_END) != 0) {
    std::fclose(fp);
    return {};
  }
  const long sz = std::ftell(fp);
  if (sz <= 0 || std::fseek(fp, 0, SEEK_SET) != 0) {
    std::fclose(fp);
    return {};
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  const size_t got = std::fread(bytes.data(), 1, bytes.size(), fp);
  std::fclose(fp);
  if (got != bytes.size()) return {};
  return bytes;
}

bool WriteFileBytes(const fs::path& path, std::string_view text,
                    bool ensure_dir = true) {
  if (ensure_dir && path.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
  }
  std::FILE* fp = OpenFile(path, true);
  if (!fp) return false;
  const size_t wrote = text.empty() ? 0u : std::fwrite(text.data(), 1, text.size(), fp);
  const bool ok = (wrote == text.size()) && (std::fclose(fp) == 0);
  if (wrote != text.size()) std::fclose(fp);
  return ok;
}

std::string FormatInspectInfo(const dxbc2hlsl::InspectInfo& info,
                              const fs::path& path) {
  std::string out;
  out += "File: " + path.string() + "\n";
  out += "Profile: " + info.target_profile + " (stage: " + info.stage + ")\n";
  out += "RDEF: " + std::string(info.has_rdef ? "yes" : "no") + "  DebugInfo: " + std::string(info.has_debug_info ? "yes" : "no");
  if (info.debug_source_file_count > 0) {
    out += " (" + std::to_string(info.debug_source_file_count) + " embedded source file" + (info.debug_source_file_count == 1 ? "" : "s") + ")";
  }
  out += "\n";
  if (!info.source_file.empty()) out += "Source: " + info.source_file + "\n";
  if (!info.entry_point.empty()) out += "Entry: " + info.entry_point + "\n";
  if (!info.compiler_info.empty()) out += "Compiler: " + info.compiler_info + "\n";
  out += "Instructions: " + std::to_string(info.instruction_count) + "  Temps: " + std::to_string(info.temp_count) + "\n";
  out += "Counts: in=" + std::to_string(info.input_count) + " out=" + std::to_string(info.output_count) + " cb=" + std::to_string(info.cbuffer_count) + " srv=" + std::to_string(info.srv_count) + " uav=" + std::to_string(info.uav_count) + " smp=" + std::to_string(info.sampler_count) + " tgsm=" + std::to_string(info.tgsm_count) + "\n";
  if (!info.input_semantics.empty()) {
    out += "Inputs:";
    for (const auto& s : info.input_semantics) out += " " + s;
    out += "\n";
  }
  if (!info.output_semantics.empty()) {
    out += "Outputs:";
    for (const auto& s : info.output_semantics) out += " " + s;
    out += "\n";
  }
  if (!info.resources.empty()) {
    out += "Resources:\n";
    for (const auto& r : info.resources) {
      out += "  " + r.kind + " " + r.name + " (slot=" + std::to_string(r.bind_slot);
      if (r.space > 0) out += ", space=" + std::to_string(r.space);
      out += ")\n";
    }
  }
  return out;
}

bool ValidateHlsl(const dxbc2hlsl::Result& result, const fs::path& label,
                  std::string& error) {
#ifdef _WIN32
  UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
  if (result.target_profile.ends_with("_5_1")) {
    flags |= D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES;
  }
  Microsoft::WRL::ComPtr<ID3DBlob> code;
  Microsoft::WRL::ComPtr<ID3DBlob> errors;
  const std::string src_name = label.string();
  const HRESULT hr = D3DCompile(
      result.hlsl.data(), result.hlsl.size(), src_name.c_str(), nullptr, nullptr,
      result.entry_point.c_str(), result.target_profile.c_str(), flags, 0,
      code.GetAddressOf(), errors.GetAddressOf());
  if (FAILED(hr)) {
    if (errors && errors->GetBufferSize() > 0) {
      error.assign(static_cast<const char*>(errors->GetBufferPointer()),
                   errors->GetBufferSize());
    } else {
      error = "D3DCompile failed with HRESULT";
    }
    return false;
  }
  return true;
#else
  (void)result;
  (void)label;
  error = "--validate is only supported on Windows (requires d3dcompiler)";
  return false;
#endif
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string FormatInspectJson(const dxbc2hlsl::InspectInfo& info,
                              const fs::path& path) {
  std::string out = "{\n";
  out += "  \"file\": \"" + JsonEscape(path.string()) + "\",\n";
  out += "  \"profile\": \"" + JsonEscape(info.target_profile) + "\",\n";
  out += "  \"stage\": \"" + JsonEscape(info.stage) + "\",\n";
  out += "  \"hasRdef\": " + std::string(info.has_rdef ? "true" : "false") + ",\n";
  out += "  \"hasDebugInfo\": " + std::string(info.has_debug_info ? "true" : "false") + ",\n";
  out += "  \"debugSourceFileCount\": " + std::to_string(info.debug_source_file_count) + ",\n";
  out += "  \"sourceFile\": \"" + JsonEscape(info.source_file) + "\",\n";
  out += "  \"entryPoint\": \"" + JsonEscape(info.entry_point) + "\",\n";
  out += "  \"compilerInfo\": \"" + JsonEscape(info.compiler_info) + "\",\n";
  out += "  \"instructionCount\": " + std::to_string(info.instruction_count) + ",\n";
  out += "  \"tempCount\": " + std::to_string(info.temp_count) + ",\n";
  out += "  \"counts\": { \"in\": " + std::to_string(info.input_count) + ", \"out\": " + std::to_string(info.output_count) + ", \"cb\": " + std::to_string(info.cbuffer_count) + ", \"srv\": " + std::to_string(info.srv_count) + ", \"uav\": " + std::to_string(info.uav_count) + ", \"smp\": " + std::to_string(info.sampler_count) + ", \"tgsm\": " + std::to_string(info.tgsm_count) + " },\n";
  auto write_str_arr = [&](const char* key, const std::vector<std::string>& arr) {
    out += std::string("  \"") + key + "\": [";
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) out += ", ";
      out += "\"" + JsonEscape(arr[i]) + "\"";
    }
    out += "],\n";
  };
  write_str_arr("inputSemantics", info.input_semantics);
  write_str_arr("outputSemantics", info.output_semantics);
  out += "  \"resources\": [";
  for (size_t i = 0; i < info.resources.size(); ++i) {
    const auto& r = info.resources[i];
    if (i > 0) out += ",";
    out += "\n    { \"kind\": \"" + JsonEscape(r.kind) + "\", \"name\": \"" + JsonEscape(r.name) + "\", \"slot\": " + std::to_string(r.bind_slot) + ", \"space\": " + std::to_string(r.space) + ", \"rangeId\": " + std::to_string(r.range_id) + " }";
  }
  if (!info.resources.empty()) out += "\n  ";
  out += "]\n}\n";
  return out;
}

void PrintUsage() {
  std::fprintf(stderr,
               "Usage: dxbc2hlsl <input.cso|dir>... [-o <out.hlsl|out_dir>] "
               "[-j <1..N>] [-r|--recursive] [--stage <vs,ps,...>] "
               "[--validate] [--mode readable|exact] [--no-debug-names] "
               "[--comments] [--info [--json]] [--extract-source] "
               "[-V|--version]\n");
}

struct InputItem {
  fs::path src;
  fs::path rel_dir;  // preserved under -o when -r is used on a directory
  bool from_dir = false;
};

bool IsUnsupportedDxilError(std::string_view err) {
  return err.starts_with("Unsupported DXIL");
}

bool IsUnsupportedDx9Error(std::string_view err) {
  return err.starts_with("Unsupported DX9");
}

}  // namespace

int RunCli(int argc, char** argv) {
  const bool explorer_drop = IsExplorerDropLaunch();
  if (argc < 2) {
    PrintUsage();
    PauseIfExplorerDrop(explorer_drop);
    return 2;
  }

  std::vector<fs::path> inputs;
  fs::path output;
  const int max_jobs =
      std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  int jobs = 1;
  bool jobs_specified = false;
  bool recursive = false;
  bool validate = false;
  bool info_mode = false;
  bool json_mode = false;
  bool extract_source = false;
  std::unordered_set<std::string> stage_filter;
  dxbc2hlsl::Options options;

  bool end_of_opts = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (end_of_opts) {
      inputs.emplace_back(argv[i]);
      continue;
    }
    if (arg == "--") {
      end_of_opts = true;
    } else if (arg == "-o") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", argv[i]);
        PauseIfExplorerDrop(explorer_drop);
        return 2;
      }
      output = argv[++i];
    } else if (arg == "-j") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", argv[i]);
        PauseIfExplorerDrop(explorer_drop);
        return 2;
      }
      const char* val = argv[++i];
      char* end = nullptr;
      errno = 0;
      const long parsed = std::strtol(val, &end, 10);
      if (end == val || *end != '\0' || errno == ERANGE || parsed <= 0) {
        std::fprintf(stderr, "Invalid thread count: %s\n", val);
        PauseIfExplorerDrop(explorer_drop);
        return 2;
      }
      jobs = static_cast<int>(std::min<long>(parsed, max_jobs));
      jobs_specified = true;
    } else if (arg == "-r" || arg == "--recursive") {
      recursive = true;
    } else if (arg == "--stage") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", argv[i]);
        PauseIfExplorerDrop(explorer_drop);
        return 2;
      }
      stage_filter = ParseStageFilter(argv[++i]);
    } else if (arg == "--validate") {
      validate = true;
    } else if (arg == "--no-debug-names") {
      options.emit_debug_names = false;
    } else if (arg == "--comments") {
      options.emit_comments = true;
    } else if (arg == "--info") {
      info_mode = true;
    } else if (arg == "--json") {
      json_mode = true;
    } else if (arg == "--extract-source") {
      extract_source = true;
    } else if (arg == "--mode") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", argv[i]);
        PauseIfExplorerDrop(explorer_drop);
        return 2;
      }
      const std::string_view mode = argv[++i];
      if (mode == "exact") {
        options.mode = dxbc2hlsl::Mode::EXACT;
      } else if (mode == "readable") {
        options.mode = dxbc2hlsl::Mode::READABLE;
      } else {
        std::fprintf(stderr, "Unknown mode: %s\n", argv[i]);
        PauseIfExplorerDrop(explorer_drop);
        return 2;
      }
    } else if (arg == "-V" || arg == "--version") {
      std::printf("dxbc2hlsl %s\n", DXBC2HLSL_VERSION);
      return 0;
    } else if (arg == "-h" || arg == "--help") {
      PrintUsage();
      return 0;
    } else if (arg.size() > 1 && arg[0] == '-') {
      std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
      PrintUsage();
      PauseIfExplorerDrop(explorer_drop);
      return 2;
    } else {
      inputs.emplace_back(argv[i]);
    }
  }

#ifndef _WIN32
  if (validate) {
    std::fprintf(stderr, "--validate is only supported on Windows\n");
    return 2;
  }
#endif

  if (inputs.empty()) {
    PrintUsage();
    PauseIfExplorerDrop(explorer_drop);
    return 2;
  }

  // Single regular file mode (stdout when -o omitted in CLI; sibling output on Explorer drop).
  std::error_code ec;
  if (inputs.size() == 1 && !fs::is_directory(inputs[0], ec)) {
    const fs::path& input = inputs[0];
    const auto bytes = ReadFileBytes(input);
    if (bytes.empty()) {
      std::fprintf(stderr, "Failed to read input: %s\n", input.string().c_str());
      PauseIfExplorerDrop(explorer_drop);
      return 1;
    }

    if (!MatchesStageFilter(bytes, stage_filter)) {
      return 0;
    }

    if (info_mode) {
      const auto info = dxbc2hlsl::Inspect(bytes);
      if (!info.ok) {
        std::fprintf(stderr, "Inspect failed: %s\n", info.error.c_str());
        PauseIfExplorerDrop(explorer_drop);
        return 1;
      }
      const std::string text =
          json_mode ? FormatInspectJson(info, input)
                    : FormatInspectInfo(info, input);
      if (!output.empty()) {
        if (!WriteFileBytes(output, text)) {
          std::fprintf(stderr, "Failed to write output: %s\n",
                       output.string().c_str());
          return 1;
        }
      } else {
        std::fwrite(text.data(), 1, text.size(), stdout);
      }
      PauseIfExplorerDrop(explorer_drop);
      return 0;
    }

    if (extract_source) {
      const auto files = dxbc2hlsl::ExtractDebugSources(bytes);
      if (files.empty()) {
        std::fprintf(stderr, "No embedded SDBG source found in %s\n",
                     input.string().c_str());
        PauseIfExplorerDrop(explorer_drop);
        return 1;
      }
      fs::path out_path = output;
      if (out_path.empty() && explorer_drop) {
        out_path = input.parent_path() / (input.stem().string() + ".orig.hlsl");
      }
      if (!out_path.empty()) {
        if (!WriteFileBytes(out_path, files[0].content)) {
          std::fprintf(stderr, "Failed to write output: %s\n",
                       out_path.string().c_str());
          PauseIfExplorerDrop(explorer_drop);
          return 1;
        }
      } else {
        std::fwrite(files[0].content.data(), 1, files[0].content.size(), stdout);
      }
      return 0;
    }

    fs::path out_path = output;
    if (out_path.empty() && explorer_drop) {
      out_path = input.parent_path() / (input.stem().string() + ".hlsl");
    }

    const auto result = dxbc2hlsl::Decompile(bytes, options);
    if (!result.ok) {
      std::fprintf(stderr, "Decompile failed: %s\n", result.error.c_str());
      PauseIfExplorerDrop(explorer_drop);
      return 1;
    }

    if (validate) {
      std::string v_err;
      if (!ValidateHlsl(result, out_path.empty() ? input : out_path, v_err)) {
        std::fprintf(stderr, "Validation failed: %s\n", v_err.c_str());
        PauseIfExplorerDrop(explorer_drop);
        return 1;
      }
    }

    if (!out_path.empty()) {
      if (!WriteFileBytes(out_path, result.hlsl)) {
        std::fprintf(stderr, "Failed to write output: %s\n",
                     out_path.string().c_str());
        PauseIfExplorerDrop(explorer_drop);
        return 1;
      }
    } else {
      std::fwrite(result.hlsl.data(), 1, result.hlsl.size(), stdout);
    }
    return 0;
  }

  // Batch mode: single directory, multiple files, or mixed files + directories.
  std::vector<InputItem> files;
  for (const auto& inp : inputs) {
    ec.clear();
    if (fs::is_directory(inp, ec)) {
      std::vector<InputItem> dir_files;
      if (recursive) {
        for (const auto& entry :
             fs::recursive_directory_iterator(inp, fs::directory_options::skip_permission_denied, ec)) {
          std::error_code file_ec;
          if (entry.is_regular_file(file_ec) && !file_ec && ToLower(entry.path().extension().string()) == ".cso") {
            std::error_code rel_ec;
            fs::path rel = fs::relative(entry.path().parent_path(), inp, rel_ec);
            if (rel_ec || rel == ".") rel.clear();
            dir_files.push_back({entry.path(), rel, true});
          }
        }
      } else {
        for (const auto& entry :
             fs::directory_iterator(inp, fs::directory_options::skip_permission_denied, ec)) {
          std::error_code file_ec;
          if (entry.is_regular_file(file_ec) && !file_ec && ToLower(entry.path().extension().string()) == ".cso") {
            dir_files.push_back({entry.path(), {}, true});
          }
        }
      }
      std::sort(dir_files.begin(), dir_files.end(),
                [](const InputItem& a, const InputItem& b) {
                  return a.src < b.src;
                });
      files.insert(files.end(), dir_files.begin(), dir_files.end());
    } else {
      files.push_back({inp, {}, false});
    }
  }
  if (files.empty()) {
    std::fprintf(stderr, "No .cso files found in inputs\n");
    PauseIfExplorerDrop(explorer_drop);
    return 1;
  }

  if (info_mode) {
    size_t fail_count = 0;
    size_t skipped_dxil = 0;
    size_t skipped_dx9 = 0;
    size_t emitted = 0;
    std::string combined = json_mode ? "[\n" : "";
    for (const auto& item : files) {
      const auto bytes = ReadFileBytes(item.src);
      if (bytes.empty()) {
        std::fprintf(stderr, "READ_FAIL %s\n", item.src.string().c_str());
        ++fail_count;
        continue;
      }
      if (!MatchesStageFilter(bytes, stage_filter)) continue;
      const auto info = dxbc2hlsl::Inspect(bytes);
      if (!info.ok) {
        if ((item.from_dir || files.size() > 1) && IsUnsupportedDxilError(info.error)) {
          ++skipped_dxil;
          continue;
        }
        if ((item.from_dir || files.size() > 1) && IsUnsupportedDx9Error(info.error)) {
          ++skipped_dx9;
          continue;
        }
        std::fprintf(stderr, "INSPECT_FAIL %s: %s\n", item.src.string().c_str(),
                     info.error.c_str());
        ++fail_count;
        continue;
      }
      const std::string text =
          json_mode ? FormatInspectJson(info, item.src)
                    : FormatInspectInfo(info, item.src);
      if (json_mode) {
        if (emitted > 0) combined += ",\n";
        combined += text;
        ++emitted;
      } else if (!output.empty()) {
        combined += text + "\n";
      } else {
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fputc('\n', stdout);
      }
    }
    if (json_mode) {
      combined += "]\n";
      if (!output.empty()) {
        if (!WriteFileBytes(output, combined)) {
          std::fprintf(stderr, "Failed to write output: %s\n",
                       output.string().c_str());
          return 1;
        }
      } else {
        std::fwrite(combined.data(), 1, combined.size(), stdout);
      }
    } else if (!output.empty() && !WriteFileBytes(output, combined)) {
      std::fprintf(stderr, "Failed to write output: %s\n",
                   output.string().c_str());
      return 1;
    }
    if (skipped_dx9 > 0) {
      std::fprintf(stderr,
                   "Skipped %zu DX9 (SM 1.x-3.0) shader(s) (only DXBC SM 4.0-5.1 is supported).\n",
                   skipped_dx9);
    }
    if (skipped_dxil > 0) {
      std::fprintf(stderr,
                   "Skipped %zu DXIL (SM 6.0+) shader(s) (only DXBC SM 4.0-5.1 is supported).\n",
                   skipped_dxil);
    }
    return fail_count == 0 ? 0 : 1;
  }

  if (!jobs_specified) {
    jobs = std::min(4, max_jobs);
  }

  // Pre-create output directories once before spawning workers.
  if (!output.empty()) {
    std::error_code dir_ec;
    fs::create_directories(output, dir_ec);
    if (recursive) {
      std::unordered_set<std::string> created;
      for (const auto& item : files) {
        if (item.rel_dir.empty()) continue;
        const std::string key = item.rel_dir.string();
        if (created.insert(key).second) {
          fs::create_directories(output / item.rel_dir, dir_ec);
        }
      }
    }
  }

  std::atomic<size_t> next_idx{0};
  std::atomic<size_t> fail_count{0};
  std::atomic<size_t> skipped_dxil{0};
  std::atomic<size_t> skipped_dx9{0};
  std::atomic<size_t> extracted_count{0};
  std::mutex err_mutex;
  const int thread_count = std::min(jobs, static_cast<int>(files.size()));

  auto worker = [&]() {
    while (true) {
      const size_t i = next_idx.fetch_add(1);
      if (i >= files.size()) break;
      const InputItem& item = files[i];
      const fs::path& src = item.src;
      const std::string out_name =
          src.stem().string() + (extract_source ? ".orig.hlsl" : ".hlsl");
      const fs::path dst =
          output.empty()
              ? (src.parent_path() / out_name)
              : (item.rel_dir.empty() ? (output / out_name)
                                      : (output / item.rel_dir / out_name));
      const auto bytes = ReadFileBytes(src);
      if (bytes.empty()) {
        std::lock_guard<std::mutex> lock(err_mutex);
        std::fprintf(stderr, "READ_FAIL %s\n", src.string().c_str());
        fail_count.fetch_add(1);
        continue;
      }
      if (!MatchesStageFilter(bytes, stage_filter)) continue;

      if (extract_source) {
        const auto sources = dxbc2hlsl::ExtractDebugSources(bytes);
        if (sources.empty()) continue;
        if (!WriteFileBytes(dst, sources[0].content, false)) {
          std::lock_guard<std::mutex> lock(err_mutex);
          std::fprintf(stderr, "WRITE_FAIL %s\n", dst.string().c_str());
          fail_count.fetch_add(1);
          continue;
        }
        extracted_count.fetch_add(1);
        continue;
      }

      const auto result = dxbc2hlsl::Decompile(bytes, options);
      if (!result.ok) {
        if ((item.from_dir || files.size() > 1) && IsUnsupportedDxilError(result.error)) {
          skipped_dxil.fetch_add(1);
          continue;
        }
        if ((item.from_dir || files.size() > 1) && IsUnsupportedDx9Error(result.error)) {
          skipped_dx9.fetch_add(1);
          continue;
        }
        std::lock_guard<std::mutex> lock(err_mutex);
        std::fprintf(stderr, "DECOMP_FAIL %s: %s\n", src.string().c_str(),
                     result.error.c_str());
        fail_count.fetch_add(1);
        continue;
      }
      if (validate) {
        std::string v_err;
        if (!ValidateHlsl(result, dst, v_err)) {
          std::lock_guard<std::mutex> lock(err_mutex);
          std::fprintf(stderr, "VALIDATE_FAIL %s: %s\n", src.string().c_str(),
                       v_err.c_str());
          fail_count.fetch_add(1);
          continue;
        }
      }
      if (!WriteFileBytes(dst, result.hlsl, false)) {
        std::lock_guard<std::mutex> lock(err_mutex);
        std::fprintf(stderr, "WRITE_FAIL %s\n", dst.string().c_str());
        fail_count.fetch_add(1);
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(thread_count));
  for (int t = 0; t < thread_count; ++t) threads.emplace_back(worker);
  for (auto& t : threads) t.join();

  const size_t fails = fail_count.load();
  const size_t skipped_9 = skipped_dx9.load();
  const size_t skipped = skipped_dxil.load();
  if (skipped_9 > 0) {
    std::fprintf(stderr,
                 "Skipped %zu DX9 (SM 1.x-3.0) shader(s) (only DXBC SM 4.0-5.1 is supported).\n",
                 skipped_9);
  }
  if (skipped > 0) {
    std::fprintf(stderr,
                 "Skipped %zu DXIL (SM 6.0+) shader(s) (only DXBC SM 4.0-5.1 is supported).\n",
                 skipped);
  }
  if (extract_source) {
    std::fprintf(stderr, "Extracted %zu embedded source file(s).\n",
                 extracted_count.load());
  }
  if (fails > 0 && explorer_drop) {
    std::fprintf(stderr, "Finished with %zu error(s) out of %zu file(s).\n",
                 fails, files.size());
    PauseIfExplorerDrop(true);
  }
  return fails == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return RunCli(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Fatal error: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "Fatal unknown error\n");
    return 1;
  }
}

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc2hlsl/dxbc2hlsl.h"

#include <d3dcompiler.h>
#include <io.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;

bool IsExplorerDropLaunch() {
  if (!_isatty(_fileno(stdout))) return false;
  DWORD pids[2] = {};
  return GetConsoleProcessList(pids, 2) == 1;
}

void PauseIfExplorerDrop(bool explorerDrop) {
  if (explorerDrop) {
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

bool MatchesStageFilter(const std::vector<uint8_t>& bytes,
                        const std::unordered_set<std::string>& filter) {
  if (filter.empty()) return true;
  const auto info = dxbc2hlsl::Inspect(bytes);
  return info.ok && filter.count(info.stage) > 0;
}

std::vector<uint8_t> ReadFileBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return {};
  const auto end = in.tellg();
  if (end <= 0) return {};
  std::vector<uint8_t> bytes(static_cast<size_t>(end));
  in.seekg(0, std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(bytes.data()), end)) return {};
  return bytes;
}

bool WriteFileBytes(const fs::path& path, std::string_view text) {
  if (path.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  return out.good();
}

std::string FormatInspectInfo(const dxbc2hlsl::InspectInfo& info,
                              const fs::path& path) {
  std::string out;
  out += "File: " + path.string() + "\n";
  out += "Profile: " + info.targetProfile + " (stage: " + info.stage + ")\n";
  out += "RDEF: " + std::string(info.hasRdef ? "yes" : "no") +
         "  DebugInfo: " + std::string(info.hasDebugInfo ? "yes" : "no");
  if (info.debugSourceFileCount > 0) {
    out += " (" + std::to_string(info.debugSourceFileCount) +
           " embedded source file" +
           (info.debugSourceFileCount == 1 ? "" : "s") + ")";
  }
  out += "\n";
  if (!info.sourceFile.empty()) out += "Source: " + info.sourceFile + "\n";
  if (!info.entryPoint.empty()) out += "Entry: " + info.entryPoint + "\n";
  if (!info.compilerInfo.empty()) out += "Compiler: " + info.compilerInfo + "\n";
  out += "Instructions: " + std::to_string(info.instructionCount) +
         "  Temps: " + std::to_string(info.tempCount) + "\n";
  out += "Counts: in=" + std::to_string(info.inputCount) +
         " out=" + std::to_string(info.outputCount) +
         " cb=" + std::to_string(info.cbufferCount) +
         " srv=" + std::to_string(info.srvCount) +
         " uav=" + std::to_string(info.uavCount) +
         " smp=" + std::to_string(info.samplerCount) +
         " tgsm=" + std::to_string(info.tgsmCount) + "\n";
  if (!info.inputSemantics.empty()) {
    out += "Inputs:";
    for (const auto& s : info.inputSemantics) out += " " + s;
    out += "\n";
  }
  if (!info.outputSemantics.empty()) {
    out += "Outputs:";
    for (const auto& s : info.outputSemantics) out += " " + s;
    out += "\n";
  }
  if (!info.resources.empty()) {
    out += "Resources:\n";
    for (const auto& r : info.resources) {
      out += "  " + r.kind + " " + r.name + " (slot=" +
             std::to_string(r.bindSlot);
      if (r.space > 0) out += ", space=" + std::to_string(r.space);
      out += ")\n";
    }
  }
  return out;
}

bool ValidateHlsl(const dxbc2hlsl::Result& result, const fs::path& label,
                  std::string& error) {
  UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
  if (result.targetProfile.ends_with("_5_1")) {
    flags |= D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES;
  }
  Microsoft::WRL::ComPtr<ID3DBlob> code;
  Microsoft::WRL::ComPtr<ID3DBlob> errors;
  const std::string srcName = label.string();
  const HRESULT hr = D3DCompile(
      result.hlsl.data(), result.hlsl.size(), srcName.c_str(), nullptr, nullptr,
      result.entryPoint.c_str(), result.targetProfile.c_str(), flags, 0,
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
  out += "  \"profile\": \"" + JsonEscape(info.targetProfile) + "\",\n";
  out += "  \"stage\": \"" + JsonEscape(info.stage) + "\",\n";
  out += "  \"hasRdef\": " + std::string(info.hasRdef ? "true" : "false") + ",\n";
  out += "  \"hasDebugInfo\": " + std::string(info.hasDebugInfo ? "true" : "false") + ",\n";
  out += "  \"debugSourceFileCount\": " + std::to_string(info.debugSourceFileCount) + ",\n";
  out += "  \"sourceFile\": \"" + JsonEscape(info.sourceFile) + "\",\n";
  out += "  \"entryPoint\": \"" + JsonEscape(info.entryPoint) + "\",\n";
  out += "  \"compilerInfo\": \"" + JsonEscape(info.compilerInfo) + "\",\n";
  out += "  \"instructionCount\": " + std::to_string(info.instructionCount) + ",\n";
  out += "  \"tempCount\": " + std::to_string(info.tempCount) + ",\n";
  out += "  \"counts\": { \"in\": " + std::to_string(info.inputCount) +
         ", \"out\": " + std::to_string(info.outputCount) +
         ", \"cb\": " + std::to_string(info.cbufferCount) +
         ", \"srv\": " + std::to_string(info.srvCount) +
         ", \"uav\": " + std::to_string(info.uavCount) +
         ", \"smp\": " + std::to_string(info.samplerCount) +
         ", \"tgsm\": " + std::to_string(info.tgsmCount) + " },\n";
  auto writeStrArr = [&](const char* key, const std::vector<std::string>& arr) {
    out += std::string("  \"") + key + "\": [";
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) out += ", ";
      out += "\"" + JsonEscape(arr[i]) + "\"";
    }
    out += "],\n";
  };
  writeStrArr("inputSemantics", info.inputSemantics);
  writeStrArr("outputSemantics", info.outputSemantics);
  out += "  \"resources\": [";
  for (size_t i = 0; i < info.resources.size(); ++i) {
    const auto& r = info.resources[i];
    if (i > 0) out += ",";
    out += "\n    { \"kind\": \"" + JsonEscape(r.kind) +
           "\", \"name\": \"" + JsonEscape(r.name) +
           "\", \"slot\": " + std::to_string(r.bindSlot) +
           ", \"space\": " + std::to_string(r.space) +
           ", \"rangeId\": " + std::to_string(r.rangeId) + " }";
  }
  if (!info.resources.empty()) out += "\n  ";
  out += "]\n}\n";
  return out;
}

void PrintUsage() {
  std::fprintf(stderr,
               "Usage: dxbc2hlsl <input.cso|dir>... [-o <out.hlsl|out_dir>] "
               "[-j <1..4>] [-r|--recursive] [--stage <vs,ps,...>] "
               "[--validate] [--mode readable|exact] [--info [--json]] "
               "[--extract-source]\n");
}

struct InputItem {
  fs::path src;
  fs::path relDir;  // preserved under -o when -r is used on a directory
};

}  // namespace

int main(int argc, char** argv) {
  const bool explorerDrop = IsExplorerDropLaunch();
  if (argc < 2) {
    PrintUsage();
    PauseIfExplorerDrop(explorerDrop);
    return 2;
  }

  std::vector<fs::path> inputs;
  fs::path output;
  int jobs = 1;
  bool jobsSpecified = false;
  bool recursive = false;
  bool validate = false;
  bool infoMode = false;
  bool jsonMode = false;
  bool extractSource = false;
  std::unordered_set<std::string> stageFilter;
  dxbc2hlsl::Options options;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-o" && i + 1 < argc) {
      output = argv[++i];
    } else if (arg == "-j" && i + 1 < argc) {
      jobs = std::clamp(std::atoi(argv[++i]), 1, 4);
      jobsSpecified = true;
    } else if (arg == "-r" || arg == "--recursive") {
      recursive = true;
    } else if (arg == "--stage" && i + 1 < argc) {
      stageFilter = ParseStageFilter(argv[++i]);
    } else if (arg == "--validate") {
      validate = true;
    } else if (arg == "--info") {
      infoMode = true;
    } else if (arg == "--json") {
      jsonMode = true;
    } else if (arg == "--extract-source") {
      extractSource = true;
    } else if (arg == "--mode" && i + 1 < argc) {
      const std::string_view mode = argv[++i];
      if (mode == "exact") {
        options.mode = dxbc2hlsl::Mode::Exact;
      } else if (mode == "readable") {
        options.mode = dxbc2hlsl::Mode::Readable;
      } else {
        std::fprintf(stderr, "Unknown mode: %s\n", argv[i]);
        PauseIfExplorerDrop(explorerDrop);
        return 2;
      }
    } else if (arg == "-h" || arg == "--help") {
      PrintUsage();
      return 0;
    } else {
      inputs.emplace_back(argv[i]);
    }
  }

  if (inputs.empty()) {
    PrintUsage();
    PauseIfExplorerDrop(explorerDrop);
    return 2;
  }

  // Single regular file mode (stdout when -o omitted in CLI; sibling output on Explorer drop).
  std::error_code ec;
  if (inputs.size() == 1 && !fs::is_directory(inputs[0], ec)) {
    const fs::path& input = inputs[0];
    const auto bytes = ReadFileBytes(input);
    if (bytes.empty()) {
      std::fprintf(stderr, "Failed to read input: %s\n", input.string().c_str());
      PauseIfExplorerDrop(explorerDrop);
      return 1;
    }

    if (!MatchesStageFilter(bytes, stageFilter)) {
      return 0;
    }

    if (infoMode) {
      const auto info = dxbc2hlsl::Inspect(bytes);
      if (!info.ok) {
        std::fprintf(stderr, "Inspect failed: %s\n", info.error.c_str());
        PauseIfExplorerDrop(explorerDrop);
        return 1;
      }
      const std::string text =
          jsonMode ? FormatInspectJson(info, input)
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
      PauseIfExplorerDrop(explorerDrop);
      return 0;
    }

    if (extractSource) {
      const auto files = dxbc2hlsl::ExtractDebugSources(bytes);
      if (files.empty()) {
        std::fprintf(stderr, "No embedded SDBG source found in %s\n",
                     input.string().c_str());
        PauseIfExplorerDrop(explorerDrop);
        return 1;
      }
      fs::path outPath = output;
      if (outPath.empty() && explorerDrop) {
        outPath = input.parent_path() / (input.stem().string() + ".orig.hlsl");
      }
      if (!outPath.empty()) {
        if (!WriteFileBytes(outPath, files[0].content)) {
          std::fprintf(stderr, "Failed to write output: %s\n",
                       outPath.string().c_str());
          PauseIfExplorerDrop(explorerDrop);
          return 1;
        }
      } else {
        std::fwrite(files[0].content.data(), 1, files[0].content.size(), stdout);
      }
      return 0;
    }

    fs::path outPath = output;
    if (outPath.empty() && explorerDrop) {
      outPath = input.parent_path() / (input.stem().string() + ".hlsl");
    }

    const auto result = dxbc2hlsl::Decompile(bytes, options);
    if (!result.ok) {
      std::fprintf(stderr, "Decompile failed: %s\n", result.error.c_str());
      PauseIfExplorerDrop(explorerDrop);
      return 1;
    }

    if (validate) {
      std::string vErr;
      if (!ValidateHlsl(result, outPath.empty() ? input : outPath, vErr)) {
        std::fprintf(stderr, "Validation failed: %s\n", vErr.c_str());
        PauseIfExplorerDrop(explorerDrop);
        return 1;
      }
    }

    if (!outPath.empty()) {
      if (!WriteFileBytes(outPath, result.hlsl)) {
        std::fprintf(stderr, "Failed to write output: %s\n",
                     outPath.string().c_str());
        PauseIfExplorerDrop(explorerDrop);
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
      std::vector<InputItem> dirFiles;
      if (recursive) {
        for (const auto& entry : fs::recursive_directory_iterator(inp, ec)) {
          if (entry.is_regular_file() &&
              ToLower(entry.path().extension().string()) == ".cso") {
            std::error_code relEc;
            fs::path rel = fs::relative(entry.path().parent_path(), inp, relEc);
            if (relEc || rel == ".") rel.clear();
            dirFiles.push_back({entry.path(), rel});
          }
        }
      } else {
        for (const auto& entry : fs::directory_iterator(inp, ec)) {
          if (entry.is_regular_file() &&
              ToLower(entry.path().extension().string()) == ".cso") {
            dirFiles.push_back({entry.path(), {}});
          }
        }
      }
      std::sort(dirFiles.begin(), dirFiles.end(),
                [](const InputItem& a, const InputItem& b) {
                  return a.src < b.src;
                });
      files.insert(files.end(), dirFiles.begin(), dirFiles.end());
    } else {
      files.push_back({inp, {}});
    }
  }
  if (files.empty()) {
    std::fprintf(stderr, "No .cso files found in inputs\n");
    PauseIfExplorerDrop(explorerDrop);
    return 1;
  }

  if (infoMode) {
    size_t failCount = 0;
    size_t emitted = 0;
    std::string combined = jsonMode ? "[\n" : "";
    for (const auto& item : files) {
      const auto bytes = ReadFileBytes(item.src);
      if (bytes.empty()) {
        std::fprintf(stderr, "READ_FAIL %s\n", item.src.string().c_str());
        ++failCount;
        continue;
      }
      if (!MatchesStageFilter(bytes, stageFilter)) continue;
      const auto info = dxbc2hlsl::Inspect(bytes);
      if (!info.ok) {
        std::fprintf(stderr, "INSPECT_FAIL %s: %s\n", item.src.string().c_str(),
                     info.error.c_str());
        ++failCount;
        continue;
      }
      const std::string text =
          jsonMode ? FormatInspectJson(info, item.src)
                   : FormatInspectInfo(info, item.src);
      if (jsonMode) {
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
    if (jsonMode) {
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
    return failCount == 0 ? 0 : 1;
  }

  if (explorerDrop && !jobsSpecified) {
    jobs = 4;
  }

  std::atomic<size_t> nextIdx{0};
  std::atomic<size_t> failCount{0};
  std::atomic<size_t> extractedCount{0};
  std::mutex errMutex;
  const int threadCount = std::min(jobs, static_cast<int>(files.size()));

  auto worker = [&]() {
    while (true) {
      const size_t i = nextIdx.fetch_add(1);
      if (i >= files.size()) break;
      const InputItem& item = files[i];
      const fs::path& src = item.src;
      const std::string outName =
          src.stem().string() + (extractSource ? ".orig.hlsl" : ".hlsl");
      const fs::path dst =
          output.empty()
              ? (src.parent_path() / outName)
              : (item.relDir.empty() ? (output / outName)
                                     : (output / item.relDir / outName));
      const auto bytes = ReadFileBytes(src);
      if (bytes.empty()) {
        std::lock_guard<std::mutex> lock(errMutex);
        std::fprintf(stderr, "READ_FAIL %s\n", src.string().c_str());
        failCount.fetch_add(1);
        continue;
      }
      if (!MatchesStageFilter(bytes, stageFilter)) continue;

      if (extractSource) {
        const auto sources = dxbc2hlsl::ExtractDebugSources(bytes);
        if (sources.empty()) continue;
        if (!WriteFileBytes(dst, sources[0].content)) {
          std::lock_guard<std::mutex> lock(errMutex);
          std::fprintf(stderr, "WRITE_FAIL %s\n", dst.string().c_str());
          failCount.fetch_add(1);
          continue;
        }
        extractedCount.fetch_add(1);
        continue;
      }

      const auto result = dxbc2hlsl::Decompile(bytes, options);
      if (!result.ok) {
        std::lock_guard<std::mutex> lock(errMutex);
        std::fprintf(stderr, "DECOMP_FAIL %s: %s\n", src.string().c_str(),
                     result.error.c_str());
        failCount.fetch_add(1);
        continue;
      }
      if (validate) {
        std::string vErr;
        if (!ValidateHlsl(result, dst, vErr)) {
          std::lock_guard<std::mutex> lock(errMutex);
          std::fprintf(stderr, "VALIDATE_FAIL %s: %s\n", src.string().c_str(),
                       vErr.c_str());
          failCount.fetch_add(1);
          continue;
        }
      }
      if (!WriteFileBytes(dst, result.hlsl)) {
        std::lock_guard<std::mutex> lock(errMutex);
        std::fprintf(stderr, "WRITE_FAIL %s\n", dst.string().c_str());
        failCount.fetch_add(1);
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(threadCount));
  for (int t = 0; t < threadCount; ++t) threads.emplace_back(worker);
  for (auto& t : threads) t.join();

  const size_t fails = failCount.load();
  if (extractSource) {
    std::fprintf(stderr, "Extracted %zu embedded source file(s).\n",
                 extractedCount.load());
  }
  if (fails > 0 && explorerDrop) {
    std::fprintf(stderr, "Finished with %zu error(s) out of %zu file(s).\n",
                 fails, files.size());
    PauseIfExplorerDrop(true);
  }
  return fails == 0 ? 0 : 1;
}

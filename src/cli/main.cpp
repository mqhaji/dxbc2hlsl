#include "dxbc2hlsl/dxbc2hlsl.h"

#include <d3dcompiler.h>
#include <io.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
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

void PrintUsage() {
  std::fprintf(stderr,
               "Usage: dxbc2hlsl <input.cso|dir>... [-o <out.hlsl|out_dir>] "
               "[-j <1..4>] [--validate] [--mode readable|exact]\n");
}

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
  bool validate = false;
  dxbc2hlsl::Options options;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-o" && i + 1 < argc) {
      output = argv[++i];
    } else if (arg == "-j" && i + 1 < argc) {
      jobs = std::clamp(std::atoi(argv[++i]), 1, 4);
      jobsSpecified = true;
    } else if (arg == "--validate") {
      validate = true;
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

  // Single regular file mode (stdout when -o omitted in CLI; sibling .hlsl on Explorer drop).
  std::error_code ec;
  if (inputs.size() == 1 && !fs::is_directory(inputs[0], ec)) {
    const fs::path& input = inputs[0];
    fs::path outPath = output;
    if (outPath.empty() && explorerDrop) {
      outPath = input.parent_path() / (input.stem().string() + ".hlsl");
    }

    const auto bytes = ReadFileBytes(input);
    if (bytes.empty()) {
      std::fprintf(stderr, "Failed to read input: %s\n", input.string().c_str());
      PauseIfExplorerDrop(explorerDrop);
      return 1;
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
  std::vector<fs::path> files;
  for (const auto& inp : inputs) {
    ec.clear();
    if (fs::is_directory(inp, ec)) {
      std::vector<fs::path> dirFiles;
      for (const auto& entry : fs::directory_iterator(inp, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".cso") {
          dirFiles.push_back(entry.path());
        }
      }
      std::sort(dirFiles.begin(), dirFiles.end());
      files.insert(files.end(), dirFiles.begin(), dirFiles.end());
    } else {
      files.push_back(inp);
    }
  }
  if (files.empty()) {
    std::fprintf(stderr, "No .cso files found in inputs\n");
    PauseIfExplorerDrop(explorerDrop);
    return 1;
  }

  if (explorerDrop && !jobsSpecified) {
    jobs = 4;
  }

  std::atomic<size_t> nextIdx{0};
  std::atomic<size_t> failCount{0};
  std::mutex errMutex;
  const int threadCount = std::min(jobs, static_cast<int>(files.size()));

  auto worker = [&]() {
    while (true) {
      const size_t i = nextIdx.fetch_add(1);
      if (i >= files.size()) break;
      const fs::path& src = files[i];
      const fs::path dst =
          output.empty()
              ? src.parent_path() / (src.stem().string() + ".hlsl")
              : output / (src.stem().string() + ".hlsl");
      const auto bytes = ReadFileBytes(src);
      if (bytes.empty()) {
        std::lock_guard<std::mutex> lock(errMutex);
        std::fprintf(stderr, "READ_FAIL %s\n", src.string().c_str());
        failCount.fetch_add(1);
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
  if (fails > 0 && explorerDrop) {
    std::fprintf(stderr, "Finished with %zu error(s) out of %zu file(s).\n",
                 fails, files.size());
    PauseIfExplorerDrop(true);
  }
  return fails == 0 ? 0 : 1;
}

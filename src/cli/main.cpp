#include "dxbc2hlsl/dxbc2hlsl.h"

#include <d3dcompiler.h>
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
               "Usage: dxbc2hlsl <input.cso|dir> [-o <out.hlsl|out_dir>] "
               "[-j <1..4>] [--validate] [--mode exact|readable]\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    PrintUsage();
    return 2;
  }

  fs::path input;
  fs::path output;
  int jobs = 1;
  bool validate = false;
  dxbc2hlsl::Options options;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-o" && i + 1 < argc) {
      output = argv[++i];
    } else if (arg == "-j" && i + 1 < argc) {
      jobs = std::clamp(std::atoi(argv[++i]), 1, 4);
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
        return 2;
      }
    } else if (arg == "-h" || arg == "--help") {
      PrintUsage();
      return 0;
    } else if (input.empty()) {
      input = argv[i];
    } else {
      std::fprintf(stderr, "Unexpected argument: %s\n", argv[i]);
      return 2;
    }
  }

  if (input.empty()) {
    PrintUsage();
    return 2;
  }

  std::error_code ec;
  if (fs::is_directory(input, ec)) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(input, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == ".cso") {
        files.push_back(entry.path());
      }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
      std::fprintf(stderr, "No .cso files found in %s\n", input.string().c_str());
      return 1;
    }

    std::atomic<size_t> nextIdx{0};
    std::atomic<size_t> failCount{0};
    std::mutex errMutex;
    const int threadCount =
        std::min(jobs, static_cast<int>(files.size()));

    auto worker = [&]() {
      while (true) {
        const size_t i = nextIdx.fetch_add(1);
        if (i >= files.size()) break;
        const fs::path& src = files[i];
        const fs::path dst = output.empty()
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
    return failCount.load() == 0 ? 0 : 1;
  }

  // Single file mode
  const auto bytes = ReadFileBytes(input);
  if (bytes.empty()) {
    std::fprintf(stderr, "Failed to read input: %s\n", input.string().c_str());
    return 1;
  }

  const auto result = dxbc2hlsl::Decompile(bytes, options);
  if (!result.ok) {
    std::fprintf(stderr, "Decompile failed: %s\n", result.error.c_str());
    return 1;
  }

  if (validate) {
    std::string vErr;
    if (!ValidateHlsl(result, output.empty() ? input : output, vErr)) {
      std::fprintf(stderr, "Validation failed: %s\n", vErr.c_str());
      return 1;
    }
  }

  if (!output.empty()) {
    if (!WriteFileBytes(output, result.hlsl)) {
      std::fprintf(stderr, "Failed to write output: %s\n",
                   output.string().c_str());
      return 1;
    }
  } else {
    std::fwrite(result.hlsl.data(), 1, result.hlsl.size(), stdout);
  }
  return 0;
}

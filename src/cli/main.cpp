#include "dxbc2hlsl/dxbc2hlsl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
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

void PrintUsage() {
  std::fprintf(stderr,
               "Usage: dxbc2hlsl <input.cso|dir> [-o <out>] [-j <threads>] "
               "[--validate] [--mode exact|readable]\n");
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
      jobs = std::max(1, std::atoi(argv[++i]));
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

  (void)output;
  (void)jobs;
  (void)validate;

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

  std::fwrite(result.hlsl.data(), 1, result.hlsl.size(), stdout);
  return 0;
}

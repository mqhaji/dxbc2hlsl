// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "warp_common.h"

using namespace warp_verify;

int main(int argc, char** argv) {
  std::string batch_file, log_path;
  std::vector<std::string> positional;
  int jobs = 4;
  int trials = 2;
  uint32_t max_ulp = 0;
  uint32_t refactor_ulp = 0;
  bool verbose = false;
  bool debug_layer = false;
  bool low_priority = false;
  bool use_hardware = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--batch" && i + 1 < argc)
      batch_file = argv[++i];
    else if (a == "--jobs" && i + 1 < argc)
      jobs = std::max(1, std::min(4, std::atoi(argv[++i])));
    else if (a == "--trials" && i + 1 < argc)
      trials = std::max(1, std::atoi(argv[++i]));
    else if (a == "--max-ulp" && i + 1 < argc)
      max_ulp = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--refactor-ulp" && i + 1 < argc)
      refactor_ulp = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--log" && i + 1 < argc)
      log_path = argv[++i];
    else if (a == "--verbose")
      verbose = true;
    else if (a == "--debug-layer")
      debug_layer = true;
    else if (a == "--low-priority")
      low_priority = true;
    else if (a == "--hardware")
      use_hardware = true;
    else
      positional.push_back(a);
  }

  if (low_priority) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
  }

  if (batch_file.empty()) {
    if (positional.size() != 2) {
      std::fprintf(stderr,
                   "Usage:\n"
                   "  warp_verify <orig.cso> <new.cso> [--trials N] [--max-ulp U] [--refactor-ulp R] [--verbose] [--debug-layer] [--hardware]\n"
                   "  warp_verify --batch <pairs.tsv> [--jobs 1..4] [--trials N] [--max-ulp U] [--refactor-ulp R] [--low-priority] [--hardware] [--log path]\n");
      return 2;
    }
    auto shared_dev = CreateD3D12Device(debug_layer, use_hardware, verbose);
    WorkerCtx ctx;
    ctx.use_hardware = use_hardware;
    if (!shared_dev || !ctx.Init(shared_dev.Get())) {
      std::fprintf(stderr, "Failed to initialize D3D12 %s device\n", use_hardware ? "hardware" : "WARP");
      return 1;
    }
    auto r = VerifyPair(ctx, positional[0], positional[1], trials, max_ulp, refactor_ulp, verbose);
    if (debug_layer) DumpInfoQueue(ctx.device.Get());
    if (!verbose || r.status == CompareResult::FAIL || r.status == CompareResult::SKIP) {
      std::printf("%s  elems=%llu  mismatches=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s  %s\n",
                  StatusName(r.status),
                  static_cast<unsigned long long>(r.total_elements),
                  static_cast<unsigned long long>(r.mismatches),
                  static_cast<unsigned long long>(r.nan_inf_matches),
                  r.max_ulp, r.max_abs,
                  r.detail.c_str(), positional[0].c_str());
    }
    return (r.status == CompareResult::FAIL || r.status == CompareResult::SKIP) ? 1 : 0;
  }

  std::ifstream in(batch_file);
  if (!in) {
    std::fprintf(stderr, "Failed to open batch file: %s\n", batch_file.c_str());
    return 2;
  }
  std::vector<std::pair<std::string, std::string>> pairs;
  std::string line;
  while (std::getline(in, line)) {
    line = Trim(line);
    if (line.empty()) continue;
    size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    pairs.push_back({line.substr(0, tab), line.substr(tab + 1)});
  }

  std::ofstream log_file;
  if (!log_path.empty()) log_file.open(log_path, std::ios::out | std::ios::trunc);

  auto shared_dev = CreateD3D12Device(false, use_hardware, verbose);
  if (!shared_dev) {
    std::fprintf(stderr, "Failed to initialize shared D3D12 %s device\n", use_hardware ? "hardware" : "WARP");
    return 1;
  }

  std::atomic<size_t> next_idx{0};
  std::atomic<uint64_t> c_exact{0}, c_exact_nan{0}, c_exact_min16{0}, c_ulp{0}, c_fail{0}, c_skip{0};
  std::mutex log_mtx;

  const int num_workers = std::min<int>(jobs, std::max<int>(1, static_cast<int>(pairs.size())));
  std::vector<std::thread> workers;
  for (int w = 0; w < num_workers; ++w) {
    workers.emplace_back([&]() {
      WorkerCtx ctx;
      ctx.use_hardware = use_hardware;
      if (!ctx.Init(shared_dev.Get())) {
        std::lock_guard<std::mutex> lk(log_mtx);
        std::fprintf(stderr, "Worker D3D12 WARP init failed\n");
        std::fflush(stderr);
        return;
      }
      while (true) {
        size_t i = next_idx.fetch_add(1);
        if (i >= pairs.size()) break;
        const auto& p = pairs[i];
        auto r = VerifyPair(ctx, p.first, p.second, trials, max_ulp, refactor_ulp, false);
        switch (r.status) {
          case CompareResult::EXACT:       c_exact++; break;
          case CompareResult::EXACT_NAN:   c_exact_nan++; break;
          case CompareResult::EXACT_MIN16: c_exact_min16++; break;
          case CompareResult::ULP_OK:      c_ulp++; break;
          case CompareResult::FAIL:        c_fail++; break;
          case CompareResult::SKIP:        c_skip++; break;
        }
        if (r.status == CompareResult::FAIL || r.status == CompareResult::SKIP || verbose) {
          std::lock_guard<std::mutex> lk(log_mtx);
          char buf[1024];
          std::snprintf(buf, sizeof(buf), "%s\t%s\telems=%llu\tmismatches=%llu\tmax_ulp=%u\tmax_abs=%.3e\t%s\n",
                        StatusName(r.status), p.first.c_str(),
                        static_cast<unsigned long long>(r.total_elements),
                        static_cast<unsigned long long>(r.mismatches),
                        r.max_ulp, r.max_abs, r.detail.c_str());
          if (log_file.is_open()) {
            log_file << buf;
            log_file.flush();
          }
          if (r.status == CompareResult::FAIL || verbose) {
            std::fputs(buf, stdout);
            std::fflush(stdout);
          }
        }
      }
    });
  }
  for (auto& t : workers) t.join();

  std::printf("SUMMARY: total=%zu EXACT=%llu EXACT_NAN=%llu EXACT_MIN16=%llu ULP_OK=%llu FAIL=%llu SKIP=%llu\n",
              pairs.size(),
              static_cast<unsigned long long>(c_exact.load()),
              static_cast<unsigned long long>(c_exact_nan.load()),
              static_cast<unsigned long long>(c_exact_min16.load()),
              static_cast<unsigned long long>(c_ulp.load()),
              static_cast<unsigned long long>(c_fail.load()),
              static_cast<unsigned long long>(c_skip.load()));
  std::fflush(stdout);
  if (log_file.is_open()) {
    log_file << "SUMMARY: total=" << pairs.size()
             << " EXACT=" << c_exact.load()
             << " EXACT_NAN=" << c_exact_nan.load()
             << " EXACT_MIN16=" << c_exact_min16.load()
             << " ULP_OK=" << c_ulp.load()
             << " FAIL=" << c_fail.load()
             << " SKIP=" << c_skip.load() << "\n";
  }
  return c_fail.load() == 0 ? 0 : 1;
}

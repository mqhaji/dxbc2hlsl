#include "dxbc2hlsl/dxbc2hlsl.h"

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

int gFailures = 0;

void Check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "CHECK failed at line %d: %s\n", line, expr);
    ++gFailures;
  }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

void TestInvalidInputs() {
  const auto empty = dxbc2hlsl::Decompile({});
  CHECK(!empty.ok);
  CHECK(!empty.error.empty());

  const std::array<uint8_t, 8> junk = {'N', 'O', 'P', 'E', 0, 1, 2, 3};
  const auto bad = dxbc2hlsl::Decompile(junk);
  CHECK(!bad.ok);
  CHECK(!bad.error.empty());
}

}  // namespace

int main() {
  TestInvalidInputs();
  if (gFailures > 0) {
    std::fprintf(stderr, "unit_tests: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("unit_tests: all passed\n");
  return 0;
}

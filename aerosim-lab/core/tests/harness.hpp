#pragma once
// Minimal self-contained test harness (no external test framework needed).
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace th {
struct Case { std::string name; std::function<void()> fn; };
inline std::vector<Case>& registry() { static std::vector<Case> r; return r; }
inline int& failures() { static int f = 0; return f; }
struct Reg { Reg(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };
inline int run_all(int argc, char** argv) {
  int ran = 0;
  for (auto& c : registry()) {
    if (argc > 1 && c.name.find(argv[1]) == std::string::npos) continue;
    const int before = failures();
    c.fn();
    ++ran;
    std::printf("%s %s\n", failures() == before ? "[ ok ]" : "[FAIL]", c.name.c_str());
  }
  std::printf("%d tests, %d failed checks\n", ran, failures());
  return failures() == 0 ? 0 : 1;
}
}  // namespace th

#define TH_CAT2(a, b) a##b
#define TH_CAT(a, b) TH_CAT2(a, b)
#define TEST_CASE(name)                                       \
  static void TH_CAT(test_fn_, __LINE__)();                   \
  static th::Reg TH_CAT(test_reg_, __LINE__)(name, TH_CAT(test_fn_, __LINE__)); \
  static void TH_CAT(test_fn_, __LINE__)()
#define EXPECT_TRUE(c)                                                                   \
  do { if (!(c)) { ++th::failures(); std::printf("  %s:%d: expected %s\n", __FILE__, __LINE__, #c); } } while (0)
#define EXPECT_NEAR(a, b, tol)                                                                        \
  do { const double _a = (a), _b = (b);                                                               \
    if (!(std::abs(_a - _b) <= (tol))) { ++th::failures();                                            \
      std::printf("  %s:%d: %s = %.9g, expected %.9g +- %.3g\n", __FILE__, __LINE__, #a, _a, _b, (double)(tol)); } } while (0)
#define TEST_MAIN() int main(int argc, char** argv) { return th::run_all(argc, argv); }

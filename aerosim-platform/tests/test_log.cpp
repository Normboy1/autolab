#include <bit>
#include <fstream>
#include <iterator>

#include "common.hpp"

namespace {
using namespace asp;

std::vector<Sample> samples(int n) {
  std::vector<Sample> all;
  for (int i = 0; i < n; ++i) {
    Sample s;
    s.vehicle = static_cast<std::uint32_t>(i % 2);
    s.moment = static_cast<std::uint64_t>(i / 2);
    s.status = i > 5 ? Status::Ended : Status::Ok;
    double v = i + 0.1;
    for (const Field& f : kFields) s.state.*f.value = v *= -1.7;
    all.push_back(s);
  }
  return all;
}

void write(const std::string& path, const std::vector<Sample>& all, bool finish = true) {
  LogWriter w(path, make_header(mixed(), kData));
  for (const Sample& s : all) w.add(s);
  if (finish) w.finish();
}

std::vector<char> slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void spill(const std::string& path, const std::vector<char>& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}
int read_all(const std::string& path) {
  LogReader r(path);
  int n = 0;
  while (r.next()) ++n;
  return n;
}
}  // namespace

TEST(Log, KeepsEveryBit) {
  VERIFIES("LOG-001");
  const TempFile file;
  const auto all = samples(10);
  write(file.path(), all);
  LogReader r(file.path());
  EXPECT_EQ(parse_scenario(mixed().json).vehicles.size(), 4U);
  EXPECT_NE(r.header().find("\"scenario\""), std::string::npos);
  for (const Sample& s : all) {
    const auto x = r.next();
    ASSERT_TRUE(x);
    EXPECT_EQ(x->vehicle, s.vehicle);
    EXPECT_EQ(x->moment, s.moment);
    EXPECT_EQ(x->status, s.status);
    for (const Field& f : kFields) EXPECT_EQ(std::bit_cast<std::uint64_t>(x->state.*f.value), std::bit_cast<std::uint64_t>(s.state.*f.value));
  }
  EXPECT_FALSE(r.next());
  EXPECT_FALSE(r.next());
}

TEST(Log, ChecksumIsTheStandardOne) {
  VERIFIES("LOG-001");
  const std::string s = "123456789";
  EXPECT_EQ(crc32({reinterpret_cast<const std::uint8_t*>(s.data()), s.size()}), 0xCBF43926U);  // published check value
}

TEST(Log, FindsAnyFlippedBit) {
  VERIFIES("LOG-002");
  const TempFile file;
  write(file.path(), samples(6));
  const auto good = slurp(file.path());
  EXPECT_EQ(read_all(file.path()), 6);
  for (std::size_t i = 0; i < good.size(); ++i) {
    auto bad = good;
    bad[i] = static_cast<char>(static_cast<unsigned char>(bad[i]) ^ (1U << (i % 8)));
    spill(file.path(), bad);
    EXPECT_THROW(read_all(file.path()), Error) << "byte " << i;
  }
}

TEST(Log, FindsAnyCut) {
  VERIFIES("LOG-002");
  const TempFile file;
  write(file.path(), samples(6));
  const auto good = slurp(file.path());
  for (std::size_t n = 0; n < good.size(); ++n) {
    spill(file.path(), {good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n)});
    EXPECT_THROW(read_all(file.path()), Error) << n << " bytes";
  }
  write(file.path(), samples(6), false);  // a program that died while recording
  EXPECT_THROW(read_all(file.path()), Error);
}

TEST(Log, FindsAMissingRecord) {
  VERIFIES("LOG-002");
  const TempFile file;
  write(file.path(), samples(6));
  auto bytes = slurp(file.path());
  const auto size = static_cast<std::ptrdiff_t>(24 + 8 * kFields.size());
  bytes.erase(bytes.end() - 24 - 2 * size, bytes.end() - 24 - size);
  spill(file.path(), bytes);
  EXPECT_THROW(read_all(file.path()), Error);
}

TEST(Log, InterfaceDocumentListsEveryField) {
  VERIFIES("LOG-001,LOG-004");
  const auto bytes = slurp(std::string(ASP_ROOT) + "/docs/icd.md");
  const std::string text(bytes.begin(), bytes.end());
  ASSERT_FALSE(text.empty());
  for (const Field& f : kFields) EXPECT_NE(text.find("`" + std::string(f.name) + "`"), std::string::npos) << f.name;
}

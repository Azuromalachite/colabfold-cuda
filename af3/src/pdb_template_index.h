#pragma once
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

// cpp/featurise encodes an atom number in the first two coordinates of
// pdb.template. The fields are decimal integers printed with %8.3f.
namespace lfpdb {
inline bool indexField(const std::string& field, std::int64_t& out) {
  // strtod also accepts hex. "    0x10" silently selects atom 16 even
  // with full-field consumption and a subsequent check against the atom count.
  if (field.find_first_of("xX") != std::string::npos) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(field.c_str(), &end);
  if (errno == ERANGE || end == field.c_str()) return false;
  while (*end && std::isspace((unsigned char)*end)) ++end;
  if (end != field.c_str() + field.size()) return false;
  if (!std::isfinite(v) || v < 0 || v > 1e9 || std::floor(v) != v) return false;
  out = (std::int64_t)v;
  return true;
}

inline bool templateAtomIndex(const std::string& line, std::int64_t& atom) {
  std::int64_t hi, lo;
  if (line.size() < 46 || !indexField(line.substr(30, 8), hi) ||
      !indexField(line.substr(38, 8), lo) || lo >= 1000) return false;
  atom = hi * 1000 + lo;
  return true;
}
}  // namespace lfpdb

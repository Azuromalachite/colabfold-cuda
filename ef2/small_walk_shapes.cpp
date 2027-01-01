// FALSIFY's host-only input producer for check_small_walk.py. See ef2/README.md.
// Follow Model::loadBundle's record enumeration including lm/ names and the
// convention entry. A cold cache can require decompressing the entire bundle.
// The JSON contains only names and dimensions.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#define LF_WEIGHTCACHE_EXIT(code) std::exit(code)
#include "weightcache.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s <600M fold bundle directory> <300M fold bundle directory>\n", argv[0]);
    return 2;
  }
  std::ostringstream out;
  out << "{\"shapes\": {";
  for (int a = 1; a <= 2; ++a) {
    const std::string model = a == 1 ? "esmfold2_lm600m" : "esmfold2_lm300m";
    const std::string dir = argv[a], blob = findBlob(dir), npz = findNpz(dir);
    const std::string base = blob.substr(blob.rfind('/') + 1);
    if (base != model + ".bin.zst" && base != model + ".int8.bin.zst") {
      fprintf(stderr, "%s: expected a %s folding bundle\n", blob.c_str(), model.c_str());
      return 1;
    }
    if (npz.empty()) {
      fprintf(stderr, "%s: missing .lm.npz shim\n", dir.c_str());
      return 1;
    }
    std::vector<WeightCacheRecord> records;
    std::vector<std::string> files = blobShards(blob, &records);
    for (auto& f : npzShards(npz, &records, (int)files.size())) files.push_back(std::move(f));
    out << (a > 1 ? "," : "") << "\n  \"" << model << "\": {";
    bool first = true;
    for (auto& [name, rec, shape] : blobRecordsFromCache(files, records, true)) {
      (void)rec;
      if (name.find_first_of("\"\\") != std::string::npos ||
          std::any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32; })) {
        fprintf(stderr, "%s: unexpected character in a record name\n", model.c_str());
        return 1;
      }
      out << (first ? "" : ",") << "\n    \"" << name << "\": [";
      for (size_t k = 0; k < shape.size(); ++k) out << (k ? ", " : "") << (long long)shape[k];
      out << "]";
      first = false;
    }
    out << "\n  }";
  }
  out << "\n}}\n";
  // Publish only after both directories have been read.
  return std::fputs(out.str().c_str(), stdout) == EOF || std::fflush(stdout) != 0;
}

// Standalone CPU regression for rfd4p/src/bundle.cuh readBlob and readBlobMetaRecord.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Irfd4p/src tests/rfd4p_bundle_io_test.cpp -o /tmp/rfd4p_bundle_io_test && /tmp/rfd4p_bundle_io_test
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct ExitCalled : std::runtime_error {
  int code;
  explicit ExitCalled(int c) : std::runtime_error("lfExit"), code(c) {}
};

[[noreturn]] inline void lfExit(int code) { throw ExitCalled(code); }

static std::vector<std::string> gShards;
inline std::string findBlob(const std::string& dir) { return dir; }
inline std::vector<std::string> blobShards(const std::string&) { return gShards; }

#define LF_RFD4P_BUNDLE_IO_ONLY
#include "bundle.cuh"

namespace fs = std::filesystem;

static void appendRecord(std::ofstream& out, const std::string& scope, const std::string& name,
                         const std::string& dtype, const std::vector<int32_t>& shape,
                         const std::string& payload) {
  int32_t h[5] = {
      (int32_t)scope.size(),
      (int32_t)name.size(),
      (int32_t)dtype.size(),
      (int32_t)shape.size(),
      (int32_t)(uint32_t)payload.size(),
  };
  out.write(reinterpret_cast<const char*>(h), sizeof(h));
  out.write(scope.data(), (std::streamsize)scope.size());
  out.write(name.data(), (std::streamsize)name.size());
  out.write(dtype.data(), (std::streamsize)dtype.size());
  if (!shape.empty())
    out.write(reinterpret_cast<const char*>(shape.data()), (std::streamsize)(shape.size() * 4));
  out.write(payload.data(), (std::streamsize)payload.size());
}

int main() {
  int failures = 0;
  std::string tmpl = (fs::temp_directory_path() / "rfd4p_bundle_io_test_XXXXXX").string();
  std::vector<char> tmplBuf(tmpl.begin(), tmpl.end());
  tmplBuf.push_back('\0');
  const char* created = mkdtemp(tmplBuf.data());
  if (!created) {
    std::fprintf(stderr, "FAIL mkdtemp failed\n");
    return 1;
  }
  const fs::path tmp(created);
  struct TempGuard {
    fs::path dir;
    ~TempGuard() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } guard{tmp};

  // 1. readBlob rejects a directory cleanly via lfExit(1) instead of returning zero-filled bytes.
  {
    bool exited = false;
    try {
      (void)rfd4p::readBlob(tmp.string());
    } catch (const ExitCalled& e) {
      exited = (e.code == 1);
    }
    if (!exited) {
      std::fprintf(stderr, "FAIL readBlob(directory) did not call lfExit(1)\n");
      ++failures;
    }
  }

  // 2. readBlob reads empty and regular files accurately.
  {
    const fs::path emptyFile = tmp / "empty.bin";
    std::ofstream(emptyFile, std::ios::binary);
    if (!rfd4p::readBlob(emptyFile.string()).empty()) {
      std::fprintf(stderr, "FAIL readBlob(empty) expected empty string\n");
      ++failures;
    }
    const fs::path regFile = tmp / "ok.json";
    { std::ofstream f(regFile, std::ios::binary); f << "{\"ok\":1}"; }
    if (rfd4p::readBlob(regFile.string()) != "{\"ok\":1}") {
      std::fprintf(stderr, "FAIL readBlob(regular) mismatch\n");
      ++failures;
    }
  }

  // 3. readBlobMetaRecord rejects negative header lengths without throwing std::length_error / OOM.
  {
    const fs::path badNeg = tmp / "bad_neg.shard";
    {
      std::ofstream f(badNeg, std::ios::binary);
      int32_t h[5] = {-1, 4, 2, 0, 8};
      f.write(reinterpret_cast<const char*>(h), sizeof(h));
    }
    gShards = {badNeg.string()};
    try {
      const std::string res = rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__");
      if (!res.empty()) {
        std::fprintf(stderr, "FAIL badNeg expected empty result\n");
        ++failures;
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL badNeg threw: %s\n", e.what());
      ++failures;
    }
  }

  // 4. readBlobMetaRecord rejects huge out-of-file header lengths without OOM allocation.
  {
    const fs::path badHuge = tmp / "bad_huge.shard";
    {
      std::ofstream f(badHuge, std::ios::binary);
      int32_t h[5] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
      f.write(reinterpret_cast<const char*>(h), sizeof(h));
    }
    gShards = {badHuge.string()};
    try {
      const std::string res = rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__");
      if (!res.empty()) {
        std::fprintf(stderr, "FAIL badHuge expected empty result\n");
        ++failures;
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL badHuge threw: %s\n", e.what());
      ++failures;
    }
  }

  // 5. readBlobMetaRecord skips a corrupt first shard and finds valid __meta__/__manifest__ in second shard.
  {
    const fs::path badFirst = tmp / "bad_first.shard";
    {
      std::ofstream f(badFirst, std::ios::binary);
      int32_t h[5] = {8, 12, 2, -3, 16};
      f.write(reinterpret_cast<const char*>(h), sizeof(h));
    }
    const fs::path good = tmp / "good.shard";
    {
      std::ofstream f(good, std::ios::binary);
      appendRecord(f, "w", "layer.weight", "f32", {2, 2}, "1234567890123456");
      appendRecord(f, "__meta__", "__manifest__", "u8", {10}, "{\"v\":true}");
    }
    gShards = {badFirst.string(), good.string()};
    const std::string got = rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__");
    if (got != "{\"v\":true}") {
      std::fprintf(stderr, "FAIL good shard lookup got '%s'\n", got.c_str());
      ++failures;
    }
  }

  // 6. readBlobMetaRecord handles null recordName, 0-D scalar records (h[3] == 0), and truncated payload cleanly.
  {
    const fs::path trunc = tmp / "trunc_payload.shard";
    {
      std::ofstream f(trunc, std::ios::binary);
      int32_t h[5] = {8, 12, 2, 0, 100};
      f.write(reinterpret_cast<const char*>(h), sizeof(h));
      f.write("__meta__", 8);
      f.write("__manifest__", 12);
      f.write("u8", 2);
      f.write("short", 5);
    }
    gShards = {trunc.string()};
    if (!rfd4p::readBlobMetaRecord(tmp.string(), nullptr).empty()) {
      std::fprintf(stderr, "FAIL null recordName expected empty result\n");
      ++failures;
    }
    if (!rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__").empty()) {
      std::fprintf(stderr, "FAIL truncated payload expected empty result\n");
      ++failures;
    }

    // Valid 0-D scalar preceding __meta__/__manifest__ (must not call fread(nullptr, 4, 0, f)).
    const fs::path scalarShard = tmp / "scalar.shard";
    {
      std::ofstream f(scalarShard, std::ios::binary);
      appendRecord(f, "w", "scalar.bias", "f32", {}, "1234");
      appendRecord(f, "__meta__", "__manifest__", "u8", {}, "{\"scalar\":1}");
    }
    gShards = {trunc.string(), scalarShard.string()};
    if (rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__") != "{\"scalar\":1}") {
      std::fprintf(stderr, "FAIL 0-D scalar shard lookup\n");
      ++failures;
    }
  }

  // 7. readBlob and readBlobMetaRecord reject FIFOs (without blocking), character devices, and symlinked dirs.
  {
    const fs::path fifoPath = tmp / "no_writer.fifo";
    if (::mkfifo(fifoPath.c_str(), 0600) != 0) {
      std::fprintf(stderr, "FAIL mkfifo failed\n");
      ++failures;
    } else {
      bool fifoExited = false;
      try {
        (void)rfd4p::readBlob(fifoPath.string());
      } catch (const ExitCalled& e) {
        fifoExited = (e.code == 1);
      }
      if (!fifoExited) {
        std::fprintf(stderr, "FAIL readBlob(fifo) did not call lfExit(1)\n");
        ++failures;
      }
      const fs::path good = tmp / "after_fifo.shard";
      {
        std::ofstream f(good, std::ios::binary);
        appendRecord(f, "__meta__", "__manifest__", "u8", {9}, "{\"ok\":42}");
      }
      gShards = {fifoPath.string(), "/dev/zero", tmp.string(), good.string()};
      if (rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__") != "{\"ok\":42}") {
        std::fprintf(stderr, "FAIL readBlobMetaRecord did not skip fifo/chardev/dir shards\n");
        ++failures;
      }
    }

    if (fs::exists("/dev/zero")) {
      bool devZeroExited = false;
      try {
        (void)rfd4p::readBlob("/dev/zero");
      } catch (const ExitCalled& e) {
        devZeroExited = (e.code == 1);
      }
      if (!devZeroExited) {
        std::fprintf(stderr, "FAIL readBlob(/dev/zero) did not call lfExit(1)\n");
        ++failures;
      }
    }

    const fs::path dirLink = tmp / "dir_link";
    fs::create_directory_symlink(tmp, dirLink);
    bool exitedLink = false;
    try {
      (void)rfd4p::readBlob(dirLink.string());
    } catch (const ExitCalled& e) {
      exitedLink = (e.code == 1);
    }
    if (!exitedLink) {
      std::fprintf(stderr, "FAIL readBlob(symlink-to-dir) did not call lfExit(1)\n");
      ++failures;
    }
  }

  // 8. readBlobMetaRecord rejects oversized header lengths (>65536) and >64 MiB meta payloads in sparse shards.
  {
    const fs::path sparseShard = tmp / "sparse_oversized.shard";
    {
      int fd = ::open(sparseShard.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
      if (fd < 0) {
        std::fprintf(stderr, "FAIL open sparse_oversized failed\n");
        ++failures;
      } else {
        int32_t h[5] = {1000000, 12, 2, 0, 16};
        if (::write(fd, h, sizeof(h)) != (ssize_t)sizeof(h) || ::ftruncate(fd, 2 * 1024 * 1024) != 0) {
          std::fprintf(stderr, "FAIL write/ftruncate sparse_oversized failed\n");
          ++failures;
        }
        ::close(fd);
      }
    }
    const fs::path sparseHugeMeta = tmp / "sparse_huge_meta.shard";
    {
      int fd = ::open(sparseHugeMeta.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
      if (fd < 0) {
        std::fprintf(stderr, "FAIL open sparse_huge_meta failed\n");
        ++failures;
      } else {
        const uint32_t hugeNbytes = 64u * 1024u * 1024u + 1u;
        int32_t h[5] = {8, 12, 2, 0, (int32_t)hugeNbytes};
        const char metaHdr[] = "__meta____manifest__u8";
        const off_t totalSize = (off_t)(20 + 22) + (off_t)hugeNbytes;
        if (::write(fd, h, sizeof(h)) != (ssize_t)sizeof(h) ||
            ::write(fd, metaHdr, 22) != 22 ||
            ::ftruncate(fd, totalSize) != 0) {
          std::fprintf(stderr, "FAIL write/ftruncate sparse_huge_meta failed\n");
          ++failures;
        }
        ::close(fd);
      }
    }
    const fs::path good2 = tmp / "after_sparse.shard";
    {
      std::ofstream f(good2, std::ios::binary);
      appendRecord(f, "__meta__", "__manifest__", "u8", {7}, "{\"s\":2}");
    }
    gShards = {sparseShard.string(), sparseHugeMeta.string(), good2.string()};
    if (rfd4p::readBlobMetaRecord(tmp.string(), "__manifest__") != "{\"s\":2}") {
      std::fprintf(stderr, "FAIL sparse oversized/huge-meta shards were not skipped cleanly\n");
      ++failures;
    }
  }

  if (failures) return 1;
  std::puts("PASS rfd4p_bundle_io_test");
  return 0;
}

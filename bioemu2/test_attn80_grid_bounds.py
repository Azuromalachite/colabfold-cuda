#!/usr/bin/env python3
"""Pure-CPU regression tests for grid-dimension overflow guards in bioemu2/src/attn80_tu.cu.

Compiles the real host launch code in bioemu2/src/attn80_tu.cu against minimal
mock CUDA runtime headers with g++ (no GPU or nvcc required) under both:
  - C++17 with ASan + UBSan (-fsanitize=address,undefined -fno-sanitize-recover=all)
  - C++20 without sanitizers (verifies two's-complement wrap guard-bypass bugs)

Usage:
    python3 bioemu2/test_attn80_grid_bounds.py
"""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest

MOCK_CUDA_FP16_H = r"""#pragma once
#include <cstdint>
struct half { uint16_t raw; };
struct half2 { uint32_t raw; };
using __half2 = half2;
"""

MOCK_CUDA_RUNTIME_H = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#define __global__
#define __host__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
inline void __trap() {}

struct dim3 {
  unsigned x = 1, y = 1, z = 1;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

using cudaStream_t = void*;

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
};

enum cudaDeviceAttr {
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};

enum cudaFuncAttribute {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
};

enum cudaStreamCaptureMode {
  cudaStreamCaptureModeGlobal = 0,
  cudaStreamCaptureModeThreadLocal = 1,
  cudaStreamCaptureModeRelaxed = 2,
};

struct cudaFuncAttributes {
  int numRegs = 0;
  int ptxVersion = 0;
  int binaryVersion = 0;
  size_t sharedSizeBytes = 0;
  int maxDynamicSharedSizeBytes = 0;
};

namespace be2_attn80_test {

struct LaunchRecord {
  std::string kernel;
  dim3 grid;
  unsigned block = 0;
  size_t smem = 0;
  cudaStream_t stream = nullptr;
};

inline int gDev = 0;
inline int gOptinSmem[64] = {};
inline int gBinaryVersion = 80;
inline int gPtxVersion = 80;
inline std::vector<LaunchRecord> gLaunches;

inline auto captureLaunch(const char* kernel, dim3 grid, unsigned block, size_t smem, cudaStream_t stream) {
  gLaunches.push_back(LaunchRecord{kernel, grid, block, smem, stream});
  return [](auto&&...) {};
}

}  // namespace be2_attn80_test

inline cudaError_t cudaGetDevice(int* dev) {
  if (!dev) return cudaErrorInvalidValue;
  *dev = be2_attn80_test::gDev;
  return cudaSuccess;
}

inline cudaError_t cudaGetLastError() { return cudaSuccess; }

inline cudaError_t cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureMode* mode) {
  if (!mode) return cudaErrorInvalidValue;
  *mode = cudaStreamCaptureModeGlobal;
  return cudaSuccess;
}

inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) {
  if (!val || dev < 0 || dev >= 64) return cudaErrorInvalidValue;
  if (attr == cudaDevAttrMaxSharedMemoryPerBlockOptin) {
    *val = be2_attn80_test::gOptinSmem[dev];
    return cudaSuccess;
  }
  return cudaErrorInvalidValue;
}

template <class K>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, K) {
  if (!attr) return cudaErrorInvalidValue;
  attr->numRegs = 64;
  attr->ptxVersion = be2_attn80_test::gPtxVersion;
  attr->binaryVersion = be2_attn80_test::gBinaryVersion;
  attr->sharedSizeBytes = 0;
  attr->maxDynamicSharedSizeBytes = 49152;
  return cudaSuccess;
}

template <class K>
inline cudaError_t cudaFuncSetAttribute(K, cudaFuncAttribute, int) {
  return cudaSuccess;
}
"""

TEST_DRIVER_CPP = r"""#include "attn80.cuh"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int gFail = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    ++gFail;
  }
}

#define CHECK(c) check((c), #c, __LINE__)

void resetLaunches() { be2_attn80_test::gLaunches.clear(); }

}  // namespace

int main() {
  // Configure three mock devices with realistic opt-in SMEM limits to exercise
  // every kernel readiness subset through the real readyMaskForDevice():
  //   dev 0 (101376 B): WIN_RR4 (82432), WIN_RR2 (49664), WIN_RR1 (33280), TOK_RR2 (45184), TOK_RR1 (30848)
  //   dev 1 (65536 B):  WIN_RR2, WIN_RR1, TOK_RR2, TOK_RR1 (WIN_RR4 rejected)
  //   dev 2 (36000 B):  WIN_RR1, TOK_RR1 only
  be2_attn80_test::gOptinSmem[0] = 101376;
  be2_attn80_test::gOptinSmem[1] = 65536;
  be2_attn80_test::gOptinSmem[2] = 36000;

  alignas(16) half qkvgBuf[16] = {};
  alignas(16) float qBiasBuf[16] = {};
  alignas(16) float biasBuf[16] = {};
  alignas(16) int maskBuf[16] = {};
  alignas(16) half outBuf[16] = {};

  // -------------------------------------------------------------------------
  // 1. launchWindow: signed int overflow in (S + 3) / 4 <= 65535 (RR=4 path)
  // -------------------------------------------------------------------------
  be2_attn80_test::gDev = 0;
  const int winOvfS[] = {INT_MAX - 2, INT_MAX - 1, INT_MAX};
  for (int s : winOvfS) {
    resetLaunches();
    const bool ok = be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, s, 80, nullptr);
    CHECK(!ok);
    CHECK(be2_attn80_test::gLaunches.empty());
  }

  // Exact RR=4 boundary: 65535 * 4 = 262140 succeeds; 262141 fails.
  resetLaunches();
  CHECK(be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, 262140, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.size() == 1);
  if (be2_attn80_test::gLaunches.size() == 1) {
    const auto& r = be2_attn80_test::gLaunches[0];
    CHECK(r.kernel == "windowAttentionSm80K<4, 2>");
    CHECK(r.grid.x == 2u && r.grid.y == 4u && r.grid.z == 65535u);
    CHECK(r.block == 256u);
  }
  resetLaunches();
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, 262141, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  // -------------------------------------------------------------------------
  // 2. launchWindow: signed int overflow in (S + 1) / 2 <= 65535 (RR=2 path)
  // -------------------------------------------------------------------------
  be2_attn80_test::gDev = 1;
  resetLaunches();
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, INT_MAX, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  // Exact RR=2 boundary: 65535 * 2 = 131070 succeeds; 131071 fails.
  resetLaunches();
  CHECK(be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, 131070, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.size() == 1);
  if (be2_attn80_test::gLaunches.size() == 1) {
    const auto& r = be2_attn80_test::gLaunches[0];
    CHECK(r.kernel == "windowAttentionSm80K<2, 3>");
    CHECK(r.grid.x == 2u && r.grid.y == 4u && r.grid.z == 65535u);
    CHECK(r.block == 128u);
  }
  resetLaunches();
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, 131071, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  // RR=1-only device boundary: 65535 succeeds; 65536 and INT_MAX fail.
  be2_attn80_test::gDev = 2;
  resetLaunches();
  CHECK(be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, 65535, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.size() == 1);
  if (be2_attn80_test::gLaunches.size() == 1) {
    const auto& r = be2_attn80_test::gLaunches[0];
    CHECK(r.kernel == "windowAttentionSm80K<1, 5>");
    CHECK(r.grid.x == 2u && r.grid.y == 4u && r.grid.z == 65535u);
    CHECK(r.block == 64u);
  }
  resetLaunches();
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, 65536, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 4, INT_MAX, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  // -------------------------------------------------------------------------
  // 3. launchToken48: signed int overflow in (T + 63) / 64 and (S + 1) / 2
  // -------------------------------------------------------------------------
  be2_attn80_test::gDev = 0;

  // T > INT_MAX - 63 must compute exact gx = 33554432u without signed overflow.
  struct TokT { int T; int S; unsigned gx; unsigned gz; const char* kernel; };
  const TokT tokTCases[] = {
      {1,           1, 1u,        1u, "tokenAttention48Sm80K<1, 4>"},
      {64,          1, 1u,        1u, "tokenAttention48Sm80K<1, 4>"},
      {65,          1, 2u,        1u, "tokenAttention48Sm80K<1, 4>"},
      {96,          2, 2u,        2u, "tokenAttention48Sm80K<1, 4>"},
      {97,          2, 2u,        1u, "tokenAttention48Sm80K<2, 2>"},
      {128,         3, 2u,        2u, "tokenAttention48Sm80K<2, 2>"},
      {INT_MAX - 63, 1, 33554431u, 1u, "tokenAttention48Sm80K<1, 4>"},
      {INT_MAX - 62, 1, 33554432u, 1u, "tokenAttention48Sm80K<1, 4>"},
      {INT_MAX,     1, 33554432u, 1u, "tokenAttention48Sm80K<1, 4>"},
      {INT_MAX,     2, 33554432u, 1u, "tokenAttention48Sm80K<2, 2>"},
  };
  for (const auto& tc : tokTCases) {
    resetLaunches();
    CHECK(be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, tc.T, 16, tc.S, 80, nullptr));
    CHECK(be2_attn80_test::gLaunches.size() == 1);
    if (be2_attn80_test::gLaunches.size() == 1) {
      const auto& r = be2_attn80_test::gLaunches[0];
      CHECK(r.kernel == tc.kernel);
      CHECK(r.grid.x == tc.gx && r.grid.y == 16u && r.grid.z == tc.gz);
    }
  }

  // S == INT_MAX must NOT bypass ((S + 1) / 2) <= 65535 on RR=2.
  resetLaunches();
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 128, 16, INT_MAX, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  // Exact Token48 RR=2 S boundary: 131070 succeeds; 131071 fails.
  resetLaunches();
  CHECK(be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 128, 16, 131070, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.size() == 1);
  if (be2_attn80_test::gLaunches.size() == 1) {
    const auto& r = be2_attn80_test::gLaunches[0];
    CHECK(r.kernel == "tokenAttention48Sm80K<2, 2>");
    CHECK(r.grid.x == 2u && r.grid.y == 16u && r.grid.z == 65535u);
    CHECK(r.block == 256u);
  }
  resetLaunches();
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 128, 16, 131071, 80, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  // -------------------------------------------------------------------------
  // 4. Normal RR selection & invalid-argument rejection controls
  // -------------------------------------------------------------------------
  struct WinSel { int S; unsigned gz; const char* kernel; };
  const WinSel winSelCases[] = {
      {1, 1u, "windowAttentionSm80K<1, 5>"},
      {2, 1u, "windowAttentionSm80K<2, 3>"},
      {3, 2u, "windowAttentionSm80K<2, 3>"},
      {4, 1u, "windowAttentionSm80K<4, 2>"},
      {5, 3u, "windowAttentionSm80K<2, 3>"},
      {7, 4u, "windowAttentionSm80K<2, 3>"},
      {8, 2u, "windowAttentionSm80K<4, 2>"},
      {9, 3u, "windowAttentionSm80K<4, 2>"},
  };
  for (const auto& wc : winSelCases) {
    resetLaunches();
    CHECK(be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 4, wc.S, 80, nullptr));
    CHECK(be2_attn80_test::gLaunches.size() == 1);
    if (be2_attn80_test::gLaunches.size() == 1) {
      const auto& r = be2_attn80_test::gLaunches[0];
      CHECK(r.kernel == wc.kernel);
      CHECK(r.grid.x == 1u && r.grid.y == 4u && r.grid.z == wc.gz);
    }
  }

  resetLaunches();
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 0, 4, 1, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 33, 4, 1, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 0, 1, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 65536, 1, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 4, 0, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 4, -4, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(nullptr, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 4, 1, 80, nullptr));
  CHECK(!be2_attn80::launchWindow(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 32, 4, 1, 89, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 0, 16, 1, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, -1, 16, 1, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 0, 1, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 65536, 1, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 16, 0, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 16, -1, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(nullptr, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 16, 1, 80, nullptr));
  CHECK(!be2_attn80::launchToken48(qkvgBuf, qBiasBuf, biasBuf, maskBuf, outBuf, 64, 16, 1, 75, nullptr));
  CHECK(be2_attn80_test::gLaunches.empty());

  if (gFail != 0) {
    std::fprintf(stderr, "attn80_grid_bounds: %d failure(s)\n", gFail);
    return 1;
  }
  std::printf("attn80_grid_bounds: PASS\n");
  return 0;
}
"""

LAUNCH_RE = re.compile(r"([A-Za-z_]\w*)\s*(<[^;\n]*?>)?\s*<<<([\s\S]*?)>>>\s*\(")


def rewrite_launches(cu_src: str) -> str:
    def repl(match: re.Match) -> str:
        name = match.group(1) + (match.group(2) or "")
        cfg = match.group(3)
        return f'be2_attn80_test::captureLaunch("{name}", {cfg})('

    out, count = LAUNCH_RE.subn(repl, cu_src)
    if count < 5:
        raise AssertionError(f"Expected >= 5 kernel launches in attn80_tu.cu, rewrote {count}")
    return out


class TestAttn80GridBounds(unittest.TestCase):
    def _compile_and_run(self, extra_flags):
        root = Path(__file__).resolve().parents[1]
        src_dir = root / "bioemu2" / "src"
        cu_path = src_dir / "attn80_tu.cu"
        cu_text = cu_path.read_text(encoding="utf-8")
        cpp_text = rewrite_launches(cu_text)

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inc_dir = tmp_path / "mock_cuda"
            inc_dir.mkdir()
            (inc_dir / "cuda_fp16.h").write_text(MOCK_CUDA_FP16_H, encoding="utf-8")
            (inc_dir / "cuda_runtime.h").write_text(MOCK_CUDA_RUNTIME_H, encoding="utf-8")

            tu_cpp = tmp_path / "attn80_tu_host.cpp"
            tu_cpp.write_text(cpp_text, encoding="utf-8")
            driver_cpp = tmp_path / "driver.cpp"
            driver_cpp.write_text(TEST_DRIVER_CPP, encoding="utf-8")
            exe = tmp_path / "attn80_grid_bounds_test"

            cmd = [
                "g++",
                *extra_flags,
                "-I", str(inc_dir),
                "-I", str(src_dir),
                str(tu_cpp),
                str(driver_cpp),
                "-o", str(exe),
            ]
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(
                comp.returncode, 0,
                f"Compilation failed ({' '.join(extra_flags)}):\n{comp.stderr}",
            )
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(
                run.returncode, 0,
                f"Test binary failed ({' '.join(extra_flags)}):\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}",
            )
            self.assertIn("attn80_grid_bounds: PASS", run.stdout)
            self.assertNotIn("runtime error:", run.stderr)
            self.assertNotIn("AddressSanitizer", run.stderr)

    def test_cpp17_asan_ubsan(self):
        self._compile_and_run([
            "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        ])

    def test_cpp20_release(self):
        self._compile_and_run([
            "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
        ])

    def test_cpp20_wrapv(self):
        self._compile_and_run([
            "-std=c++20", "-O2", "-fwrapv", "-Wall", "-Wextra", "-Werror",
        ])


if __name__ == "__main__":
    unittest.main()

// Standalone pure-CPU test for rf3sym::svd3 / rf3sym::rmsAlign on rank-0 and rank-1 point clouds.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "rf3sym.h"

static bool checkRotation(const double R[3][3], const char* label) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (!std::isfinite(R[i][j])) {
        fprintf(stderr, "FAIL %s: non-finite R[%d][%d]=%g\n", label, i, j, R[i][j]);
        return false;
      }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double dot = 0;
      for (int k = 0; k < 3; ++k) dot += R[k][i] * R[k][j];
      const double want = i == j ? 1.0 : 0.0;
      if (std::fabs(dot - want) > 1e-9) {
        fprintf(stderr, "FAIL %s: (R^T R)[%d][%d]=%g (want %g)\n", label, i, j, dot, want);
        return false;
      }
    }
  const double det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
                     R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
                     R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
  if (std::fabs(det - 1.0) > 1e-9) {
    fprintf(stderr, "FAIL %s: det(R)=%g (want +1)\n", label, det);
    return false;
  }
  return true;
}

int main() {
  // 1. Rank-0 covariance (all points identical): previously read uninitialized U and produced NaN.
  {
    std::vector<std::array<double, 3>> pts(4, {1.0, 2.0, 3.0});
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(pts, pts, mm, R, mf);
    if (!checkRotation(R, "rank0")) return 1;
  }
  // 2. Rank-1 covariance (collinear points): previously read uninitialized U[*][2] and produced NaN.
  {
    std::vector<std::array<double, 3>> moving = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}};
    std::vector<std::array<double, 3>> fixed = {{0, 0, 0}, {0, 1, 0}, {0, 2, 0}, {0, 3, 0}};
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(fixed, moving, mm, R, mf);
    if (!checkRotation(R, "rank1")) return 1;
    // Aligned moving points must match fixed points to machine precision.
    for (size_t i = 0; i < moving.size(); ++i) {
      double p[3];
      for (int q = 0; q < 3; ++q) {
        p[q] = mf[q];
        for (int c = 0; c < 3; ++c) p[q] += (moving[i][c] - mm[c]) * R[c][q];
        if (std::fabs(p[q] - fixed[i][q]) > 1e-9) {
          fprintf(stderr, "FAIL rank1 alignment point %zu coord %d: got %g want %g\n", i, q, p[q], fixed[i][q]);
          return 1;
        }
      }
    }
  }
  // 3. Rank-2 covariance (coplanar points): regression check.
  {
    std::vector<std::array<double, 3>> moving = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {1, 2, 0}};
    std::vector<std::array<double, 3>> fixed = {{0, 0, 0}, {0, 1, 0}, {-2, 0, 0}, {-2, 1, 0}};
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(fixed, moving, mm, R, mf);
    if (!checkRotation(R, "rank2")) return 1;
  }
  // 4. Empty point cloud: returns identity without 0/0.
  {
    std::vector<std::array<double, 3>> empty;
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(empty, empty, mm, R, mf);
    if (!checkRotation(R, "empty")) return 1;
  }
  printf("PASS rf3sym_svd3_test\n");
  return 0;
}

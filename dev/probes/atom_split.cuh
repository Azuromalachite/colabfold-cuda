// Replace the projection and store inside atomQkv90LnTK for standalone tests.
// Finish 64 channels at a time. Reuse just the two consumed 8 KiB weight
// tiles for this warpgroup. Swizzle each 128-byte row before stmatrix.
const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
auto off = [&](int row, int col) { return (row >> 6) * 16384 + (row & 63) * 128 + (col ^ ((row & 7) * 16)); };
#pragma unroll 2
for (int c = 0; c < 2; ++c) {
  float acc[NA / 2];
  fenceF(acc);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  const unsigned wc = st + c * 8192;
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const unsigned wa = wc + ks * 16384 + kk * 32, xb = sX_u + ks * XS + kk * 32;
      if (!ks && !kk)
        mmaSST<0>(acc, desc128(wa), desc128(xb));
      else
        mmaSST<1>(acc, desc128(wa), desc128(xb));
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fenceF(acc);
#pragma unroll
  for (int j = 0; j < NA / 16; j++) {
    int at = j * 16 + (mi >> 1) * 8 + mj, col = 16 * w4 + 8 * (mi & 1), i = j * 8;
    stmT4(wc + off(at, col * 2), pack2h(acc[i], acc[i + 1]), pack2h(acc[i + 2], acc[i + 3]),
          pack2h(acc[i + 4], acc[i + 5]), pack2h(acc[i + 6], acc[i + 7]));
  }
}
asm volatile("bar.sync %0, 128;" ::"r"(2 + wg) : "memory");
half* dstBase = (wg < 2) ? p.qg : p.kv;
const int colOff = (wg & 1) * 128;
#pragma unroll 4
for (int r = 0; r < NA / 4; r++) {
  const int sr = w4 * (NA / 4) + r, row = a0 + sr;
  if (row < p.A) {
    reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] =
        *reinterpret_cast<const uint2*>(sW + wg * WUP_B + 8192 * (lane >> 4) + off(sr, (lane & 15) * 8));
  }
}

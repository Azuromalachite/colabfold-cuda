#pragma once

#ifndef LF_B2_VG16_REUSE
#define LF_B2_VG16_REUSE 1
#endif
#if LF_B2_VG16_REUSE != 0 && LF_B2_VG16_REUSE != 1
#error "LF_B2_VG16_REUSE must be 0 or 1"
#endif

#ifndef LF_B2_VG8_REUSE
#define LF_B2_VG8_REUSE 1
#endif
#if LF_B2_VG8_REUSE != 0 && LF_B2_VG8_REUSE != 1
#error "LF_B2_VG8_REUSE must be 0 or 1"
#endif

#if LF_B2_VG16_REUSE || LF_B2_VG8_REUSE
// Block zero sees the same MSA embedding on every fixed-row Boltz-2 pass.
// Only its value and sigmoid gate can be kept. Pair weights change each pass.
template <class Elem> struct B2Vg {
  bool enabled = false;
  Elem* saved = nullptr;
  static constexpr const char* key = sizeof(Elem) == 1 ? "keep.b2vg8" : "keep.b2vg16";

  struct Use {
    Elem** slot = nullptr;
    bool first = false;

    // Called after sizing the ordinary chunk. Keep its storage available to later blocks.
    bool bind(Elem*& v, Elem*& gate, int n, int np, int rows) const {
      if (!slot) return false;
      const size_t cols = (size_t)rows * 256;
      const size_t bytes = cols * (np + n) * sizeof(Elem);
      if (first) {
        const size_t chunk = cols * (np + 2 * n) * sizeof(Elem);
        if (!roomFor(bytes + chunk + pendingCacheBytes() + othersReserved(key) + (size_t(16) << 30))) return false;
        *slot = scratchNamed<Elem>(key, bytes / sizeof(Elem), false);
        // The eager pass owns the data. A capture must never reallocate an empty copy.
        SCRATCH_ASKED.erase(key);
      }
      if (!*slot) return false;
      const auto it = SCRATCH.find(key);
      if (it == SCRATCH.end() || it->second.first != *slot || it->second.second < bytes) return false;
      v = *slot;
      gate = v + cols * np;
      return !first;
    }
  };

  Use select(const std::string& pre, int pass) {
    if (!enabled || pre != "trunk.msaBlocks.0.msaAttention1") return {};
    return {&saved, pass == 1};  // embed has already advanced the counter
  }
};
using B2Vg8 = B2Vg<uint8_t>;
using B2Vg16 = B2Vg<half>;
#endif

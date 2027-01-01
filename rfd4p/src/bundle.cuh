// RFD4-Proteina's weights, read natively: af3-any-model's rfd4p/rfd4p.<storage>.bin.zst - NVIDIA's state dict as
// records, read through the weight walk like every other model's blob - and the checkpoint's config.json beside it.
// int8 (what is fetched) is 361 MB against the float32 file's 1.5 GB: the matrices coded per channel and block, the
// rest float16 (converters/quantise.py, as for every model), relative RMS 5.4e-3 against NVIDIA's float32.
//
// 🔴 AND IT USES af3/src/common.cuh's OWN `Json`, not cpp/featurise/json.h's. Both are called
// `Json` at a scope this file can see, and including the second one makes every use ambiguous.
#pragma once
#ifndef LF_RFD4P_BUNDLE_IO_ONLY
#include "trunk.cuh"
#endif
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace rfd4p {

namespace bundle_detail {
struct FdGuard {
  int fd = -1;
  explicit FdGuard(int f) : fd(f) {}
  ~FdGuard() {
    if (fd >= 0) ::close(fd);
  }
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
  int release() {
    int out = fd;
    fd = -1;
    return out;
  }
};
struct FileCloser {
  void operator()(FILE* p) const noexcept {
    if (p) std::fclose(p);
  }
};
}  // namespace bundle_detail

// 🔴 ONE `read`, NOT AN ITERATOR. `std::istreambuf_iterator` walks a file a CHARACTER at a time;
// over 331 MB of shards that alone was most of a cold run, and it looked exactly like the int8
// format being slow to load.
inline std::string readBlob(const std::string& path) {
  bundle_detail::FdGuard fg(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC));
  if (fg.fd < 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
  struct stat st;
  if (::fstat(fg.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    fprintf(stderr, "cannot read non-regular file %s\n", path.c_str()); lfExit(1);
  }
  const uint64_t fileSize = (uint64_t)st.st_size;
  if (fileSize > std::string().max_size()) {
    fprintf(stderr, "cannot size %s\n", path.c_str()); lfExit(1);
  }
  std::string out((size_t)fileSize, '\0');
  size_t off = 0;
  while (off < out.size()) {
    const ssize_t n = ::read(fg.fd, out.data() + off, out.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1);
    }
    if (n == 0) {
      fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1);
    }
    off += (size_t)n;
  }
  return out;
}

inline bool fileReadable(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline std::string readBlobMetaRecord(const std::string& dir, const char* recordName) {
  if (!recordName) return "";
  const size_t recordNameLen = std::strlen(recordName);
  constexpr int32_t kMaxScope = 65536;
  constexpr int32_t kMaxName = 65536;
  constexpr int32_t kMaxDtype = 256;
  constexpr int32_t kMaxNdim = 128;
  constexpr uint64_t kMaxMetaBytes = 64ull * 1024ull * 1024ull;
  const std::vector<std::string> shards = blobShards(findBlob(dir));
  for (const std::string& shard : shards) {
    bundle_detail::FdGuard fg(::open(shard.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC));
    if (fg.fd < 0) continue;
    struct stat st;
    if (::fstat(fg.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) continue;
    std::unique_ptr<FILE, bundle_detail::FileCloser> f(::fdopen(fg.fd, "rb"));
    if (!f) continue;
    fg.release();
    const uint64_t fileSize = (uint64_t)st.st_size;
    uint64_t at = 0;
    for (;;) {
      if (fileSize - at < 20) break;
      int32_t h[5];
      if (std::fread(h, 4, 5, f.get()) != 5) break;
      if (h[0] < 0 || h[1] < 0 || h[2] < 0 || h[3] < 0 ||
          h[0] > kMaxScope || h[1] > kMaxName || h[2] > kMaxDtype || h[3] > kMaxNdim) break;
      const uint64_t headerBytes = 20ull + (uint64_t)h[0] + (uint64_t)h[1] + (uint64_t)h[2] + 4ull * (uint64_t)h[3];
      const uint64_t nbytes = (uint64_t)(uint32_t)h[4];
      if (headerBytes > fileSize - at || nbytes > fileSize - at - headerBytes) break;
      if ((size_t)h[0] == 8 && (size_t)h[1] == recordNameLen && nbytes > 0 && nbytes <= kMaxMetaBytes) {
        std::string scope(8, '\0'), name(recordNameLen, '\0');
        if (std::fread(scope.data(), 1, 8, f.get()) != 8) break;
        if (recordNameLen > 0 && std::fread(name.data(), 1, recordNameLen, f.get()) != recordNameLen) break;
        if (scope == "__meta__" && name == recordName) {
          const uint64_t payloadOff = at + headerBytes;
          if (payloadOff > (uint64_t)std::numeric_limits<off_t>::max() ||
              fseeko(f.get(), (off_t)payloadOff, SEEK_SET) != 0) break;
          std::string payload((size_t)nbytes, '\0');
          if (std::fread(payload.data(), 1, (size_t)nbytes, f.get()) == (size_t)nbytes) return payload;
          break;
        }
      }
      at += headerBytes + nbytes;
      if (at > (uint64_t)std::numeric_limits<off_t>::max() || fseeko(f.get(), (off_t)at, SEEK_SET) != 0) break;
    }
  }
  return "";
}
#ifndef LF_RFD4P_BUNDLE_IO_ONLY

/**
 * The architecture scalars, from `dir`/config.json (or manifest.json / __meta__/__manifest__),
 * as `meta/...` entries. Every tensor is registered under `w/<name>` as float32 by loadBlob below -
 * the same names and the same layout the float32 export produces, so nothing downstream can tell
 * which it got.
 */
inline void loadConfigMeta(const std::string& dir) {
  // 🔴 THE ARCHITECTURE SCALARS COME FROM config.json HERE, where the float32 export writes them as
  // `m meta/...` lines. Same keys, same values, so the port sizes itself identically whichever
  // bundle it was given - and no dimension is typed into the CUDA source either way.
  {
    std::string cfgText;
    if (fileReadable(dir + "/config.json")) {
      cfgText = readBlob(dir + "/config.json");
    } else if (fileReadable(dir + "/manifest.json")) {
      cfgText = readBlob(dir + "/manifest.json");
    } else {
      cfgText = readBlobMetaRecord(dir, "__manifest__");
      if (cfgText.empty()) {
        fprintf(stderr, "cannot read %s/config.json (and no manifest.json or __meta__/__manifest__ found)\n",
                dir.c_str());
        lfExit(1);
      }
    }
    const Json cfgFile = Json::parse(cfgText);
    if (cfgFile.t != Json::OBJ) {
      fprintf(stderr, "rfd4p: invalid config/manifest root (expected object)\n");
      lfExit(1);
    }
    auto strictOptObj = [](const Json* o, const char* k, const char* field) -> const Json* {
      const Json* v = o ? o->get(k) : nullptr;
      if (!v || v->t == Json::NUL) return nullptr;
      if (v->t != Json::OBJ) {
        fprintf(stderr, "rfd4p: invalid %s (expected object or null)\n", field);
        lfExit(1);
      }
      return v;
    };
    const Json* unwrapped = strictOptObj(&cfgFile, "config", "config");
    const Json* cfg = unwrapped ? unwrapped : &cfgFile;
    const Json* nn = strictOptObj(cfg, "nn", "nn");
    const Json* ae = strictOptObj(cfg, "autoencoder_config", "autoencoder_config");
    const Json* nnAe = ae ? strictOptObj(ae, "nn_ae", "autoencoder_config.nn_ae")
                          : strictOptObj(cfg, "nn_ae", "nn_ae");
    const Json* dec = nnAe ? strictOptObj(nnAe, "decoder", "nn_ae.decoder")
                           : strictOptObj(cfg, "decoder", "decoder");
    const Json* enc = nnAe ? strictOptObj(nnAe, "encoder", "nn_ae.encoder")
                           : strictOptObj(cfg, "encoder", "encoder");
    const Json* pfm = strictOptObj(cfg, "product_flowmatcher", "product_flowmatcher");
    if (pfm) {
      (void)strictOptObj(pfm, "local_latents", "product_flowmatcher.local_latents");
      (void)strictOptObj(pfm, "bb_ca", "product_flowmatcher.bb_ca");
    }
    if (!nn || !dec) { fprintf(stderr, "%s config/manifest has no nn/decoder\n", dir.c_str()); lfExit(1); }
    auto num = [](const Json* o, const char* k, double fallback) {
      const Json* v = o ? o->get(k) : nullptr;
      return v && v->t == Json::NUM ? v->num : fallback;
    };
    auto flag = [](const Json* o, const char* k, double fallback) {
      const Json* v = o ? o->get(k) : nullptr;
      return v ? (v->t == Json::BOOL ? (v->num != 0 ? 1.0 : 0.0) : (v->t == Json::NUM ? v->num : fallback)) : fallback;
    };
    auto str = [](const Json* o, const char* k, const char* fallback) -> std::string {
      const Json* v = o ? o->get(k) : nullptr;
      return v && v->t == Json::STR ? v->str : std::string(fallback);
    };
    auto strictOptStr = [](const Json* o, const char* k, const char* fallback, const char* field) -> std::string {
      const Json* v = o ? o->get(k) : nullptr;
      if (!v || v->t == Json::NUL) return std::string(fallback);
      if (v->t != Json::STR) {
        fprintf(stderr, "rfd4p: invalid %s (expected string or null)\n", field);
        lfExit(1);
      }
      return v->str;
    };
    auto hasNonEmptyArr = [](const Json* o, const char* k) -> bool {
      const Json* v = o ? o->get(k) : nullptr;
      return v && v->t == Json::ARR && !v->arr.empty();
    };
    auto normId = [](const std::string& raw) -> double {
      std::string s;
      s.reserve(raw.size());
      for (unsigned char c : raw) s.push_back((char)std::tolower(c));
      if (s == "layer_norm" || s == "layernorm" || s == "ln") return 1.0;
      if (s == "rmsnorm_torch" || s == "rmsnorm_torch_fused" || s == "rmsnorm_apex" ||
          s == "rmsnorm" || s == "rms_norm" || s == "rms") return 0.0;
      fprintf(stderr, "rfd4p: unknown norm_type '%s'\n", raw.c_str());
      lfExit(1);
    };
    auto gateId = [](const std::string& s) -> double {
      return (s == "silu" || s == "swish") ? 1.0 : 0.0;
    };
    auto pairWriteId = [](const std::string& s) -> double {
      return (s == "sum" || s == "outer_sum" || s == "add") ? 1.0 : 0.0;
    };
    auto outParamId = [](const std::string& s) -> double {
      if (s == "v") return 0.0;
      if (s == "x_1" || s == "x1") return 1.0;
      fprintf(stderr, "rfd4p: unknown output_parameterization '%s'\n", s.c_str());
      lfExit(1);
    };
    const Json* readout = strictOptObj(nn, "sequence_readout", "nn.sequence_readout");
    const Json* recycle = strictOptObj(nn, "recycle", "nn.recycle");
    const Json* outParam = strictOptObj(nn, "output_parameterization", "output_parameterization");
    const double condDim = num(nn, "dim_cond", 256);
    // (without a conditioning_dim, the depth the gradient reaches: the featuriser's rule, featurise.cpp's cfg.recycleDim)
    const std::string grad = str(recycle, "grad", "last");
    const double gradDepth = grad == "last2" ? 2 : grad == "all" ? num(recycle, "training_max_recycles", 1) : 1;
    const double recycleCondDim = std::max(1.0, num(recycle, "conditioning_dim", gradDepth));
    int recycleCondOff = -1;
    if (const Json* fcs = nn->get("feats_cond_seq"); fcs && fcs->t == Json::ARR) {
      const int tEmb = (int)num(nn, "t_emb_dim", 256);
      int off = 0;
      for (const Json& item : fcs->arr) {
        if (item.t != Json::STR) { off = -1; break; }
        if (item.str == "recycle_remaining") { recycleCondOff = off; break; }
        if (item.str == "time_emb_bb_ca" || item.str == "time_emb_local_latents") off += tEmb;
        else if (item.str == "cath_code") off += 96;
        else { off = -1; break; }
      }
    }
    const double decLayers = num(dec, "nlayers", 12);
    const double decTokenDim = num(dec, "token_dim", 768);
    const double decHeads = num(dec, "nheads", 12);
    const double decPairDim = num(dec, "pair_repr_dim", 256);
    const double decCondDim = num(dec, "dim_cond", 128);
    const std::pair<const char*, double> meta[] = {
        {"meta/nlayers", num(nn, "nlayers", 14)},
        {"meta/tokenDim", num(nn, "token_dim", 768)},
        {"meta/nheads", num(nn, "nheads", 12)},
        {"meta/pairDim", num(nn, "pair_repr_dim", 384)},
        {"meta/condDim", condDim},
        {"meta/pairCondDim", num(nn, "pair_cond_factory_dim", condDim)},
        {"meta/triMultC", num(nn, "tri_mult_c", 256)},
        {"meta/triMultBias", flag(nn, "tri_mult_bias", 1)},
        {"meta/updatePairRepr", flag(nn, "update_pair_repr", 1)},
        {"meta/updatePairEveryN", num(nn, "update_pair_repr_every_n", 2)},
        {"meta/useQkln", flag(nn, "use_qkln", 1)},
        {"meta/useTriMult", flag(nn, "use_tri_mult", 1)},
        {"meta/normType", normId(strictOptStr(nn, "norm_type", "layer_norm", "nn.norm_type"))},
        {"meta/triMultGate", gateId(str(nn, "tri_mult_gate", "sigmoid"))},
        {"meta/pairWrite", pairWriteId(str(nn, "pair_write", "sum"))},
        {"meta/recycleCondDim", recycleCondDim},
        {"meta/outParamBb", outParamId(strictOptStr(outParam, "bb_ca", "v", "output_parameterization.bb_ca"))},
        {"meta/outParamLl", outParamId(strictOptStr(outParam, "local_latents", "v", "output_parameterization.local_latents"))},
        {"meta/seqReadoutClasses", num(readout, "num_classes", 147)},
        {"meta/latentDim", num(nnAe, "latent_z_dim", num(nn, "latent_z_dim", 32))},
        {"meta/decLayers", decLayers},
        {"meta/decTokenDim", decTokenDim},
        {"meta/decHeads", decHeads},
        {"meta/decPairDim", decPairDim},
        {"meta/decCondDim", decCondDim},
        {"meta/decNormType", normId(strictOptStr(dec, "norm_type", "layer_norm", "decoder.norm_type"))},
        {"meta/decUseAttnPairBias", flag(dec, "use_attn_pair_bias", 0)},
        {"meta/decUseQkln", flag(dec, "use_qkln", 0)},
        {"meta/decTriMultC", num(dec, "tri_mult_c", 0)},
        {"meta/decUseTriMult", flag(dec, "use_tri_mult", 1)},
        {"meta/decTriMultGate", gateId(str(dec, "tri_mult_gate", "sigmoid"))},
        {"meta/decPairWrite", pairWriteId(str(dec, "pair_write", "sum"))},
        {"meta/decHasCondFeats", hasNonEmptyArr(dec, "feats_cond_seq") ? 1.0 : 0.0},
        {"meta/absCoors", flag(dec, "abs_coors", 1)},
        {"meta/decoderLayers", decLayers},
        {"meta/decoderTokenDim", decTokenDim},
        {"meta/decoderHeads", decHeads},
        {"meta/decoderPairDim", decPairDim},
        {"meta/decoderCondDim", decCondDim},
        {"meta/nResidueTypes", num(nnAe, "n_residue_types", 147)},
        {"meta/nTokenTypes", num(nnAe, "n_token_types", 7)},
    };
    for (const auto& [key, value] : meta) M.index[key] = Entry{'m', 0, 0, value, 0};
    if (const Json* decFeats = dec->get("feats_seq"); decFeats && decFeats->t != Json::NUL) {
      if (decFeats->t != Json::ARR) {
        fprintf(stderr, "rfd4p: invalid decoder.feats_seq (expected array or null)\n");
        lfExit(1);
      }
      int caIdx = -1, latIdx = -1, ttIdx = -1, seqIdx = -1;
      for (size_t fi = 0; fi < decFeats->arr.size(); ++fi) {
        if (decFeats->arr[fi].t != Json::STR) continue;
        const std::string& fn = decFeats->arr[fi].str;
        if (fn == "ca_coors_nm" || fn == "ca_coords_nm" || fn == "ca_coords" || fn == "ca_coors" ||
            fn == "bb_ca" || fn == "ca_nm" || fn == "ca" || fn == "ca_pos" || fn == "coors_nm") {
          caIdx = (int)fi;
        } else if (fn == "local_latents" || fn == "latents" || fn == "latent" ||
                   fn == "z_latent" || fn == "z") {
          latIdx = (int)fi;
        } else if (fn == "token_type") {
          ttIdx = (int)fi;
        } else if (fn == "cond_residue_type" || fn == "condition_sequence" || fn == "cond_sequence" ||
                   fn == "residue_type" || fn == "cond_seq" || fn == "seq_cond" ||
                   fn == "seq_one_hot" || fn == "seq") {
          seqIdx = (int)fi;
        }
      }
      if (caIdx >= 0) M.index["meta/decCaCreator"] = Entry{'m', 0, 0, (double)caIdx, 0};
      if (latIdx >= 0) M.index["meta/decLatCreator"] = Entry{'m', 0, 0, (double)latIdx, 0};
      M.index["meta/decTtCreator"] = Entry{'m', 0, 0, (double)ttIdx, 0};
      M.index["meta/decSeqCreator"] = Entry{'m', 0, 0, (double)seqIdx, 0};
    }
    if (const double v = num(dec, "token_type_emb_dim", 0); v > 0) {
      M.index["meta/decTtDim"] = Entry{'m', 0, 0, v, 0};
    }
    if (const double v = num(dec, "seq_emb_dim", num(dec, "residue_type_emb_dim", 0)); v > 0) {
      M.index["meta/decSeqDim"] = Entry{'m', 0, 0, v, 0};
    }
    if (recycleCondOff >= 0 && !M.index.count("meta/recycleCondOff")) {
      M.index["meta/recycleCondOff"] = Entry{'m', 0, 0, (double)recycleCondOff, 0};
    }
    if (enc) {
      const std::pair<const char*, double> encMeta[] = {
          {"meta/encLayers", num(enc, "nlayers", 12)},
          {"meta/encTokenDim", num(enc, "token_dim", 768)},
          {"meta/encHeads", num(enc, "nheads", 12)},
          {"meta/encPairDim", num(enc, "pair_repr_dim", 0)},
          {"meta/encCondDim", num(enc, "dim_cond", 128)},
          {"meta/encNormType", normId(strictOptStr(enc, "norm_type", "layer_norm", "encoder.norm_type"))},
          {"meta/encUseAttnPairBias", flag(enc, "use_attn_pair_bias", 0)},
          {"meta/encUseQkln", flag(enc, "use_qkln", 0)},
          {"meta/encTriMultC", num(enc, "tri_mult_c", 0)},
          {"meta/encUseTriMult", flag(enc, "use_tri_mult", 1)},
          {"meta/encTriMultGate", gateId(str(enc, "tri_mult_gate", "sigmoid"))},
          {"meta/encPairWrite", pairWriteId(str(enc, "pair_write", "sum"))},
          {"meta/encHasCondFeats", hasNonEmptyArr(enc, "feats_cond_seq") ? 1.0 : 0.0},
      };
      for (const auto& [key, value] : encMeta) M.index[key] = Entry{'m', 0, 0, value, 0};
      const double encElDim = num(enc, "element_emb_dim", 0);
      if (encElDim > 0) M.index["meta/encElDim"] = Entry{'m', 0, 0, encElDim, 0};
    }
  }
}

/**
 * af3-any-model's rfd4p/rfd4p.<storage>.bin.zst: NVIDIA's state dict as records (`a.b.c` scope `a.b`, name `c`), read
 * through the weight walk - each record whole under `w/a.b.c`, an int8 one decoded on the device - and the scalars
 * from the config.json published beside it. Every tensor, the encoder's included.
 */
inline void loadBlob(const std::string& dir) {
  loadConfigMeta(dir);
  M.loadBundle(dir, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    std::vector<std::string> lines;
    const std::string elSuffix = ".element_embedding.weight";
    for (const auto& [rec, shape] : shapes) {
      const size_t slash = rec.rfind('/');
      if (slash == std::string::npos || !rec.compare(0, 9, "__meta__/")) continue;
      const std::string fullName = rec.substr(0, slash) + "." + rec.substr(slash + 1);
      if (shape.size() == 2 && shape[1] > 0 && !fullName.compare(0, 20, "autoencoder.encoder.") &&
          fullName.size() > elSuffix.size() &&
          !fullName.compare(fullName.size() - elSuffix.size(), elSuffix.size(), elSuffix) &&
          !M.index.count("meta/encElDim")) {
        M.index["meta/encElDim"] = Entry{'m', 0, 0, (double)shape[1], 0};
      }
      long long n = 1;
      for (long long d : shape) n *= d;
      lines.push_back("b w/" + fullName + " " + rec + " 0 " + std::to_string(n));
    }
    return lines;
  });
}
#endif  // LF_RFD4P_BUNDLE_IO_ONLY

}  // namespace rfd4p

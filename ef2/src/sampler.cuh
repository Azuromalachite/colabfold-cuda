// ESMFold2's EDM sampler (biohub's DiffusionStructureHead.sample, cpu/esmfold2/sampler.js):
//   schedule: sigma_data (sMax^(1/p) + k/(n-1) (sMin^(1/p) - sMax^(1/p)))^p, k < n, then 0; the levels
//             above max_sigma dropped and max_sigma prepended (the released checkpoint, rho 7: 200 scheduled -> 134
//             steps run, 14 -> 10)
//   x = schedule[0] N(0, 1)
//   each step (sigma -> sigma'): centre, rotate at random, translate by N(0, 1);
//     t = sigma (1 + gamma), gamma = gamma0 where the NEXT level exceeds gammaMin;
//     x_noisy = x + noiseScale sqrt(t^2 - sigma^2) N(0, 1);  d = D(x_noisy, t);
//     x_noisy = Kabsch(x_noisy onto d);  x = x_noisy + stepScale (sigma' - t) (x_noisy - d) / t
// The draws are this port's own (a seeded mt19937), so a fold is a different sample from the
// reference's; the denoiser is held to the reference's own recorded inputs instead.
#pragma once
#include <atomic>
#include <random>
#include <thread>
#include "diffusion.cuh"

// geometric, exponential, churn: the discretisation options af3/src/sampler.cuh's DiffusionOptions has (after
// Blitz) - the levels evenly spaced in log sigma (the zero and max_sigma's cap kept), the step
// x = r^S x_noisy + (1 - r^S) d with r = sigma' / t in place of Euler's, and the noise injection off. The defaults
// are biohub's own sampler. 200 scheduled steps is what biohub's own fold() runs (esm 3.5.0's
// ESMFold2Processor.fold: num_sampling_steps=200, the 256 cap kept - 134 run); the checkpoint's
// inference_num_steps (14, 10 run) is only model.forward's default when called bare
struct SamplerSettings { int steps = 200; double sMax = 160, sMin = 4e-4, p = 8, maxSigma = 256, gamma0 = 0.605,
                         gammaMin = 1.107, noiseScale = 0.901, stepScale = 1.638;
                         bool geometric = false, exponential = false, churn = true; };
// a discretisation flag read into s (--schedule=karras|geometric, --update=euler|exponential, --no-churn): 1 taken, 0
// not one of these, -1 refused (its value named on stderr) - the caller fails the fold, or on a server the job
inline int samplerFlag(const char* f, SamplerSettings& s) {
  bool bad = false;
  auto value = [&](const char* name, const char* a, const char* b, bool& set) {
    const size_t n = strlen(name);
    if (strncmp(f, name, n)) return false;
    if (!strcmp(f + n, a)) set = false; else if (!strcmp(f + n, b)) set = true;
    else { fprintf(stderr, "%s takes %s or %s, not %s\n", name, a, b, f + n); bad = true; }
    return true;
  };
  if (value("--schedule=", "karras", "geometric", s.geometric) || value("--update=", "euler", "exponential", s.exponential)) return bad ? -1 : 1;
  if (!strcmp(f, "--no-churn")) { s.churn = false; return 1; }
  return 0;
}

inline std::vector<double> noiseSchedule(const SamplerSettings& s, double sigmaData) {
  std::vector<double> v;
  if (s.steps == 1) v = {s.sMax * sigmaData, 0};
  else {
    double hi = pow(s.sMax, 1 / s.p), lo = pow(s.sMin, 1 / s.p);
    for (int k = 0; k < s.steps; ++k)
      v.push_back(s.geometric ? sigmaData * exp(log(s.sMax) + (double)k / (s.steps - 1) * (log(s.sMin) - log(s.sMax)))
                              : sigmaData * pow(hi + (double)k / (s.steps - 1) * (lo - hi), s.p));
    v.push_back(0);
  }
  if (s.maxSigma <= 0) return v;
  std::vector<double> out{s.maxSigma};
  for (double x : v) if (x <= s.maxSigma) out.push_back(x);
  return out;
}

#include "../../cpp/af3/src/rigid.cuh"   // rigidAlign, shared with boltz2's sampler
#include "../../af3/src/rigidpolar.cuh"   // rigidAlignPolarK: the same alignment without the float64 per-atom sums and the serial Jacobi

// A sampler step's update on the device (the host's arithmetic, float64): the masked centroid out, the step's rotation, shift and noise in
struct StepFrame { double R[9], sh[3]; };
__global__ void __launch_bounds__(256) samplerPreK(float* __restrict__ x, const float* __restrict__ mask, const float* __restrict__ noise,
                                                    StepFrame f, int A) {
  __shared__ double red[8][4];
  __shared__ double cen[3];
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  double tot = 0, c0 = 0, c1 = 0, c2 = 0;
  for (int a = tx; a < A; a += 256) { const double m = mask[a]; tot += m; c0 += m * x[a * 3]; c1 += m * x[a * 3 + 1]; c2 += m * x[a * 3 + 2]; }
  for (int o = 16; o; o >>= 1) {
    tot += __shfl_xor_sync(~0u, tot, o); c0 += __shfl_xor_sync(~0u, c0, o); c1 += __shfl_xor_sync(~0u, c1, o); c2 += __shfl_xor_sync(~0u, c2, o);
  }
  if (lane == 0) { red[warp][0] = tot; red[warp][1] = c0; red[warp][2] = c1; red[warp][3] = c2; }
  __syncthreads();
  if (tx == 0) {
    double t = 0, s0 = 0, s1 = 0, s2 = 0;
    for (int k = 0; k < 8; ++k) { t += red[k][0]; s0 += red[k][1]; s1 += red[k][2]; s2 += red[k][3]; }
    if (t < 1.0) t = 1.0;
    cen[0] = s0 / t; cen[1] = s1 / t; cen[2] = s2 / t;
  }
  __syncthreads();
  const double c[3] = {cen[0], cen[1], cen[2]};
  for (int a = tx; a < A; a += 256) {
    const double p0 = x[a * 3] - c[0], p1 = x[a * 3 + 1] - c[1], p2 = x[a * 3 + 2] - c[2];
#pragma unroll
    for (int k = 0; k < 3; ++k) x[a * 3 + k] = (float)(p0 * f.R[k] + p1 * f.R[3 + k] + p2 * f.R[6 + k] + f.sh[k]) + noise[a * 3 + k];
  }
}
__global__ void __launch_bounds__(256) samplerPreBatchK(float* __restrict__ xAll, const float* __restrict__ mask,
                                                        const float* __restrict__ noiseAll, const StepFrame* __restrict__ frames, int A) {
  __shared__ double red[8][4];
  __shared__ double cen[3];
  const int s = (int)blockIdx.x;
  float* x = xAll + (size_t)s * A * 3;
  const float* noise = noiseAll + (size_t)s * A * 3;
  const StepFrame f = frames[s];
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  double tot = 0, c0 = 0, c1 = 0, c2 = 0;
  for (int a = tx; a < A; a += 256) { const double m = mask[a]; tot += m; c0 += m * x[a * 3]; c1 += m * x[a * 3 + 1]; c2 += m * x[a * 3 + 2]; }
  for (int o = 16; o; o >>= 1) {
    tot += __shfl_xor_sync(~0u, tot, o); c0 += __shfl_xor_sync(~0u, c0, o); c1 += __shfl_xor_sync(~0u, c1, o); c2 += __shfl_xor_sync(~0u, c2, o);
  }
  if (lane == 0) { red[warp][0] = tot; red[warp][1] = c0; red[warp][2] = c1; red[warp][3] = c2; }
  __syncthreads();
  if (tx == 0) {
    double t = 0, s0 = 0, s1 = 0, s2 = 0;
    for (int k = 0; k < 8; ++k) { t += red[k][0]; s0 += red[k][1]; s1 += red[k][2]; s2 += red[k][3]; }
    if (t < 1.0) t = 1.0;
    cen[0] = s0 / t; cen[1] = s1 / t; cen[2] = s2 / t;
  }
  __syncthreads();
  const double c[3] = {cen[0], cen[1], cen[2]};
  for (int a = tx; a < A; a += 256) {
    const double p0 = x[a * 3] - c[0], p1 = x[a * 3 + 1] - c[1], p2 = x[a * 3 + 2] - c[2];
#pragma unroll
    for (int k = 0; k < 3; ++k) x[a * 3 + k] = (float)(p0 * f.R[k] + p1 * f.R[3 + k] + p2 * f.R[6 + k] + f.sh[k]) + noise[a * 3 + k];
  }
}
// x += f (x - d)
__global__ void samplerEulerK(float* __restrict__ x, const float* __restrict__ d, double f, int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) x[k] = (float)(x[k] + f * (x[k] - d[k]));
}
// the whole sampler; returns the final coordinates [A, 3] on the host
// what a sampler step's prediction is handed to (ef2.cu's --frames): the denoised positions on the device
inline std::function<void(const float*, int, int)> FRAME_HOOK;
inline std::vector<float> sample(const Denoiser& d, const SamplerSettings& s, uint64_t seed, int* stepsRun = nullptr) {
  int A = d.A;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0, 1);
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  std::vector<float> mask = download(d.atoms.ctx.mask, A);
  std::vector<float> x(A * 3), xd(A * 3), noise(A * 3), nextNoise(A * 3);
  for (auto& v : x) v = (float)(sched[0] * N(rng));
  float* dx = scratch<float>("samp.dx", (size_t)A * 3);
  float* dd = scratch<float>("samp.dd", (size_t)A * 3);
  int steps = (int)sched.size() - 1;
  cudaGraphExec_t graph = nullptr;
  double R[9], sh[3], nextR[9], nextSh[3];
  auto drawStep = [&](int idx, double* rot, double* shift, float* ns) {
    double sig = sched[idx], nxt = sched[idx + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
    double q[4]; for (auto& v : q) v = N(rng);
    double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
    rot[0] = 1 - 2 * (qj * qj + qk * qk); rot[1] = 2 * (qi * qj - qk * qr); rot[2] = 2 * (qi * qk + qj * qr);
    rot[3] = 2 * (qi * qj + qk * qr); rot[4] = 1 - 2 * (qi * qi + qk * qk); rot[5] = 2 * (qj * qk - qi * qr);
    rot[6] = 2 * (qi * qk - qj * qr); rot[7] = 2 * (qj * qk + qi * qr); rot[8] = 1 - 2 * (qi * qi + qj * qj);
    shift[0] = N(rng); shift[1] = N(rng); shift[2] = N(rng);
    double t = sig * (1 + gam);
    double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
    for (int k = 0; k < A * 3; ++k) ns[k] = (float)(eps * N(rng));
  };
  // One GPU and no frame hook: the walk stays on the device. A step's centring, rotation and noise, its realignment onto the
  // prediction and its update are three small kernels around the captured denoiser, and nothing waits on the host: its draws (the
  // same stream of them, a pinned slot a step) run ahead of the queue. The host round trip - the prediction down, the noisy
  // positions up, a synchronisation a step - was 5 / 10 / 21 ms of a 256 / 512 / 1,024-residue fold's sampler.
  if (!FRAME_HOOK && !EF2_SPLIT && steps > 0) {
    static float* pinned = nullptr; static size_t pinnedN = 0;
    const size_t need = (size_t)steps * A * 3;
    if (need > pinnedN) { if (pinned) CK(cudaFreeHost(pinned)); CK(cudaMallocHost(&pinned, need * 4)); pinnedN = need; }
    float* dn = scratch<float>("samp.noise", (size_t)A * 3);
    CK(cudaMemcpyAsync(dx, x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));                    // (x is pageable: its copy done before the vector is touched again)
    for (int i = 0; i < steps; ++i) {
      double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
      float* ns = pinned + (size_t)i * A * 3;
      StepFrame fr;
      drawStep(i, fr.R, fr.sh, ns);
      CK(cudaMemcpyAsync(dn, ns, (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
      samplerPreK<<<1, 256, 0, STREAM>>>(dx, d.atoms.ctx.mask, dn, fr, A);
      double t = sigma * (1 + gamma);
      setLevel(d, (float)t);
      if (i == 0) denoiseAtLevel(d, dx, dd);
      else {
        if (!graph) {
          cudaGraph_t g;
          CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
          denoiseAtLevel(d, dx, dd);
          CK(cudaStreamEndCapture(STREAM, &g));
          CK(cudaGraphInstantiate(&graph, g, 0));
          CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(graph, STREAM));
      }
      rigidAlignPolarK<float, float><<<1, 256, 0, STREAM>>>(dx, dd, d.atoms.ctx.mask, A);
      double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
      samplerEulerK<<<(A * 3 + 255) / 256, 256, 0, STREAM>>>(dx, dd, f, A * 3);
    }
    CK(cudaMemcpyAsync(x.data(), dx, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (graph) CK(cudaGraphExecDestroy(graph));
    if (stepsRun) *stepsRun = steps;
    return x;
  }
  if (steps > 0) drawStep(0, R, sh, noise.data());
  for (int i = 0; i < steps; ++i) {
    double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    // centre, a uniform random rotation (a normalised Gaussian quaternion), a N(0, 1) translation
    double tot = 0, c[3] = {0, 0, 0};
    for (int a = 0; a < A; ++a) { tot += mask[a]; for (int k = 0; k < 3; ++k) c[k] += mask[a] * x[a * 3 + k]; }
    for (int k = 0; k < 3; ++k) c[k] /= std::max(tot, 1.0);
    for (int a = 0; a < A; ++a) {
      double p[3] = {x[a * 3] - c[0], x[a * 3 + 1] - c[1], x[a * 3 + 2] - c[2]};
      for (int k = 0; k < 3; ++k)
        x[a * 3 + k] = (float)(p[0] * R[0 * 3 + k] + p[1] * R[1 * 3 + k] + p[2] * R[2 * 3 + k] + sh[k]) + noise[a * 3 + k];
    }
    double t = sigma * (1 + gamma);
    CK(cudaMemcpyAsync(dx, x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
    setLevel(d, (float)t);
    // the first step runs as it is (every scratch buffer and cuBLAS plan made), the second is captured
    // and every later one replays it: ~350 launches a step become one (one GPU: on several a fence cannot be in a graph)
    if (i == 0 || EF2_SPLIT) denoiseAtLevel(d, dx, dd);
    else {
      if (!graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        denoiseAtLevel(d, dx, dd);
        CK(cudaStreamEndCapture(STREAM, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        CK(cudaGraphDestroy(g));
      }
      CK(cudaGraphLaunch(graph, STREAM));
    }
    if (FRAME_HOOK) FRAME_HOOK(dd, i + 1, steps);
    CK(cudaMemcpyAsync(xd.data(), dd, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
    if (i + 1 < steps) {
      drawStep(i + 1, nextR, nextSh, nextNoise.data());
      memcpy(R, nextR, sizeof(R));
      memcpy(sh, nextSh, sizeof(sh));
      noise.swap(nextNoise);
    }
    CK(cudaStreamSynchronize(STREAM));
    rigidAlign(x, xd, mask, A);
    // (Euler's x + f (x - d) is the exponential step's r^S x + (1 - r^S) d at f = r^S - 1)
    double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
    for (int k = 0; k < A * 3; ++k) x[k] = (float)(x[k] + f * (x[k] - xd[k]));
  }
  if (graph) CK(cudaGraphExecDestroy(graph));
  if (stepsRun) *stepsRun = steps;
  return x;
}

// SEVERAL SAMPLES AT ONCE (--samples=N). A step of N samples is ONE captured graph: the level's conditioning once (it does
// not read the coordinates - the same bytes every sample would compute), then each sample's atom encoder, token blocks and
// decoder as a branch of its own - a stream, a cuBLAS handle and scratch names of its own (never a shared slot) - which the
// device runs side by side: a 261-residue step's kernels each fill a fraction of it. Sample k's draws are sample(seed k)'s
// own stream of them, so each sample is the one it would be alone. Every sample's every step is computed.
struct SampleLane { cudaStream_t s = nullptr; cublasHandle_t h = nullptr; cudaEvent_t done = nullptr; char ns[8]; };
inline std::deque<SampleLane>& sampleLanes(int n) {
  static LF_TLS std::deque<SampleLane> lanes;
  while ((int)lanes.size() < n) {
    SampleLane l; snprintf(l.ns, sizeof l.ns, "@s%d", (int)lanes.size());
    CK(cudaStreamCreateWithFlags(&l.s, cudaStreamNonBlocking));
    CB(cublasCreate(&l.h)); CB(cublasSetStream(l.h, l.s));
    cublasMath_t mode; if (cublasGetMathMode(H, &mode) == CUBLAS_STATUS_SUCCESS) cublasSetMathMode(l.h, mode);
    void* ws = nullptr; CK(cudaMalloc(&ws, 64 << 20)); CB(cublasSetWorkspace(l.h, ws, 64 << 20));
    CK(cudaEventCreateWithFlags(&l.done, cudaEventDisableTiming));
    lanes.push_back(l);
  }
  return lanes;
}
inline std::vector<std::vector<float>> sampleMany(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds, int* stepsRun = nullptr) {
  const int NS = (int)seeds.size(), A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  static const bool lanesOn = !(getenv("EF2_SAMPLE_LANES") && !atoi(getenv("EF2_SAMPLE_LANES")));
  if (!lanesOn || NS < 2 || FRAME_HOOK || EF2_SPLIT || steps < 2) {           // one after another
    std::vector<std::vector<float>> out;
    for (int k = 0; k < NS; ++k) out.push_back(sample(d, s, seeds[k], k ? nullptr : stepsRun));
    return out;
  }
  std::deque<SampleLane>& L = sampleLanes(NS);
  static LF_TLS cudaEvent_t ev0 = nullptr;
  if (!ev0) CK(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming));
  std::vector<std::mt19937_64> rng; for (uint64_t sd : seeds) rng.emplace_back(sd);
  std::vector<std::normal_distribution<double>> Nk(NS, std::normal_distribution<double>(0, 1));   // (one a sample: it holds a draw back)
  const size_t A3 = (size_t)A * 3;
  static float* pinned = nullptr; static size_t pinnedN = 0;
  const size_t need = (size_t)steps * A3 * NS;
  if (need > pinnedN) { if (pinned) CK(cudaFreeHost(pinned)); CK(cudaMallocHost(&pinned, need * 4)); pinnedN = need; }
  std::vector<float*> dx(NS), dd(NS), dn(NS);
  std::vector<std::vector<float>> x(NS, std::vector<float>(A3));
  for (int k = 0; k < NS; ++k) {
    const std::string t = std::to_string(k);
    dx[k] = scratch<float>("samp.dx" + t, A3); dd[k] = scratch<float>("samp.dd" + t, A3); dn[k] = scratch<float>("samp.noise" + t, A3);
    for (auto& v : x[k]) v = (float)(sched[0] * Nk[k](rng[k]));
    CK(cudaMemcpyAsync(dx[k], x[k].data(), A3 * 4, cudaMemcpyHostToDevice, STREAM));
  }
  CK(cudaStreamSynchronize(STREAM));                      // (x is pageable)
  // ROOM: every lane holds a denoiser's scratch of its own. What lane 0 takes of the device in the first step (run as it
  // is, sample 0 first) is what each other lane would: without room for them and a margin, every sample goes through lane 0
  // in turn instead - the same structures (the conditioning still once a step), a sample's time each. (Not measured by a
  // call of its own before the walk: the denoiser's first call of a job sets state the fold then keeps - a warm-up call on
  // other coordinates moved every sample by a last digit.)
  int lanesUsed = NS; size_t free0 = 0, memTotal = 0; bool measure = true;
  CK(cudaMemGetInfo(&free0, &memTotal));
  auto drawStep = [&](int k, int idx, double* rot, double* shift, float* ns) {      // (sample()'s, on sample k's stream of draws)
    double sig = sched[idx], nxt = sched[idx + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
    double q[4]; for (auto& v : q) v = Nk[k](rng[k]);
    double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
    rot[0] = 1 - 2 * (qj * qj + qk * qk); rot[1] = 2 * (qi * qj - qk * qr); rot[2] = 2 * (qi * qk + qj * qr);
    rot[3] = 2 * (qi * qj + qk * qr); rot[4] = 1 - 2 * (qi * qi + qk * qk); rot[5] = 2 * (qj * qk - qi * qr);
    rot[6] = 2 * (qi * qk - qj * qr); rot[7] = 2 * (qj * qk + qi * qr); rot[8] = 1 - 2 * (qi * qi + qj * qj);
    shift[0] = Nk[k](rng[k]); shift[1] = Nk[k](rng[k]); shift[2] = Nk[k](rng[k]);
    double t = sig * (1 + gam);
    double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
    for (size_t j = 0; j < A3; ++j) ns[j] = (float)(eps * Nk[k](rng[k]));
  };
  auto stepAll = [&] {
    DN_PART = 1; denoiseAtLevel(d, nullptr, nullptr);
    DN_PART = 2;
    const cudaStream_t mainS = STREAM; const cublasHandle_t mainH = H;
    CK(cudaEventRecord(ev0, mainS));
    SCRATCH_PRIVATE = true;
    for (int k = 0; k < NS; ++k) {
      SampleLane& ln = L[k % lanesUsed];
      if (k < lanesUsed) CK(cudaStreamWaitEvent(ln.s, ev0, 0));
      STREAM = ln.s; H = ln.h; SCRATCH_NS = ln.ns;
      denoiseAtLevel(d, dx[k], dd[k]);
      if (measure) {                              // (the first step's first sample, not in a capture)
        measure = false;
        CK(cudaStreamSynchronize(STREAM));
        size_t free1 = 0; CK(cudaMemGetInfo(&free1, &memTotal));
        const size_t lane = free0 > free1 ? free0 - free1 : 0;
        static const size_t forced = getenv("EF2_SAMPLE_LANES_ROOM") ? (size_t)atoll(getenv("EF2_SAMPLE_LANES_ROOM")) << 20 : 0;   // (a test: as though this many MB were free)
        const size_t have = forced ? forced : free1;
        if (have < (size_t)(NS - 1) * (lane + lane / 4) + ((size_t)2 << 30)) {
          lanesUsed = 1;
          fprintf(stderr, "sampler: %d samples through one lane in turn (a lane holds %.2f GB, %.2f GB free)\n", NS, lane / 1e9, have / 1e9);
        }
      }
    }
    for (int k = 0; k < lanesUsed; ++k) CK(cudaEventRecord(L[k].done, L[k].s));
    STREAM = mainS; H = mainH; SCRATCH_NS = nullptr; SCRATCH_PRIVATE = false; DN_PART = 0;
    for (int k = 0; k < lanesUsed; ++k) CK(cudaStreamWaitEvent(mainS, L[k].done, 0));
  };
  cudaGraphExec_t graph = nullptr;
  for (int i = 0; i < steps; ++i) {
    double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    for (int k = 0; k < NS; ++k) {
      float* ns = pinned + ((size_t)i * NS + k) * A3;
      StepFrame fr;
      drawStep(k, i, fr.R, fr.sh, ns);
      CK(cudaMemcpyAsync(dn[k], ns, A3 * 4, cudaMemcpyHostToDevice, STREAM));
      samplerPreK<<<1, 256, 0, STREAM>>>(dx[k], d.atoms.ctx.mask, dn[k], fr, A);
    }
    double t = sigma * (1 + gamma);
    setLevel(d, (float)t);
    if (i == 0) stepAll();                      // (as it is: every lane's scratch and cuBLAS plans made)
    else {
      if (!graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        stepAll();
        CK(cudaStreamEndCapture(STREAM, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        CK(cudaGraphDestroy(g));
      }
      CK(cudaGraphLaunch(graph, STREAM));
    }
    double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
    for (int k = 0; k < NS; ++k) {
      rigidAlignPolarK<float, float><<<1, 256, 0, STREAM>>>(dx[k], dd[k], d.atoms.ctx.mask, A);
      samplerEulerK<<<(A * 3 + 255) / 256, 256, 0, STREAM>>>(dx[k], dd[k], f, A * 3);
    }
  }
  for (int k = 0; k < NS; ++k) CK(cudaMemcpyAsync(x[k].data(), dx[k], A3 * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if (graph) CK(cudaGraphExecDestroy(graph));
  if (stepsRun) *stepsRun = steps;
  return x;
}

// Batched S-sample EDM sampler: runs conditioning ONCE per step (identical noise level t across samples),
// batches all S samples through atom encoder/decoder (S*A) and token transformer (S*T, S rows in tok90),
// and captures one CUDA graph for the whole S-sample denoiser. Sample k uses seed + (k << 32) with its own
// RNG + normal_distribution so every sample draws the exact same noise stream as sequential sample().
inline std::vector<std::vector<float>> sampleBatch(const Denoiser& d, const SamplerSettings& s, uint64_t seed, int S, int* stepsRun = nullptr) {
  static const bool batchOn = !(getenv("EF2_BATCH_SAMP") && !atoi(getenv("EF2_BATCH_SAMP")));
  const int A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  // Estimate extra device scratch needed for S samples vs 1 (~48 * S * A * 4 + 32 * S * T * 4 bytes)
  const size_t estBytes = (size_t)S * ((size_t)A * 192 + (size_t)d.T * 64 * 1024);
  if (!batchOn || S <= 1 || !FAST || !d.flashBias || FRAME_HOOK || EF2_SPLIT || steps <= 0 || !roomFor(estBytes)) {
    std::vector<std::vector<float>> out;
    out.reserve(S);
    for (int k = 0; k < S; ++k) out.push_back(sample(d, s, seed + ((uint64_t)k << 32), k == 0 ? stepsRun : nullptr));
    return out;
  }
  static float* pinned = nullptr; static size_t pinnedN = 0;
  static StepFrame* pinnedFr = nullptr; static size_t pinnedFrN = 0;
  const size_t need = (size_t)(steps + 1) * S * A * 3;  // slot 0..steps-1 = step noise; slot steps = initial x
  if (need > pinnedN) { if (pinned) CK(cudaFreeHost(pinned)); CK(cudaMallocHost(&pinned, need * 4)); pinnedN = need; }
  const size_t needFr = (size_t)steps * S;
  if (needFr > pinnedFrN) { if (pinnedFr) CK(cudaFreeHost(pinnedFr)); CK(cudaMallocHost(&pinnedFr, needFr * sizeof(StepFrame))); pinnedFrN = needFr; }

  // Parallel per-sample RNG workers produce each step's frame + noise ahead of the GPU queue
  std::vector<std::atomic<int>> ready(S);
  for (int k = 0; k < S; ++k) ready[k].store(0, std::memory_order_relaxed);
  std::vector<std::thread> workers;
  workers.reserve(S);
  float* initX = pinned + (size_t)steps * S * A * 3;
  for (int k = 0; k < S; ++k) {
    workers.emplace_back([&, k] {
      std::mt19937_64 rng(seed + ((uint64_t)k << 32));
      std::normal_distribution<double> N(0, 1);
      float* x0 = initX + (size_t)k * A * 3;
      for (int a = 0; a < A * 3; ++a) x0[a] = (float)(sched[0] * N(rng));
      ready[k].store(1, std::memory_order_release);
      for (int i = 0; i < steps; ++i) {
        double sig = sched[i], nxt = sched[i + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
        double q[4]; for (auto& v : q) v = N(rng);
        double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
        StepFrame& fr = pinnedFr[(size_t)i * S + k];
        fr.R[0] = 1 - 2 * (qj * qj + qk * qk); fr.R[1] = 2 * (qi * qj - qk * qr); fr.R[2] = 2 * (qi * qk + qj * qr);
        fr.R[3] = 2 * (qi * qj + qk * qr);     fr.R[4] = 1 - 2 * (qi * qi + qk * qk); fr.R[5] = 2 * (qj * qk - qi * qr);
        fr.R[6] = 2 * (qi * qk - qj * qr);     fr.R[7] = 2 * (qj * qk + qi * qr);     fr.R[8] = 1 - 2 * (qi * qi + qj * qj);
        fr.sh[0] = N(rng); fr.sh[1] = N(rng); fr.sh[2] = N(rng);
        double t = sig * (1 + gam);
        double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
        float* ns = pinned + ((size_t)i * S + k) * A * 3;
        for (int a = 0; a < A * 3; ++a) ns[a] = (float)(eps * N(rng));
        ready[k].store(i + 2, std::memory_order_release);
      }
    });
  }
  auto waitReady = [&](int target) {
    for (int k = 0; k < S; ++k)
      while (ready[k].load(std::memory_order_acquire) < target) std::this_thread::yield();
  };

  float* dx = scratch<float>("samp.dx", (size_t)S * A * 3);
  float* dd = scratch<float>("samp.dd", (size_t)S * A * 3);
  float* dn = scratch<float>("samp.noise", (size_t)S * A * 3);
  StepFrame* dfr = scratch<StepFrame>("samp.frames", (size_t)S);
  waitReady(1);
  CK(cudaMemcpyAsync(dx, initX, (size_t)S * A * 12, cudaMemcpyHostToDevice, STREAM));
  cudaGraphExec_t graph = nullptr;
  for (int i = 0; i < steps; ++i) {
    double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    waitReady(i + 2);
    CK(cudaMemcpyAsync(dn, pinned + (size_t)i * S * A * 3, (size_t)S * A * 12, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(dfr, pinnedFr + (size_t)i * S, (size_t)S * sizeof(StepFrame), cudaMemcpyHostToDevice, STREAM));
    samplerPreBatchK<<<(unsigned)S, 256, 0, STREAM>>>(dx, d.atoms.ctx.mask, dn, dfr, A);
    double t = sigma * (1 + gamma);
    setLevel(d, (float)t);
    if (i == 0) denoiseAtLevel(d, dx, dd, false, S);
    else {
      if (!graph) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        denoiseAtLevel(d, dx, dd, false, S);
        CK(cudaStreamEndCapture(STREAM, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        CK(cudaGraphDestroy(g));
      }
      CK(cudaGraphLaunch(graph, STREAM));
    }
    rigidAlignPolarK<float, float><<<(unsigned)S, 256, 0, STREAM>>>(dx, dd, d.atoms.ctx.mask, A);
    double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
    samplerEulerK<<<(unsigned)(((size_t)S * A * 3 + 255) / 256), 256, 0, STREAM>>>(dx, dd, f, S * A * 3);
  }
  for (auto& th : workers) th.join();
  std::vector<float> flat((size_t)S * A * 3);
  CK(cudaMemcpyAsync(flat.data(), dx, (size_t)S * A * 12, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if (graph) CK(cudaGraphExecDestroy(graph));
  if (stepsRun) *stepsRun = steps;
  std::vector<std::vector<float>> out(S);
  for (int k = 0; k < S; ++k)
    out[k].assign(flat.begin() + (size_t)k * A * 3, flat.begin() + (size_t)(k + 1) * A * 3);
  return out;
}

// the page's records (pdb.template, from export_input.mjs) with these coordinates
inline void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x,
                     const std::vector<float>* bfactor = nullptr) {
  std::ifstream in(templatePath);
  if (!in) { fprintf(stderr, "no %s (cpp/featurise/ef2-featurise writes it)\n", templatePath.c_str()); lfExit(1); }
  FILE* f = openOut(out, "w");
  if (!f) { fprintf(stderr, "cannot write %s: %s\n", out.c_str(), strerror(errno)); lfExit(1); }
  std::string line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      int atom = (int)lround(atof(line.substr(30, 8).c_str())) * 1000 + (int)lround(atof(line.substr(38, 8).c_str()));
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2],
               bfactor ? (*bfactor)[atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    fprintf(f, "%s\n", line.c_str());
  }
  fclose(f);
}


#include "../../cpp/structure.h"

// Use full chain and component identities for mmCIF; PDB keeps its legacy layout.
inline void writeStructure(const std::string& dir, const std::string& out, const std::vector<float>& x,
                           const std::vector<float>& bfactor, int tokens) {
  if (!cifPath(out)) { writePdb(dir + "/pdb.template", out, x, &bfactor); return; }
  std::ifstream in(dir + "/pdb.template");
  if (!in) throw std::runtime_error("Missing " + dir + "/pdb.template");
  std::vector<float> slots;
  auto atoms = pdbAtoms(in, &slots);
  std::vector<int> a2t(x.size() / 3), asym(tokens), molecule(tokens);
  CK(cudaMemcpy(a2t.data(), Idev("atom_to_token"), a2t.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(asym.data(), Idev("asym_id"), tokens * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(molecule.data(), Idev("mol_type"), tokens * sizeof(int), cudaMemcpyDeviceToHost));
  std::ifstream cf(dir + "/components.txt");
  std::map<int, std::string> components;
  for (int from, count; cf >> from >> count;) {
    std::string code; cf >> code;
    for (int k = 0; k < count; ++k) components[from + k] = code;
  }
  for (size_t i = 0; i < atoms.size(); ++i) {
    auto& a = atoms[i];
    a.slot = (size_t)std::lround(slots[i * 3]) * 1000 + (size_t)std::lround(slots[i * 3 + 1]);
    int token = a2t.at(a.slot);
    a.chain = chainLabel(asym.at(token) + 1);
    // pdb.template already carries authored residue IDs. Positional features
    // may use a separate topology-derived map and must not rename output atoms.
    a.molecule = molecule.at(token) + 1;
    if (components.count(token)) a.comp = components.at(token);
  }
  try { writeCif(out, x, bfactor.data(), atoms, pdbLinks(dir + "/pdb.template")); }   // (a file it cannot write: named, and the job ends - #6)
  catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); lfExit(1); }
}

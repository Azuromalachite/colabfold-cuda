#pragma once
#include <dlfcn.h>

// NVML reports cumulative board energy in millijoules. Use the same
// physical device as the CUDA context even with CUDA_VISIBLE_DEVICES.
static double energy() {
  using Read = int (*)(void*, unsigned long long*);
  static void* device = nullptr;
  static Read readEnergy = nullptr;
  if (!device) {
    char bus[64];
#ifdef TRI90_DRIVER
    CUdevice dev;
    CK(cuCtxGetDevice(&dev));
    CK(cuDeviceGetPCIBusId(bus, sizeof bus, dev));
#else
    CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
#endif
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    auto init = lib ? reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2")) : nullptr;
    auto find = lib ? reinterpret_cast<int (*)(const char*, void**)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2")) : nullptr;
    readEnergy = lib ? reinterpret_cast<Read>(dlsym(lib, "nvmlDeviceGetTotalEnergyConsumption")) : nullptr;
    if (!init || !find || !readEnergy || init() || find(bus, &device)) {
      fprintf(stderr, "Cannot initialize NVML for %s\n", bus);
      exit(2);
    }
  }
  unsigned long long mj;
  if (readEnergy(device, &mj)) {
    fprintf(stderr, "NVML energy counter unavailable\n");
    exit(2);
  }
  return double(mj);
}

// The kernels of kshard5_tu.cu. Written by dev/gen_kshard_forms.py.
template __global__ void cub::DeviceSegmentedRadixSortKernel<cub::DeviceRadixSortPolicy<float, int, int>::Policy900, false, true, float, int, int*, int*, int, cub::detail::identity_decomposer_t>(float const*, float*, int const*, int*, int*, int*, int, int, int, cub::detail::identity_decomposer_t);
template __global__ void cub::DeviceSegmentedRadixSortKernel<cub::DeviceRadixSortPolicy<float, int, int>::Policy900, true, true, float, int, int*, int*, int, cub::detail::identity_decomposer_t>(float const*, float*, int const*, int*, int*, int*, int, int, int, cub::detail::identity_decomposer_t);
template __global__ void cub::EmptyKernel<void>();
template __global__ void flash8hSm12K<2, 2, 4, 2, false, false, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, unsigned int*);
template __global__ void flash8hSm12K<2, 2, 4, 2, false, true, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, unsigned int*);
template __global__ void flash8hSm12K<2, 2, 4, 2, true, false, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, unsigned int*);
template __global__ void flash8hSm12K<2, 2, 4, 2, true, false, true>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, unsigned int*);
template __global__ void flash8hSm12K<2, 2, 4, 2, true, true, false>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, unsigned int*);
template __global__ void flash8hSm12K<2, 2, 4, 2, true, true, true>(__half const*, unsigned char const*, unsigned char const*, __half const*, int, __half*, int, int, int, unsigned long, float, float const*, int, unsigned int*);
template __global__ void flashSplitHalf<16, 4, false>(__half const*, __half const*, int, float const*, __half*, int, int, unsigned long, bool, float, float const*);
template __global__ void flashSplitHalf<16, 4, true>(__half const*, __half const*, int, float const*, __half*, int, int, unsigned long, bool, float, float const*);
template __global__ void flashSplitHalf<32, 4, false>(__half const*, __half const*, int, float const*, __half*, int, int, unsigned long, bool, float, float const*);
template __global__ void flashSplitHalf<32, 4, true>(__half const*, __half const*, int, float const*, __half*, int, int, unsigned long, bool, float, float const*);
template __global__ void flashSplitHalf<64, 4, false>(__half const*, __half const*, int, float const*, __half*, int, int, unsigned long, bool, float, float const*);
template __global__ void flashSplitHalf<64, 4, true>(__half const*, __half const*, int, float const*, __half*, int, int, unsigned long, bool, float, float const*);

// mx8grid12_mpfa_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) fused MPFA/NVFP4 gridIn producer.
#include "mx8grid12_dev.cuh"
#if LF_MXFP8_GRID_SM12
namespace mx8g12 {
#include "mx8grid12_mpfa.inc"
}  // namespace mx8g12
#endif

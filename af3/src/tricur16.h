#pragma once
// tricur16.h — Single-Pass Online Channel-CUR Triangle Multiplication (Pure FP16 TC, sm_70+).
//
// Discovered by 6,000-eval unshackled PTEMCSurrogateOptimizer evolution
// (evo/evo_tricur_rainbow_ptemc.py) on real OpenBind-0 TriMul activations.
// Formal spec: af3/src/bean/tricur16.bean
//
// Compile-time opt-in switches (default OFF -> 0-byte exact parity):
//   LF_TRICUR16            : 1 enables under --approx on sm_70+, 0 compiled out (default 0)
//   LF_TRICUR16_MIN_N      : minimum N to activate (default 769)
//   LF_TRICUR16_SKETCH_N   : stratified grid side (S = SN*SN; default 24 -> 576 pairs)
//   LF_TRICUR16_TAU_MILLI  : Cholesky residual stopping threshold x1000 (default 74 -> ID=99)
//   LF_TRICUR16_FIXED_K    : 0 = adaptive K in {16..112,128}, >0 = fixed multiple of 16
//   LF_TRICUR16_REC_MODE   : 0 = CUR centered, 1 = CUR raw (ID=99), 3 = ZERO fill, 4 = MEAN fill
//   LF_TRICUR16_WCS_MILLI  : |cScale| exponent x1000 (default 350)
//   LF_TRICUR16_WWO_MILLI  : ||Wout|| exponent x1000 (default 410)
//   LF_TRICUR16_WSD_MILLI  : std exponent x1000 (default -10)
//   LF_TRICUR16_WMU_MILLI  : |mean| exponent x1000 (default 70)
//   LF_TRICUR16_PINV_MILLI : pair inv_std exponent x1000 (default 580)
//   LF_TRICUR16_LRDG_MILLI : log10(ridge) x1000 (default -2320)
//   LF_TRICUR16_SHR_MILLI  : ridge shrinkage x1000 (default 60)

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifndef LF_TRICUR16
#define LF_TRICUR16 0
#endif
#ifndef LF_TRICUR16_MIN_N
#define LF_TRICUR16_MIN_N 769
#endif
#ifndef LF_TRICUR16_SKETCH_N
#define LF_TRICUR16_SKETCH_N 24
#endif
#ifndef LF_TRICUR16_TAU_MILLI
#define LF_TRICUR16_TAU_MILLI 74
#endif
#ifndef LF_TRICUR16_FIXED_K
#define LF_TRICUR16_FIXED_K 0
#endif
#ifndef LF_TRICUR16_REC_MODE
#define LF_TRICUR16_REC_MODE 1
#endif
#ifndef LF_TRICUR16_WCS_MILLI
#define LF_TRICUR16_WCS_MILLI 350
#endif
#ifndef LF_TRICUR16_WWO_MILLI
#define LF_TRICUR16_WWO_MILLI 410
#endif
#ifndef LF_TRICUR16_WSD_MILLI
#define LF_TRICUR16_WSD_MILLI -10
#endif
#ifndef LF_TRICUR16_WMU_MILLI
#define LF_TRICUR16_WMU_MILLI 70
#endif
#ifndef LF_TRICUR16_PINV_MILLI
#define LF_TRICUR16_PINV_MILLI 580
#endif
#ifndef LF_TRICUR16_LRDG_MILLI
#define LF_TRICUR16_LRDG_MILLI -2320
#endif
#ifndef LF_TRICUR16_SHR_MILLI
#define LF_TRICUR16_SHR_MILLI 60
#endif

namespace tricur16 {

constexpr int C_DIM = 128;
constexpr int MAX_S = 1024;  // up to 24x24 + 256 tail/ligand pairs = 832 <= 1024

// Set per job in af3.cu (explicit model allowlist: openbind0 only, !f32, allowApprox()).
inline thread_local bool modelOn = false;

inline bool eligible(int cc, int n, int C) {
#if LF_TRICUR16
  return modelOn && cc == 70 && C == C_DIM && n >= LF_TRICUR16_MIN_N;
#else
  (void)cc; (void)n; (void)C;
  return false;
#endif
}

// Compute scratch bytes needed for single-pass online Channel-CUR.
size_t workspaceBytes(int n, int np);

// Returns true if TriCUR16 handled the ENTIRE TriMul call (triIn + triContract + triOut).
// Returns false to fall straight through to exact stock triangleFused128 (e.g. K==128,
// capture mode, OOM, non-finite sketch, or unsupported pair type).
// pairBf16=true means `pair` points to __nv_bfloat16 elements; false means float32.
bool tryRun(
    float* pair, bool pairBf16, const float* mask,
    const float* lnScale, const float* lnOffset,
    const half* Wpg, const half* Wg,
    const float* cnScale, const float* cnOffset,
    const half* Wout,
    half* ab, half* bb, half* pb, half* t2,
    int n, int np, size_t cs, bool outgoing, float alpha, int sclLog2,
    unsigned* ovfFlag, void* work, size_t workBytes,
    cublasHandle_t cublas, cudaStream_t stream);

bool ready();

}  // namespace tricur16

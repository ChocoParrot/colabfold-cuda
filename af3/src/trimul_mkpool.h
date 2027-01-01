// trimul_mkpool.h - Dynamic Multi-BK (1, 4, 16) Channel-Adaptive TriMul O(N^3) Contraction.
//
// Zero masks, zero token sorting, zero static calibration, zero host sync (100% CUDA-Graph safe).
// Default OFF (LF_TRIMUL_MKPOOL=0 -> 0-byte diff).
// Formal spec: af3/src/bean/trimul_mkpool.bean
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>

#ifndef LF_TRIMUL_MKPOOL
#define LF_TRIMUL_MKPOOL 0
#endif
#ifndef LF_TRIMUL_MKPOOL_C1
#define LF_TRIMUL_MKPOOL_C1 48
#endif
#ifndef LF_TRIMUL_MKPOOL_C4
#define LF_TRIMUL_MKPOOL_C4 48
#endif
#ifndef LF_TRIMUL_MKPOOL_MIN_N
#define LF_TRIMUL_MKPOOL_MIN_N 256
#endif
#ifndef LF_TRIMUL_MKPOOL_SKIP_HEAD
#define LF_TRIMUL_MKPOOL_SKIP_HEAD 8
#endif
#ifndef LF_TRIMUL_MKPOOL_SKIP_TAIL
#define LF_TRIMUL_MKPOOL_SKIP_TAIL 8
#endif
#ifndef LF_TRIMUL_MKPOOL_NBLOCKS
#define LF_TRIMUL_MKPOOL_NBLOCKS 48
#endif

namespace trimul_mkpool {

inline constexpr const char* workKey = "tri.mkpool";
// Loaded pairformer trunk block count (set by trunk.cuh; 0 disables pooling).
inline thread_local int TRUNK_BLOCKS = 0;

// Returns true if this triangle layer should use dynamic multi-BK pooling.
bool wantLayer(const char* pre, int np, size_t cs, int C, cudaDataType abd, cudaDataType cd);
size_t scratchBytes(int np, int C);

// cScale: device float[C] (.centerNormScale), wOut: device half[C, C] (.outputProjection).
// Returns true if contraction ran; false falls back cleanly to stock triContractBf16.
bool run(cublasHandle_t H, cudaStream_t stream, bool outgoing, int np, size_t cs, int C,
         float alpha, const void* a, const void* b, void* p,
         cudaDataType abd, cudaDataType cd,
         const float* cScale, const void* wOutHalf,
         void* work, size_t workBytes);

} // namespace trimul_mkpool

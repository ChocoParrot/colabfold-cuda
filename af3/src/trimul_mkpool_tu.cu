// trimul_mkpool_tu.cu - Standalone TU for Dynamic Multi-BK (1, 4, 16) TriMul O(N^3) Contraction.
// Zero host sync, zero masks, zero token sorting, zero getenv(), zero raw exit(), zero dynamic libcuda.
#include "trimul_mkpool.h"

#if LF_TRIMUL_MKPOOL

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace trimul_mkpool {

static inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

static inline int pooledK(int np, int bk) {
  int nk = (np + bk - 1) / bk;
  return (nk + 7) & ~7;
}

bool wantLayer(const char* pre, int np, size_t cs, int C, cudaDataType abd, cudaDataType cd) {
  if (!pre || C <= 0 || C > 512 || np < LF_TRIMUL_MKPOOL_MIN_N) return false;
  if (cs != (size_t)np * (size_t)np) return false;
  if (abd != CUDA_R_16F && abd != CUDA_R_16BF) return false;
  // Partition builds pointer strides with 2-byte elements for A, B, and P.
  if (cd != CUDA_R_16F && cd != CUDA_R_16BF) return false;
  if (LF_TRIMUL_MKPOOL_C1 < 0 || LF_TRIMUL_MKPOOL_C4 < 0) return false;
  if (LF_TRIMUL_MKPOOL_C1 + LF_TRIMUL_MKPOOL_C4 > C) return false;
  if (pooledK(np, 16) >= np) return false;
  if (TRUNK_BLOCKS <= 0) return false;
  // Match pairformer trunk prefix at start (never touch template/MSA/pairMixer/confidence stacks).
  static constexpr const char kPrefix[] = "trunk.pairformerBlocks.";
  static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
  if (std::strncmp(pre, kPrefix, kPrefixLen) != 0) return false;
  const char* p = pre + kPrefixLen;
  if (*p < '0' || *p > '9') return false;
  int bidx = 0;
  while (*p >= '0' && *p <= '9') {
    bidx = bidx * 10 + (*p - '0');
    if (bidx >= TRUNK_BLOCKS) return false;
    ++p;
  }
  if (*p != '.') return false;
  if (bidx < LF_TRIMUL_MKPOOL_SKIP_HEAD) return false;
  if (LF_TRIMUL_MKPOOL_SKIP_TAIL > 0 && bidx >= TRUNK_BLOCKS - LF_TRIMUL_MKPOOL_SKIP_TAIL) return false;
  return true;
}

size_t scratchBytes(int np, int C) {
  const int c1 = LF_TRIMUL_MKPOOL_C1;
  const int c4 = LF_TRIMUL_MKPOOL_C4;
  const int c16 = C - c1 - c4;
  const int nk4 = pooledK(np, 4);
  const int nk16 = pooledK(np, 16);
  size_t b = 0;
  b += 2u * align256((size_t)c4 * (size_t)np * (size_t)nk4 * 2u);
  b += 2u * align256((size_t)c16 * (size_t)np * (size_t)nk16 * 2u);
  b += 2u * align256((size_t)C * 64u * (size_t)np * 2u);
  b += 2u * align256((size_t)C * 64u * (size_t)nk4 * 2u);
  b += 2u * align256((size_t)C * 64u * (size_t)nk16 * 2u);
  b += 3u * align256((size_t)C * 64u * 64u * 2u);
  b += 3u * align256((size_t)C * sizeof(void*));
  b += align256((size_t)C * sizeof(int));
  b += 3u * align256((size_t)C * sizeof(float)); // e14, e416, wc
  return b;
}

template <class T> __device__ __forceinline__ float toF(T x);
template <> __device__ __forceinline__ float toF<half>(half x) { return __half2float(x); }
template <> __device__ __forceinline__ float toF<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <class T> __device__ __forceinline__ T fromF(float x);
template <> __device__ __forceinline__ half fromF<half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 fromF<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

// 0) Tiny weight-prior kernel: wc[c] = cScale[c]^2 * sum_o Wout[o, c]^2 (128x128 = 16k elements!).
__global__ void computeChWeightK(
    const float* __restrict__ cScale,
    const half* __restrict__ wOut,
    float* __restrict__ wc,
    int C) {
  const int c = blockIdx.x;
  if (c >= C) return;
  float s = 0.f;
  for (int o = threadIdx.x; o < C; o += blockDim.x) {
    float v = __half2float(wOut[(size_t)o * (size_t)C + (size_t)c]);
    s += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
  __shared__ float sm[4];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) sm[wid] = s;
  __syncthreads();
  if (wid == 0) {
    float a = (lane < 4) ? sm[lane] : 0.f;
    for (int off = 2; off > 0; off >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
    if (lane == 0) {
      float g = cScale[c];
      float w = g * g * a;
      wc[c] = isfinite(w) ? w : 1.f;
    }
  }
}

// 1) Gather 64 uniformly strided rows (outgoing) or cols (incoming) into contiguous [C, 64, np].
template <class T>
__global__ void gather64K(
    const T* __restrict__ a, const T* __restrict__ b,
    T* __restrict__ sa, T* __restrict__ sb,
    int np, size_t cs, int C, bool outgoing) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y;
  const int c = blockIdx.z;
  if (k >= np || s >= 64 || c >= C) return;
  const int idx = (np > 1) ? (int)(((long long)s * (long long)(np - 1)) / 63LL) : 0;
  const size_t srcOff = outgoing
      ? ((size_t)c * cs + (size_t)idx * (size_t)np + (size_t)k)
      : ((size_t)c * cs + (size_t)k * (size_t)np + (size_t)idx);
  const size_t dstOff = ((size_t)c * 64u + (size_t)s) * (size_t)np + (size_t)k;
  sa[dstOff] = a[srcOff];
  sb[dstOff] = b[srcOff];
}

// 2) K-pool by 4 along innermost axis for the 64-row probe: sum / sqrt(cnt) preserves dot variance.
template <class T>
__global__ void pool4InnerK(
    const T* __restrict__ sa, const T* __restrict__ sb,
    T* __restrict__ pa, T* __restrict__ pb,
    int rows, int inK, int outK, int outKPad, int C) {
  const int kb = blockIdx.x * blockDim.x + threadIdx.x;
  const int r  = blockIdx.y;
  const int c  = blockIdx.z;
  if (kb >= outKPad || r >= rows || c >= C) return;
  const size_t dstOff = ((size_t)c * (size_t)rows + (size_t)r) * (size_t)outKPad + (size_t)kb;
  if (kb >= outK) {
    pa[dstOff] = fromF<T>(0.f);
    pb[dstOff] = fromF<T>(0.f);
    return;
  }
  const int k0 = kb * 4;
  const size_t srcBase = ((size_t)c * (size_t)rows + (size_t)r) * (size_t)inK + (size_t)k0;
  float fa = 0.f, fb = 0.f;
  if (k0 + 4 <= inK) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) { fa += toF(sa[srcBase + i]); fb += toF(sb[srcBase + i]); }
    pa[dstOff] = fromF<T>(fa * 0.5f);
    pb[dstOff] = fromF<T>(fb * 0.5f);
  } else {
    const int cnt = inK - k0;
    for (int i = 0; i < cnt; ++i) { fa += toF(sa[srcBase + i]); fb += toF(sb[srcBase + i]); }
    const float sc = rsqrtf((float)cnt);
    pa[dstOff] = fromF<T>(fa * sc);
    pb[dstOff] = fromF<T>(fb * sc);
  }
}

// 3) Per-channel weighted residual energies e14[c], e416[c] (NaN -> +inf so exact BK=1 catches it).
template <class T>
__global__ void channelErrK(
    const T* __restrict__ sp1, const T* __restrict__ sp4, const T* __restrict__ sp16,
    const float* __restrict__ chWeight,
    float* __restrict__ e14, float* __restrict__ e416, int C) {
  const int c = blockIdx.x;
  if (c >= C) return;
  const size_t base = (size_t)c * 4096u;
  float s14 = 0.f, s416 = 0.f;
  for (int idx = threadIdx.x; idx < 4096; idx += blockDim.x) {
    float v1  = toF(sp1[base + idx]);
    float v4  = toF(sp4[base + idx]);
    float v16 = toF(sp16[base + idx]);
    float d14 = v4 - v1;
    float d416 = v16 - v4;
    s14 += d14 * d14;
    s416 += d416 * d416;
  }
  for (int off = 16; off > 0; off >>= 1) {
    s14 += __shfl_xor_sync(0xFFFFFFFFu, s14, off);
    s416 += __shfl_xor_sync(0xFFFFFFFFu, s416, off);
  }
  __shared__ float sm14[8], sm416[8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { sm14[wid] = s14; sm416[wid] = s416; }
  __syncthreads();
  if (wid == 0) {
    float a = (lane < 8) ? sm14[lane] : 0.f;
    float b = (lane < 8) ? sm416[lane] : 0.f;
    for (int off = 4; off > 0; off >>= 1) {
      a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      b += __shfl_xor_sync(0xFFFFFFFFu, b, off);
    }
    if (lane == 0) {
      const float w = chWeight ? chWeight[c] : 1.f;
      e14[c] = (isfinite(a) && isfinite(w)) ? (a * w) : 1e38f;
      e416[c] = (isfinite(b) && isfinite(w)) ? (b * w) : 1e38f;
    }
  }
}

// 4) Single-block parallel deterministic partition (<<<1, 128>>>, strict 0 B stack frame, ~60x faster!).
//    Tie-break strictly prefers lower channel index (bit-identical to serial argmax).
__global__ void partitionBuildPtrsK(
    const float* __restrict__ e14, const float* __restrict__ e416,
    const char* __restrict__ aBase, const char* __restrict__ bBase, char* __restrict__ pBase,
    const char* __restrict__ a4Base, const char* __restrict__ b4Base,
    const char* __restrict__ a16Base, const char* __restrict__ b16Base,
    const void** __restrict__ dA, const void** __restrict__ dB, void** __restrict__ dP,
    int* __restrict__ chOrder,
    int C, int c1, int c4, size_t csBytes, size_t cs4Bytes, size_t cs16Bytes) {
  if (blockIdx.x != 0) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ int used[512];
  __shared__ float wVal[4];
  __shared__ int wIdx[4];
  __shared__ int chosen;
  for (int c = tid; c < C; c += blockDim.x) used[c] = 0;
  __syncthreads();

  auto pickBest = [&](const float* scores) {
    float bv = -1.f;
    int bi = -1;
    for (int c = tid; c < C; c += blockDim.x) {
      if (used[c]) continue;
      float v = scores[c];
      if (bi < 0 || v > bv || (v == bv && c < bi)) { bv = v; bi = c; }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wVal[wid] = bv; wIdx[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float rv = wVal[0]; int ri = wIdx[0];
      #pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (wIdx[w] >= 0 && (ri < 0 || wVal[w] > rv || (wVal[w] == rv && wIdx[w] < ri))) {
          rv = wVal[w]; ri = wIdx[w];
        }
      }
      chosen = ri;
      used[ri] = 1;
    }
    __syncthreads();
    return chosen;
  };

  for (int k = 0; k < c1; ++k) {
    int best = pickBest(e14);
    if (tid == 0) {
      chOrder[k] = best;
      dA[k] = aBase + (size_t)best * csBytes;
      dB[k] = bBase + (size_t)best * csBytes;
      dP[k] = pBase + (size_t)best * csBytes;
    }
  }
  for (int k = 0; k < c4; ++k) {
    int best = pickBest(e416);
    if (tid == 0) {
      int slot = c1 + k;
      chOrder[slot] = best;
      dA[slot] = a4Base + (size_t)k * cs4Bytes;
      dB[slot] = b4Base + (size_t)k * cs4Bytes;
      dP[slot] = pBase + (size_t)best * csBytes;
    }
  }
  if (tid == 0) {
    int k16 = 0;
    for (int c = 0; c < C; ++c) {
      if (used[c]) continue;
      int slot = c1 + c4 + k16;
      chOrder[slot] = c;
      dA[slot] = a16Base + (size_t)k16 * cs16Bytes;
      dB[slot] = b16Base + (size_t)k16 * cs16Bytes;
      dP[slot] = pBase + (size_t)c * csBytes;
      ++k16;
    }
  }
}

// 5) Bucketed K-pool for outgoing (contiguous vectorized loads) and incoming (coalesced across j).
template <class T, int BK>
__global__ void poolBucketOutK(
    const T* __restrict__ a, const T* __restrict__ b,
    T* __restrict__ ap, T* __restrict__ bp,
    const int* __restrict__ chList, int count,
    int np, int nk, int nkPad, size_t cs, size_t csp) {
  const int kb = blockIdx.x * blockDim.x + threadIdx.x;
  const int i  = blockIdx.y;
  const int slot = blockIdx.z;
  if (kb >= nkPad || i >= np || slot >= count) return;
  const int c = chList[slot];
  const size_t dst = (size_t)slot * csp + (size_t)i * (size_t)nkPad + (size_t)kb;
  if (kb >= nk) { ap[dst] = fromF<T>(0.f); bp[dst] = fromF<T>(0.f); return; }
  const int k0 = kb * BK;
  const size_t base = (size_t)c * cs + (size_t)i * (size_t)np + (size_t)k0;
  float sa = 0.f, sb = 0.f;
  if (k0 + BK <= np) {
    if constexpr (BK == 4) {
      if ((uintptr_t)(a + base) % 8 == 0 && (uintptr_t)(b + base) % 8 == 0) {
        const uint2 va = *reinterpret_cast<const uint2*>(a + base);
        const uint2 vb = *reinterpret_cast<const uint2*>(b + base);
        const T* pa = reinterpret_cast<const T*>(&va);
        const T* pb = reinterpret_cast<const T*>(&vb);
        #pragma unroll
        for (int r = 0; r < 4; ++r) { sa += toF(pa[r]); sb += toF(pb[r]); }
      } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) { sa += toF(a[base + r]); sb += toF(b[base + r]); }
      }
    } else if constexpr (BK == 16) {
      if ((uintptr_t)(a + base) % 16 == 0 && (uintptr_t)(b + base) % 16 == 0) {
        const uint4 va0 = *reinterpret_cast<const uint4*>(a + base);
        const uint4 va1 = *reinterpret_cast<const uint4*>(a + base + 8);
        const uint4 vb0 = *reinterpret_cast<const uint4*>(b + base);
        const uint4 vb1 = *reinterpret_cast<const uint4*>(b + base + 8);
        const T* pa0 = reinterpret_cast<const T*>(&va0);
        const T* pa1 = reinterpret_cast<const T*>(&va1);
        const T* pb0 = reinterpret_cast<const T*>(&vb0);
        const T* pb1 = reinterpret_cast<const T*>(&vb1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          sa += toF(pa0[r]) + toF(pa1[r]);
          sb += toF(pb0[r]) + toF(pb1[r]);
        }
      } else {
        #pragma unroll
        for (int r = 0; r < 16; ++r) { sa += toF(a[base + r]); sb += toF(b[base + r]); }
      }
    }
    constexpr float invBK = 1.f / (float)BK;
    ap[dst] = fromF<T>(sa * invBK);
    bp[dst] = fromF<T>(sb * invBK);
  } else {
    const int cnt = np - k0;
    for (int r = 0; r < cnt; ++r) { sa += toF(a[base + r]); sb += toF(b[base + r]); }
    const float sc = rsqrtf((float)cnt * (float)BK);
    ap[dst] = fromF<T>(sa * sc);
    bp[dst] = fromF<T>(sb * sc);
  }
}

template <class T, int BK>
__global__ void poolBucketInK(
    const T* __restrict__ a, const T* __restrict__ b,
    T* __restrict__ ap, T* __restrict__ bp,
    const int* __restrict__ chList, int count,
    int np, int nk, int nkPad, size_t cs, size_t csp) {
  const int j  = blockIdx.x * blockDim.x + threadIdx.x;
  const int kb = blockIdx.y;
  const int slot = blockIdx.z;
  if (j >= np || kb >= nkPad || slot >= count) return;
  const int c = chList[slot];
  const size_t dst = (size_t)slot * csp + (size_t)kb * (size_t)np + (size_t)j;
  if (kb >= nk) { ap[dst] = fromF<T>(0.f); bp[dst] = fromF<T>(0.f); return; }
  const int k0 = kb * BK;
  const size_t base = (size_t)c * cs + (size_t)k0 * (size_t)np + (size_t)j;
  float sa = 0.f, sb = 0.f;
  if (k0 + BK <= np) {
    #pragma unroll
    for (int r = 0; r < BK; ++r) {
      const size_t off = base + (size_t)r * (size_t)np;
      sa += toF(a[off]); sb += toF(b[off]);
    }
    constexpr float invBK = 1.f / (float)BK;
    ap[dst] = fromF<T>(sa * invBK);
    bp[dst] = fromF<T>(sb * invBK);
  } else {
    const int cnt = np - k0;
    for (int r = 0; r < cnt; ++r) {
      const size_t off = base + (size_t)r * (size_t)np;
      sa += toF(a[off]); sb += toF(b[off]);
    }
    const float sc = rsqrtf((float)cnt * (float)BK);
    ap[dst] = fromF<T>(sa * sc);
    bp[dst] = fromF<T>(sb * sc);
  }
}

template <class T>
static bool runTyped(cublasHandle_t H, cudaStream_t stream, bool outgoing, int np, size_t cs, int C,
                     float alpha, const void* a, const void* b, void* p,
                     cudaDataType abd, cudaDataType cd,
                     const float* cScale, const void* wOutHalf,
                     void* work, size_t workBytes) {
  const int c1 = LF_TRIMUL_MKPOOL_C1;
  const int c4 = LF_TRIMUL_MKPOOL_C4;
  const int c16 = C - c1 - c4;
  const int nk4 = (np + 3) / 4;
  const int nk4Pad = (nk4 + 7) & ~7;
  const int nk16 = (np + 15) / 16;
  const int nk16Pad = (nk16 + 7) & ~7;
  const size_t csp4 = (size_t)np * nk4Pad;
  const size_t csp16 = (size_t)np * nk16Pad;

  unsigned char* ptr = static_cast<unsigned char*>(work);
  auto take = [&](size_t bytes) -> void* {
    void* out = ptr;
    ptr += align256(bytes);
    return out;
  };
  void* a4   = take((size_t)c4 * csp4 * 2u);
  void* b4   = take((size_t)c4 * csp4 * 2u);
  void* a16  = take((size_t)c16 * csp16 * 2u);
  void* b16  = take((size_t)c16 * csp16 * 2u);
  void* sa   = take((size_t)C * 64u * np * 2u);
  void* sb   = take((size_t)C * 64u * np * 2u);
  void* sa4  = take((size_t)C * 64u * nk4Pad * 2u);
  void* sb4  = take((size_t)C * 64u * nk4Pad * 2u);
  void* sa16 = take((size_t)C * 64u * nk16Pad * 2u);
  void* sb16 = take((size_t)C * 64u * nk16Pad * 2u);
  void* sp1  = take((size_t)C * 4096u * 2u);
  void* sp4  = take((size_t)C * 4096u * 2u);
  void* sp16 = take((size_t)C * 4096u * 2u);
  const void** dA = static_cast<const void**>(take((size_t)C * sizeof(void*)));
  const void** dB = static_cast<const void**>(take((size_t)C * sizeof(void*)));
  void** dP       = static_cast<void**>(take((size_t)C * sizeof(void*)));
  int* chOrder    = static_cast<int*>(take((size_t)C * sizeof(int)));
  float* e14      = static_cast<float*>(take((size_t)C * sizeof(float)));
  float* e416     = static_cast<float*>(take((size_t)C * sizeof(float)));
  float* wc       = static_cast<float*>(take((size_t)C * sizeof(float)));
  if ((size_t)(ptr - static_cast<unsigned char*>(work)) > workBytes) return false;

  const float* wcPtr = nullptr;
  if (cScale && wOutHalf) {
    computeChWeightK<<<(unsigned)C, 128, 0, stream>>>(cScale, static_cast<const half*>(wOutHalf), wc, C);
    wcPtr = wc;
  }

  gather64K<T><<<dim3((unsigned)((np + 127) / 128), 64u, (unsigned)C), 128, 0, stream>>>(
      (const T*)a, (const T*)b, (T*)sa, (T*)sb, np, cs, C, outgoing);
  pool4InnerK<T><<<dim3((unsigned)((nk4Pad + 63) / 64), 64u, (unsigned)C), 64, 0, stream>>>(
      (const T*)sa, (const T*)sb, (T*)sa4, (T*)sb4, 64, np, nk4, nk4Pad, C);
  pool4InnerK<T><<<dim3((unsigned)((nk16Pad + 31) / 32), 64u, (unsigned)C), 32, 0, stream>>>(
      (const T*)sa4, (const T*)sb4, (T*)sa16, (T*)sb16, 64, nk4Pad, (nk4 + 3) / 4, nk16Pad, C);

  const float zero = 0.f;
  if (cublasGemmStridedBatchedEx(
          H, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, np, &alpha,
          sb, abd, np, (long long)64 * np, sa, abd, np, (long long)64 * np,
          &zero, sp1, abd, 64, 4096LL, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    return false;
  if (cublasGemmStridedBatchedEx(
          H, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, nk4Pad, &alpha,
          sb4, abd, nk4Pad, (long long)64 * nk4Pad, sa4, abd, nk4Pad, (long long)64 * nk4Pad,
          &zero, sp4, abd, 64, 4096LL, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    return false;
  if (cublasGemmStridedBatchedEx(
          H, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, nk16Pad, &alpha,
          sb16, abd, nk16Pad, (long long)64 * nk16Pad, sa16, abd, nk16Pad, (long long)64 * nk16Pad,
          &zero, sp16, abd, 64, 4096LL, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    return false;

  channelErrK<T><<<(unsigned)C, 256, 0, stream>>>((const T*)sp1, (const T*)sp4, (const T*)sp16, wcPtr, e14, e416, C);
  partitionBuildPtrsK<<<1, 128, 0, stream>>>(
      e14, e416,
      (const char*)a, (const char*)b, (char*)p,
      (const char*)a4, (const char*)b4,
      (const char*)a16, (const char*)b16,
      dA, dB, dP, chOrder,
      C, c1, c4, cs * 2u, csp4 * 2u, csp16 * 2u);

  if (c4 > 0) {
    if (outgoing)
      poolBucketOutK<T, 4><<<dim3((unsigned)((nk4Pad + 127) / 128), (unsigned)np, (unsigned)c4), 128, 0, stream>>>(
          (const T*)a, (const T*)b, (T*)a4, (T*)b4, chOrder + c1, c4, np, nk4, nk4Pad, cs, csp4);
    else
      poolBucketInK<T, 4><<<dim3((unsigned)((np + 127) / 128), (unsigned)nk4Pad, (unsigned)c4), 128, 0, stream>>>(
          (const T*)a, (const T*)b, (T*)a4, (T*)b4, chOrder + c1, c4, np, nk4, nk4Pad, cs, csp4);
  }
  if (c16 > 0) {
    if (outgoing)
      poolBucketOutK<T, 16><<<dim3((unsigned)((nk16Pad + 63) / 64), (unsigned)np, (unsigned)c16), 64, 0, stream>>>(
          (const T*)a, (const T*)b, (T*)a16, (T*)b16, chOrder + c1 + c4, c16, np, nk16, nk16Pad, cs, csp16);
    else
      poolBucketInK<T, 16><<<dim3((unsigned)((np + 127) / 128), (unsigned)nk16Pad, (unsigned)c16), 128, 0, stream>>>(
          (const T*)a, (const T*)b, (T*)a16, (T*)b16, chOrder + c1 + c4, c16, np, nk16, nk16Pad, cs, csp16);
  }
  if (cudaGetLastError() != cudaSuccess) return false;

  auto runBucket = [&](int offset, int count, int kDim, int ldIn, float bkScale) -> bool {
    if (count <= 0) return true;
    const float aS = alpha * bkScale;
    if (outgoing) {
      return cublasGemmBatchedEx(
                 H, CUBLAS_OP_T, CUBLAS_OP_N, np, np, kDim, &aS,
                 dB + offset, abd, ldIn, dA + offset, abd, ldIn,
                 &zero, dP + offset, cd, np, count,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
    }
    return cublasGemmBatchedEx(
               H, CUBLAS_OP_N, CUBLAS_OP_T, np, np, kDim, &aS,
               dA + offset, abd, ldIn, dB + offset, abd, ldIn,
               &zero, dP + offset, cd, np, count,
               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
  };
  if (!runBucket(0, c1, np, np, 1.f)) return false;
  if (!runBucket(c1, c4, nk4Pad, outgoing ? nk4Pad : np, 4.f)) return false;
  if (!runBucket(c1 + c4, c16, nk16Pad, outgoing ? nk16Pad : np, 16.f)) return false;
  return true;
}

bool run(cublasHandle_t H, cudaStream_t stream, bool outgoing, int np, size_t cs, int C,
         float alpha, const void* a, const void* b, void* p,
         cudaDataType abd, cudaDataType cd,
         const float* cScale, const void* wOutHalf,
         void* work, size_t workBytes) {
  if (!work || C <= 0 || C > 512 || np < LF_TRIMUL_MKPOOL_MIN_N) return false;
  if (cs != (size_t)np * (size_t)np || pooledK(np, 16) >= np) return false;
  if (abd != CUDA_R_16F && abd != CUDA_R_16BF) return false;
  if (cd != CUDA_R_16F && cd != CUDA_R_16BF) return false;
  if (LF_TRIMUL_MKPOOL_C1 < 0 || LF_TRIMUL_MKPOOL_C4 < 0 || LF_TRIMUL_MKPOOL_C1 + LF_TRIMUL_MKPOOL_C4 > C) return false;
  if (workBytes < scratchBytes(np, C)) return false;
  if (abd == CUDA_R_16F)
    return runTyped<half>(H, stream, outgoing, np, cs, C, alpha, a, b, p, abd, cd, cScale, wOutHalf, work, workBytes);
  return runTyped<__nv_bfloat16>(H, stream, outgoing, np, cs, C, alpha, a, b, p, abd, cd, cScale, wOutHalf, work, workBytes);
}

} // namespace trimul_mkpool

#else

namespace trimul_mkpool {
bool wantLayer(const char*, int, size_t, int, cudaDataType, cudaDataType) { return false; }
size_t scratchBytes(int, int) { return 0; }
bool run(cublasHandle_t, cudaStream_t, bool, int, size_t, int, float, const void*, const void*,
         void*, cudaDataType, cudaDataType, const float*, const void*, void*, size_t) {
  return false;
}
} // namespace trimul_mkpool

#endif

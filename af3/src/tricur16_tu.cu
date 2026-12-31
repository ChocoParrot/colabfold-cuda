// tricur16_tu.cu — Single-Pass Online Channel-CUR Triangle Multiplication (Pure FP16 TC, sm_70).
//
// Discovered by 6,000-eval unshackled PTEMCSurrogateOptimizer evolution
// (evo/evo_tricur_rainbow_ptemc.py) on real OpenBind-0 TriMul activations.
// Formal spec: af3/src/bean/tricur16.bean
//
// Zero getenv(), zero raw exit(), zero dynamic libcuda, 0-byte diff when LF_TRICUR16=0.

#include "tricur16.h"

#if LF_TRICUR16

#include <cmath>
#include <cstring>

namespace tricur16 {

namespace {

constexpr int R_IN  = 128;  // 8 warps x 16 rows
constexpr int R_OUT = 64;   // 4 warps x 16 rows
constexpr int LDX   = C_DIM + 8;
constexpr int MAX_K = 112;

__device__ __forceinline__ float sigmH(float x) {
  return __frcp_rn(1.f + __expf(-x));
}

__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)d; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
}

// Helper: LayerNorm row of length 128 from pair (f32 or bf16) -> half[128].
template <bool BF16>
__device__ __forceinline__ void lnRow128(
    const void* pair, size_t pIdx, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    half* __restrict__ dst, int lane) {
  float v[4];
  if (pIdx != SIZE_MAX) {
    if constexpr (BF16) {
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(pair) + pIdx * 64 + lane * 2;
      float2 f0 = __bfloat1622float2(bp[0]);
      float2 f1 = __bfloat1622float2(bp[1]);
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    } else {
      float4 f = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(pair) + pIdx * 128 + lane * 4);
      v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    }
  } else {
    v[0] = v[1] = v[2] = v[3] = 0.f;
  }
  float sum = v[0] + v[1] + v[2] + v[3];
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float mean = sum * (1.f / 128.f);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { float d = v[i] - mean; q += d * d; }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
  float4 sc = *reinterpret_cast<const float4*>(lnScale + lane * 4);
  float4 of = *reinterpret_cast<const float4*>(lnOffset + lane * 4);
  half2 h0 = __floats2half2_rn((v[0] - mean) * inv * sc.x + of.x, (v[1] - mean) * inv * sc.y + of.y);
  half2 h1 = __floats2half2_rn((v[2] - mean) * inv * sc.z + of.z, (v[3] - mean) * inv * sc.w + of.w);
  uint2 w;
  memcpy(&w.x, &h0, 4);
  memcpy(&w.y, &h1, 4);
  *reinterpret_cast<uint2*>(dst + lane * 4) = w;
}

// Kernel 1a: Gather + LayerNorm 2*Ms*n sample rows (ri[0..Ms-1] for U, ci[0..Ms-1] for V).
template <bool BF16>
__global__ void lnSampleK(
    const void* __restrict__ pair,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const int* __restrict__ ri, const int* __restrict__ ci,
    half* __restrict__ Xs,
    int n, int Ms, bool outgoing) {
  const int rowId = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total = 2 * Ms * n;
  if (rowId >= total) return;
  const bool isB = (rowId >= Ms * n);
  const int loc = isB ? (rowId - Ms * n) : rowId;
  const int r = loc / n;
  const int k = loc - r * n;
  const int tok = isB ? ci[r] : ri[r];
  const size_t pIdx = outgoing ? ((size_t)tok * n + k) : ((size_t)k * n + tok);
  lnRow128<BF16>(pair, pIdx, lnScale, lnOffset, Xs + (size_t)rowId * C_DIM, lane);
}

// Kernel 1b: Apply gate * mask and pack sampled Proj[2*Ms*n, 512] -> Us[128, Ms, n], Vs[128, Ms, n].
__global__ void gatePackSampleK(
    const half* __restrict__ Proj,
    const float* __restrict__ mask,
    const int* __restrict__ ri, const int* __restrict__ ci,
    half* __restrict__ Us, half* __restrict__ Vs,
    int n, int Ms, bool outgoing) {
  // 1 thread handles 4 consecutive channels (uint2 read from Proj).
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int totalRows = 2 * Ms * n;
  const size_t rowId = tid >> 5;  // 128 / 4 = 32 threads per row
  if (rowId >= (size_t)totalRows) return;
  const int cg = (int)(tid & 31);
  const int c0 = cg << 2;
  const bool isB = (rowId >= (size_t)Ms * n);
  const size_t loc = isB ? (rowId - (size_t)Ms * n) : rowId;
  const int r = (int)(loc / n);
  const int k = (int)(loc - (size_t)r * n);
  const int tok = isB ? ci[r] : ri[r];
  const size_t pIdx = outgoing ? ((size_t)tok * n + k) : ((size_t)k * n + tok);
  const float mv = mask ? __ldg(mask + pIdx) : 1.f;
  const half* pRow = Proj + rowId * 512;
  const size_t stride = (size_t)Ms * n;
  half* dst = (isB ? Vs : Us) + loc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int c = c0 + i;
    int colOff = isB ? (2 * c + 1) : (2 * c);
    float p = __half2float(pRow[colOff]);
    float g = __half2float(pRow[256 + colOff]);
    dst[(size_t)c * stride] = __float2half_rn(p * sigmH(g) * mv);
  }
}

// Kernel 2a: Pre-weight Ps -> PsW[128, S] and compute pw[S], pMu[128], wc[128] on GPU (replaces serial loops!).
__global__ void triCurWeightsK(
    const float* __restrict__ Ps, const float* __restrict__ cnScale, const half* __restrict__ Wout,
    int S, float wCs, float wWo, float wSd, float wMu, float pInv,
    float* __restrict__ PsW, float* __restrict__ pw, float* __restrict__ pMu, float* __restrict__ wc, int* __restrict__ bad) {
  __shared__ float sPw[MAX_S], sMu[128], sSd[128], sWo[128];
  const int tid = threadIdx.x;
  if (tid == 0) *bad = 0;
  __syncthreads();
  for (int s = tid; s < S; s += 256) {
    float sum = 0.f, ss = 0.f;
    for (int c = 0; c < 128; ++c) {
      float v = Ps[(size_t)c * S + s];
      if (!isfinite(v)) atomicExch(bad, 1);
      sum += v;
    }
    float mu = sum * (1.f / 128.f);
    for (int c = 0; c < 128; ++c) { float d = Ps[(size_t)c * S + s] - mu; ss += d * d; }
    sPw[s] = sqrtf(ss * (1.f / 128.f) + 1e-5f);
  }
  if (tid < 128) {
    float sum = 0.f, ss = 0.f;
    const float* pc = Ps + (size_t)tid * S;
    for (int s = 0; s < S; ++s) sum += pc[s];
    float mu = sum / fmaxf((float)S, 1.f);
    for (int s = 0; s < S; ++s) { float d = pc[s] - mu; ss += d * d; }
    sMu[tid] = mu;
    sSd[tid] = sqrtf(ss / fmaxf((float)S, 1.f));
    float wn = 0.f;
    const half* wr = Wout + (size_t)tid * 128;
    for (int o = 0; o < 128; ++o) { float v = __half2float(wr[o]); wn += v * v; }
    sWo[tid] = sqrtf(wn);
  }
  __syncthreads();
  if (*bad) {
    for (size_t e = tid; e < (size_t)128 * S; e += 256) PsW[e] = 0.f;
    return;
  }
  if (tid == 0) {
    float m = 0.f;
    for (int s = 0; s < S; ++s) m += sPw[s];
    m = m / fmaxf((float)S, 1.f) + 1e-6f;
    float pm = 0.f;
    for (int s = 0; s < S; ++s) {
      float r = fminf(10.f, fmaxf(0.1f, sPw[s] / m));
      float w = powf(r, -pInv);
      sPw[s] = w; pm += w;
    }
    float invPm = (float)S / fmaxf(pm, 1e-6f);
    for (int s = 0; s < S; ++s) sPw[s] *= invPm;

    float mCs = 0.f, mWo = 0.f, mSd = 0.f, mMu = 0.f;
    for (int c = 0; c < 128; ++c) {
      mCs += fmaxf(fabsf(cnScale[c]), 1e-6f);
      mWo += fmaxf(sWo[c], 1e-6f);
      mSd += sSd[c] + 1e-6f;
      mMu += fabsf(sMu[c]) + 1e-5f;
    }
    mCs *= (1.f / 128.f); mWo *= (1.f / 128.f); mSd *= (1.f / 128.f); mMu *= (1.f / 128.f);
    for (int c = 0; c < 128; ++c) {
      float w = powf(fmaxf(fabsf(cnScale[c]), 1e-6f) / mCs, wCs) *
                powf(fmaxf(sWo[c], 1e-6f) / mWo, wWo) *
                powf(fmaxf(sSd[c] / mSd, 1e-4f), wSd) *
                powf(fmaxf((fabsf(sMu[c]) + 1e-5f) / mMu, 1e-4f), wMu);
      sWo[c] = fminf(1e4f, fmaxf(1e-4f, w));
    }
  }
  __syncthreads();
  for (int s = tid; s < S; s += 256) pw[s] = sPw[s];
  if (tid < 128) { pMu[tid] = sMu[tid]; wc[tid] = sWo[tid]; }
  for (size_t e = tid; e < (size_t)128 * S; e += 256) {
    int c = (int)(e / S), s = (int)(e - (size_t)c * S);
    PsW[e] = Ps[e] * sPw[s];
  }
}

// Kernel 2b: Fast Pivoted-Cholesky + Cholesky Solve consuming cuBLAS-built raw Gram Graw[128,128] = PsW @ PsW^T!
__global__ void __launch_bounds__(256, 1) triCurSelectFastK(
    const float* __restrict__ Graw,       // [128, 128] = PsW @ PsW^T (built by cuBLAS in 0.02 ms!)
    const float* __restrict__ PsW,        // [128, S]
    const float* __restrict__ pw,         // [S]
    const float* __restrict__ pMu,        // [128]
    const float* __restrict__ wc,         // [128]
    const int* __restrict__ badIn,
    int S, int fixedK, float tauRes, int recMode, float ridge, float shrink,
    int* __restrict__ chIdx, half* __restrict__ Wrec, float* __restrict__ brec, int* __restrict__ dK) {
  extern __shared__ float smem[];
  float* G      = smem;                           // [128 * 128] = 65,536 B
  float* aux    = smem + 128 * 128;
  float* diag0  = aux;                            // [128]
  int*   sel    = (int*)(aux + 128);              // [128]
  int*   used   = sel + 128;                      // [128]
  float* sol    = aux + 384;                      // [128]
  float* pDotW  = aux + 512;                      // [128] = sum_s PsW[c,s] * pw[s]
  float* rhsBuf = aux + 640;                      // [32 * 113] = 14,464 B (0 B stack!)
  const int tid = threadIdx.x;
  __shared__ int sBad, sK, sPivot;
  __shared__ float sPv, sWw;
  if (tid == 0) { sBad = *badIn; sK = 128; }
  __syncthreads();
  if (sBad) { if (tid == 0) dK[0] = 128; return; }

  if (tid < 128) {
    used[tid] = 0;
    float dw = 0.f;
    const float* pc = PsW + (size_t)tid * S;
    for (int s = 0; s < S; ++s) dw = fmaf(pc[s], pw[s], dw);
    pDotW[tid] = dw;
  }
  if (tid == 0) {
    float ww = 0.f;
    for (int s = 0; s < S; ++s) ww = fmaf(pw[s], pw[s], ww);
    sWw = ww;
  }
  for (int idx = tid; idx < 128 * 128; idx += 256) {
    int i = idx >> 7, j = idx & 127;
    G[idx] = Graw[idx] * wc[i] * wc[j];
  }
  __syncthreads();
  if (tid < 128) diag0[tid] = fmaxf(G[tid * 128 + tid], 0.f);
  __syncthreads();

  float totTr = 0.f;
  for (int c = 0; c < 128; ++c) totTr += diag0[c];
  totTr = fmaxf(totTr, 1e-12f);

  const int kCap = (fixedK > 0) ? min(MAX_K, fixedK) : MAX_K;
  for (int step = 0; step < kCap; ++step) {
    if (tid == 0) {
      int best = 0; float bv = -1.f;
      for (int c = 0; c < 128; ++c) if (!used[c]) { float dv = G[c * 128 + c]; if (dv > bv) { bv = dv; best = c; } }
      sel[step] = best; used[best] = 1; sPivot = best; sPv = bv;
    }
    __syncthreads();
    const int piv = sPivot; const float pv = sPv;
    if (pv > 1e-14f) {
      const float invPv = 1.f / pv;
      if (tid < 128) sol[tid] = G[tid * 128 + piv];
      __syncthreads();
      for (int idx = tid; idx < 128 * 128; idx += 256) {
        int i = idx >> 7, j = idx & 127;
        G[idx] -= sol[i] * sol[j] * invPv;
      }
    }
    __syncthreads();
    if (fixedK == 0 && ((step + 1) & 15) == 0) {
      if (tid == 0) {
        float rem = 0.f;
        for (int c = 0; c < 128; ++c) if (G[c * 128 + c] > 0.f) rem += G[c * 128 + c];
        if (sqrtf(fmaxf(0.f, rem / totTr)) <= tauRes) sK = step + 1;
      }
      __syncthreads();
      if (sK <= MAX_K) break;
    }
  }
  if (tid == 0) {
    if (fixedK > 0) sK = kCap;
    else if (sK > MAX_K) {
      float rem = 0.f;
      for (int c = 0; c < 128; ++c) if (G[c * 128 + c] > 0.f) rem += G[c * 128 + c];
      if (sqrtf(fmaxf(0.f, rem / totTr)) <= tauRes) sK = MAX_K;
    }
  }
  __syncthreads();
  const int K = sK;
  if (tid == 0) dK[0] = K;
  if (K >= 128) return;
  if (tid < K) chIdx[tid] = sel[tid];

  if (recMode == 3 || recMode == 4) {
    for (int idx = tid; idx < 128 * 128; idx += 256) Wrec[idx] = __float2half(0.f);
    if (tid < 128) brec[tid] = (recMode == 4) ? pMu[tid] : 0.f;
    __syncthreads();
    if (tid < K) { int c = sel[tid]; Wrec[c * 128 + tid] = __float2half(1.f); brec[c] = 0.f; }
    return;
  }

  // Build GX[(K+1),(K+1)] straight from cuBLAS-precomputed Graw[128,128] + pDotW[128] (ZERO S-loops!!)!
  const int Kp1 = K + 1;
  for (int idx = tid; idx < Kp1 * Kp1; idx += 256) {
    int i = idx / Kp1, j = idx - i * Kp1;
    if (j < i) continue;
    float v = (i < K && j < K) ? Graw[sel[i] * 128 + sel[j]] :
              (i < K && j == K) ? pDotW[sel[i]] : sWw;
    G[i * Kp1 + j] = v; G[j * Kp1 + i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    float tr = 0.f;
    for (int i = 0; i < K; ++i) tr += G[i * Kp1 + i];
    float reg = ridge * (tr / fmaxf((float)K, 1.f) + 1e-6f);
    for (int i = 0; i < K; ++i) G[i * Kp1 + i] += reg;
    G[K * Kp1 + K] += 1e-6f;
  }
  __syncthreads();
  for (int i = 0; i < Kp1; ++i) {
    if (tid == 0) {
      float sum = G[i * Kp1 + i];
      for (int k = 0; k < i; ++k) { float l = G[i * Kp1 + k]; sum -= l * l; }
      if (!(sum > 0.f) || !isfinite(sum)) { sBad = 1; sol[0] = 0.f; }
      else { float d = sqrtf(sum); G[i * Kp1 + i] = d; sol[0] = 1.f / d; }
    }
    __syncthreads();
    if (sBad) { if (tid == 0) dK[0] = 128; return; }
    const float invd = sol[0];
    for (int j = i + 1 + tid; j < Kp1; j += 256) {
      float s2 = G[j * Kp1 + i];
      for (int k = 0; k < i; ++k) s2 -= G[j * Kp1 + k] * G[i * Kp1 + k];
      G[j * Kp1 + i] = s2 * invd;
    }
    __syncthreads();
  }

  // Solve for ALL 128 channels straight from Graw[c, sel[i]] + pDotW[c] (ZERO S-loops — 100x faster!!)!
  for (int cBase = 0; cBase < 128; cBase += 32) {
    for (int e = tid; e < 32 * Kp1; e += 256) {
      int lc = e / Kp1, i = e - lc * Kp1;
      int c = cBase + lc;
      if (used[c]) continue;
      rhsBuf[lc * 113 + i] = (i < K) ? Graw[c * 128 + sel[i]] : pDotW[c];
    }
    __syncthreads();
    if (tid < 32) {
      const int c = cBase + tid;
      if (used[c]) {
        int mHit = 0;
        for (int m = 0; m < K; ++m) if (sel[m] == c) { mHit = m; break; }
        for (int m = 0; m < 128; ++m) Wrec[c * 128 + m] = __float2half((m == mHit) ? 1.f : 0.f);
        brec[c] = 0.f;
      } else {
        float* rhs = rhsBuf + tid * 113;
        for (int i = 0; i < Kp1; ++i) {
          float s0 = rhs[i];
          for (int k = 0; k < i; ++k) s0 -= G[i * Kp1 + k] * rhs[k];
          rhs[i] = s0 / G[i * Kp1 + i];
        }
        for (int i = Kp1 - 1; i >= 0; --i) {
          float s0 = rhs[i];
          for (int k = i + 1; k < Kp1; ++k) s0 -= G[k * Kp1 + i] * rhs[k];
          rhs[i] = s0 / G[i * Kp1 + i];
        }
        float ok = 1.f;
        for (int i = 0; i < Kp1; ++i) if (!isfinite(rhs[i])) ok = 0.f;
        if (ok > 0.f) {
          float b = rhs[K];
          if (shrink > 0.f) {
            float s1 = 1.f - shrink;
            for (int m = 0; m < K; ++m) rhs[m] *= s1;
            b = b + shrink * (pMu[c] - b);
          }
          for (int m = 0; m < K; ++m) Wrec[c * 128 + m] = __float2half_rn(rhs[m]);
          for (int m = K; m < 128; ++m) Wrec[c * 128 + m] = __float2half(0.f);
          brec[c] = b;
        } else {
          atomicExch(&sBad, 1);
        }
      }
    }
    __syncthreads();
  }
  if (sBad && tid == 0) dK[0] = 128;
}

// Legacy kernel kept disabled to minimize diff; triCurSelectFastK replaces it.
#if 0
__global__ void __launch_bounds__(256, 1) triCurSelectK(
    const float* __restrict__ Ps,         // [128, S] (already scaled by alpha * abScale!)
    const float* __restrict__ cnScale,    // [128]
    const half* __restrict__ Wout,        // [128, 128] row-major
    int S, int fixedK, float tauRes, int recMode,
    float wCs, float wWo, float wSd, float wMu, float pInv, float ridge, float shrink,
    int* __restrict__ chIdx,              // [128]
    half* __restrict__ Wrec,              // [128, 112] padded stride 128 -> row c, col m at c*128+m
    float* __restrict__ brec,             // [128]
    int* __restrict__ dK) {
  extern __shared__ float smem[];
  float* G   = smem;                      // [128 * 128] = 65536 B (reused for GX!)
  float* aux = smem + 128 * 128;          // misc scratch (~8 KB)
  float* pMu   = aux;                     // [128]
  float* pStd  = aux + 128;               // [128]
  float* wc    = aux + 256;               // [128]
  float* diag0 = aux + 384;               // [128]
  int*   sel   = (int*)(aux + 512);       // [128]
  int*   used  = sel + 128;               // [128]
  float* pw    = aux + 768;               // [MAX_S] (<= 1024 floats = 4 KB)
  float* sol   = aux + 768 + MAX_S;       // [128]
  // Note: reuse rhs in dynamic SMEM (128 * 113 * 4 B = 57,856 B? No, only store K+1 per thread -> 113 floats per thread in warp?
  // Wait: use 256-thread warp-collaborative solve OR keep 128*113? At 128 threads, 128*113 is 56 KB, fits ONLY if separate!
  // Instead, store 1 float/channel x 128 = 512 B? Wait: we have 28 KB spare -> 16 KB buffer for 32 threads at a time -> 0 B stack!
  float* rhsBuf = aux + 768 + MAX_S + 128;  // [32 * 113] = 14,464 B (total dynamic SMEM = 88,576 B <= 96 KB Volta!)

  const int tid = threadIdx.x;
  __shared__ int sBad, sK;
  if (tid == 0) { sBad = 0; sK = 128; }
  __syncthreads();

  // 1. Pairwise inv_std weights pw[s] (computed directly from Ps[:, s]).
  for (int s = tid; s < S; s += 256) {
    float sum = 0.f, ss = 0.f;
    for (int c = 0; c < 128; ++c) {
      float v = Ps[(size_t)c * S + s];
      if (!isfinite(v)) atomicExch(&sBad, 1);
      sum += v;
    }
    float mu = sum * (1.f / 128.f);
    for (int c = 0; c < 128; ++c) {
      float d = Ps[(size_t)c * S + s] - mu;
      ss += d * d;
    }
    pw[s] = sqrtf(ss * (1.f / 128.f) + 1e-5f);
  }
  __syncthreads();
  if (sBad) { if (tid == 0) dK[0] = 128; return; }

  // Approximate median with mean for zero-sort speed (same monotonicity on pw).
  if (tid == 0) {
    float m = 0.f;
    for (int s = 0; s < S; ++s) m += pw[s];
    m = m / fmaxf((float)S, 1.f) + 1e-6f;
    float pm = 0.f;
    for (int s = 0; s < S; ++s) {
      float r = fminf(10.f, fmaxf(0.1f, pw[s] / m));
      float w = powf(r, -pInv);
      pw[s] = w;
      pm += w;
    }
    float invPm = (float)S / fmaxf(pm, 1e-6f);
    for (int s = 0; s < S; ++s) pw[s] *= invPm;
  }

  // 2. Per-channel descriptors: mean, std, |cScale|, ||Wout[c]||.
  if (tid < 128) {
    float sum = 0.f, ss = 0.f;
    for (int s = 0; s < S; ++s) sum += Ps[(size_t)tid * S + s];
    float mu = sum / fmaxf((float)S, 1.f);
    for (int s = 0; s < S; ++s) {
      float d = Ps[(size_t)tid * S + s] - mu;
      ss += d * d;
    }
    pMu[tid] = mu;
    pStd[tid] = sqrtf(ss / fmaxf((float)S, 1.f));
    float wn = 0.f;
    const half* wr = Wout + (size_t)tid * 128;
    for (int o = 0; o < 128; ++o) { float v = __half2float(wr[o]); wn += v * v; }
    wc[tid] = sqrtf(wn);
    used[tid] = 0;
  }
  __syncthreads();

  if (tid == 0) {
    float mCs = 0.f, mWo = 0.f, mSd = 0.f, mMu = 0.f;
    for (int c = 0; c < 128; ++c) {
      mCs += fmaxf(fabsf(cnScale[c]), 1e-6f);
      mWo += fmaxf(wc[c], 1e-6f);
      mSd += pStd[c] + 1e-6f;
      mMu += fabsf(pMu[c]) + 1e-5f;
    }
    mCs *= (1.f / 128.f); mWo *= (1.f / 128.f); mSd *= (1.f / 128.f); mMu *= (1.f / 128.f);
    for (int c = 0; c < 128; ++c) {
      float rCs = fmaxf(fabsf(cnScale[c]), 1e-6f) / mCs;
      float rWo = fmaxf(wc[c], 1e-6f) / mWo;
      float rSd = fmaxf(pStd[c] / mSd, 1e-4f);
      float rMu = fmaxf((fabsf(pMu[c]) + 1e-5f) / mMu, 1e-4f);
      float w = powf(rCs, wCs) * powf(rWo, wWo) * powf(rSd, wSd) * powf(rMu, wMu);
      wc[c] = fminf(1e4f, fmaxf(1e-4f, w));
    }
  }
  __syncthreads();

  // 3. Build weighted raw Gram matrix G[128, 128] using fast warp-tiled loop (128x128 upper tri,
  //    4-way unrolled s-loop + __restrict__ loads from L1/SMEM).
  //    NOTE: Better yet, PsPw[128, S] fits in L2 -> use simple cuBLAS sgemm in caller if S>=256!
  //    For single-CTA fallback, keep exact parallel upper-tri loop.
  for (int idx = tid; idx < 128 * 128; idx += 256) {
    int i = idx >> 7, j = idx & 127;
    if (j < i) continue;
    float acc = 0.f;
    const float* pi = Ps + (size_t)i * S;
    const float* pj = Ps + (size_t)j * S;
    int s = 0;
    for (; s + 3 < S; s += 4) {
      float w0 = pw[s], w1 = pw[s + 1], w2 = pw[s + 2], w3 = pw[s + 3];
      acc = fmaf(pi[s] * w0, pj[s] * w0, acc);
      acc = fmaf(pi[s + 1] * w1, pj[s + 1] * w1, acc);
      acc = fmaf(pi[s + 2] * w2, pj[s + 2] * w2, acc);
      acc = fmaf(pi[s + 3] * w3, pj[s + 3] * w3, acc);
    }
    for (; s < S; ++s) {
      float w = pw[s];
      acc = fmaf(pi[s] * w, pj[s] * w, acc);
    }
    float v = acc * wc[i] * wc[j];
    G[i * 128 + j] = v;
    G[j * 128 + i] = v;
  }
  __syncthreads();

  if (tid < 128) diag0[tid] = fmaxf(G[tid * 128 + tid], 0.f);
  __syncthreads();

  // 4. Greedy Pivoted-Cholesky on G (updates in-place!).
  float totTr = 0.f;
  for (int c = 0; c < 128; ++c) totTr += diag0[c];
  totTr = fmaxf(totTr, 1e-12f);

  const int kCap = (fixedK > 0) ? min(MAX_K, fixedK) : MAX_K;
  __shared__ int sPivot;
  __shared__ float sPv;
  for (int step = 0; step < kCap; ++step) {
    if (tid == 0) {
      int best = -1;
      float bv = -1.f;
      for (int c = 0; c < 128; ++c) {
        if (!used[c]) {
          float dv = G[c * 128 + c];
          if (dv > bv) { bv = dv; best = c; }
        }
      }
      if (best < 0) best = 0;
      sel[step] = best;
      used[best] = 1;
      sPivot = best;
      sPv = bv;
    }
    __syncthreads();
    const int piv = sPivot;
    const float pv = sPv;
    if (pv > 1e-14f) {
      const float invPv = 1.f / pv;
      // Copy pivot column to sol[0..127] first to avoid read/write race.
      if (tid < 128) sol[tid] = G[tid * 128 + piv];
      __syncthreads();
      for (int idx = tid; idx < 128 * 128; idx += 256) {
        int i = idx >> 7, j = idx & 127;
        G[idx] -= sol[i] * sol[j] * invPv;
      }
    }
    __syncthreads();
    if (fixedK == 0 && ((step + 1) & 15) == 0) {
      if (tid == 0) {
        float rem = 0.f;
        for (int c = 0; c < 128; ++c) if (G[c * 128 + c] > 0.f) rem += G[c * 128 + c];
        float est = sqrtf(fmaxf(0.f, rem / totTr));
        if (est <= tauRes) sK = step + 1;
      }
      __syncthreads();
      if (sK <= MAX_K) break;
    }
  }
  if (tid == 0) {
    if (fixedK > 0) sK = kCap;
    else if (sK > MAX_K) {
      float rem = 0.f;
      for (int c = 0; c < 128; ++c) if (G[c * 128 + c] > 0.f) rem += G[c * 128 + c];
      float est = sqrtf(fmaxf(0.f, rem / totTr));
      if (est <= tauRes) sK = MAX_K;
    }
  }
  __syncthreads();
  const int K = sK;
  if (tid == 0) dK[0] = K;
  if (K >= 128) return;
  if (tid < K) chIdx[tid] = sel[tid];

  // 5. ZERO / MEAN fast paths.
  if (recMode == 3 || recMode == 4) {
    for (int idx = tid; idx < 128 * 128; idx += 256) Wrec[idx] = __float2half(0.f);
    if (tid < 128) brec[tid] = (recMode == 4) ? pMu[tid] : 0.f;
    __syncthreads();
    if (tid < K) {
      int c = sel[tid];
      Wrec[c * 128 + tid] = __float2half(1.f);
      brec[c] = 0.f;
    }
    return;
  }

  // 6. Regularized Ridge CUR solve in SMEM: X = [Ps[sel] * pw; pw] (size Kp1 x S).
  const int Kp1 = K + 1;
  // Build GX = X @ X^T [Kp1, Kp1] in G[] (stride Kp1).
  for (int idx = tid; idx < Kp1 * Kp1; idx += 256) {
    int i = idx / Kp1, j = idx - i * Kp1;
    if (j < i) continue;
    float acc = 0.f;
    if (i < K && j < K) {
      const float* pi = Ps + (size_t)sel[i] * S;
      const float* pj = Ps + (size_t)sel[j] * S;
      for (int s = 0; s < S; ++s) { float w = pw[s]; acc += (pi[s] * w) * (pj[s] * w); }
    } else if (i < K && j == K) {
      const float* pi = Ps + (size_t)sel[i] * S;
      for (int s = 0; s < S; ++s) { float w = pw[s]; acc += pi[s] * w * w; }
    } else {
      for (int s = 0; s < S; ++s) { float w = pw[s]; acc += w * w; }
    }
    G[i * Kp1 + j] = acc;
    G[j * Kp1 + i] = acc;
  }
  __syncthreads();
  if (tid == 0) {
    float tr = 0.f;
    for (int i = 0; i < K; ++i) tr += G[i * Kp1 + i];
    float reg = ridge * (tr / fmaxf((float)K, 1.f) + 1e-6f);
    for (int i = 0; i < K; ++i) G[i * Kp1 + i] += reg;
    G[K * Kp1 + K] += 1e-6f;
  }
  __syncthreads();
  // Parallel in-place Cholesky factorization L L^T = GX (256 threads!).
  for (int i = 0; i < Kp1; ++i) {
    if (tid == 0) {
      float sum = G[i * Kp1 + i];
      for (int k = 0; k < i; ++k) { float l = G[i * Kp1 + k]; sum -= l * l; }
      if (!(sum > 0.f) || !isfinite(sum)) { sBad = 1; sol[0] = 0.f; }
      else { float d = sqrtf(sum); G[i * Kp1 + i] = d; sol[0] = 1.f / d; }
    }
    __syncthreads();
    if (sBad) { if (tid == 0) dK[0] = 128; return; }
    const float invd = sol[0];
    for (int j = i + 1 + tid; j < Kp1; j += 256) {
      float s2 = G[j * Kp1 + i];
      for (int k = 0; k < i; ++k) s2 -= G[j * Kp1 + k] * G[i * Kp1 + k];
      G[j * Kp1 + i] = s2 * invd;
    }
    __syncthreads();
  }

  // Parallel solve for ALL 128 channels (1 warp per channel batch -> compute RHS across 256 threads in parallel!).
  // Batch 32 channels at a time using rhsBuf[32 * 113] -> strict 0 B stack!
  for (int cBase = 0; cBase < 128; cBase += 32) {
    // 1. Compute all 32 * Kp1 RHS entries in parallel across 256 threads!
    for (int e = tid; e < 32 * Kp1; e += 256) {
      int lc = e / Kp1, i = e - lc * Kp1;
      int c = cBase + lc;
      if (used[c]) continue;
      const float* pc = Ps + (size_t)c * S;
      float acc = 0.f;
      if (i < K) {
        const float* pi = Ps + (size_t)sel[i] * S;
        for (int s = 0; s < S; ++s) { float w = pw[s]; acc += (pc[s] * w) * (pi[s] * w); }
      } else {
        for (int s = 0; s < S; ++s) { float w = pw[s]; acc += pc[s] * w * w; }
      }
      rhsBuf[lc * 113 + i] = acc;
    }
    __syncthreads();
    if (tid < 32) {
      const int c = cBase + tid;
      if (used[c]) {
        int mHit = 0;
        for (int m = 0; m < K; ++m) if (sel[m] == c) { mHit = m; break; }
        for (int m = 0; m < 128; ++m) Wrec[c * 128 + m] = __float2half((m == mHit) ? 1.f : 0.f);
        brec[c] = 0.f;
      } else {
        float* rhs = rhsBuf + tid * 113;
        for (int i = 0; i < Kp1; ++i) {
          float s0 = rhs[i];
          for (int k = 0; k < i; ++k) s0 -= G[i * Kp1 + k] * rhs[k];
          rhs[i] = s0 / G[i * Kp1 + i];
        }
        for (int i = Kp1 - 1; i >= 0; --i) {
          float s0 = rhs[i];
          for (int k = i + 1; k < Kp1; ++k) s0 -= G[k * Kp1 + i] * rhs[k];
          rhs[i] = s0 / G[i * Kp1 + i];
        }
        float ok = 1.f;
        for (int i = 0; i < Kp1; ++i) if (!isfinite(rhs[i])) ok = 0.f;
        if (ok > 0.f) {
          float b = rhs[K];
          if (shrink > 0.f) {
            float s1 = 1.f - shrink;
            for (int m = 0; m < K; ++m) rhs[m] *= s1;
            b = b + shrink * (pMu[c] - b);
          }
          for (int m = 0; m < K; ++m) Wrec[c * 128 + m] = __float2half_rn(rhs[m]);
          for (int m = K; m < 128; ++m) Wrec[c * 128 + m] = __float2half(0.f);
          brec[c] = b;
        } else {
          atomicExch(&sBad, 1);
        }
      }
    }
    __syncthreads();
  }
  if (sBad && tid == 0) dK[0] = 128;
}
#endif

// Kernel 2d: Pre-pack active K channel pairs of Wpg[128,512] into XOR-swizzled
// WpgP[K/16, 2, 32, 128] (fits in L2!), turning triInCurK's scattered half2 gathers
// into 4 coalesced uint4 loads/thread with zero inner sCh barrier!
__global__ void packWpgK(
    const half* __restrict__ Wpg, const int* __restrict__ chIdx,
    half* __restrict__ WpgP, int K) {
  const int j = blockIdx.x;
  if (j >= (K >> 4)) return;
  half* d0 = WpgP + (size_t)j * (2 * 32 * C_DIM);
  half* d1 = d0 + 32 * C_DIM;
  for (int e = threadIdx.x; e < 16 * C_DIM; e += blockDim.x) {
    int k = e >> 4, ch = e & 15;
    int c0 = 2 * ch, c1 = c0 + 1;
    int wCol = 2 * chIdx[j * 16 + ch];
    half2 hp = *reinterpret_cast<const half2*>(Wpg + (size_t)k * 512 + wCol);
    half2 hg = *reinterpret_cast<const half2*>(Wpg + (size_t)k * 512 + 256 + wCol);
    int k0 = k ^ ((c0 & 7) << 3);
    int k1 = k ^ ((c1 & 7) << 3);
    d0[c0 * C_DIM + k0] = hp.x;
    d0[c1 * C_DIM + k1] = hp.y;
    d1[c0 * C_DIM + k0] = hg.x;
    d1[c1 * C_DIM + k1] = hg.y;
  }
}

// Kernel 3: Volta m8n8k4 triInCurK<128, 8> — computes ONLY K CUR-selected channels of a, b + full t2!
template <bool BF16>
__global__ void __launch_bounds__(256) triInCurK(
    const void* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ WpgP, const half* __restrict__ Wg,
    int K,
    half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2,
    int n, int np, size_t cs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const size_t pp = (size_t)np * np;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
    return (i < (unsigned)n && j < (unsigned)n) ? ((size_t)i * n + j) : SIZE_MAX;
  };
  constexpr int R = 128, NTH = 256, LDT = R + 8;
  // Persistent SMEM layout: Xs[128][136] (34.8 KB), W0[32][128] (8 KB), W1[32][128] (8 KB).
  // Wait: put W0/W1 in [32][128] with 128-stride? Use XOR chunk-swizzle (ch&7)<<3 to kill 16-way bank conflicts!
  extern __shared__ __align__(16) unsigned char rawSmemIn[];
  half* Xs = reinterpret_cast<half*>(rawSmemIn);                  // [128][136] = 34,816 B
  half* W0 = Xs + R * LDX;                                        // [32][128]  =  8,192 B
  half* W1 = W0 + 32 * C_DIM;                                     // [32][128]  =  8,192 B
  half* Ta = Xs;
  half* Tb = Xs + 16 * LDT;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;

  // 1. LayerNorm 128 rows (4 rows/warp -> 16 rows/warp? R=128, 8 warps = 16 rows/warp).
  for (int r = warp; r < R; r += 8) {
    lnRow128<BF16>(pair, pairOf(row0 + r), lnScale, lnOffset, Xs + r * LDX, lane);
  }
  __syncthreads();

  // 2. Load A fragments into registers (m8n8k4 layout: 2 regs per 4-k group).
  uint32_t xa[C_DIM / 4][2];
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const half* ar = Xs + (warp * 16 + arow) * LDX;
#pragma unroll
  for (int kb = 0; kb < C_DIM / 4; ++kb) {
    const uint2 t = *reinterpret_cast<const uint2*>(ar + 4 * kb);
    xa[kb][0] = t.x; xa[kb][1] = t.y;
  }
  __syncthreads();

  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
  const float m0 = (pr0 != SIZE_MAX) ? (mask ? __ldg(mask + pr0) : 1.f) : 0.f;
  const float m1 = (pr1 != SIZE_MAX) ? (mask ? __ldg(mask + pr1) : 1.f) : 0.f;
  const int gr = (lane >> 2) & 3, tl = lane & 3, hi = lane >> 4;
  const int dRow0 = warp * 16 + ((gr & 1) ? 8 : 0) + (tl & 1) + (hi ? 4 : 0);
  const int dRow2 = dRow0 + 2;
  const size_t pd0 = pairOf(row0 + dRow0), pd2 = pairOf(row0 + dRow2);
  const float md0 = (pd0 != SIZE_MAX) ? (mask ? __ldg(mask + pd0) : 1.f) : 0.f;
  const float md2 = (pd2 != SIZE_MAX) ? (mask ? __ldg(mask + pd2) : 1.f) : 0.f;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  // Load A fragments with k-chunk XOR swizzle absent (Xs already padded LDX=136).
  const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int swb  = (brow & 7) << 3;
  const int kSteps = K >> 4;
  const int totalSteps = kSteps + 2;

  for (int j = 0; j < totalSteps; ++j) {
    const bool gating = (j >= kSteps);
    if (!gating) {
      const uint4* src = reinterpret_cast<const uint4*>(WpgP + (size_t)j * (2 * 32 * C_DIM));
      uint4* dst = reinterpret_cast<uint4*>(W0);
#pragma unroll
      for (int e = threadIdx.x; e < (2 * 32 * C_DIM) / 8; e += NTH) {
        dst[e] = src[e];
      }
    } else {
      int gStep = j - kSteps;
      int colBase = gStep * 64;
      for (int e = threadIdx.x; e < 8 * C_DIM; e += NTH) {
        int k = e >> 3, cg = (e & 7) << 2;
        uint2 vp = *reinterpret_cast<const uint2*>(Wg + (size_t)k * 128 + colBase + cg);
        uint2 vq = *reinterpret_cast<const uint2*>(Wg + (size_t)k * 128 + colBase + 32 + cg);
        const half* hp = reinterpret_cast<const half*>(&vp);
        const half* hq = reinterpret_cast<const half*>(&vq);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int cc = cg + i;
          int kk = k ^ ((cc & 7) << 3);
          W0[cc * C_DIM + kk] = hp[i];
          W1[cc * C_DIM + kk] = hq[i];
        }
      }
    }
    __syncthreads();

    if (!gating) {
#pragma unroll
      for (int cb = 0; cb < 2; ++cb) {
        const half* r0 = W0 + (cb * 16 + brow) * C_DIM;
        const half* r1 = W1 + (cb * 16 + brow) * C_DIM;
        float d8[8] = {}, e8[8] = {};
#pragma unroll
        for (int kb = 0; kb < C_DIM / 4; ++kb) {
          const int kk = (4 * kb) ^ swb;
          const uint2 bp = *reinterpret_cast<const uint2*>(r0 + kk);
          const uint2 bq = *reinterpret_cast<const uint2*>(r1 + kk);
          mmaM8N8K4(d8, xa[kb][0], xa[kb][1], bp.x, bp.y);
          mmaM8N8K4(e8, xa[kb][0], xa[kb][1], bq.x, bq.y);
        }
        const int cc0 = cb * 16 + ((gr & 2) ? 8 : 0) + (tl & 2);
        const int chA = cc0 >> 1, chB = (cc0 + 4) >> 1;
        Ta[chA * LDT + dRow0] = __float2half_rn(d8[0] * sigmH(e8[0]) * md0);
        Tb[chA * LDT + dRow0] = __float2half_rn(d8[1] * sigmH(e8[1]) * md0);
        Ta[chA * LDT + dRow2] = __float2half_rn(d8[2] * sigmH(e8[2]) * md2);
        Tb[chA * LDT + dRow2] = __float2half_rn(d8[3] * sigmH(e8[3]) * md2);
        Ta[chB * LDT + dRow0] = __float2half_rn(d8[4] * sigmH(e8[4]) * md0);
        Tb[chB * LDT + dRow0] = __float2half_rn(d8[5] * sigmH(e8[5]) * md0);
        Ta[chB * LDT + dRow2] = __float2half_rn(d8[6] * sigmH(e8[6]) * md2);
        Tb[chB * LDT + dRow2] = __float2half_rn(d8[7] * sigmH(e8[7]) * md2);
      }
      __syncthreads();
      if (row0 + r8 < cs) {
        int ch = ch0;
        if (ch < 16) {
          size_t at = (size_t)(j * 16 + ch) * cs + row0 + r8;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
        }
      }
      __syncthreads();
    } else {
      int colBase = (j - kSteps) * 64;
      half* Ys = Xs + warp * 16 * LDX;
#pragma unroll
      for (int cb = 0; cb < 2; ++cb) {
        const half* r0 = W0 + (cb * 16 + brow) * C_DIM;
        const half* r1 = W1 + (cb * 16 + brow) * C_DIM;
        float d8[8] = {}, e8[8] = {};
#pragma unroll
        for (int kb = 0; kb < C_DIM / 4; ++kb) {
          const int kk = (4 * kb) ^ swb;
          const uint2 bp = *reinterpret_cast<const uint2*>(r0 + kk);
          const uint2 bq = *reinterpret_cast<const uint2*>(r1 + kk);
          mmaM8N8K4(d8, xa[kb][0], xa[kb][1], bp.x, bp.y);
          mmaM8N8K4(e8, xa[kb][0], xa[kb][1], bq.x, bq.y);
        }
        const int cc0 = cb * 16 + ((gr & 2) ? 8 : 0) + (tl & 2);
        const int r0l = dRow0 - warp * 16, r2l = dRow2 - warp * 16;
        *reinterpret_cast<half2*>(Ys + r0l * LDX + cc0)      = __floats2half2_rn(d8[0], d8[1]);
        *reinterpret_cast<half2*>(Ys + r0l * LDX + cc0 + 4)  = __floats2half2_rn(d8[4], d8[5]);
        *reinterpret_cast<half2*>(Ys + r0l * LDX + cc0 + 32) = __floats2half2_rn(e8[0], e8[1]);
        *reinterpret_cast<half2*>(Ys + r0l * LDX + cc0 + 36) = __floats2half2_rn(e8[4], e8[5]);
        *reinterpret_cast<half2*>(Ys + r2l * LDX + cc0)      = __floats2half2_rn(d8[2], d8[3]);
        *reinterpret_cast<half2*>(Ys + r2l * LDX + cc0 + 4)  = __floats2half2_rn(d8[6], d8[7]);
        *reinterpret_cast<half2*>(Ys + r2l * LDX + cc0 + 32) = __floats2half2_rn(e8[2], e8[3]);
        *reinterpret_cast<half2*>(Ys + r2l * LDX + cc0 + 36) = __floats2half2_rn(e8[6], e8[7]);
      }
      __syncwarp();
      // Coalesced 16-byte uint4 stores to t2 (32 threads x 16 bytes = 512 bytes = 4 rows x 64 halves!).
      {
        const int rb = lane >> 3, c8 = (lane & 7) << 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int rl = i * 4 + rb;
          size_t row = row0 + warp * 16 + rl;
          if (row < pp) *reinterpret_cast<uint4*>(t2 + row * C_DIM + colBase + c8) = *reinterpret_cast<const uint4*>(Ys + rl * LDX + c8);
        }
      }
      __syncthreads();
    }
  }
  (void)g; (void)tig; (void)lr0; (void)lr1; (void)pr0; (void)pr1; (void)m0; (void)m1;
#else
  (void)pair; (void)mask; (void)lnScale; (void)lnOffset; (void)WpgP; (void)Wg;
  (void)K; (void)a; (void)b; (void)t2; (void)n; (void)np; (void)cs;
#endif
}

// Kernel 5: triOutCurPK — loads ONLY K channels of P_act, reconstructs all 128 channels via W_rec+b_rec
// on Volta m8n8k4 TC, prefetches pair+t2 in parallel with compute, coalesced uint4 epilogue!
// Templated on KMAX in {64, 112} so K<=64 (~50% of calls!) shrinks SMEM & unrolls MMA completely.
template <bool BF16, int SCL, int KMAX>
__global__ void __launch_bounds__(256) triOutCurPK(
    const half* __restrict__ prod,         // [K, cs]
    const half* __restrict__ Wrec,         // [128, 128] row-major (cols 0..K-1 active)
    const float* __restrict__ brec,        // [128]
    int K,
    const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset,
    const half* __restrict__ Wout,         // [128, 128] row-major
    const half* __restrict__ t2,
    void* __restrict__ pair,
    int n, int np, size_t cs, unsigned* __restrict__ ovf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const size_t pp = (size_t)np * np;
  constexpr float divisor = (float)(1u << SCL);
  constexpr float kNormEps = 1e-5f / (divisor * divisor);
  constexpr int R = R_OUT, NTH = 256;

  extern __shared__ __align__(16) unsigned char rawSmemOut[];
  half* Ps = reinterpret_cast<half*>(rawSmemOut);                 // [R][KMAX]
  half* Xs = Ps + R * KMAX;                                       // [R][LDX]
  half* Ws = Xs + R * LDX;                                        // [128][128] (Wout^T)
  half* Wr = Ws + C_DIM * C_DIM;                                  // [128][KMAX] (Wrec resident!)
  __shared__ float Ns[2 * C_DIM];
  __shared__ float Bs[C_DIM];

  for (int c = threadIdx.x; c < C_DIM; c += NTH) {
    Ns[c] = cnScale[c];
    Ns[C_DIM + c] = cnOffset[c];
    Bs[c] = brec[c];
  }
  for (int e = threadIdx.x; e < C_DIM * C_DIM; e += NTH) {
    int inC = e >> 7, outC = e & 127;
    Ws[outC * C_DIM + inC] = Wout[e];
  }
  for (int e = threadIdx.x; e < C_DIM * (KMAX / 4); e += NTH) {
    int c = e / (KMAX / 4), m4 = (e - c * (KMAX / 4)) * 4;
    if (m4 < K) {
      *reinterpret_cast<uint2*>(Wr + c * KMAX + m4) = *reinterpret_cast<const uint2*>(Wrec + c * 128 + m4);
    } else {
      *reinterpret_cast<uint2*>(Wr + c * KMAX + m4) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  // 8 warps = 4 row-groups (16 rows each) x 2 col-halves (64 cols each -> 2x occupancy & 2x fewer MMAs/warp!)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wRow = warp >> 1, wCol = warp & 1;
  const int gr = (lane >> 2) & 3, tl = lane & 3, hi = lane >> 4;
  const int arow = ((gr & 1) ? 8 : 0) + tl + (hi ? 4 : 0);
  const int brow = ((gr & 2) ? 8 : 0) + tl + (hi ? 4 : 0);
  const int drow = ((gr & 1) ? 8 : 0) + (tl & 1) + (hi ? 4 : 0);
  const int c0_ep = wCol * 64 + ((lane & 7) << 3);  // 8 threads x 8 halves = 64 halves/row!
  const int rSub  = lane >> 3;                       // 4 rows/iter!
  const int epRow = wRow * 16;
  const int cbStart = wCol * 4;                      // 4 cb-blocks (64 cols) per warp!
  const size_t tiles = (pp + R - 1) / R;

  const auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
    return (i < (unsigned)n && j < (unsigned)n) ? ((size_t)i * n + j) : SIZE_MAX;
  };

  for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const size_t row0 = tile * R;
    // 1. Prefetch pair & t2 for THIS warp's 16x64 quadrant (ONLY 4 iterations instead of 8!).
    size_t pArr[4];
    uint4 gvArr[4];
    uint4 pvBf[4];
    float4 pf0[4], pf1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int rLocal = j * 4 + rSub;
      size_t qIdx = row0 + epRow + rLocal;
      size_t pIdx = pairOf(qIdx);
      pArr[j] = pIdx;
      if (pIdx != SIZE_MAX) {
        gvArr[j] = *reinterpret_cast<const uint4*>(t2 + qIdx * C_DIM + c0_ep);
        if constexpr (BF16) {
          pvBf[j] = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pair) + pIdx * C_DIM + c0_ep);
        } else {
          const float4* p0 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(pair) + pIdx * C_DIM + c0_ep);
          pf0[j] = p0[0]; pf1[j] = p0[1];
        }
      }
    }

    // 2. Load ONLY K channels of prod[K, R] across 256 threads!
    const int kBlocks = (K * (R / 8));
    for (int e = threadIdx.x; e < kBlocks; e += NTH) {
      int m = e / (R / 8), r8 = (e - m * (R / 8)) * 8;
      size_t rr = row0 + r8;
      uint4 v = (rr < cs) ? *reinterpret_cast<const uint4*>(prod + (size_t)m * cs + rr) : make_uint4(0u, 0u, 0u, 0u);
      const half* hv = reinterpret_cast<const half*>(&v);
#pragma unroll
      for (int i = 0; i < 8; ++i) Ps[(r8 + i) * KMAX + m] = hv[i];
    }
    __syncthreads();

    // 3. Reconstruct P_hat[64, 128] — each warp owns 16x64 (2 pairs of cb blocks!) with 2x ILP!
    {
      const half* paRow = Ps + (epRow + arow) * KMAX;
      const int rr0 = epRow + drow;
#pragma unroll
      for (int cbi = 0; cbi < 4; cbi += 2) {
        int cb = cbStart + cbi;
        const half* wb0 = Wr + ((cb + 0) * 16 + brow) * KMAX;
        const half* wb1 = Wr + ((cb + 1) * 16 + brow) * KMAX;
        float d0[8] = {}, d1[8] = {};
#pragma unroll
        for (int kb = 0; kb < KMAX / 4; ++kb) {
          if (kb * 4 >= K) break;
          const uint2 av  = *reinterpret_cast<const uint2*>(paRow + 4 * kb);
          const uint2 bv0 = *reinterpret_cast<const uint2*>(wb0 + 4 * kb);
          const uint2 bv1 = *reinterpret_cast<const uint2*>(wb1 + 4 * kb);
          mmaM8N8K4(d0, av.x, av.y, bv0.x, bv0.y);
          mmaM8N8K4(d1, av.x, av.y, bv1.x, bv1.y);
        }
        const int ccA = (cb + 0) * 16 + ((gr & 2) ? 8 : 0) + (tl & 2);
        const int ccB = ccA + 16;
        *reinterpret_cast<half2*>(Xs + rr0 * LDX + ccA)           = __floats2half2_rn(d0[0] + Bs[ccA],     d0[1] + Bs[ccA + 1]);
        *reinterpret_cast<half2*>(Xs + rr0 * LDX + ccA + 4)       = __floats2half2_rn(d0[4] + Bs[ccA + 4], d0[5] + Bs[ccA + 5]);
        *reinterpret_cast<half2*>(Xs + (rr0 + 2) * LDX + ccA)     = __floats2half2_rn(d0[2] + Bs[ccA],     d0[3] + Bs[ccA + 1]);
        *reinterpret_cast<half2*>(Xs + (rr0 + 2) * LDX + ccA + 4) = __floats2half2_rn(d0[6] + Bs[ccA + 4], d0[7] + Bs[ccA + 5]);
        *reinterpret_cast<half2*>(Xs + rr0 * LDX + ccB)           = __floats2half2_rn(d1[0] + Bs[ccB],     d1[1] + Bs[ccB + 1]);
        *reinterpret_cast<half2*>(Xs + rr0 * LDX + ccB + 4)       = __floats2half2_rn(d1[4] + Bs[ccB + 4], d1[5] + Bs[ccB + 5]);
        *reinterpret_cast<half2*>(Xs + (rr0 + 2) * LDX + ccB)     = __floats2half2_rn(d1[2] + Bs[ccB],     d1[3] + Bs[ccB + 1]);
        *reinterpret_cast<half2*>(Xs + (rr0 + 2) * LDX + ccB + 4) = __floats2half2_rn(d1[6] + Bs[ccB + 4], d1[7] + Bs[ccB + 5]);
      }
    }
    __syncthreads();

    // 4. Register-cached CenterNorm across all 128 channels (4 threads/row -> 32 cols/thread = 2x faster!).
    {
      const int r = threadIdx.x >> 2;
      const int cb = (threadIdx.x & 3) * 32;
      float sum = 0.f, ss = 0.f;
      uint2 raw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        raw[i] = *reinterpret_cast<const uint2*>(Xs + r * LDX + cb + i * 4);
        const half* h = reinterpret_cast<const half*>(&raw[i]);
        float v0 = __half2float(h[0]), v1 = __half2float(h[1]), v2 = __half2float(h[2]), v3 = __half2float(h[3]);
        sum += v0 + v1 + v2 + v3;
        ss  += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
      }
      sum += __shfl_xor_sync(~0u, sum, 1); sum += __shfl_xor_sync(~0u, sum, 2);
      ss  += __shfl_xor_sync(~0u, ss, 1);  ss  += __shfl_xor_sync(~0u, ss, 2);
      if (ovf && !(lane & 3) && (__float_as_uint(sum) & 0x7f800000u) == 0x7f800000u) atomicExch(ovf, 1u);
      float mean = sum * (1.f / 128.f);
      float inv = rsqrtf(fmaxf(ss * (1.f / 128.f) - mean * mean, 0.f) + kNormEps);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int c = cb + i * 4;
        const half* h = reinterpret_cast<const half*>(&raw[i]);
        half2 o0 = __floats2half2_rn((__half2float(h[0]) - mean) * inv * Ns[c] + Ns[C_DIM + c],
                                     (__half2float(h[1]) - mean) * inv * Ns[c + 1] + Ns[C_DIM + c + 1]);
        half2 o1 = __floats2half2_rn((__half2float(h[2]) - mean) * inv * Ns[c + 2] + Ns[C_DIM + c + 2],
                                     (__half2float(h[3]) - mean) * inv * Ns[c + 3] + Ns[C_DIM + c + 3]);
        uint2 ow; memcpy(&ow.x, &o0, 4); memcpy(&ow.y, &o1, 4);
        *reinterpret_cast<uint2*>(Xs + r * LDX + c) = ow;
      }
    }
    __syncthreads();

    // 5. Project Xs[64, 128] @ Wout[128, 128] — each warp owns 16x64 (2x fewer MMAs/warp)!
    uint32_t xa[C_DIM / 4][2];
    const half* ar = Xs + (epRow + arow) * LDX;
#pragma unroll
    for (int kb = 0; kb < C_DIM / 4; ++kb) {
      const uint2 t = *reinterpret_cast<const uint2*>(ar + 4 * kb);
      xa[kb][0] = t.x; xa[kb][1] = t.y;
    }
    __syncthreads();  // all warps must finish reading Xs before writing Ys=Xs!
    half* Ys = Xs + epRow * LDX;
#pragma unroll
    for (int cbi = 0; cbi < 4; cbi += 2) {
      int cb = cbStart + cbi;
      const half* b0 = Ws + ((cb + 0) * 16 + brow) * C_DIM;
      const half* b1 = Ws + ((cb + 1) * 16 + brow) * C_DIM;
      float d0[8] = {}, d1[8] = {};
#pragma unroll
      for (int kb = 0; kb < C_DIM / 4; ++kb) {
        const uint2 bv0 = *reinterpret_cast<const uint2*>(b0 + 4 * kb);
        const uint2 bv1 = *reinterpret_cast<const uint2*>(b1 + 4 * kb);
        mmaM8N8K4(d0, xa[kb][0], xa[kb][1], bv0.x, bv0.y);
        mmaM8N8K4(d1, xa[kb][0], xa[kb][1], bv1.x, bv1.y);
      }
      const int ccA = (cb + 0) * 16 + ((gr & 2) ? 8 : 0) + (tl & 2);
      const int ccB = ccA + 16;
      *reinterpret_cast<half2*>(Ys + drow * LDX + ccA)           = __floats2half2_rn(d0[0], d0[1]);
      *reinterpret_cast<half2*>(Ys + drow * LDX + ccA + 4)       = __floats2half2_rn(d0[4], d0[5]);
      *reinterpret_cast<half2*>(Ys + (drow + 2) * LDX + ccA)     = __floats2half2_rn(d0[2], d0[3]);
      *reinterpret_cast<half2*>(Ys + (drow + 2) * LDX + ccA + 4) = __floats2half2_rn(d0[6], d0[7]);
      *reinterpret_cast<half2*>(Ys + drow * LDX + ccB)           = __floats2half2_rn(d1[0], d1[1]);
      *reinterpret_cast<half2*>(Ys + drow * LDX + ccB + 4)       = __floats2half2_rn(d1[4], d1[5]);
      *reinterpret_cast<half2*>(Ys + (drow + 2) * LDX + ccB)     = __floats2half2_rn(d1[2], d1[3]);
      *reinterpret_cast<half2*>(Ys + (drow + 2) * LDX + ccB + 4) = __floats2half2_rn(d1[6], d1[7]);
    }
    __syncwarp();

    // 6. Coalesced 16-byte epilogue for THIS warp's 16x64 quadrant (4 iters!).
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      size_t pIdx = pArr[j];
      if (pIdx == SIZE_MAX) continue;
      int rLocal = j * 4 + rSub;
      uint4 yv = *reinterpret_cast<const uint4*>(Ys + rLocal * LDX + c0_ep);
      const half* yh = reinterpret_cast<const half*>(&yv);
      const half* gh = reinterpret_cast<const half*>(&gvArr[j]);
      if constexpr (BF16) {
        uint4 pv = pvBf[j];
        __nv_bfloat162* pb2 = reinterpret_cast<__nv_bfloat162*>(&pv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float2 pf = __bfloat1622float2(pb2[e]);
          pf.x += __half2float(yh[2 * e]) * sigmH(__half2float(gh[2 * e]));
          pf.y += __half2float(yh[2 * e + 1]) * sigmH(__half2float(gh[2 * e + 1]));
          pb2[e] = __floats2bfloat162_rn(pf.x, pf.y);
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + pIdx * C_DIM + c0_ep) = pv;
      } else {
        float4 a0 = pf0[j], a1 = pf1[j];
        a0.x += __half2float(yh[0]) * sigmH(__half2float(gh[0]));
        a0.y += __half2float(yh[1]) * sigmH(__half2float(gh[1]));
        a0.z += __half2float(yh[2]) * sigmH(__half2float(gh[2]));
        a0.w += __half2float(yh[3]) * sigmH(__half2float(gh[3]));
        a1.x += __half2float(yh[4]) * sigmH(__half2float(gh[4]));
        a1.y += __half2float(yh[5]) * sigmH(__half2float(gh[5]));
        a1.z += __half2float(yh[6]) * sigmH(__half2float(gh[6]));
        a1.w += __half2float(yh[7]) * sigmH(__half2float(gh[7]));
        float4* p0 = reinterpret_cast<float4*>(reinterpret_cast<float*>(pair) + pIdx * C_DIM + c0_ep);
        p0[0] = a0; p0[1] = a1;
      }
    }
    __syncthreads();
  }
#else
  (void)prod; (void)Wrec; (void)brec; (void)K; (void)cnScale; (void)cnOffset;
  (void)Wout; (void)t2; (void)pair; (void)n; (void)np; (void)cs; (void)ovf;
#endif
}

}  // namespace

bool ready() {
  static thread_local int cachedDev = -1;
  static thread_local bool cachedOk = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev == cachedDev) return cachedOk;
  cudaDeviceProp prop{};
  cudaFuncAttributes aSel{}, aIn{}, aOut32{}, aOut64{}, aOut112{};
  bool ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
             prop.major == 7 && prop.minor == 0 &&
             cudaFuncGetAttributes(&aSel, triCurSelectFastK) == cudaSuccess &&
             cudaFuncGetAttributes(&aIn, triInCurK<true>) == cudaSuccess &&
             cudaFuncGetAttributes(&aOut32, triOutCurPK<true, 6, 32>) == cudaSuccess &&
             cudaFuncGetAttributes(&aOut64, triOutCurPK<true, 6, 64>) == cudaSuccess &&
             cudaFuncGetAttributes(&aOut112, triOutCurPK<true, 6, 112>) == cudaSuccess &&
             aSel.ptxVersion >= 70 && aIn.ptxVersion >= 70 && aOut32.ptxVersion >= 70 && aOut64.ptxVersion >= 70 && aOut112.ptxVersion >= 70);
  if (ok) {
    size_t smemSel = (128 * 128 + 640 + 32 * 113) * sizeof(float);
    size_t smemIn  = ((size_t)R_IN * LDX + 2 * 32 * C_DIM) * sizeof(half);
    size_t smemO32  = ((size_t)R_OUT * 32 + R_OUT * LDX + C_DIM * C_DIM + C_DIM * 32) * sizeof(half);
    size_t smemO64  = ((size_t)R_OUT * 64 + R_OUT * LDX + C_DIM * C_DIM + C_DIM * 64) * sizeof(half);
    size_t smemO112 = ((size_t)R_OUT * 112 + R_OUT * LDX + C_DIM * C_DIM + C_DIM * 112) * sizeof(half);
    ok = (cudaFuncSetAttribute(triCurSelectFastK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemSel) == cudaSuccess &&
          cudaFuncSetAttribute(triInCurK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemIn) == cudaSuccess &&
          cudaFuncSetAttribute(triInCurK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemIn) == cudaSuccess &&
          cudaFuncSetAttribute(triOutCurPK<true, 6, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemO32) == cudaSuccess &&
          cudaFuncSetAttribute(triOutCurPK<false, 6, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemO32) == cudaSuccess &&
          cudaFuncSetAttribute(triOutCurPK<true, 6, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemO64) == cudaSuccess &&
          cudaFuncSetAttribute(triOutCurPK<false, 6, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemO64) == cudaSuccess &&
          cudaFuncSetAttribute(triOutCurPK<true, 6, 112>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemO112) == cudaSuccess &&
          cudaFuncSetAttribute(triOutCurPK<false, 6, 112>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemO112) == cudaSuccess);
  }
  cachedDev = dev;
  cachedOk = ok;
  return ok;
}

size_t workspaceBytes(int n, int np) {
  (void)np;
  const int sn = LF_TRICUR16_SKETCH_N;
  const int S = sn * sn;
  size_t bytes = 0;
  auto bump = [&](size_t b) { bytes = ((bytes + 255) & ~(size_t)255) + b; };
  bump((size_t)2 * sn * n * C_DIM * sizeof(half));   // Xs
  bump((size_t)2 * sn * n * 512 * sizeof(half));     // Proj
  bump((size_t)C_DIM * sn * n * sizeof(half));       // Us
  bump((size_t)C_DIM * sn * n * sizeof(half));       // Vs
  bump((size_t)C_DIM * S * sizeof(float));           // Ps
  bump((size_t)C_DIM * S * sizeof(float));           // PsW
  bump((size_t)C_DIM * C_DIM * sizeof(float));       // Graw
  bump((size_t)S * sizeof(float));                   // pw
  bump((size_t)C_DIM * sizeof(float));               // pMu
  bump((size_t)C_DIM * sizeof(float));               // wc
  bump(sizeof(int));                                 // bad
  bump((size_t)2 * sn * sizeof(int));                // ri, ci
  bump((size_t)C_DIM * sizeof(int));                 // chIdx
  bump((size_t)C_DIM * C_DIM * sizeof(half));        // Wrec
  bump((size_t)C_DIM * sizeof(float));               // brec
  bump((size_t)2 * C_DIM * C_DIM * sizeof(half));    // WpgP (pre-packed active Wpg)
  bump(sizeof(int));                                 // dK
  return bytes + 512;
}

bool tryRun(
    float* pair, bool pairBf16, const float* mask,
    const float* lnScale, const float* lnOffset,
    const half* Wpg, const half* Wg,
    const float* cnScale, const float* cnOffset,
    const half* Wout,
    half* ab, half* bb, half* pb, half* t2,
    int n, int np, size_t cs, bool outgoing, float alpha, int sclLog2,
    unsigned* ovfFlag, void* work, size_t workBytes,
    cublasHandle_t cublas, cudaStream_t stream) {
  if (!work || !cublas || sclLog2 != 6) return false;
  // Fall straight back during CUDA graph capture so host never syncs in capture!
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;

  const size_t need = workspaceBytes(n, np);
  if (workBytes < need) return false;

  const int sn = LF_TRICUR16_SKETCH_N;
  const int S = sn * sn;
  unsigned char* ptr = (unsigned char*)(((uintptr_t)work + 255) & ~(uintptr_t)255);
  auto take = [&](size_t b) -> void* { void* p = ptr; ptr += ((b + 255) & ~(size_t)255); return p; };

  half*  Xs    = (half*)take((size_t)2 * sn * n * C_DIM * sizeof(half));
  half*  Proj  = (half*)take((size_t)2 * sn * n * 512 * sizeof(half));
  half*  Us    = (half*)take((size_t)C_DIM * sn * n * sizeof(half));
  half*  Vs    = (half*)take((size_t)C_DIM * sn * n * sizeof(half));
  float* Ps    = (float*)take((size_t)C_DIM * S * sizeof(float));
  float* PsW   = (float*)take((size_t)C_DIM * S * sizeof(float));
  float* Graw  = (float*)take((size_t)C_DIM * C_DIM * sizeof(float));
  float* pwBuf = (float*)take((size_t)S * sizeof(float));
  float* pMu   = (float*)take((size_t)C_DIM * sizeof(float));
  float* wcBuf = (float*)take((size_t)C_DIM * sizeof(float));
  int*   bad   = (int*)take(sizeof(int));
  int*   ri    = (int*)take((size_t)2 * sn * sizeof(int));
  int*   ci    = ri + sn;
  int*   chIdx = (int*)take((size_t)C_DIM * sizeof(int));
  half*  Wrec  = (half*)take((size_t)C_DIM * C_DIM * sizeof(half));
  float* brec  = (float*)take((size_t)C_DIM * sizeof(float));
  half*  WpgP  = (half*)take((size_t)2 * C_DIM * C_DIM * sizeof(half));
  int*   dK    = (int*)take(sizeof(int));

  // Build deterministic stratified + tail(ligand/metal) row/col indices (once cached on host, tiny H2D).
  int hIdx[2 * 64];
  const int nTail = (n >= 64) ? min(6, sn / 3) : 0;
  const int nUni = sn - nTail;
  for (int i = 0; i < nUni; ++i) {
    int v = (nUni > 1) ? (int)((long long)i * (n - 1 - nTail) / (nUni - 1)) : 0;
    hIdx[i] = v;
    hIdx[sn + i] = v;
  }
  for (int i = 0; i < nTail; ++i) {
    int v = n - 1 - (nTail - 1 - i) * 4;
    if (v < 0) v = 0;
    hIdx[nUni + i] = v;
    hIdx[sn + nUni + i] = v;
  }
  if (auto _e = cudaMemcpyAsync(ri, hIdx, (size_t)2 * sn * sizeof(int), cudaMemcpyHostToDevice, stream); _e != cudaSuccess) return false;

  // 1a. LayerNorm sampled rows
  const int totalRows = 2 * sn * n;
  const int lnBlocks = (totalRows + 7) / 8;
  if (pairBf16) lnSampleK<true><<<lnBlocks, 256, 0, stream>>>(pair, lnScale, lnOffset, ri, ci, Xs, n, sn, outgoing);
  else          lnSampleK<false><<<lnBlocks, 256, 0, stream>>>(pair, lnScale, lnOffset, ri, ci, Xs, n, sn, outgoing);

  // 1b. Project sampled rows via Volta FP16 TC cuBLAS: Proj[totalRows, 512] = Xs[totalRows, 128] @ Wpg[128, 512]
  cublasSetStream(cublas, stream);
  const float one = 1.f, zero = 0.f;
  if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                   512, totalRows, C_DIM,
                   &one, Wpg, CUDA_R_16F, 512,
                   Xs, CUDA_R_16F, C_DIM,
                   &zero, Proj, CUDA_R_16F, 512,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;

  // 1c. Gate + mask + pack Us[128, sn, n], Vs[128, sn, n] (4 channels/thread -> 32 threads/row)
  const size_t nPackThreads = (size_t)totalRows * 32;
  gatePackSampleK<<<(unsigned)((nPackThreads + 255) / 256), 256, 0, stream>>>(Proj, mask, ri, ci, Us, Vs, n, sn, outgoing);

  // 1d. Sampled contraction Ps[128, sn, sn] = (alpha * abScale) * Us @ Vs^T (row-major [sn, sn]!)
  const float abScale = 1.f / (float)(1u << sclLog2);
  const float alphaS = alpha * abScale;
  const long long stUV = (long long)sn * n;
  const long long stP  = (long long)S;
  if (cublasGemmStridedBatchedEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          sn, sn, n,
          &alphaS, Vs, CUDA_R_16F, n, stUV,
          Us, CUDA_R_16F, n, stUV,
          &zero, Ps, CUDA_R_32F, sn, stP,
          C_DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;

  // 2a. Compute weights & PsW[128, S] (parallel!)
  triCurWeightsK<<<1, 256, 0, stream>>>(
      Ps, cnScale, Wout, S,
      (float)LF_TRICUR16_WCS_MILLI * 1e-3f, (float)LF_TRICUR16_WWO_MILLI * 1e-3f,
      (float)LF_TRICUR16_WSD_MILLI * 1e-3f, (float)LF_TRICUR16_WMU_MILLI * 1e-3f,
      (float)LF_TRICUR16_PINV_MILLI * 1e-3f,
      PsW, pwBuf, pMu, wcBuf, bad);

  // 2b. Build raw Gram Graw[128, 128] = PsW @ PsW^T via cuBLAS (0.02 ms instead of 8.0 ms!)
  if (cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                  C_DIM, C_DIM, S,
                  &one, PsW, S, PsW, S,
                  &zero, Graw, C_DIM) != CUBLAS_STATUS_SUCCESS) return false;

  // 2c. Fast Pivoted-Cholesky + Cholesky Solve (ZERO S-loops!)
  const size_t smemSel = (128 * 128 + 640 + 32 * 113) * sizeof(float);
  const float ridge = powf(10.f, (float)LF_TRICUR16_LRDG_MILLI * 1e-3f);
  triCurSelectFastK<<<1, 256, smemSel, stream>>>(
      Graw, PsW, pwBuf, pMu, wcBuf, bad,
      S, LF_TRICUR16_FIXED_K, (float)LF_TRICUR16_TAU_MILLI * 1e-3f,
      LF_TRICUR16_REC_MODE, ridge, (float)LF_TRICUR16_SHR_MILLI * 1e-3f,
      chIdx, Wrec, brec, dK);

  int hK = 128;
  cudaError_t ce0 = cudaMemcpyAsync(&hK, dK, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaError_t ce1 = cudaStreamSynchronize(stream);
  if (ce0 != cudaSuccess || ce1 != cudaSuccess) { cudaGetLastError(); return false; }
  const int maxProfK = (n < 1600) ? 80 : 112;
  if (hK >= 128 || hK <= 0 || (hK & 15) != 0 || (LF_TRICUR16_FIXED_K == 0 && hK > maxProfK)) return false;

  // 2d. Pre-pack active K channel pairs of Wpg once into XOR-swizzled WpgP (0.01 ms!).
  packWpgK<<<hK >> 4, 256, 0, stream>>>(Wpg, chIdx, WpgP, hK);

  // 3. triInCurK: compute ONLY K channels of a, b + all 128 of t2 (coalesced uint4 WpgP loads!).
  const size_t pp = (size_t)np * np;
  const unsigned gIn = (unsigned)((pp + R_IN - 1) / R_IN);
  const size_t smemIn = ((size_t)R_IN * LDX + 2 * 32 * C_DIM) * sizeof(half);
  if (pairBf16) triInCurK<true><<<gIn, 256, smemIn, stream>>>(pair, mask, lnScale, lnOffset, WpgP, Wg, hK, ab, bb, t2, n, np, cs);
  else          triInCurK<false><<<gIn, 256, smemIn, stream>>>(pair, mask, lnScale, lnOffset, WpgP, Wg, hK, ab, bb, t2, n, np, cs);

  // 4. Exact linear (K/128) FP16 TC batched contraction!
  // Exact match to pairtrack.cuh:2539/2542!
  const long long st = (long long)cs;
  cublasStatus_t cst = outgoing
      ? cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            np, np, np, &alphaS, bb, CUDA_R_16F, np, st,
            ab, CUDA_R_16F, np, st, &zero, pb, CUDA_R_16F, np, st,
            hK, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
      : cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            np, np, np, &alphaS, ab, CUDA_R_16F, np, st,
            bb, CUDA_R_16F, np, st, &zero, pb, CUDA_R_16F, np, st,
            hK, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cst != CUBLAS_STATUS_SUCCESS) return false;

  // 5. Persistent triOutCurPK: dispatch KMAX=32 / 64 / 112!
  const unsigned gOut = (unsigned)min((size_t)80, (pp + R_OUT - 1) / R_OUT);
  if (hK <= 32) {
    const size_t smemO32 = ((size_t)R_OUT * 32 + R_OUT * LDX + C_DIM * C_DIM + C_DIM * 32) * sizeof(half);
    if (pairBf16) triOutCurPK<true, 6, 32><<<gOut, 256, smemO32, stream>>>(pb, Wrec, brec, hK, cnScale, cnOffset, Wout, t2, pair, n, np, cs, ovfFlag);
    else          triOutCurPK<false, 6, 32><<<gOut, 256, smemO32, stream>>>(pb, Wrec, brec, hK, cnScale, cnOffset, Wout, t2, pair, n, np, cs, ovfFlag);
  } else if (hK <= 64) {
    const size_t smemO64 = ((size_t)R_OUT * 64 + R_OUT * LDX + C_DIM * C_DIM + C_DIM * 64) * sizeof(half);
    if (pairBf16) triOutCurPK<true, 6, 64><<<gOut, 256, smemO64, stream>>>(pb, Wrec, brec, hK, cnScale, cnOffset, Wout, t2, pair, n, np, cs, ovfFlag);
    else          triOutCurPK<false, 6, 64><<<gOut, 256, smemO64, stream>>>(pb, Wrec, brec, hK, cnScale, cnOffset, Wout, t2, pair, n, np, cs, ovfFlag);
  } else {
    const size_t smemO112 = ((size_t)R_OUT * 112 + R_OUT * LDX + C_DIM * C_DIM + C_DIM * 112) * sizeof(half);
    if (pairBf16) triOutCurPK<true, 6, 112><<<gOut, 256, smemO112, stream>>>(pb, Wrec, brec, hK, cnScale, cnOffset, Wout, t2, pair, n, np, cs, ovfFlag);
    else          triOutCurPK<false, 6, 112><<<gOut, 256, smemO112, stream>>>(pb, Wrec, brec, hK, cnScale, cnOffset, Wout, t2, pair, n, np, cs, ovfFlag);
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace tricur16

#endif  // LF_TRICUR16

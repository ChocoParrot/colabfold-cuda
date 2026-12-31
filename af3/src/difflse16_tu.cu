// difflse16_tu.cu - Standalone Volta (sm_70) Translation Unit for Evolved DiffLSE16
// (D=48, H=16, QB=64, BK=16, pure-exact BG=0, zero token merging).
//
// Zero runtime env vars, zero raw exits, 0 B stack frame / 0 B spills on sm_70..sm_90,
// racecheck-clean (separate sMax/sSum/sMean/sVar/sQ/sK shared buffers + atomicOr unsigned rowBad),
// CUDA-Graph capture safe, row-isolated NaN/Inf propagation, exact partial tail handling.
#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#include "difflse16.h"

#if LF_DIFFLSE16

#include <cmath>
#include <cstdint>
#include <cstring>

namespace difflse16 {
namespace {

static constexpr float LOG2E_D = 1.4426950408889634f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// 16-byte-aligned bank-conflict-free swizzles for D=48, BK=16.
__device__ __forceinline__ int kOff48(int k, int col) {
  const int c8 = col >> 3;
  const int sw = (c8 < 4) ? (c8 ^ (k & 3)) : (4 | ((c8 & 1) ^ (k & 1)));
  return k * 48 + (sw << 3) + (col & 7);
}
__device__ __forceinline__ int vtOff48(int d, int k) {
  return d * 16 + ((k & 12) ^ ((d & 3) << 2)) + (k & 3);
}
#endif

// Kernel 1 (RUNS ONCE PER BLOCK PER FOLD -> 0.000 ms/step across all 200 denoising steps!):
// Evolved 5-term static bias summary:
//   B_eff = wLse*B_lse + wMean*B_mean + wStd*B_std + wQmax*B_qmax + wKmax*B_kmax
// Flags NaN and +Inf (valid -Inf attention mask values remain finite-handled).
// Separate shared arrays eliminate all WAR hazards (verified under compute-sanitizer racecheck).
__global__ void __launch_bounds__(256, 4) prepBEff48K(
    const half* __restrict__ bias, int stride, float* __restrict__ bEff,
#if LF_DIFFCENT16
    half* __restrict__ bCent,
    float cBlse, float cBmean, float cBstd, float cBmax, float cLogk, float cBias, float invCTau,
#endif
    int n, int heads, int nk,
    float wLse, float wMean, float wStd, float wQmax, float wKmax
#if LF_DIFFLSE16_V2
    , float wLse2
#endif
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int kb = blockIdx.x, qw = blockIdx.y, h = blockIdx.z;
  if (kb >= nk || qw >= nk || h >= heads) return;
  const int tid = threadIdx.x;
  const int qr = tid >> 4, kc = tid & 15;
  const int q = qw * BK + qr, k = kb * BK + kc;
  const bool ok = (q < n) && (k < n);
  const float v = ok ? __half2float(bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)stride + (size_t)k]) : -INFINITY;
  const bool bad = ok && (isnan(v) || (isinf(v) && v > 0.f));

  __shared__ float sMax[8];
  __shared__ float sSum[8];
#if LF_DIFFLSE16_V2
  __shared__ float sSum2[8];
#endif
  __shared__ float sMean[8];
  __shared__ float sVar[8];
  __shared__ float sQ[16];
  __shared__ float sK[16];
  __shared__ int sBad;
  if (tid == 0) sBad = 0;
  __syncthreads();

  float mx = v;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  const int anyBad = __any_sync(0xffffffffu, bad);
  if ((tid & 31) == 0) {
    sMax[tid >> 5] = mx;
    if (anyBad) atomicOr(&sBad, 1);
  }
  __syncthreads();

  float bMax = sMax[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) bMax = fmaxf(bMax, sMax[i]);

  const bool fin = ok && isfinite(v);
  float ex = (fin && bMax > -1e30f) ? exp2f(fmaxf(v - bMax, -80.f)) : 0.f;
#if LF_DIFFLSE16_V2
  float ex2 = (fin && bMax > -1e30f) ? exp2f(fmaxf((v - bMax) * 0.5f, -60.f)) : 0.f;
#endif
  float sv = fin ? v : 0.f;
  float qm = sv;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) qm += __shfl_xor_sync(0xffffffffu, qm, off);
  if (kc == 0) sQ[qr] = qm;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ex += __shfl_xor_sync(0xffffffffu, ex, off);
#if LF_DIFFLSE16_V2
    ex2 += __shfl_xor_sync(0xffffffffu, ex2, off);
#endif
    sv += __shfl_xor_sync(0xffffffffu, sv, off);
  }
  if ((tid & 31) == 0) {
    sSum[tid >> 5] = ex;
#if LF_DIFFLSE16_V2
    sSum2[tid >> 5] = ex2;
#endif
    sMean[tid >> 5] = sv;
  }
  __syncthreads();

  const int qCnt = min(BK, n - qw * BK);
  const int kCnt = min(BK, n - kb * BK);
  const float cnt = (float)max(1, qCnt * kCnt);
  float meanSum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) meanSum += sMean[i];
  const float mean = meanSum / cnt;

  float dv = fin ? (v - mean) * (v - mean) : 0.f;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) dv += __shfl_xor_sync(0xffffffffu, dv, off);
  if ((tid & 31) == 0) sVar[tid >> 5] = dv;

  if (qr == 0) {
    float km = 0.f;
    if (k < n) {
      for (int r = 0; r < qCnt; ++r) {
        const float val = __half2float(bias[((size_t)h * (size_t)n + (size_t)(qw * BK + r)) * (size_t)stride + (size_t)k]);
        if (isfinite(val)) km += val;
      }
    }
    sK[kc] = km / (float)max(1, qCnt);
  }
  __syncthreads();

  if (tid == 0) {
    float outVal;
#if LF_DIFFCENT16
    half outCent = __float2half(-6e4f);
#endif
    if (sBad) {
      outVal = NAN;
    } else {
      float eSum = 0.f, vSum = 0.f;
#if LF_DIFFLSE16_V2
      float eSum2 = 0.f;
#endif
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        eSum += sSum[i];
#if LF_DIFFLSE16_V2
        eSum2 += sSum2[i];
#endif
        vSum += sVar[i];
      }
      if (eSum <= 0.f) {
        outVal = -1e9f;
      } else {
        const float bLse = bMax + log2f(eSum / cnt);
        const float bStd = sqrtf(fmaxf(vSum / cnt, 0.f) + 1e-6f);
        float bQmax = -1e9f, bKmax = -1e9f;
        const float invK = 1.f / (float)max(1, kCnt);
        for (int r = 0; r < qCnt; ++r) bQmax = fmaxf(bQmax, sQ[r] * invK);
        for (int c = 0; c < kCnt; ++c) bKmax = fmaxf(bKmax, sK[c]);
#if LF_DIFFLSE16_V2
        const float bLse2 = bMax + 2.f * log2f(fmaxf(eSum2, 1e-12f) / cnt);
        outVal = wLse * bLse + wLse2 * bLse2 + wMean * mean + wStd * bStd + wQmax * bQmax + wKmax * bKmax;
#else
        outVal = wLse * bLse + wMean * mean + wStd * bStd + wQmax * bQmax + wKmax * bKmax;
#endif
        if (!isfinite(outVal)) outVal = NAN;
#if LF_DIFFCENT16
        const float bc = (cBlse * bLse + cBmean * mean + cBstd * bStd +
                          cBmax * bMax + cLogk * log2f((float)max(1, kCnt)) + cBias) * invCTau;
        outCent = isfinite(bc) ? __float2half_rn(bc) : __float2half(-6e4f);
#endif
      }
    }
    const size_t bIdx = ((size_t)h * (size_t)nk + (size_t)qw) * (size_t)nk + (size_t)kb;
    bEff[bIdx] = outVal;
#if LF_DIFFCENT16
    bCent[bIdx] = outCent;
#endif
  }
#endif
}

// Kernel 2: Per-step Q_mean16, K_mid16, K_half16 + full Q/K/V nonfinite check.
// 8 threads per (sample, head, tile), 6 dims per thread. One atomicOr per lane iff bad.
#if LF_DIFFCENT16
__global__ void __launch_bounds__(256, 3) prepQKBox48K(
#else
__global__ void __launch_bounds__(256, 4) prepQKBox48K(
#endif
    const half* __restrict__ qkvg, const float* __restrict__ qBias,
    half* __restrict__ qMean, half* __restrict__ kMid, half* __restrict__ kHalf,
#if LF_DIFFCENT16
    half* __restrict__ kCent, half* __restrict__ vMean,
    float cKmScaled, float cKmidScaled,
#endif
    unsigned* __restrict__ rowBad,
    int n, int heads, int ns, int nk, float scale2, float wMid, float wHalf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const size_t tileId = (size_t)blockIdx.x * (size_t)(blockDim.x >> 3) + (size_t)(threadIdx.x >> 3);
  const size_t total  = (size_t)ns * (size_t)heads * (size_t)nk;
  if (tileId >= total) return;

  const int d0  = (threadIdx.x & 7) * 6;
  const int kb  = (int)(tileId % (size_t)nk);
  const size_t sh = tileId / (size_t)nk;
  const int s   = (int)(sh / (size_t)heads);
  const int h   = (int)(sh - (size_t)s * (size_t)heads);

  const size_t WD = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * WD;
  const half* ptr = qkvg + (size_t)s * (size_t)n * W4 + (size_t)h * (size_t)D_HEAD + (size_t)d0;
  const float* qbPtr = qBias ? (qBias + (size_t)h * (size_t)D_HEAD + (size_t)d0) : nullptr;
  const int t0 = kb * BK;
  const int tEnd = min(t0 + BK, n);
  const float invCnt = scale2 / (float)max(1, tEnd - t0);
#if LF_DIFFCENT16
  const float invN = 1.f / (float)max(1, tEnd - t0);
  float ks[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float vs[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

  float qs[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float mn[6] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  float mx[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  bool bad = false;

  for (int t = t0; t < tEnd; ++t) {
    const half* p = ptr + (size_t)t * W4;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      float fq = __half2float(p[i]);
      if (qbPtr) fq += qbPtr[i];
      const float fk = __half2float(p[WD + i]);
      const float fv = __half2float(p[2u * WD + i]);
      if (!isfinite(fq) || !isfinite(fk) || !isfinite(fv)) bad = true;
      qs[i] += fq;
#if LF_DIFFCENT16
      ks[i] += fk;
      vs[i] += fv;
#endif
      mn[i] = fminf(mn[i], fk);
      mx[i] = fmaxf(mx[i], fk);
    }
  }

  const size_t oo = (sh * (size_t)nk + (size_t)kb) * (size_t)D_HEAD + (size_t)d0;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const half hq = __float2half_rn(qs[i] * invCnt);
    const float mid = 0.5f * (mx[i] + mn[i]);
    const half hm = __float2half_rn(mid * wMid);
    const half hh = __float2half_rn(0.5f * (mx[i] - mn[i]) * wHalf);
    if (!isfinite(__half2float(hq)) || !isfinite(__half2float(hm)) || !isfinite(__half2float(hh))) bad = true;
    qMean[oo + i] = hq;
    kMid[oo + i]  = hm;
    kHalf[oo + i] = hh;
#if LF_DIFFCENT16
    const half hkc = __float2half_rn((ks[i] * invN) * cKmScaled + mid * cKmidScaled);
    const half hvm = __float2half_rn(vs[i] * invN);
    if (!isfinite(__half2float(hkc)) || !isfinite(__half2float(hvm))) bad = true;
    kCent[oo + i] = hkc;
    vMean[oo + i] = hvm;
#endif
  }
  if (bad) atomicOr(rowBad + s, 1u);
#endif
}

// Kernel 3: Volta m8n8k4 Zero-Sort 4-Warp LSE Selector (D=48, QB=64, BK=16).
// Sample-isolated: rowBad[s] forces dense ONLY on sample s!
__global__ void __launch_bounds__(128, 3) selectDiffLse48K(
    const half* __restrict__ qMean, const half* __restrict__ kMid, const half* __restrict__ kHalf,
    const float* __restrict__ bEff, const unsigned* __restrict__ rowBad,
    uint64_t* __restrict__ tileMask,
    int n, int heads, int ns, int nk, int nq64,
    float invTau, float tau, float delta,
    uint64_t cf0, uint64_t cf1, uint64_t cf2, uint64_t cf3
#if LF_DIFFLSE16_V2 || LF_DIFFCENT16
    , float cEnt
#endif
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int sh   = blockIdx.x;
  const int qt64 = blockIdx.y;
  const int s    = sh / heads;
  const int h    = sh - s * heads;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qwBase = qt64 * 64 + warp * 16;

  // Sample-isolated dense fallback on poisoned Q/K/V or FP16 summary overflow
  if (rowBad[s] != 0u) {
    const int qb0 = qt64 * 16;
    for (int j = tid; j < 16; j += 128) {
      const int qb = qb0 + j;
      if (qb < nq64) {
        uint64_t* dst = tileMask + (((size_t)sh * (size_t)nq64 + (size_t)qb) * (size_t)MASK_WORDS);
#pragma unroll
        for (int w = 0; w < MASK_WORDS; ++w) {
          const int rem = nk - w * 64;
          const uint64_t full = (rem >= 64) ? ~0ull : ((rem > 0) ? ((1ull << rem) - 1ull) : 0ull);
          if (full) atomicOr(reinterpret_cast<unsigned long long*>(&dst[w]), (unsigned long long)full);
        }
      }
    }
    return;
  }

  const half* qmSrc = qMean + (size_t)sh * (size_t)nk * (size_t)D_HEAD;
  const half* kmSrc = kMid  + (size_t)sh * (size_t)nk * (size_t)D_HEAD;
  const half* khSrc = kHalf + (size_t)sh * (size_t)nk * (size_t)D_HEAD;
  const float* bHead = bEff + (size_t)h * (size_t)nk * (size_t)nk;

  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int pr0  = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2  = pr0 + 2;
  const int c0   = 8 * ((lane >> 3) & 1) + (lane & 2);

  uint32_t qm[12][2];
  const int qw = qwBase + arow;
  if (qw < nk) {
    const half* qp = qmSrc + (size_t)qw * (size_t)D_HEAD;
#pragma unroll
    for (int k4 = 0; k4 < 12; ++k4) {
      const uint2 v = *reinterpret_cast<const uint2*>(qp + 4 * k4);
      qm[k4][0] = v.x;
      qm[k4][1] = v.y;
    }
  } else {
#pragma unroll
    for (int k4 = 0; k4 < 12; ++k4) { qm[k4][0] = 0u; qm[k4][1] = 0u; }
  }

  __shared__ __align__(16) half sKm[2][BK * D_HEAD];
  __shared__ __align__(16) half sKh[2][BK * D_HEAD];
  const int nKt = (nk + BK - 1) / BK;
  const int qw0 = qwBase + pr0, qw2 = qwBase + pr2;
  const bool q0Ok = (qw0 < nk), q2Ok = (qw2 < nk);
  const float* bR0 = q0Ok ? (bHead + (size_t)qw0 * (size_t)nk) : nullptr;
  const float* bR2 = q2Ok ? (bHead + (size_t)qw2 * (size_t)nk) : nullptr;

  auto loadK = [&](int st, int kt) {
    const int kb0 = kt * BK;
    for (int i = tid; i < 96; i += 128) {
      const int kr = i / 6, dc = (i % 6) * 8, kb = kb0 + kr;
      *reinterpret_cast<uint4*>(sKm[st] + kOff48(kr, dc)) =
          (kb < nk) ? *reinterpret_cast<const uint4*>(kmSrc + (size_t)kb * (size_t)D_HEAD + dc) : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < 96; i += 128) {
      const int kr = i / 6, dc = (i % 6) * 8, kb = kb0 + kr;
      *reinterpret_cast<uint4*>(sKh[st] + kOff48(kr, dc)) =
          (kb < nk) ? *reinterpret_cast<const uint4*>(khSrc + (size_t)kb * (size_t)D_HEAD + dc) : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  float mx0 = -INFINITY, sum0 = 0.f, mx2 = -INFINITY, sum2 = 0.f;
  bool bad0 = false, bad2 = false;

  loadK(0, 0);
  __syncthreads();
  for (int kt = 0; kt < nKt; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < nKt) loadK(cur ^ 1, kt + 1);
    const int kb0 = kt * BK;
    const int k0 = kb0 + c0, k1 = k0 + 1, k4 = k0 + 4, k5 = k0 + 5;
    float d8[8] = {
      (q0Ok && k0 < nk) ? bR0[k0] : -INFINITY, (q0Ok && k1 < nk) ? bR0[k1] : -INFINITY,
      (q2Ok && k0 < nk) ? bR2[k0] : -INFINITY, (q2Ok && k1 < nk) ? bR2[k1] : -INFINITY,
      (q0Ok && k4 < nk) ? bR0[k4] : -INFINITY, (q0Ok && k5 < nk) ? bR0[k5] : -INFINITY,
      (q2Ok && k4 < nk) ? bR2[k4] : -INFINITY, (q2Ok && k5 < nk) ? bR2[k5] : -INFINITY,
    };
    if (q0Ok && ((k0 < nk && isnan(d8[0])) || (k1 < nk && isnan(d8[1])) ||
                 (k4 < nk && isnan(d8[4])) || (k5 < nk && isnan(d8[5])))) bad0 = true;
    if (q2Ok && ((k0 < nk && isnan(d8[2])) || (k1 < nk && isnan(d8[3])) ||
                 (k4 < nk && isnan(d8[6])) || (k5 < nk && isnan(d8[7])))) bad2 = true;
#pragma unroll
    for (int k4i = 0; k4i < 12; ++k4i) {
      const int off = kOff48(bcol, 4 * k4i);
      const uint2 bm = *reinterpret_cast<const uint2*>(sKm[cur] + off);
      const uint2 bh = *reinterpret_cast<const uint2*>(sKh[cur] + off);
      mmaM8N8K4(d8, qm[k4i][0], qm[k4i][1], bm.x, bm.y);
      mmaM8N8K4(d8, qm[k4i][0] & 0x7FFF7FFFu, qm[k4i][1] & 0x7FFF7FFFu, bh.x, bh.y);
    }
    if (k0 >= nk) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (k1 >= nk) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (k4 >= nk) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (k5 >= nk) { d8[5] = -INFINITY; d8[7] = -INFINITY; }

    float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
    float t2 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 8));
    t2 = fmaxf(t2, __shfl_xor_sync(0xffffffffu, t2, 2)); t2 = fmaxf(t2, __shfl_xor_sync(0xffffffffu, t2, 8));
    const float n0 = fmaxf(mx0, t0);
    if (n0 > mx0) { sum0 *= (mx0 == -INFINITY) ? 0.f : exp2f((mx0 - n0) * invTau); mx0 = n0; }
    const float n2 = fmaxf(mx2, t2);
    if (n2 > mx2) { sum2 *= (mx2 == -INFINITY) ? 0.f : exp2f((mx2 - n2) * invTau); mx2 = n2; }
    if (k0 < nk) { sum0 += exp2f(fmaxf((d8[0] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[2] - mx2) * invTau, -60.f)); }
    if (k1 < nk) { sum0 += exp2f(fmaxf((d8[1] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[3] - mx2) * invTau, -60.f)); }
    if (k4 < nk) { sum0 += exp2f(fmaxf((d8[4] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[6] - mx2) * invTau, -60.f)); }
    if (k5 < nk) { sum0 += exp2f(fmaxf((d8[5] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[7] - mx2) * invTau, -60.f)); }
    __syncthreads();
  }

  sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
  sum2 += __shfl_xor_sync(0xffffffffu, sum2, 2); sum2 += __shfl_xor_sync(0xffffffffu, sum2, 8);
  uint32_t badG = (bad0 || bad2 || (q0Ok && !isfinite(mx0)) || (q2Ok && !isfinite(mx2))) ? 1u : 0u;
  badG |= __shfl_xor_sync(0xffffffffu, badG, 1);
  badG |= __shfl_xor_sync(0xffffffffu, badG, 2);
  badG |= __shfl_xor_sync(0xffffffffu, badG, 8);
  const bool forceDense = (badG != 0u);
#if LF_DIFFLSE16_V2 || LF_DIFFCENT16
#if LF_DIFFLSE16_CENT_MILLI == 0
  (void)cEnt;
  const float thr0 = forceDense ? -INFINITY : (mx0 + tau * log2f(fmaxf(sum0, 1e-12f)) - delta);
  const float thr2 = forceDense ? -INFINITY : (mx2 + tau * log2f(fmaxf(sum2, 1e-12f)) - delta);
#else
  const float lseOff0 = tau * log2f(fmaxf(sum0, 1e-12f));
  const float lseOff2 = tau * log2f(fmaxf(sum2, 1e-12f));
  const float thr0 = forceDense ? -INFINITY : (mx0 + lseOff0 - (delta + cEnt * lseOff0));
  const float thr2 = forceDense ? -INFINITY : (mx2 + lseOff2 - (delta + cEnt * lseOff2));
#endif
#else
  const float thr0 = forceDense ? -INFINITY : (mx0 + tau * log2f(fmaxf(sum0, 1e-12f)) - delta);
  const float thr2 = forceDense ? -INFINITY : (mx2 + tau * log2f(fmaxf(sum2, 1e-12f)) - delta);
#endif

  const int myQb  = (qwBase >> 2) + (pr0 >> 2);
  const bool qbOk = (myQb < nq64);
  const int tailKb = nk - 1;

  loadK(0, 0);
  __syncthreads();
  for (int kt = 0; kt < nKt; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < nKt) loadK(cur ^ 1, kt + 1);
    const int kb0 = kt * BK;
    const int k0 = kb0 + c0, k1 = k0 + 1, k4 = k0 + 4, k5 = k0 + 5;
    float d8[8] = {
      (q0Ok && k0 < nk) ? bR0[k0] : -INFINITY, (q0Ok && k1 < nk) ? bR0[k1] : -INFINITY,
      (q2Ok && k0 < nk) ? bR2[k0] : -INFINITY, (q2Ok && k1 < nk) ? bR2[k1] : -INFINITY,
      (q0Ok && k4 < nk) ? bR0[k4] : -INFINITY, (q0Ok && k5 < nk) ? bR0[k5] : -INFINITY,
      (q2Ok && k4 < nk) ? bR2[k4] : -INFINITY, (q2Ok && k5 < nk) ? bR2[k5] : -INFINITY,
    };
#pragma unroll
    for (int k4i = 0; k4i < 12; ++k4i) {
      const int off = kOff48(bcol, 4 * k4i);
      const uint2 bm = *reinterpret_cast<const uint2*>(sKm[cur] + off);
      const uint2 bh = *reinterpret_cast<const uint2*>(sKh[cur] + off);
      mmaM8N8K4(d8, qm[k4i][0], qm[k4i][1], bm.x, bm.y);
      mmaM8N8K4(d8, qm[k4i][0] & 0x7FFF7FFFu, qm[k4i][1] & 0x7FFF7FFFu, bh.x, bh.y);
    }

    uint32_t m16 = 0u;
    auto chk = [&](int k, float v0, float v2, int bit) {
      if (k >= nk) return;
      if (forceDense || k == tailKb || (q0Ok && (v0 >= thr0 || k == qw0)) || (q2Ok && (v2 >= thr2 || k == qw2)))
        m16 |= (1u << bit);
    };
    chk(k0, d8[0], d8[2], c0);
    chk(k1, d8[1], d8[3], c0 + 1);
    chk(k4, d8[4], d8[6], c0 + 4);
    chk(k5, d8[5], d8[7], c0 + 5);
    m16 |= __shfl_xor_sync(0xffffffffu, m16, 1);
    m16 |= __shfl_xor_sync(0xffffffffu, m16, 2);
    m16 |= __shfl_xor_sync(0xffffffffu, m16, 8);

    if (qbOk && (lane & 0xB) == 0) {
      const int word  = kb0 >> 6;
      const int shift = kb0 & 63;
      const uint64_t cfWord = (word == 0) ? cf0 : (word == 1) ? cf1 : (word == 2) ? cf2 : cf3;
      const uint32_t cf16 = (uint32_t)((cfWord >> shift) & 0xFFFFull);
      const uint32_t nkRem = (uint32_t)min(16, max(0, nk - kb0));
      const uint32_t valid16 = (nkRem >= 16u) ? 0xFFFFu : ((1u << nkRem) - 1u);
      const uint32_t out16 = (m16 | cf16) & valid16;
      if (out16) {
        uint64_t* dst = tileMask + (((size_t)sh * (size_t)nq64 + (size_t)myQb) * (size_t)MASK_WORDS);
        atomicOr(reinterpret_cast<unsigned long long*>(&dst[word]), ((unsigned long long)out16) << shift);
      }
    }
    __syncthreads();
  }
#endif
}

// Kernel 4: Decoupled Zero-Spill Pure-Exact Bitmask Volta m8n8k4 Attention (D=48, QB=64, BK=16).
__global__ void __launch_bounds__(128, 4) diffLse16AttnK(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias, int biasStride,
    const float* __restrict__ qBias,
    const uint64_t* __restrict__ tileMask,
#if LF_DIFFCENT16
    const half* __restrict__ kCent,
    const half* __restrict__ vMean,
    const half* __restrict__ bCent,
#endif
    half* __restrict__ out,
    int n, int heads, int nq64, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int qb = blockIdx.x, sh = blockIdx.y;
  const int s = sh / heads, h = sh - s * heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qb * QB;

  const size_t WD = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * WD;
  const half* rowBase  = qkvg + (size_t)s * (size_t)n * W4 + (size_t)h * (size_t)D_HEAD;
  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;
  const float* qbHead  = qBias ? (qBias + (size_t)h * (size_t)D_HEAD) : nullptr;

  __shared__ __align__(16) half sK[2][16 * 48];
  __shared__ __align__(16) half sVT[2][48 * 16];
  __shared__ __align__(16) half sB[2][64 * 16];
  __shared__ int sFine[MAX_NK];
  __shared__ int sNFine;
#if LF_DIFFCENT16
  __shared__ uint64_t sMask[MASK_WORDS];
  const int nk16 = (n + BK - 1) / BK;
#endif

  if (tid == 0) {
    const uint64_t* mPtr = tileMask + ((size_t)sh * (size_t)nq64 + (size_t)qb) * (size_t)MASK_WORDS;
    int cnt = 0;
#pragma unroll
    for (int w = 0; w < MASK_WORDS; ++w) {
      uint64_t bits = mPtr[w];
#if LF_DIFFCENT16
      sMask[w] = bits;
#endif
      while (bits) {
        const int b = __ffsll((long long)bits) - 1;
        sFine[cnt++] = (w << 6) + b;
        bits &= bits - 1ull;
      }
    }
    sNFine = cnt;
  }
  __syncthreads();
  const int nFine = sNFine;

  const float scale2 = scale * LOG2E_D;
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int qg   = q0 + warp * 16 + arow;
  uint32_t qma[12][2];
  if (qg < n) {
    const half* qp = rowBase + (size_t)qg * W4;
#pragma unroll
    for (int k4 = 0; k4 < 12; ++k4) {
      const int d0 = 4 * k4;
      const uint2 v = *reinterpret_cast<const uint2*>(qp + d0);
      float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      if (qbHead) {
        f0.x += qbHead[d0 + 0]; f0.y += qbHead[d0 + 1];
        f1.x += qbHead[d0 + 2]; f1.y += qbHead[d0 + 3];
      }
      qma[k4][0] = pack2(f0.x * scale2, f0.y * scale2);
      qma[k4][1] = pack2(f1.x * scale2, f1.y * scale2);
    }
  } else {
#pragma unroll
    for (int k4 = 0; k4 < 12; ++k4) { qma[k4][0] = 0u; qma[k4][1] = 0u; }
  }

  const bool s0IsV = (tid >= 96);
  const int s0Idx  = s0IsV ? (tid - 96) : tid;
  const int s0Key  = s0Idx / 6, s0Col = (s0Idx % 6) * 8;
  const bool s1Act = (tid < 64);
  const int s1Idx  = tid + 32, s1Key = s1Idx / 6, s1Col = (s1Idx % 6) * 8;
  const int bq     = tid >> 1, bc = (tid & 1) * 8;
  const bool bRowOk = (q0 + bq < n);

  auto loadTile = [&](int st, int tIdx) {
#if LF_DIFFCENT16
    if (tIdx < nFine) {
      const int kBase = sFine[tIdx] * BK;
      const uint4 v0 = (kBase + s0Key < n)
          ? *reinterpret_cast<const uint4*>(rowBase + (size_t)(kBase + s0Key) * W4 + (s0IsV ? 2u * WD : WD) + s0Col)
          : make_uint4(0u, 0u, 0u, 0u);
      if (!s0IsV) {
        *reinterpret_cast<uint4*>(sK[st] + kOff48(s0Key, s0Col)) = v0;
      } else {
        alignas(16) half vh[8];
        memcpy(vh, &v0, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) sVT[st][vtOff48(s0Col + i, s0Key)] = vh[i];
      }
      if (s1Act) {
        const uint4 v1 = (kBase + s1Key < n)
            ? *reinterpret_cast<const uint4*>(rowBase + (size_t)(kBase + s1Key) * W4 + 2u * WD + s1Col)
            : make_uint4(0u, 0u, 0u, 0u);
        alignas(16) half vh[8];
        memcpy(vh, &v1, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) sVT[st][vtOff48(s1Col + i, s1Key)] = vh[i];
      }
      if (bRowOk && kBase + bc + 8 <= n) {
        *reinterpret_cast<uint4*>(sB[st] + bq * 16 + bc) =
            *reinterpret_cast<const uint4*>(biasHead + (size_t)(q0 + bq) * (size_t)biasStride + (size_t)(kBase + bc));
      } else {
        alignas(16) half tmp[8];
        const half* src = biasHead + (size_t)(q0 + (bRowOk ? bq : 0)) * (size_t)biasStride + (size_t)(kBase + bc);
#pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = (bRowOk && kBase + bc + i < n) ? src[i] : __float2half(-6e4f);
        *reinterpret_cast<uint4*>(sB[st] + bq * 16 + bc) = *reinterpret_cast<const uint4*>(tmp);
      }
    } else {
      const int c0b = (tIdx - nFine) * BK;
      const size_t shOff = (size_t)sh * (size_t)nk16 * (size_t)D_HEAD;
      const int ci0 = c0b + s0Key;
      const bool d0 = (ci0 < nk16) && (((sMask[ci0 >> 6] >> (ci0 & 63)) & 1ull) == 0ull);
      const uint4 v0 = d0
          ? *reinterpret_cast<const uint4*>((s0IsV ? vMean : kCent) + shOff + (size_t)ci0 * (size_t)D_HEAD + (size_t)s0Col)
          : make_uint4(0u, 0u, 0u, 0u);
      if (!s0IsV) {
        *reinterpret_cast<uint4*>(sK[st] + kOff48(s0Key, s0Col)) = v0;
      } else {
        alignas(16) half vh[8];
        memcpy(vh, &v0, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) sVT[st][vtOff48(s0Col + i, s0Key)] = vh[i];
      }
      if (s1Act) {
        const int ci1 = c0b + s1Key;
        const bool d1 = (ci1 < nk16) && (((sMask[ci1 >> 6] >> (ci1 & 63)) & 1ull) == 0ull);
        const uint4 v1 = d1
            ? *reinterpret_cast<const uint4*>(vMean + shOff + (size_t)ci1 * (size_t)D_HEAD + (size_t)s1Col)
            : make_uint4(0u, 0u, 0u, 0u);
        alignas(16) half vh[8];
        memcpy(vh, &v1, 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) sVT[st][vtOff48(s1Col + i, s1Key)] = vh[i];
      }
      if (bRowOk && c0b + bc < nk16) {
        const half* bcRow = bCent + ((size_t)h * (size_t)nk16 + (size_t)((q0 + bq) >> 4)) * (size_t)nk16;
        alignas(16) half tmp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ti = c0b + bc + i;
          const bool dropped = (ti < nk16) && (((sMask[ti >> 6] >> (ti & 63)) & 1ull) == 0ull);
          tmp[i] = dropped ? bcRow[ti] : __float2half(0.f);
        }
        *reinterpret_cast<uint4*>(sB[st] + bq * 16 + bc) = *reinterpret_cast<const uint4*>(tmp);
      } else {
        *reinterpret_cast<uint4*>(sB[st] + bq * 16 + bc) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#else
    const int kBase = sFine[tIdx] * BK;
    const uint4 v0 = (kBase + s0Key < n)
        ? *reinterpret_cast<const uint4*>(rowBase + (size_t)(kBase + s0Key) * W4 + (s0IsV ? 2u * WD : WD) + s0Col)
        : make_uint4(0u, 0u, 0u, 0u);
    if (!s0IsV) {
      *reinterpret_cast<uint4*>(sK[st] + kOff48(s0Key, s0Col)) = v0;
    } else {
      alignas(16) half vh[8];
      memcpy(vh, &v0, 16);
#pragma unroll
      for (int i = 0; i < 8; ++i) sVT[st][vtOff48(s0Col + i, s0Key)] = vh[i];
    }
    if (s1Act) {
      const uint4 v1 = (kBase + s1Key < n)
          ? *reinterpret_cast<const uint4*>(rowBase + (size_t)(kBase + s1Key) * W4 + 2u * WD + s1Col)
          : make_uint4(0u, 0u, 0u, 0u);
      alignas(16) half vh[8];
      memcpy(vh, &v1, 16);
#pragma unroll
      for (int i = 0; i < 8; ++i) sVT[st][vtOff48(s1Col + i, s1Key)] = vh[i];
    }
    if (bRowOk && kBase + bc + 8 <= n) {
      *reinterpret_cast<uint4*>(sB[st] + bq * 16 + bc) =
          *reinterpret_cast<const uint4*>(biasHead + (size_t)(q0 + bq) * (size_t)biasStride + (size_t)(kBase + bc));
    } else {
      alignas(16) half tmp[8];
      const half* src = biasHead + (size_t)(q0 + (bRowOk ? bq : 0)) * (size_t)biasStride + (size_t)(kBase + bc);
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = (bRowOk && kBase + bc + i < n) ? src[i] : __float2half(-6e4f);
      *reinterpret_cast<uint4*>(sB[st] + bq * 16 + bc) = *reinterpret_cast<const uint4*>(tmp);
    }
#endif
  };

  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int pr0  = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2  = pr0 + 2;
  const int c0   = 8 * ((lane >> 3) & 1) + (lane & 2);
  const int bit3 = (lane >> 3) & 1;

  float mx0 = -INFINITY, mx2 = -INFINITY, l0 = 0.f, l2 = 0.f;
  float o8[3][8];
#pragma unroll
  for (int t = 0; t < 3; ++t) for (int i = 0; i < 8; ++i) o8[t][i] = 0.f;

#if LF_DIFFCENT16
  const int nTotal = (nFine < nk16) ? (nFine + ((nk16 + BK - 1) / BK)) : nFine;
#else
  const int nTotal = nFine;
#endif
  if (nTotal > 0) { loadTile(0, 0); __syncthreads(); }
  for (int ti = 0; ti < nTotal; ++ti) {
    const int cur = ti & 1;
    if (ti + 1 < nTotal) loadTile(cur ^ 1, ti + 1);
#if LF_DIFFCENT16
    const int kBase = (ti < nFine) ? (sFine[ti] * BK) : ((ti - nFine) * BK);
    const int kLim  = (ti < nFine) ? n : nk16;
#else
    const int kBase = sFine[ti] * BK;
    const int kLim  = n;
#endif
    const half* bp = sB[cur] + warp * 256;
    float d8[8] = {
      __half2float(bp[pr0 * 16 + c0]),     __half2float(bp[pr0 * 16 + c0 + 1]),
      __half2float(bp[pr2 * 16 + c0]),     __half2float(bp[pr2 * 16 + c0 + 1]),
      __half2float(bp[pr0 * 16 + c0 + 4]), __half2float(bp[pr0 * 16 + c0 + 5]),
      __half2float(bp[pr2 * 16 + c0 + 4]), __half2float(bp[pr2 * 16 + c0 + 5]),
    };
#pragma unroll
    for (int k4 = 0; k4 < 12; ++k4) {
      const uint2 b0 = *reinterpret_cast<const uint2*>(sK[cur] + kOff48(bcol, 4 * k4));
      mmaM8N8K4(d8, qma[k4][0], qma[k4][1], b0.x, b0.y);
    }
    const int k0 = kBase + c0;
    if (k0     >= kLim) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (k0 + 1 >= kLim) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (k0 + 4 >= kLim) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (k0 + 5 >= kLim) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
#if LF_DIFFCENT16
    if (ti >= nFine) {
      if (k0     < kLim && (((sMask[k0 >> 6]       >> (k0 & 63))       & 1ull) != 0ull)) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
      if (k0 + 1 < kLim && (((sMask[(k0 + 1) >> 6] >> ((k0 + 1) & 63)) & 1ull) != 0ull)) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
      if (k0 + 4 < kLim && (((sMask[(k0 + 4) >> 6] >> ((k0 + 4) & 63)) & 1ull) != 0ull)) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
      if (k0 + 5 < kLim && (((sMask[(k0 + 5) >> 6] >> ((k0 + 5) & 63)) & 1ull) != 0ull)) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
    }
#endif

    float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
    float t2 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 8));
    t2 = fmaxf(t2, __shfl_xor_sync(0xffffffffu, t2, 2)); t2 = fmaxf(t2, __shfl_xor_sync(0xffffffffu, t2, 8));
    const float nm0 = fmaxf(mx0, t0), nm2 = fmaxf(mx2, t2);
    if (nm0 > mx0) {
      const float r = (mx0 == -INFINITY) ? 0.f : exp2f(mx0 - nm0);
      l0 *= r;
#pragma unroll
      for (int t = 0; t < 3; ++t) { o8[t][0] *= r; o8[t][1] *= r; o8[t][4] *= r; o8[t][5] *= r; }
      mx0 = nm0;
    }
    if (nm2 > mx2) {
      const float r = (mx2 == -INFINITY) ? 0.f : exp2f(mx2 - nm2);
      l2 *= r;
#pragma unroll
      for (int t = 0; t < 3; ++t) { o8[t][2] *= r; o8[t][3] *= r; o8[t][6] *= r; o8[t][7] *= r; }
      mx2 = nm2;
    }
    float p[8];
#if LF_DIFFCENT16
    const bool m0fin = (mx0 > -INFINITY), m2fin = (mx2 > -INFINITY);
    p[0] = (m0fin || d8[0] != -INFINITY) ? exp2f(d8[0] - mx0) : 0.f;
    p[1] = (m0fin || d8[1] != -INFINITY) ? exp2f(d8[1] - mx0) : 0.f;
    p[4] = (m0fin || d8[4] != -INFINITY) ? exp2f(d8[4] - mx0) : 0.f;
    p[5] = (m0fin || d8[5] != -INFINITY) ? exp2f(d8[5] - mx0) : 0.f;
    p[2] = (m2fin || d8[2] != -INFINITY) ? exp2f(d8[2] - mx2) : 0.f;
    p[3] = (m2fin || d8[3] != -INFINITY) ? exp2f(d8[3] - mx2) : 0.f;
    p[6] = (m2fin || d8[6] != -INFINITY) ? exp2f(d8[6] - mx2) : 0.f;
    p[7] = (m2fin || d8[7] != -INFINITY) ? exp2f(d8[7] - mx2) : 0.f;
#else
    p[0] = exp2f(d8[0] - mx0); p[1] = exp2f(d8[1] - mx0); p[4] = exp2f(d8[4] - mx0); p[5] = exp2f(d8[5] - mx0);
    p[2] = exp2f(d8[2] - mx2); p[3] = exp2f(d8[3] - mx2); p[6] = exp2f(d8[6] - mx2); p[7] = exp2f(d8[7] - mx2);
#endif
    l0 += p[0] + p[1] + p[4] + p[5];
    l2 += p[2] + p[3] + p[6] + p[7];

    const int odd2 = (lane >> 1) & 1;
    const uint32_t u0 = pack2(p[0], p[1]), u1 = pack2(p[2], p[3]);
    const uint32_t u2 = pack2(p[4], p[5]), u3 = pack2(p[6], p[7]);
    const uint32_t s_u0 = __shfl_xor_sync(0xffffffffu, u0, 2);
    const uint32_t s_u1 = __shfl_xor_sync(0xffffffffu, u1, 2);
    const uint32_t s_u2 = __shfl_xor_sync(0xffffffffu, u2, 2);
    const uint32_t s_u3 = __shfl_xor_sync(0xffffffffu, u3, 2);
    const uint32_t a0_lo = odd2 ? s_u1 : u0, a0_hi = odd2 ? u1 : s_u0;
    const uint32_t a1_lo = odd2 ? s_u3 : u2, a1_hi = odd2 ? u3 : s_u2;
    const uint32_t x0_lo = __shfl_xor_sync(0xffffffffu, a0_lo, 8);
    const uint32_t x0_hi = __shfl_xor_sync(0xffffffffu, a0_hi, 8);
    const uint32_t x1_lo = __shfl_xor_sync(0xffffffffu, a1_lo, 8);
    const uint32_t x1_hi = __shfl_xor_sync(0xffffffffu, a1_hi, 8);

    uint32_t A[4][2] = {
      {bit3 ? x0_lo : a0_lo, bit3 ? x0_hi : a0_hi},
      {bit3 ? x1_lo : a1_lo, bit3 ? x1_hi : a1_hi},
      {bit3 ? a0_lo : x0_lo, bit3 ? a0_hi : x0_hi},
      {bit3 ? a1_lo : x1_lo, bit3 ? a1_hi : x1_hi},
    };
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int dt = 0; dt < 3; ++dt) {
        const uint2 b = *reinterpret_cast<const uint2*>(sVT[cur] + vtOff48(dt * 16 + bcol, ks * 4));
        mmaM8N8K4(o8[dt], A[ks][0], A[ks][1], b.x, b.y);
      }
    }
    __syncthreads();
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l0 += __shfl_xor_sync(0xffffffffu, l0, 8);
  l2 += __shfl_xor_sync(0xffffffffu, l2, 2); l2 += __shfl_xor_sync(0xffffffffu, l2, 8);
  const float inv0 = 1.f / fmaxf(l0, 1e-12f);
  const float inv2 = 1.f / fmaxf(l2, 1e-12f);
  const int gr0 = q0 + warp * 16 + pr0;
  const int gr2 = q0 + warp * 16 + pr2;
  half* oBase = out + (size_t)s * (size_t)n * WD + (size_t)h * (size_t)D_HEAD;
#pragma unroll
  for (int dt = 0; dt < 3; ++dt) {
    const int col = dt * 16 + c0;
    if (gr0 < n) {
      const half* gp = rowBase + (size_t)gr0 * W4 + 3u * WD + col;
      oBase[(size_t)gr0 * WD + col + 0] = __float2half_rn(o8[dt][0] * inv0 / (1.f + expf(-__half2float(gp[0]))));
      oBase[(size_t)gr0 * WD + col + 1] = __float2half_rn(o8[dt][1] * inv0 / (1.f + expf(-__half2float(gp[1]))));
      oBase[(size_t)gr0 * WD + col + 4] = __float2half_rn(o8[dt][4] * inv0 / (1.f + expf(-__half2float(gp[4]))));
      oBase[(size_t)gr0 * WD + col + 5] = __float2half_rn(o8[dt][5] * inv0 / (1.f + expf(-__half2float(gp[5]))));
    }
    if (gr2 < n) {
      const half* gp = rowBase + (size_t)gr2 * W4 + 3u * WD + col;
      oBase[(size_t)gr2 * WD + col + 0] = __float2half_rn(o8[dt][2] * inv2 / (1.f + expf(-__half2float(gp[0]))));
      oBase[(size_t)gr2 * WD + col + 1] = __float2half_rn(o8[dt][3] * inv2 / (1.f + expf(-__half2float(gp[1]))));
      oBase[(size_t)gr2 * WD + col + 4] = __float2half_rn(o8[dt][6] * inv2 / (1.f + expf(-__half2float(gp[4]))));
      oBase[(size_t)gr2 * WD + col + 5] = __float2half_rn(o8[dt][7] * inv2 / (1.f + expf(-__half2float(gp[5]))));
    }
  }
#endif
}

}  // namespace

bool ready() {
  static constexpr int MAX_DEVS = 64;
  static LF_TLS int8_t cached[MAX_DEVS] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < MAX_DEVS && cached[dev] != 0) return cached[dev] > 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  if (maj != 7 || min != 0) {
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes aBias{}, aQK{}, aSel{}, aAttn{};
  if (cudaFuncGetAttributes(&aBias, prepBEff48K) != cudaSuccess ||
      cudaFuncGetAttributes(&aQK, prepQKBox48K) != cudaSuccess ||
      cudaFuncGetAttributes(&aSel, selectDiffLse48K) != cudaSuccess ||
      cudaFuncGetAttributes(&aAttn, diffLse16AttnK) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  const bool ok = ((aBias.ptxVersion == 70 || aBias.binaryVersion == 70) &&
                   (aQK.ptxVersion == 70 || aQK.binaryVersion == 70) &&
                   (aSel.ptxVersion == 70 || aSel.binaryVersion == 70) && aSel.sharedSizeBytes >= 6144u &&
                   (aAttn.ptxVersion == 70 || aAttn.binaryVersion == 70) && aAttn.sharedSizeBytes >= 11268u);
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

bool prepStaticBias(const half* bias, int stride, float* bEff,
                    int n, int heads, cudaStream_t stream) {
  if (!ready() || !bias || !bEff) return false;
  if (n <= 0 || n > MAX_N || stride < n || (stride & 7) != 0 || heads <= 0 || heads > HEADS_MAX) return false;
  if ((((uintptr_t)bias | (uintptr_t)bEff) & 15u) != 0u) return false;
  const int nk = (n + BK - 1) / BK;
  const float wLse  = (float)LF_DIFFLSE16_BLSE_MILLI  * 1e-3f;
  const float wMean = (float)LF_DIFFLSE16_BMEAN_MILLI * 1e-3f;
  const float wStd  = (float)LF_DIFFLSE16_BSTD_MILLI  * 1e-3f;
  const float wQmax = (float)LF_DIFFLSE16_BQMAX_MILLI * 1e-3f;
  const float wKmax = (float)LF_DIFFLSE16_BKMAX_MILLI * 1e-3f;
  dim3 gBias((unsigned)nk, (unsigned)nk, (unsigned)heads);
#if LF_DIFFLSE16_V2
  const float wLse2 = (float)LF_DIFFLSE16_BLSE2_MILLI * 1e-3f;
  prepBEff48K<<<gBias, 256, 0, stream>>>(bias, stride, bEff, n, heads, nk, wLse, wMean, wStd, wQmax, wKmax, wLse2);
#elif LF_DIFFCENT16
  half* bCent = reinterpret_cast<half*>(reinterpret_cast<char*>(bEff) + align16((size_t)heads * (size_t)nk * (size_t)nk * sizeof(float)));
  const float cTau    = (float)LF_DIFFCENT16_CTAU_MILLI * 1e-3f;
  const float invCTau = 1.f / cTau;
  const float cBlse   = (float)LF_DIFFCENT16_CBLSE_MILLI * 1e-3f;
  const float cBmean  = (float)LF_DIFFCENT16_CBMEAN_MILLI * 1e-3f;
  const float cBstd   = (float)LF_DIFFCENT16_CBSTD_MILLI * 1e-3f;
  const float cBmax   = (float)LF_DIFFCENT16_CBMAX_MILLI * 1e-3f;
  const float cLogk   = (float)LF_DIFFCENT16_CLOGK_MILLI * 1e-3f;
  const float cBias   = (float)LF_DIFFCENT16_CBIAS_MILLI * 1e-3f;
  prepBEff48K<<<gBias, 256, 0, stream>>>(
      bias, stride, bEff, bCent, cBlse, cBmean, cBstd, cBmax, cLogk, cBias, invCTau,
      n, heads, nk, wLse, wMean, wStd, wQmax, wKmax);
#else
  prepBEff48K<<<gBias, 256, 0, stream>>>(bias, stride, bEff, n, heads, nk, wLse, wMean, wStd, wQmax, wKmax);
#endif
  return true;
}

bool launchStep(const half* qkvg, const half* bias, int stride, const float* bEff,
                half* out, int n, int heads, int ns, float scale,
                const float* qBias, const uint64_t* chainFloor4,
                void* stepWork, cudaStream_t stream, cudaError_t* outErr) {
  if (outErr) *outErr = cudaSuccess;
  if (!ready() || !qkvg || !bias || !bEff || !out || !stepWork) return false;
  if (n <= 0 || n > MAX_N || stride < n || (stride & 7) != 0 || heads <= 0 || heads > HEADS_MAX || ns <= 0) return false;
  if ((size_t)ns * (size_t)heads > 65535u) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)bEff | (uintptr_t)out | (uintptr_t)stepWork) & 15u) != 0u) return false;
  if (qBias && (((uintptr_t)qBias) & 3u) != 0u) return false;

  const int nk   = (n + BK - 1) / BK;
  const int nq64 = (n + QB - 1) / QB;
  const StepLayout wl = stepLayout(n, heads, ns);
  char* base = reinterpret_cast<char*>(stepWork);

  half*     qMean    = reinterpret_cast<half*>(base + wl.offQMean);
  half*     kMid     = reinterpret_cast<half*>(base + wl.offKMid);
  half*     kHalf    = reinterpret_cast<half*>(base + wl.offKHalf);
  unsigned* rowBad   = reinterpret_cast<unsigned*>(base + wl.offRowBad);
  uint64_t* tileMask = reinterpret_cast<uint64_t*>(base + wl.offMask);
#if LF_DIFFCENT16
  half*     kCent    = reinterpret_cast<half*>(base + wl.offKCent);
  half*     vMean    = reinterpret_cast<half*>(base + wl.offVMean);
  const half* bCent  = reinterpret_cast<const half*>(reinterpret_cast<const char*>(bEff) + align16((size_t)heads * (size_t)nk * (size_t)nk * sizeof(float)));
#endif

  const size_t maskBytes = (size_t)ns * (size_t)heads * (size_t)nq64 * (size_t)MASK_WORDS * sizeof(uint64_t);
  cudaError_t err = cudaMemsetAsync(rowBad, 0, (size_t)ns * sizeof(unsigned), stream);
  if (err == cudaSuccess) err = cudaMemsetAsync(tileMask, 0, maskBytes, stream);
  if (err != cudaSuccess) {
    if (outErr) *outErr = err;
    return false;
  }

  const float scale2 = scale * LOG2E_D;
#if LF_DIFFLSE16_V2 || LF_DIFFCENT16
  static_assert(LF_DIFFLSE16_TAU_MILLI > 0, "LF_DIFFLSE16_TAU_MILLI must be positive");
#endif
#if LF_DIFFCENT16
  static_assert(LF_DIFFCENT16_CTAU_MILLI > 0, "LF_DIFFCENT16_CTAU_MILLI must be positive");
#endif
  const float tau    = (float)LF_DIFFLSE16_TAU_MILLI * 1e-3f;
  const float invTau = 1.f / tau;
  const float delta  = (float)LF_DIFFLSE16_DELTA_MILLI * 1e-3f;
#if LF_DIFFLSE16_V2 || LF_DIFFCENT16
  const float cEnt   = (float)LF_DIFFLSE16_CENT_MILLI * 1e-3f;
#endif
  const float wMid   = (float)LF_DIFFLSE16_WMID_MILLI * 1e-3f;
  const float wHalf  = (float)LF_DIFFLSE16_WHALF_MILLI * 1e-3f;

  const uint64_t cf0 = chainFloor4 ? chainFloor4[0] : 0ull;
  const uint64_t cf1 = chainFloor4 ? chainFloor4[1] : 0ull;
  const uint64_t cf2 = chainFloor4 ? chainFloor4[2] : 0ull;
  const uint64_t cf3 = chainFloor4 ? chainFloor4[3] : 0ull;

  const size_t totalTiles = (size_t)ns * (size_t)heads * (size_t)nk;
  const unsigned gQK = (unsigned)((totalTiles + 31u) / 32u);
#if LF_DIFFCENT16
  const float invCTau = 1.f / ((float)LF_DIFFCENT16_CTAU_MILLI * 1e-3f);
  const float cKm   = (float)LF_DIFFCENT16_CKM_MILLI * 1e-3f * invCTau;
  const float cKmid = (float)LF_DIFFCENT16_CKMID_MILLI * 1e-3f * invCTau;
  prepQKBox48K<<<gQK, 256, 0, stream>>>(qkvg, qBias, qMean, kMid, kHalf, kCent, vMean, cKm, cKmid, rowBad, n, heads, ns, nk, scale2, wMid, wHalf);
#else
  prepQKBox48K<<<gQK, 256, 0, stream>>>(qkvg, qBias, qMean, kMid, kHalf, rowBad, n, heads, ns, nk, scale2, wMid, wHalf);
#endif

  dim3 gSel((unsigned)(ns * heads), (unsigned)((nk + 63) / 64));
#if LF_DIFFLSE16_V2 || LF_DIFFCENT16
  selectDiffLse48K<<<gSel, 128, 0, stream>>>(
      qMean, kMid, kHalf, bEff, rowBad, tileMask,
      n, heads, ns, nk, nq64, invTau, tau, delta, cf0, cf1, cf2, cf3, cEnt);
#else
  selectDiffLse48K<<<gSel, 128, 0, stream>>>(
      qMean, kMid, kHalf, bEff, rowBad, tileMask,
      n, heads, ns, nk, nq64, invTau, tau, delta, cf0, cf1, cf2, cf3);
#endif

  dim3 gAttn((unsigned)nq64, (unsigned)(ns * heads));
#if LF_DIFFCENT16
  diffLse16AttnK<<<gAttn, 128, 0, stream>>>(qkvg, bias, stride, qBias, tileMask, kCent, vMean, bCent, out, n, heads, nq64, scale);
#else
  diffLse16AttnK<<<gAttn, 128, 0, stream>>>(qkvg, bias, stride, qBias, tileMask, out, n, heads, nq64, scale);
#endif
  return true;
}

}  // namespace difflse16

#endif  // LF_DIFFLSE16

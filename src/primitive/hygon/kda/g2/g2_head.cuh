// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Vendored from the hip_kda G2 kernels (csrc/g2); kept byte-aligned with upstream.
// clang-format off
// F1 (PLAN_FLASHTRAIN.md): the head of the G2 pipeline in HIP, replacing the FLA Triton
// scaffolds on the default path.  Same formulas as FLA; reduction / scan ORDER differs, so
// the outputs are not bitwise FLA (FP64-adjudicated, like every G2 stage).
//   g2_l2n2_kernel     l2norm_fwd for q AND k (grid.y): rstd = 1/sqrt(sum(x^2) + 1e-6),
//                      y = bf16(x * rstd); 16 lanes x 16 B per token row, fixed shfl tree.
//   g2_gate_kernel     chunk-local cumsum (x scale after the scan) of
//                        GATE=1: lower_bound * sigmoid(exp(A_log) * (g + dt_bias))   (kda_gate_chunk_cumsum)
//                        GATE=0: g as given                                           (chunk_local_cumsum)
//                      per (chunk, head): lane c owns columns 2c, 2c+1; four quarter-CTAs scan
//                      16 rows each serially and add the lower quarters' totals (fixed order).
//                      VL: packed rows, rows r >= clen neither read nor written.
//   g2_beta_sig_kernel fused_beta_sigmoid: y(fp32) = scale * sigmoid(x).
#include "g2_common.h"

namespace g2 {

// 16 lanes per row, 8 bf16 (16 B) per lane, 16 rows per CTA; fixed 4-step shfl tree.
__global__ void __launch_bounds__(256) g2_l2n2_kernel(
        const short* __restrict__ q, const short* __restrict__ k, short* __restrict__ qn,
        short* __restrict__ kn, float* __restrict__ q_rstd, float* __restrict__ k_rstd,
        long nrows) {
    const long row = (long)blockIdx.x * 16 + (threadIdx.x >> 4);
    const int j = threadIdx.x & 15;                               // 8 columns per lane
    if (row >= nrows) return;                                     // whole 16-lane groups
    const bool isk = blockIdx.y != 0;
    const short* x = isk ? k : q;
    short* y = isk ? kn : qn;
    float* rstd = isk ? k_rstd : q_rstd;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + row * 128 + j * 8);
    const short* e = reinterpret_cast<const short*>(&raw);
    float f[8], ss = 0.f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) { f[u] = bf2f(e[u]); ss += f[u] * f[u]; }
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor(ss, off, 64);   // within the group
    const float rs = 1.f / sqrtf(ss + 1e-6f);
    if (j == 0) rstd[row] = rs;
    uint4 out;
    short* o = reinterpret_cast<short*>(&out);
    #pragma unroll
    for (int u = 0; u < 8; ++u) o[u] = bf_rne(f[u] * rs);
    *reinterpret_cast<uint4*>(y + row * 128 + j * 8) = out;
}

struct GateParams {
    const void* g_raw;            // GATE=1: bf16, GATE=0: fp32
    const float* A_log; const float* dt_bias;
    float* g_out;
    float lower_bound, scale;
    int H;
    const int* ctok; const int* clen;   // varlen phase 2 (null = dense)
    int NT = 0, order = 0, order_m = 4; // kra P-938o2: CTA visiting order (g2_cta_order)
    float* gn_raw = nullptr;
    float* gn = nullptr;
    float* gn_nat = nullptr;
    int kp = 0;
};

// Lane c (0..63) owns columns 2c, 2c+1; quarter w (0..3) scans rows [16w, 16w+16)
// serially; quarter totals meet in LDS and each quarter adds the lower quarters' totals
// in fixed order (q0 + q1 + ...).
template <int GATE, bool VL>
__global__ void __launch_bounds__(256) g2_gate_kernel(GateParams p) {
    // Z6: the VL and dense instantiations compiled to different FMA contraction choices
    // (identical source, different guards -> different scheduling), giving ~1-2 bf16 ulp
    // between the two instances on full chunks.  Pin contraction off for the whole body
    // so both instantiations emit identical arithmetic.
    #pragma clang fp contract(off)
#if G2_ARCH_946
    __shared__ __align__(16) float2 sTot[8][64];
#else
    __shared__ float2 sTot[4][64];
#endif
    int i, hh;
    g2_cta_order(p.order, p.order_m, p.H, p.NT, i, hh);   // kra P-938o2
    const int c = threadIdx.x & 63, w = threadIdx.x >> 6;
    const long t0 = g2_row_tok<VL>(p.ctok, i);
    const int cl = g2_row_len<VL>(p.clen, i);
    if constexpr (VL) {
        if (cl == 0) return;  // trailing slack chunk
    }
#if G2_ARCH_946
    if constexpr (GATE == 1 && KDA_B1_SIG) {
        // Bit-identical to g2_wu_946_4cta_fg_kernel Phase 0 (8-block x 8-row Kahan scan, 16B stores).
        typedef float pf2 __attribute__((ext_vector_type(2)));
        auto ps = [](pf2 a, pf2 b) {
            #pragma clang fp contract(off)
            return __builtin_elementwise_fma(b, pf2{-1.f, -1.f}, a);
        };
        const int tid = threadIdx.x;
        const int c32 = tid & 31, b8 = tid >> 5, vq = c32 << 2, r0_ = b8 << 3;
        const size_t rstride = (size_t)p.H * 128;
        const size_t sbase = ((size_t)t0 * p.H + hh) * 128;
        const uint32_t rs32 = (uint32_t)p.H * 128u;
        const short* const g_raw = reinterpret_cast<const short*>(p.g_raw);
        float* const g_out = p.g_out;
        const float A_val = expf(p.A_log[hh]);
        const f4 dt4 = ld16f(p.dt_bias + hh * 128 + vq);
        const pf2 dt_lo = {dt4[0], dt4[1]}, dt_hi = {dt4[2], dt4[3]};
        const pf2 mA_rln2 = {-A_val * 1.4426950408889634f, -A_val * 1.4426950408889634f};
        const pf2 lb2 = {p.lower_bound, p.lower_bound};
        const pf2 gsc2 = {p.scale, p.scale};
        g2_vl_dispatch<VL>(cl, [&](auto mode_) {
            constexpr int M = decltype(mode_)::value;
            auto wa = [&](auto* base, int j, int vq_) {
                using E = std::remove_pointer_t<decltype(base)>;
                if constexpr (M == 2) return base + sbase + (size_t)j * rstride + vq_;
                else return reinterpret_cast<E*>(reinterpret_cast<std::conditional_t<std::is_const_v<E>, const char*, char*>>(base + sbase)
                                                 + (uint32_t)((uint32_t)j * rs32 + (uint32_t)vq_) * (uint32_t)sizeof(E));
            };
            pf2 rn_lo = {0.f, 0.f}, cm_lo = {0.f, 0.f};
            pf2 rn_hi = {0.f, 0.f}, cm_hi = {0.f, 0.f};
            pf2 vp_lo[8], vp_hi[8];
            #pragma unroll
            for (int gh = 0; gh < 2; ++gh) {
                v4bh gr[4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r = r0_ + 4 * gh + s;
                    gr[s] = g2_row_ok<M>(r, cl) ? *reinterpret_cast<const v4bh*>(wa(g_raw, r, vq)) : v4bh{0, 0, 0, 0};
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    #pragma clang fp contract(off)
                    const int u = 4 * gh + s;
                    const pf2 g_lo = {bf2f(gr[s][0]), bf2f(gr[s][1])};
                    const pf2 g_hi = {bf2f(gr[s][2]), bf2f(gr[s][3])};
                    const pf2 e_lo = (g_lo + dt_lo) * mA_rln2;
                    const pf2 e_hi = (g_hi + dt_hi) * mA_rln2;
                    const pf2 ex_lo = pf2{__builtin_amdgcn_exp2f(e_lo.x), __builtin_amdgcn_exp2f(e_lo.y)} + 1.f;
                    const pf2 ex_hi = pf2{__builtin_amdgcn_exp2f(e_hi.x), __builtin_amdgcn_exp2f(e_hi.y)} + 1.f;
                    const pf2 gt_lo = lb2 * pf2{__builtin_amdgcn_rcpf(ex_lo.x), __builtin_amdgcn_rcpf(ex_lo.y)};
                    const pf2 gt_hi = lb2 * pf2{__builtin_amdgcn_rcpf(ex_hi.x), __builtin_amdgcn_rcpf(ex_hi.y)};
                    if constexpr (M == 2) {
                        if (r0_ + u < cl) {
                            {
                                const pf2 y = ps(gt_lo, cm_lo), t = rn_lo + y;
                                cm_lo = ps(ps(t, rn_lo), y); rn_lo = t;
                            }
                            {
                                const pf2 y = ps(gt_hi, cm_hi), t = rn_hi + y;
                                cm_hi = ps(ps(t, rn_hi), y); rn_hi = t;
                            }
                        }
                        vp_lo[u] = ps(rn_lo, cm_lo);
                        vp_hi[u] = ps(rn_hi, cm_hi);
                    } else {
                        {
                            const pf2 y = ps(gt_lo, cm_lo), t = rn_lo + y;
                            cm_lo = ps(ps(t, rn_lo), y); rn_lo = t; vp_lo[u] = ps(rn_lo, cm_lo);
                        }
                        {
                            const pf2 y = ps(gt_hi, cm_hi), t = rn_hi + y;
                            cm_hi = ps(ps(t, rn_hi), y); rn_hi = t; vp_hi[u] = ps(rn_hi, cm_hi);
                        }
                    }
                }
            }
            const pf2 tot_lo = ps(rn_lo, cm_lo);
            const pf2 tot_hi = ps(rn_hi, cm_hi);
            f4* const sT = reinterpret_cast<f4*>(sTot);
            sT[b8 * 32 + c32] = f4{tot_lo.x, tot_lo.y, tot_hi.x, tot_hi.y};
            lds_barrier();
            const int last_b = (M == 2 ? (cl - 1) : 63) >> 3;
            pf2 cy_lo = {0.f, 0.f}, cq_lo = {0.f, 0.f};
            pf2 cy_hi = {0.f, 0.f}, cq_hi = {0.f, 0.f};
            pf2 carry_lo = {0.f, 0.f}, carry_hi = {0.f, 0.f};
            if constexpr (M == 2) {
                for (int b = 0; b <= last_b; ++b) {
                    #pragma clang fp contract(off)
                    const pf2 c_lo = ps(cy_lo, cq_lo);
                    const pf2 c_hi = ps(cy_hi, cq_hi);
                    if (b == b8) {
                        carry_lo = c_lo;
                        carry_hi = c_hi;
                    }
                    const f4 st = sT[b * 32 + c32];
                    if (b == last_b) {
                        cy_lo = (pf2{st[0], st[1]} + c_lo) * gsc2;
                        cy_hi = (pf2{st[2], st[3]} + c_hi) * gsc2;
                        break;
                    }
                    {
                        const pf2 y = ps(pf2{st[0], st[1]}, cq_lo), t = cy_lo + y;
                        cq_lo = ps(ps(t, cy_lo), y); cy_lo = t;
                    }
                    {
                        const pf2 y = ps(pf2{st[2], st[3]}, cq_hi), t = cy_hi + y;
                        cq_hi = ps(ps(t, cy_hi), y); cy_hi = t;
                    }
                }
            } else {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    #pragma clang fp contract(off)
                    const pf2 c_lo = ps(cy_lo, cq_lo);
                    const pf2 c_hi = ps(cy_hi, cq_hi);
                    if (b == b8) {
                        carry_lo = c_lo;
                        carry_hi = c_hi;
                    }
                    const f4 st = sT[b * 32 + c32];
                    if (b == 7) {
                        cy_lo = (pf2{st[0], st[1]} + c_lo) * gsc2;
                        cy_hi = (pf2{st[2], st[3]} + c_hi) * gsc2;
                    } else {
                        {
                            const pf2 y = ps(pf2{st[0], st[1]}, cq_lo), t = cy_lo + y;
                            cq_lo = ps(ps(t, cy_lo), y); cy_lo = t;
                        }
                        {
                            const pf2 y = ps(pf2{st[2], st[3]}, cq_hi), t = cy_hi + y;
                            cq_hi = ps(ps(t, cy_hi), y); cy_hi = t;
                        }
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                #pragma clang fp contract(off)
                const int j = r0_ + u;
                if (g2_row_ok<M>(j, cl)) {
                    const pf2 glo = (vp_lo[u] + carry_lo) * gsc2;
                    const pf2 ghi = (vp_hi[u] + carry_hi) * gsc2;
                    *reinterpret_cast<f4*>(wa(g_out, j, vq)) = f4{glo.x, glo.y, ghi.x, ghi.y};
                }
            }
            if (b8 == 7 && p.gn != nullptr) {
                const f4 gl_reg = {cy_lo.x, cy_lo.y, cy_hi.x, cy_hi.y};
                const size_t gn_base = ((size_t)hh * p.NT + i) * 128;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int d = vq + e;
                    const float x = gl_reg[e];
                    const float ev = exp2f(x);
                    const int a = d >> 4, b_ = (d >> 2) & 3, cc = d & 3;
                    const size_t go = gn_base + (size_t)a * 16 + cc * 4 + b_;
                    p.gn[go] = ev;
                    if (p.kp) {
                        const size_t gj = gn_base + d;
                        p.gn_nat[gj] = ev;
                        p.gn_raw[gj] = x;
                    } else {
                        p.gn_raw[go] = x;
                    }
                }
            }
        });
        return;
    }
#endif
    const size_t step = (size_t)p.H * 128;
    const size_t base = ((size_t)t0 * p.H + hh) * 128 + 2 * c;
    float A = 0.f, dt0 = 0.f, dt1 = 0.f;
    if constexpr (GATE == 1) {
        A = expf(p.A_log[hh]);
        const float2 d2 = *reinterpret_cast<const float2*>(p.dt_bias + hh * 128 + 2 * c);
        dt0 = d2.x; dt1 = d2.y;
    }
    const int r0 = 16 * w;
    float2 v[16];
    #pragma unroll
    for (int u = 0; u < 16; ++u) {                      // independent loads first (ILP)
        const int r = r0 + u;
        float2 x = float2{0.f, 0.f};
        if (!VL || r < cl) {
            if constexpr (GATE == 1) {
                const short2 s2 = *reinterpret_cast<const short2*>(
                    reinterpret_cast<const short*>(p.g_raw) + base + (size_t)r * step);
                x = float2{bf2f(s2.x) + dt0, bf2f(s2.y) + dt1};
            } else {
                x = *reinterpret_cast<const float2*>(
                    reinterpret_cast<const float*>(p.g_raw) + base + (size_t)r * step);
            }
        }
        v[u] = x;
    }
    // Compensated (Kahan) scan: the prefix error stays O(1) ulp instead of growing with
    // the row index (FLA's tl.cumsum tree is O(log n)); the compensation rides along into
    // the carry so every prefix is the correctly-rounded-ish sum of its gates.
    float2 run = float2{0.f, 0.f}, cmp = float2{0.f, 0.f};
#if G2_SIGFAST
    bool fast = false;                                  // kra P-938sg (gfx938): range-free sigmoid when proven
    if constexpr (GATE == 1 && !KDA_B1_SIG) {           // kra P-938sd: B1 never reads the range test
        float mx = 0.f, sx = 0.f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) { g2_sig_acc(A * v[u].x, mx, sx); g2_sig_acc(A * v[u].y, mx, sx); }
        fast = g2_sig_fast(mx, sx);
    }
#endif
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        float2 gt = v[u];
        if constexpr (GATE == 1) {
#if G2_SIGFAST
#if KDA_B1_SIG
            if (true) {
                gt.x = p.lower_bound * g2_sig_b1(A * gt.x);
                gt.y = p.lower_bound * g2_sig_b1(A * gt.y);
            } else
#endif
            if (fast) {
                gt.x = p.lower_bound * rcp1(1.f + expf_core(-(A * gt.x)));
                gt.y = p.lower_bound * rcp1(1.f + expf_core(-(A * gt.y)));
            } else
#endif
            {
            gt.x = p.lower_bound * (1.f / (1.f + expf(-(A * gt.x))));
            gt.y = p.lower_bound * (1.f / (1.f + expf(-(A * gt.y))));
            }
        }
        if (VL && r0 + u >= cl) gt = float2{0.f, 0.f};  // rows past the end add nothing
        {
            const float yx = gt.x - cmp.x, tx = run.x + yx;
            cmp.x = (tx - run.x) - yx; run.x = tx;
            const float yy = gt.y - cmp.y, ty = run.y + yy;
            cmp.y = (ty - run.y) - yy; run.y = ty;
        }
        v[u] = float2{run.x, run.y};
    }
    sTot[w][c] = float2{run.x - cmp.x, run.y - cmp.y};   // quarter total, compensation folded
    __syncthreads();
    float2 carry = float2{0.f, 0.f}, cc = float2{0.f, 0.f};
    for (int b = 0; b < w; ++b) {                        // fixed order, compensated
        const float yx = sTot[b][c].x - cc.x, tx = carry.x + yx;
        cc.x = (tx - carry.x) - yx; carry.x = tx;
        const float yy = sTot[b][c].y - cc.y, ty = carry.y + yy;
        cc.y = (ty - carry.y) - yy; carry.y = ty;
    }
    carry = float2{carry.x - cc.x, carry.y - cc.y};
    const int last_r = VL ? cl - 1 : 63;
    float2 last_out = float2{0.f, 0.f};
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int r = r0 + u;
        if (!VL || r < cl) {
            const float2 out = float2{(v[u].x + carry.x) * p.scale, (v[u].y + carry.y) * p.scale};
            *reinterpret_cast<float2*>(p.g_out + base + (size_t)r * step) = out;
            if constexpr (VL) {
                if (r == last_r) last_out = out;
            } else if (u == 15) {
                last_out = out;
            }
        }
    }
    if (p.gn != nullptr && last_r >= r0 && last_r < r0 + 16) {
        const size_t gn_base = ((size_t)hh * p.NT + i) * 128;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int d = 2 * c + e;
            const float x = e == 0 ? last_out.x : last_out.y;
            const float ev = exp2f(x);
            const int a = d >> 4, b_ = (d >> 2) & 3, cc = d & 3;
            const size_t go = gn_base + (size_t)a * 16 + cc * 4 + b_;
            p.gn[go] = ev;
            if (p.kp) {
                const size_t gj = gn_base + d;
                p.gn_nat[gj] = ev;
                p.gn_raw[gj] = x;
            } else {
                p.gn_raw[go] = x;
            }
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(256) g2_beta_sig_kernel(const T* __restrict__ x,
                                                         float* __restrict__ y, float scale,
                                                         long n) {
    const long t = (long)blockIdx.x * 256 + threadIdx.x;
    if (t >= n) return;
    float v;
    if constexpr (sizeof(T) == 2) v = bf2f(reinterpret_cast<const short*>(x)[t]);
    else v = reinterpret_cast<const float*>(x)[t];
    y[t] = scale * (1.f / (1.f + expf(-v)));
}

}  // namespace g2

extern "C" int g2_head_l2n2(const void* q, const void* k, void* qn, void* kn, void* q_rstd,
                            void* k_rstd, long rows, hipStream_t s) {
    if (rows <= 0) return 0;
    hipLaunchKernelGGL(g2::g2_l2n2_kernel, dim3((unsigned)((rows + 15) / 16), 2), dim3(256), 0, s,
                       (const short*)q, (const short*)k, (short*)qn, (short*)kn, (float*)q_rstd,
                       (float*)k_rstd, rows);
    return (int)hipGetLastError();
}

// NT chunks x H heads; dense (ctok == null): chunk i = rows [64i, 64i+64).
extern "C" int g2_head_gate2(const void* g_raw, const void* A_log, const void* dt_bias,
                             void* g_out, double lower_bound, double scale, int gate, int NT,
                             int H, const int* ctok, const int* clen,
                             void* gn_raw, void* gn, void* gn_nat, int kp, hipStream_t s) {
    if (NT <= 0) return 0;
    if ((ctok == nullptr) != (clen == nullptr)) return -1;
    g2::GateParams p{g_raw, (const float*)A_log, (const float*)dt_bias, (float*)g_out,
                     (float)lower_bound, (float)scale, H, ctok, clen};
    p.NT = NT;
    p.gn_raw = (float*)gn_raw; p.gn = (float*)gn; p.gn_nat = (float*)gn_nat; p.kp = kp;
    p.order = (int)g2::g2_env_long("KDA_G2_GATE_ORDER", g2::g2_cur_gfx938() && H % 32 == 0 ? 1 : 0);
    p.order_m = (int)g2::g2_env_long("KDA_G2_GATE_ORDER_M", 4);
    if (p.order == 3 && (p.order_m < 1 || H % p.order_m)) p.order = 0;
    const dim3 grid(NT, H), blk(256);
    if (gate) {
        if (ctok) hipLaunchKernelGGL((g2::g2_gate_kernel<1, true>), grid, blk, 0, s, p);
        else hipLaunchKernelGGL((g2::g2_gate_kernel<1, false>), grid, blk, 0, s, p);
    } else {
        if (ctok) hipLaunchKernelGGL((g2::g2_gate_kernel<0, true>), grid, blk, 0, s, p);
        else hipLaunchKernelGGL((g2::g2_gate_kernel<0, false>), grid, blk, 0, s, p);
    }
    return (int)hipGetLastError();
}

extern "C" int g2_head_gate(const void* g_raw, const void* A_log, const void* dt_bias,
                            void* g_out, double lower_bound, double scale, int gate, int NT,
                            int H, const int* ctok, const int* clen, hipStream_t s) {
    return g2_head_gate2(g_raw, A_log, dt_bias, g_out, lower_bound, scale, gate, NT, H, ctok, clen,
                         nullptr, nullptr, nullptr, 0, s);
}


extern "C" int g2_head_beta_sigmoid(const void* x, int x_bf16, void* y, double scale, long n,
                                    hipStream_t s) {
    if (n <= 0) return 0;
    const unsigned g = (unsigned)((n + 255) / 256);
    if (x_bf16)
        hipLaunchKernelGGL(g2::g2_beta_sig_kernel<short>, dim3(g), dim3(256), 0, s,
                           (const short*)x, (float*)y, (float)scale, n);
    else
        hipLaunchKernelGGL(g2::g2_beta_sig_kernel<float>, dim3(g), dim3(256), 0, s,
                           (const float*)x, (float*)y, (float)scale, n);
    return (int)hipGetLastError();
}

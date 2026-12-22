// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Vendored from the hip_kda G2 kernels (csrc/g2); kept byte-aligned with upstream.
// clang-format off
// S3-9/S3-11: recompute_w_u as one HIP kernel emitting ALL P1/P2 native operands.
//
// Math (FLA wy_fast.recompute_w_u_fwd, dense, safe-gate tier):
//   kb = bf16((k * beta) * 2^g)        w = A @ kb      (A = saved Akk, the UT inverse)
//   vb = bf16(v * beta)                u = A @ vb
//   kg = bf16(k * 2^(gn - g))  (gn = chunk-last g row)  -> A form (KgA) + B form (Kn)
//   qg = bf16(q * 2^g)                                       -> B form (Qn)
// The MMAC tier matches FLA (bf16 operands, fp32 accumulate); outputs verified
// bitwise against the FLA + torch-conversion reference chain.
//
// S3-11 structure: ONE 17.4KB LDS slab reused by the MMAC phases (kbT / vbT) plus
// a 16.9KB row-major tile for the gated emits -- ~34KB total but only ONE of the
// two slabs is live per phase... (both are declared, 34.6KB, 1 CTA/CU was the S3-9
// trap) -- instead the tile reuses the SAME storage via a union, keeping peak LDS
// at 17.4KB so 2+ CTAs fit per CU.
//
// T1 (GLM): the phase-1/2 fill loops additionally emit P3's two B5 operands
// straight from the k/g and v loads they already perform:
//   kgB = bf16(k * 2^g)   absolute gate -- NOT the 2^(gn-g) of phases 3/4, no beta
//   vB  = v               raw bf16, no beta
// both in the vB layout = A form with the row low nibble pi16-permuted and the
// P3 block order (i*H + hh).  The source quad is contiguous on BOTH sides, so the
// permutation only moves the quad base -- one extra 8B store per quad, no LDS
// round-trip, and the two layout2 convert2 calls (which re-read k/g/v, ~400 MB
// at 8K/48) disappear from B5.
//
// T2 instrumentation: G2_WU_STOP=N (env, read at launch) makes every CTA return
// right after stage N -- 1 sBeta/sGl/sA+fill1(kbT+kgB+KgA/Kn), 2 w-MMAC,
// 3 Wn/Wb emit, 4 fill2, 5 u-MMAC, 6 Un emit, 7 Qn direct pass; 0 = full.
// Stage costs come from consecutive differences (tests/g2/probe_wu_stages.py).
// Uniform branch, no data effect at stop=0.
//
// T2 round 2: (a) C-pi -- kbT staged with pi16-permuted rows so the w-MMAC C
// fragment holds lane-contiguous native Wn columns: the Wn emit is ONE aligned
// 8B quad per lane (was 4 stride-64 scalars) and Wb lands at stride 4 (was 16);
// vbT/u-MMAC keep identity staging (Un's C form IS the fragment layout).
// (b) A cached in LDS (both MMAC phases re-read it, 50 MB each).  (c) Qn
// emitted by a light standalone pass instead of the slab-tile round-trip.
//
// Emitting from the MMAC C fragments is free of layout translation except the
// known swaps: lane l holds (row = l&15, col = (l>>4)+4e), so the A form needs
// stride-64 scalars, the B form stride-16, the C form l*4 vecs.
#include "g2_common.h"

#include <type_traits>
namespace g2 {

struct WuParams {
    const short* k; const short* v; const short* q; const float* beta; const short* A;
    const float* g;
    short* Wn; short* Wb; short* Un; short* KgA; short* Kn; short* Qn;
    short* kgB; short* vB;
    int H, NT;
    const int* ctok; const int* clen;   // varlen phase 2 (null = dense)
    int stop;      // T2 staged timing (G2_WU_STOP): 0 = full kernel; 1..9 return
                   // right after the named stage (uniform branch, no data effect)
    int kp = 0;    // kra P-61e: Kn lane-permuted (H <= KPERM_MAX_H)
    const short* HbN = nullptr;   // kra P-82: saved bN(h) -> v_new = u - W h formed here (VnOut)
    short* VnOut = nullptr;
    int order = 0;   // kra P-95: CTA visiting order (see g2_wu_kernel)
    int order_m = 4; // order 3: heads interleaved per chunk (divides H)
};

// vB-layout quad base for source quad (row j, column vq..vq+3): A form with the
// row low nibble pi16-permuted and the P3 block order (g2_layout2 L2_KGB/L2_VB).
__device__ __forceinline__ size_t wu_vb_quad(int j, int vq, size_t nblk3) {
    return nblk3 + (size_t)(4 * pi16(j & 15) + 64 * ((vq & 15) >> 2)
                            + 256 * (vq >> 4) + 2048 * (j >> 4));
}

constexpr int kPadJ2 = 68;
constexpr int kPadA = 68;   // sA row stride (shorts): 136 B rows spread the MMAC A-fragment reads over all banks

// kra P-938m (ds_read_m; semantics identical on gfx936 / gfx938, dsm16.hip): ds_read_m32x16_b16 -- in every 16-lane group, lane j receives element j % 8 of the
// 16 B rows addressed by the group's source lanes (j / 8) + {0, 4, 8, 12, 2, 6, 10, 14} (verified on BW1102 with
// random addresses).  The u phase stages vb in its natural [j][v] layout (one 8 B store per thread instead of
// four transposed b16 stores) and reads each pair of MMAC B fragments (js = 2jp, 2jp + 1) with one instruction:
// the same register values, the same per-accumulator MMAC order.
// gfx938 only: on gfx936 the same layouts measured neutral (wu 144 vs 145 us), so its production path stays as is
#if G2_ARCH_938P && __has_builtin(__builtin_hcu_ds_read_m32x16_bf16)
#define G2_WU_MLS 1
#else
#define G2_WU_MLS 0
#endif
// kra P-938r (gfx938 only): A fragments in VGPRs (each wave reads only its own 16 rows of A; no sA: LDS 26880 ->
// 18176 B) and no exp2f(g) / kg carried from phase 1 to phase 3 (phase 3 re-reads k / g, the same expressions).
// Bandwidth for registers: wu 1.06-1.10x on gfx938, 0.86-0.95x on gfx936 (5 interleaved reps each), so gfx938 only.
// A VGPR cap of 168 (3 CTAs per CU) spills and loses on both (0.82-0.90x).
#if G2_ARCH_938P
#define G2_WU_LEAN 1
#else
#define G2_WU_LEAN 0
#endif
// kra P-938cg (gfx938): phase 1's exp2f(g) quads are carried to phase 3 (32 VGPRs) instead of phase 3 re-reading g.
// R70: wu runs 3 CTAs per CU bound by its 18 KB LDS, not by VGPRs, so the registers P-938r saved are free again.
// Same values (the same exp2f of the same g quad) -> bit-identical.
#if G2_WU_LEAN && !defined(G2_WU_CARRYG)
#define G2_WU_CARRYG 1
#elif !defined(G2_WU_CARRYG)
#define G2_WU_CARRYG 0
#endif
constexpr int kPadN = 136;   // natural vb row stride (shorts, 272 B): 64 x 136 = the slab's 128 x 68
// The j row lane l addresses as an MLS source for B-fragment pair jp: source offset o (even part) feeds
// output element ie = position of o in {0, 4, 8, 12, 2, 6, 10, 14}; ie < 4 -> js = 2jp, else js = 2jp + 1.
__device__ __forceinline__ int wu_mls_row(int l, int jp) {
    const int o = l & 14, g = l >> 4;
    const int ie = (o & 2) ? 4 + (o >> 2) : (o >> 2);
    return 16 * (2 * jp + (ie >> 2)) + 4 * g + (ie & 3);
}
// kra P-938m2: v_new's saved-h B tiles in the natural [k][v] layout (2 slabs x 128 k x 32 v = the slab's 8192 shorts),
// written as one 8 B quad per HbN lane (4 consecutive v of one k) and read back with ds_read_m32x16 as B-fragment pairs
// (kt = 2jp, 2jp + 1).  The 16 B granule index (v >> 3) is XOR-ed with 2 ((k >> 1) & 1) so that a read instruction's
// 64 granules (32 k rows x 2 granules) fall evenly on the 8 bank slots.
// kra P-938bc4: granule XOR 2 (k1 ^ k2) + k3 instead of 2 k1.  ds_read_m32x16 serves 8 lanes per cycle (equal lane bits
// (1 ^ 4, 3, 5), examples/kda/gfx938/lds_m_bank.hip): their rows differ in k bit 0 and in k bits 2 / 4 together, which the
// k2 term now separates (2-way -> conflict-free); a staging store group (16 k, one v) spreads over 8 granule slots
// instead of 4 (4-way -> 2-way).  Per CTA (bank model; hipprof totals match): 1792 -> 256 conflict cycles.
__device__ __forceinline__ int wu_hbn_idx(int sp, int k, int v) {
    return sp * 4096 + k * 32 + ((((v >> 3) ^ ((((k >> 1) ^ (k >> 2)) & 1) << 1) ^ ((k >> 3) & 1))) << 3) + (v & 7);
}
// kra P-938bc4: unpadded natural vb rows (L16, PN 128) with the 16 B granule (v >> 3) XOR-ed by 2 (j & 1) + 4 ((j >> 2) & 1):
// the 4 rows x 2 granules of one ds_read_m32x16 lane group (rows j, j ^ 1, j ^ 20, j ^ 21) then fall on 8 distinct slots
// (4-way -> conflict-free, 1536 -> 0 cycles per CTA); the fill stores (16 consecutive 8 B of one row) stay conflict-free.
// Padded rows (PN 136) keep the plain layout: 1 granule shift per row already leaves only the 2-way minimum there.
template <int PN>
__device__ __forceinline__ int wu_nat(int j, int v) {
    const int x = PN == 128 ? (((j & 1) << 1) | (((j >> 2) & 1) << 2)) : 0;
    return j * PN + ((((v >> 3) ^ x) & 15) << 3) + (v & 7);
}

// V1 (kra P-1): bank-conflict-free LDS layouts.  Pure address remaps -- every value is
// computed exactly as before, so all outputs stay bitwise identical.
//  slab: the 8 B column granule (j >> 2) of row r is XOR-ed with (r >> 3) & 15, which
//        spreads the column-wise b16 fill stores of phases 1/2 (8-way -> 2-way) and keeps
//        the MMAC B-fragment b64 reads conflict-free.
//  tile: the 8 B granule of element e is XOR-ed with (e >> 10) & 7 (stays inside the
//        8192-element block), spreading the B-form scalar stores (8-way -> 2-way) while
//        the linear 8 B emit reads stay conflict-free.
#if G2_ARCH_938P
// kra P-938bc4 (gfx938 only; layout only, bit-identical).  slab (kbT): with padded rows (PJ 68) the granule XOR takes
// 2 ((r >> 4) & 7) instead of r >> 3, so the 16 rows of an MMAC B read share one XOR value and their row shifts alone
// spread them (2-way -> conflict-free) while the column fill keeps its 2-way minimum; unpadded rows (L16, PJ 64) XOR
// with r's low nibble ^ 4 ((r >> 4) & 3) (8-way -> conflict-free reads, 4-way -> 2-way fill).
// tile: the granule XOR also takes element bits 6..7, which the B-form C-fragment stores (one wave instruction: bits
// 0, 1, 4, 6, 7 vary) otherwise leave on 4 banks (4-way -> conflict-free); the 16 B emit reads and the Qn / Kn row
// stores keep their counts.  Per CTA (bank model; hipprof totals match): slab 768 -> 256 (PJ 68), 4352 -> 256 (PJ 64);
// tile 1024 -> 256.
template <bool L16 = false>
__device__ __forceinline__ int wu_slab_col(int r, int j) {
#if G2_ARCH_946
    const int h = (r & 15) ^ (((r >> 4) & 3) << 2) ^ ((r >> 6) & 1);
    return ((((j >> 2) ^ h) & 15) << 2) | (j & 3);
#else
    const int h = L16 ? ((r & 15) ^ (((r >> 4) & 3) << 2)) : (((r >> 4) & 7) << 1);
    return ((((j >> 2) ^ h) & 15) << 2) | (j & 3);
#endif
}
__device__ __forceinline__ int wu_tile_idx(int e) {
#if G2_ARCH_946
    const int g = e >> 2;
    const int s = (((e >> 10) & 3) | (((e >> 12) & 1) << 4)) ^ ((e >> 6) & 3);
    return ((g ^ s) << 2) | (e & 3);
#else
    return (((e >> 2) ^ ((e >> 10) & 7) ^ ((e >> 6) & 3)) << 2) | (e & 3);
#endif
}
#else
template <bool L16 = false>
__device__ __forceinline__ int wu_slab_col(int r, int j) {
    return ((((j >> 2) ^ (r >> 3)) & 15) << 2) | (j & 3);
}
__device__ __forceinline__ int wu_tile_idx(int e) {
    return (((e >> 2) ^ ((e >> 10) & 7)) << 2) | (e & 3);
}
#endif

// VL (varlen phase 2): k/v/q/beta/A rows r >= clen read as 0 (the zero padding), g rows
// are read from the CLAMPED row (address only, the value math is the dense code), incl.
// the chunk-end row sGl = g[clen-1].  No row-major outputs.
// kra L16: emit this CTA's 8192-element native block from the LDS tile as linear 16 B pairs
// (pair t = sub-blocks 2(t>>6), 2(t>>6)+1 at lane t&63 -> nat16 position 8t).
__device__ __forceinline__ void wu_emit16(short* dst, const short* tile, int tid) {
    for (int t = tid; t < 1024; t += 256) {
        const int o0 = 512 * (t >> 6) + 4 * (t & 63);
        st16x2(dst + 8 * (size_t)t, *reinterpret_cast<const v4bh*>(tile + wu_tile_idx(o0)),
               *reinterpret_cast<const v4bh*>(tile + wu_tile_idx(o0 + 256)));
    }
}

// kra P-61e: wu_emit16 with the STORE lane pi16-permuted inside every 16-lane group (tile reads unchanged)
__device__ __forceinline__ void wu_emit16s(short* dst, const short* tile, int tid) {
    for (int t = tid; t < 1024; t += 256) {
        const int o0 = 512 * (t >> 6) + 4 * (t & 63);
        st16x2(dst + 8 * (size_t)((t & ~15) | pi16(t & 15)), *reinterpret_cast<const v4bh*>(tile + wu_tile_idx(o0)),
               *reinterpret_cast<const v4bh*>(tile + wu_tile_idx(o0 + 256)));
    }
}

// kra P-938k: KN = 0 compiles the phase-3 Kn branch out (only launched with Kn == nullptr, the saved-h / keep-state
// routes): its unrolled k / g / q loads set the kernel's VGPR peak (197 -> 173 on gfx938), although those routes never run it.
template <bool VL, bool KS = false, bool QS = false, int KN = 2, bool L16 = false>   // kra P-84b: KS; P-84c: QS
__global__ void __launch_bounds__(256) g2_wu_kernel(WuParams p_) {
    // kra P-35: field-wise copy, pointers stamped global (global_* ops, not flat)
    const WuParams p{g2_glb(p_.k), g2_glb(p_.v), g2_glb(p_.q), g2_glb(p_.beta), g2_glb(p_.A), g2_glb(p_.g), g2_glb(p_.Wn), g2_glb(p_.Wb), g2_glb(p_.Un), g2_glb(p_.KgA), g2_glb(p_.Kn), g2_glb(p_.Qn), g2_glb(p_.kgB), g2_glb(p_.vB), p_.H, p_.NT, g2_glb(p_.ctok), g2_glb(p_.clen), p_.stop, p_.kp, g2_glb(p_.HbN), g2_glb(p_.VnOut), p_.order, p_.order_m};   // kra P-82, P-95
    // kra P-95: CTA visiting order (bitwise-neutral: every CTA is independent; launcher picks it).  0 = chunk-fastest
    // (blockIdx.x = chunk); 1 = head-fastest; 2 = diagonal (i = (L/H + hh) % NT): co-resident CTAs
    // then differ by one chunk AND one head, so neither the row streams (H*16 KiB per chunk) nor the
    // natives (NT*16 KiB per head) advance in lock-step by a power of two when H / NT are.
    // 3 = M-head interleave (M = order_m | H): CTAs L .. L+M-1 take M adjacent heads at one chunk.
    const int L_ = blockIdx.y * gridDim.x + blockIdx.x;
    int hh, i;
    if (p_.order == 0) { hh = (int)blockIdx.y; i = (int)blockIdx.x; }
    else if (p_.order == 3) {
        const int M = p_.order_m, r_ = L_ / M;
        hh = (r_ / p_.NT) * M + L_ % M; i = r_ % p_.NT;
    } else { hh = L_ % p_.H; i = p_.order == 1 ? L_ / p_.H : (L_ / p_.H + hh) % p_.NT; }
    const int tid = threadIdx.x;
    const int wv = tid >> 6, l = tid & 63;
    // kra P-938w4: L16 = unpadded slab (columns already XOR-swizzled by wu_slab_col) and unpadded natural vb rows,
    // beta / the chunk-last g row read from global where used: 16384 B of LDS (the 4th CTA per CU fits).  Layout only.
#if G2_ARCH_946
    constexpr int PJ = 64, PN = L16 ? 128 : kPadN;
    __shared__ __align__(16) char wu_lds[L16 ? 128 * 64 * 2 : 64 * kPadN * 2 + (kBT + kK) * 4];
    short* const slab = reinterpret_cast<short*>(wu_lds);
    float* const sBeta = reinterpret_cast<float*>(wu_lds + 64 * kPadN * 2);   // unused when L16
#else
    constexpr int PJ = L16 ? 64 : kPadJ2, PN = L16 ? 128 : kPadN;
    __shared__ __align__(16) char wu_lds[L16 ? 128 * 64 * 2 : 128 * kPadJ2 * 2 + (kBT + kK) * 4];
    short* const slab = reinterpret_cast<short*>(wu_lds);
    float* const sBeta = reinterpret_cast<float*>(wu_lds + 128 * kPadJ2 * 2);   // unused when L16
#endif
    float* const sGl = sBeta + kBT;                    // chunk-last g row: kg = k * 2^(gl-g)
#if !G2_WU_LEAN
    __shared__ __align__(16) short sA[kBT * kPadA];
#endif
    const int cl = g2_row_len<VL>(p.clen, i);
    if constexpr (VL) if (cl == 0) return;
    g2_vl_dispatch<VL>(cl, [&](auto mode_) {
    constexpr int M = decltype(mode_)::value;
        const size_t rstride = (size_t)p.H * kK;           // [B,T,H,128] row stride
        const size_t sbase = ((size_t)g2_row_tok<VL>(p.ctok, i) * p.H + hh) * kK;
        // kra P-938sa: row (j, vq) of this chunk / head through a CTA-uniform base + a 32-bit byte offset (saddr global
        // ops instead of per-lane 64-bit address math).  Partial varlen chunks keep the 64-bit form (clamped g rows can
        // be -1 when cl == 0).
        const uint32_t rs32 = (uint32_t)p.H * kK;
        auto wa = [&](auto* base, int j, int vq) {
            using E = std::remove_pointer_t<decltype(base)>;
            if constexpr (M == 2) return base + sbase + (size_t)j * rstride + vq;
            else return reinterpret_cast<E*>(reinterpret_cast<std::conditional_t<std::is_const_v<E>, const char*, char*>>(base + sbase)
                                             + ((uint32_t)j * rs32 + (uint32_t)vq) * (uint32_t)sizeof(E));
        };
        const size_t nblk = (size_t)(hh * p.NT + i) * 8192;
        const size_t nblk3 = g2_nat_blk(i, hh, p.H, p.NT, true, 8192);   // P3's (i*H+hh)
        // 17.4KB union: transposed MMAC staging (kbT/vbT) OR the row-major gated tile
        // A (UT inverse, 64x64 bf16): read by BOTH MMAC phases -- cache it in LDS
        // (8KB; occupancy is VGPR-bound at 2 CTAs/CU, so the LDS is free).

        if constexpr (!L16) {
            if (tid < kBT)
                sBeta[tid] = g2_row_ok<M>(tid, cl)
                    ? p.beta[(size_t)(g2_row_tok<VL>(p.ctok, i) + tid) * p.H + hh] : 0.f;
            if (tid < 32)                  // 128 floats = 32 f4 quads
                reinterpret_cast<f4*>(sGl)[tid] =
                    ld16f(p.g + sbase + g2_row_g<M>(63, cl) * rstride + 4 * tid);
        }
        auto BETA = [&](int j) -> float {
            if constexpr (L16) return g2_row_ok<M>(j, cl) ? p.beta[(size_t)(g2_row_tok<VL>(p.ctok, i) + j) * p.H + hh] : 0.f;
            else return sBeta[j];
        };
        auto GL = [&](int vq) -> f4 {
            if constexpr (L16) return ld16f(p.g + sbase + g2_row_g<M>(63, cl) * rstride + vq);
            else return *reinterpret_cast<const f4*>(sGl + vq);
        };
#if G2_WU_LEAN
        v4bh aF[4];   // kra P-938r: this wave's A fragments (row 16 wv + (l & 15), columns 16 js + 4 (l >> 4))
        {
            const int r = 16 * wv + (l & 15);
            #pragma unroll
            for (int js = 0; js < 4; ++js)
                aF[js] = g2_row_ok<M>(r, cl) ? *reinterpret_cast<const v4bh*>(
                    p.A + g2_rm_tok(g2_row_tok<VL>(p.ctok, i) + r, hh, p.H, kBT) + 16 * js + (l >> 4) * 4)
                    : v4bh{0, 0, 0, 0};
        }
#else
        #pragma unroll   // kra P-34: all loads in flight before the first wait
        for (int it_ = 0; it_ < 4; ++it_) {
            const int t = tid + 256 * it_;          // sA: 64x64 bf16 row-major
            const int r = t >> 4, c4 = (t & 15) << 2;
            *reinterpret_cast<v4bh*>(sA + r * kPadA + c4) = g2_row_ok<M>(r, cl)
                ? *reinterpret_cast<const v4bh*>(
                      p.A + g2_rm_tok(g2_row_tok<VL>(p.ctok, i) + r, hh, p.H, kBT) + c4)
                : v4bh{0, 0, 0, 0};
        }
#endif
        __syncthreads();   // sBeta/sGl/sA must land before the phase-1 fill reads them

        // ---- MMAC phase: A @ (B-side staged transposed in slab) -> emit from C frags.
        // A comes from sA (cached).  EMIT CONVENTION: the w phase stages kbT with
        // pi16-permuted rows (see fill1), so its C fragment holds lane-contiguous
        // native columns: Wn (A form) is ONE aligned 8B quad store per lane and Wb
        // (B form) lands at native stride 4.  The u phase stages vbT with identity
        // rows and only uses the C-form emit (the C form IS the fragment layout).
        v4bh wA[8];   // kra P-82: the w phase's A fragments (== fwd_h_bn's wf for this wave / lane)
        auto mmac_phase = [&](short* outA, short* outB, short* outC, int stop_acc) {
            __syncthreads();
            f4 acc[8];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) acc[vt] = f4{0.f, 0.f, 0.f, 0.f};
#if G2_WU_MLS
            if (stop_acc == 5) {   // kra P-938m: u phase, natural vb rows read by MLS
                for (int jp = 0; jp < 2; ++jp) {
#if G2_WU_LEAN
                    const v4bh af0 = aF[2 * jp], af1 = aF[2 * jp + 1];
#else
                    const v4bh af0 = *reinterpret_cast<const v4bh*>(
                        sA + (size_t)(16 * wv + (l & 15)) * kPadA + 32 * jp + (l >> 4) * 4);
                    const v4bh af1 = *reinterpret_cast<const v4bh*>(
                        sA + (size_t)(16 * wv + (l & 15)) * kPadA + 32 * jp + 16 + (l >> 4) * 4);
#endif
                    const int mr = wu_mls_row(l, jp);
                    #pragma unroll
                    for (int vt = 0; vt < 8; ++vt) {
                        const v8bh_l16 r = __builtin_hcu_ds_read_m32x16_bf16(slab + wu_nat<PN>(mr, 16 * vt + 8 * (l & 1)));
                        acc[vt] = mmac(af0, __builtin_shufflevector(r, r, 0, 1, 2, 3), acc[vt]);
                        acc[vt] = mmac(af1, __builtin_shufflevector(r, r, 4, 5, 6, 7), acc[vt]);
                    }
                }
            } else
#endif
            for (int js = 0; js < 4; ++js) {
#if G2_WU_LEAN
                const v4bh af = aF[js];
#else
                const v4bh af = *reinterpret_cast<const v4bh*>(
                    sA + (size_t)(16 * wv + (l & 15)) * kPadA + 16 * js + (l >> 4) * 4);
#endif
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    const int br = 16 * vt + (l & 15);
                    const size_t lo = (size_t)br * PJ + wu_slab_col<L16>(br, 16 * js + (l >> 4) * 4);
                    acc[vt] = mmac(af, *reinterpret_cast<const v4bh*>(slab + lo), acc[vt]);
                }
            }
            if (p.stop == stop_acc) return;
            v4bh we8[8];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt)
                we8[vt] = g2_pack4_bf(acc[vt][0], acc[vt][1], acc[vt][2], acc[vt][3]);
            if (p.VnOut != nullptr && stop_acc == 2) {   // kra P-82: keep W for v_new
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) wA[vt] = we8[vt];
            }
            if (p.VnOut != nullptr && stop_acc == 5) {   // kra P-82: v_new = u - W h (fwd_h_bn's GEMM1 + rounding)
                short* hb = slab;                        // 2 x [32 v][kPadK] hB tiles
                const int m = l & 15, q4 = l >> 4;
                #pragma unroll   // static we8 indices (R55: a runtime vs puts we8 in scratch)
                for (int pr = 0; pr < 2; ++pr) {
                    __syncthreads();                     // slab free: MMAC reads / previous pair's reads done
                    #pragma unroll
                    for (int it = 0; it < 8; ++it) {     // 2 slabs x 8 kb x 2 vt x 64 lanes v4bh / 256 threads
                        const int jj = tid + 256 * it;
                        const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, sp = jj >> 10;
                        const int vs = 2 * pr + sp;
                        const v4bh val = *reinterpret_cast<const v4bh*>(
                            p.HbN + ((((size_t)i * p.H + hh) * 8 + kb) * 8 + (2 * vs + vt)) * 256 + ln * 4);
                        const int qq = ln >> 4, mm = ln & 15;
#if G2_WU_MLS
                        *reinterpret_cast<v4bh*>(hb + wu_hbn_idx(sp, 16 * kb + pi16(mm), 16 * vt + 4 * qq)) = val;
#else
                        #pragma unroll
                        for (int e = 0; e < 4; ++e)
                            hb[sp * 32 * kPadK + (16 * vt + 4 * qq + e) * kPadK + 16 * kb + pi16(mm)] = val[e];
#endif
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int sp = 0; sp < 2; ++sp) {
                        const int vs = 2 * pr + sp;
                        f4 acc0 = f4{0.f, 0.f, 0.f, 0.f}, acc1 = f4{0.f, 0.f, 0.f, 0.f};
#if G2_WU_MLS
                        #pragma unroll
                        for (int jp = 0; jp < 4; ++jp) {   // per accumulator: kt = 2jp then 2jp + 1, as before
                            const int kr = wu_mls_row(l, jp);
                            const v8bh_l16 r0 = __builtin_hcu_ds_read_m32x16_bf16(hb + wu_hbn_idx(sp, kr, 8 * (l & 1)));
                            const v8bh_l16 r1 = __builtin_hcu_ds_read_m32x16_bf16(hb + wu_hbn_idx(sp, kr, 16 + 8 * (l & 1)));
                            acc0 = mmac(wA[2 * jp], __builtin_shufflevector(r0, r0, 0, 1, 2, 3), acc0);
                            acc1 = mmac(wA[2 * jp], __builtin_shufflevector(r1, r1, 0, 1, 2, 3), acc1);
                            acc0 = mmac(wA[2 * jp + 1], __builtin_shufflevector(r0, r0, 4, 5, 6, 7), acc0);
                            acc1 = mmac(wA[2 * jp + 1], __builtin_shufflevector(r1, r1, 4, 5, 6, 7), acc1);
                        }
#else
                        const short* hs = hb + sp * 32 * kPadK;
                        #pragma unroll
                        for (int kt = 0; kt < 8; ++kt) {
                            const v4bh hbf0 = *reinterpret_cast<const v4bh*>(hs + (0 * 16 + m) * kPadK + 16 * kt + q4 * 4);
                            const v4bh hbf1 = *reinterpret_cast<const v4bh*>(hs + (1 * 16 + m) * kPadK + 16 * kt + q4 * 4);
                            acc0 = mmac(wA[kt], hbf0, acc0);
                            acc1 = mmac(wA[kt], hbf1, acc1);
                        }
#endif
                        const v4bh x0 = g2_pack4_bf(
                            bf2f(we8[2 * vs][0]) - acc0[0], bf2f(we8[2 * vs][1]) - acc0[1],
                            bf2f(we8[2 * vs][2]) - acc0[2], bf2f(we8[2 * vs][3]) - acc0[3]);
                        const v4bh x1 = g2_pack4_bf(
                            bf2f(we8[2 * vs + 1][0]) - acc1[0], bf2f(we8[2 * vs + 1][1]) - acc1[1],
                            bf2f(we8[2 * vs + 1][2]) - acc1[2], bf2f(we8[2 * vs + 1][3]) - acc1[3]);
                        *reinterpret_cast<v4bh*>(p.VnOut + nblk + (size_t)(8 * wv + 2 * vs + 0) * 256 + l * 4) = x0;
                        *reinterpret_cast<v4bh*>(p.VnOut + nblk + (size_t)(8 * wv + 2 * vs + 1) * 256 + l * 4) = x1;
                    }
                }
                __syncthreads();                         // slab reuse by the next phase
            }
            // kra L16: C form (outC) and pi-staged A form (outA: 4(l&15) + 64(l>>4) == 4l) put
            // lane l's quad of sub-block vt + 8wv at slot l, so the vt pair (2j, 2j+1) is ONE
            // full 16 B store at nat16 position base(2j + 8wv) + 8l.
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t pb = nblk + (size_t)(2 * j + 8 * wv) * 256 + 8 * l;
                if (outC) st16x2(outC + pb, we8[2 * j], we8[2 * j + 1]);
                if (outA) st16x2(outA + pb, we8[2 * j], we8[2 * j + 1]);
            }
            if (outB) { // B form, pi-staged: t = 16wv+l&15, v = 16vt+4(l>>4)+e
                // kra L16: scalars -> LDS tile (the slab: every wave's MMAC reads are done
                // after the barrier) -> linear 16 B pair emit; the barrier after the emit
                // protects the tile from the next phase's slab fill.
                short* tile = slab;
                __syncthreads();
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    const int ib = ((l & 15) & 3) + 16 * (l >> 4) + 64 * ((l & 15) >> 2)
                                   + 256 * wv + 1024 * vt;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) tile[wu_tile_idx(ib + 4 * e)] = we8[vt][e];
                }
                __syncthreads();
                wu_emit16(outB + nblk, tile, tid);
                __syncthreads();
            }
        };

        // ---- phase 1: kbT = bf16((k*beta)*2^g)^T ; w = A @ kb -> Wn (A) + Wb (B)
        // T1: the same k/g loads also emit kgB = bf16(k * 2^g) (absolute gate, no beta)
        // into the vB layout -- one extra 8B store per quad, no extra traffic reads.
        // T2: the SAME pass also computes kg = bf16(k * 2^(gl-g)) (gl = chunk-last g
        // row, sGl) and emits KgA (A form, aligned 8B quads) + Kn (B form, stride-4
        // scalars) directly -- the old kg phases re-read k+g (290 MB @8K/48) purely
        // redundantly.  Value expressions are character-identical to the retired
        // stage_gated(last_ref)/emit_AB path (bitwise gate holds).
        v4bh kgr[8];                                     // kra P-19: kg quads carried to phase 3
        f4 egr[8];                                       // kra P-19: exp2f(g) carried to phase 3
        if constexpr (KS) {   // kra P-84b: every k / g quad in flight before the first use (the kgB / KgA
            #pragma unroll    // stores of an iteration would otherwise pin the next iteration's loads)
            for (int it = 0; it < 8; ++it) {
                const int t = tid + 256 * it;
                const int j = t >> 5, vq = (t & 31) << 2;
                const size_t so = sbase + (size_t)j * rstride + vq;
                kgr[it] = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.k, j, vq)) : v4bh{0, 0, 0, 0};
                egr[it] = ld16f(wa(p.g, g2_row_g<M>(j, cl), vq));
            }
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int t = tid + 256 * it;
            const int j = t >> 5, vq = (t & 31) << 2;
            const size_t so = sbase + (size_t)j * rstride + vq;
            const v4bh kv = KS ? kgr[it] : (g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.k, j, vq))
                                                 : v4bh{0, 0, 0, 0});
            const f4 gf = KS ? egr[it] : ld16f(wa(p.g, g2_row_g<M>(j, cl), vq));
            const f4 gl = GL(vq);
            const float b = BETA(j);
            // T7: one exp2f(gf) per element serves both kb and kgB (identical
            // value; the multiply associations below are unchanged).
            f4 eg;
            #pragma unroll
            for (int dv = 0; dv < 4; ++dv) eg[dv] = __builtin_amdgcn_exp2f(gf[dv]);
            #pragma unroll
            for (int dv = 0; dv < 4; ++dv) {
                // kbT staged with pi16-permuted rows (C-pi): the w-MMAC C
                // fragment then holds lane-contiguous native Wn columns.
                const int vv = vq + dv;
                const int sr = 16 * (vv >> 4) + pi16(vv & 15);
                slab[(size_t)sr * PJ + wu_slab_col<L16>(sr, j)] =
                    bf_rne(bf2f(kv[dv]) * b * eg[dv]);
            }
            const v4bh gv = g2_pack4_bf(bf2f(kv[0]) * eg[0], bf2f(kv[1]) * eg[1],
                                        bf2f(kv[2]) * eg[2], bf2f(kv[3]) * eg[3]);
            const v4bh gkv = g2_pack4_bf(
                bf2f(kv[0]) * __builtin_amdgcn_exp2f(gl[0] - gf[0]),
                bf2f(kv[1]) * __builtin_amdgcn_exp2f(gl[1] - gf[1]),
                bf2f(kv[2]) * __builtin_amdgcn_exp2f(gl[2] - gf[2]),
                bf2f(kv[3]) * __builtin_amdgcn_exp2f(gl[3] - gf[3]));
#if !G2_WU_LEAN
            kgr[it] = gkv;
            egr[it] = eg;
#elif G2_WU_CARRYG
            egr[it] = eg;
#endif
            *reinterpret_cast<v4bh*>(p.kgB + wu_vb_quad(j, vq, nblk3)) = gv;
            // KgA: A form, plain row nibble, P1/P2 block order
            *reinterpret_cast<v4bh*>(p.KgA + nat16(nblk + (size_t)(4 * (j & 15)
                + 64 * ((vq & 15) >> 2) + 256 * (vq >> 4) + 2048 * (j >> 4)))) = gkv;
            // Kn (B form): emitted in phase 3 through the LDS tile (kra L16)
        }
        if (p.stop == 1) return;
        mmac_phase(p.Wn, p.Wb, nullptr, 2);
        if (p.stop == 2 || p.stop == 3) return;

        // ---- phase 2: vbT = bf16(v*beta)^T ; u = A @ vb -> Un (C)
        // T1: vB = raw v (no beta) into the same vB layout, from the same load.
        if (p.vB == nullptr) {   // kra P-34b: production route, no dead store in the loop
        #pragma unroll   // kra P-34: all loads in flight before the first wait
        for (int it_ = 0; it_ < 8; ++it_) {
            const int t = tid + 256 * it_;
            const int j = t >> 5, vq = (t & 31) << 2;
            const size_t so = sbase + (size_t)j * rstride + vq;
            const v4bh vv = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.v, j, vq))
                                                 : v4bh{0, 0, 0, 0};
            const float b = BETA(j);
#if G2_WU_MLS
            *reinterpret_cast<v4bh*>(slab + wu_nat<PN>(j, vq)) =
                g2_pack4_bf(bf2f(vv[0]) * b, bf2f(vv[1]) * b, bf2f(vv[2]) * b, bf2f(vv[3]) * b);
#else
            #pragma unroll
            for (int dv = 0; dv < 4; ++dv)
                slab[(size_t)(vq + dv) * PJ + wu_slab_col<L16>(vq + dv, j)] = bf_rne(bf2f(vv[dv]) * b);
#endif
        }
        } else {
        #pragma unroll   // kra P-34: all loads in flight before the first wait
        for (int it_ = 0; it_ < 8; ++it_) {
            const int t = tid + 256 * it_;
            const int j = t >> 5, vq = (t & 31) << 2;
            const size_t so = sbase + (size_t)j * rstride + vq;
            const v4bh vv = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.v, j, vq))
                                                 : v4bh{0, 0, 0, 0};
            const float b = BETA(j);
#if G2_WU_MLS
            *reinterpret_cast<v4bh*>(slab + wu_nat<PN>(j, vq)) =
                g2_pack4_bf(bf2f(vv[0]) * b, bf2f(vv[1]) * b, bf2f(vv[2]) * b, bf2f(vv[3]) * b);
#else
            #pragma unroll
            for (int dv = 0; dv < 4; ++dv)
                slab[(size_t)(vq + dv) * PJ + wu_slab_col<L16>(vq + dv, j)] = bf_rne(bf2f(vv[dv]) * b);
#endif
            if (p.vB != nullptr)   // kra P-17: production route reads v row-major in s4a instead
                *reinterpret_cast<v4bh*>(p.vB + wu_vb_quad(j, vq, nblk3)) = vv;
        }
        }
        if (p.stop == 4) return;
        mmac_phase(nullptr, nullptr, p.Un, 5);
        if (p.stop == 5 || p.stop == 6) return;

        // ---- phase 3 (T7): qg = bf16(q * 2^g) to Qn (B form) through a B-form
        // tile in the now-FREE slab: the stride-4 global scatter (the measured
        // 465 GB/s tax, Kn/Qn class) moves to the LDS side as scalar stores and
        // the global emit becomes linear 8B quads.  tile = this CTA's whole
        // 8192-element native block, aliasing the slab union (16 KB <= 17.4 KB).
        {
            short* tile = slab;                             // 64x128 in native order
            auto qg_of = [&](int t, short* qgv) {           // T7 value, unchanged
                const int j = t >> 5, vq = (t & 31) << 2;
                const size_t so = sbase + (size_t)j * rstride + vq;
                const v4bh qv = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.q, j, vq))
                                                     : v4bh{0, 0, 0, 0};
                const f4 gf = ld16f(wa(p.g, g2_row_g<M>(j, cl), vq));
                #pragma unroll
                for (int dv = 0; dv < 4; ++dv) qgv[dv] = bf_rne(bf2f(qv[dv]) * __builtin_amdgcn_exp2f(gf[dv]));
                return gf;
            };
            auto ibn_of = [](int t) {
                const int j = t >> 5, vq = (t & 31) << 2;
                return (j & 3) + 4 * (vq & 15) + 64 * ((j >> 2) & 3) + 256 * (j >> 4) + 1024 * (vq >> 4);
            };
            if (KN != 0 && p.Kn != nullptr) {               // null: keep-state backward
                // kra L16: one pass over k / q / g -- kg (phase 1's exact expression, same
                // inputs) -> tile -> linear 16 B pair emit to Kn; qg waits in registers.
                short qst[8][4];
                __syncthreads();                            // every wave's u-MMAC slab reads done
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int tt = tid + 256 * it;
                    const int j = tt >> 5, vq = (tt & 31) << 2;
                    // kra P-19: qg_of's value with the carried exp2f(g); kg = the carried quad
                    const v4bh qv = g2_row_ok<M>(j, cl)
                        ? *reinterpret_cast<const v4bh*>(wa(p.q, j, vq))
                        : v4bh{0, 0, 0, 0};
#if G2_WU_LEAN
                    const size_t so = sbase + (size_t)j * rstride + vq;
                    const v4bh kv = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.k, j, vq)) : v4bh{0, 0, 0, 0};
                    const f4 gf = ld16f(wa(p.g, g2_row_g<M>(j, cl), vq));
                    const f4 gl = GL(vq);
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv) qst[it][dv] = bf_rne(bf2f(qv[dv]) * __builtin_amdgcn_exp2f(gf[dv]));
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv)
                        tile[wu_tile_idx(ibn_of(tt) + 4 * dv)] = bf_rne(bf2f(kv[dv]) * __builtin_amdgcn_exp2f(gl[dv] - gf[dv]));
#else
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv) qst[it][dv] = bf_rne(bf2f(qv[dv]) * egr[it][dv]);
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv)
                        tile[wu_tile_idx(ibn_of(tt) + 4 * dv)] = kgr[it][dv];
#endif
                }
                __syncthreads();
                if (p.kp) wu_emit16s(p.Kn + nblk, tile, tid);   // kra P-61e
                else      wu_emit16(p.Kn + nblk, tile, tid);
                __syncthreads();
                #pragma unroll
                for (int it = 0; it < 8; ++it)
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv) tile[wu_tile_idx(ibn_of(tid + 256 * it) + 4 * dv)] = qst[it][dv];
            } else if constexpr (QS) {   // kra P-84c: carried exp2f(g) (the Kn branch's expression), q quads first
#if G2_WU_LEAN && !G2_WU_CARRYG
                // kra P-938k: two halves of 4 q / g quads;
                // the same values land in the same tile slots, so the Qn emit is unchanged
                #pragma unroll 1   // kra P-938k: NOT unrolled -- the full unroll hoists all of phase 3's addresses /
                                   // loads and was the kernel's VGPR peak (175 -> 128, no scratch: 3 CTAs per CU)
                for (int h = 0; h < 2; ++h) {
                    v4bh qvs[4];
                    f4 gfs[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int tt = tid + 256 * (4 * h + i);
                        const int j = tt >> 5, vq = (tt & 31) << 2;
                        qvs[i] = g2_row_ok<M>(j, cl)
                            ? *reinterpret_cast<const v4bh*>(wa(p.q, j, vq)) : v4bh{0, 0, 0, 0};
                        gfs[i] = ld16f(wa(p.g, g2_row_g<M>(j, cl), vq));
                    }
                    if (h == 0) __syncthreads();            // every wave's u-MMAC slab reads done
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const v4bh qbf = g2_pack4_bf(
                            bf2f(qvs[i][0]) * __builtin_amdgcn_exp2f(gfs[i][0]),
                            bf2f(qvs[i][1]) * __builtin_amdgcn_exp2f(gfs[i][1]),
                            bf2f(qvs[i][2]) * __builtin_amdgcn_exp2f(gfs[i][2]),
                            bf2f(qvs[i][3]) * __builtin_amdgcn_exp2f(gfs[i][3]));
                        #pragma unroll
                        for (int dv = 0; dv < 4; ++dv)
                            tile[wu_tile_idx(ibn_of(tid + 256 * (4 * h + i)) + 4 * dv)] = qbf[dv];
                    }
                }
#else
                v4bh qvs[8];
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int tt = tid + 256 * it;
                    const int j = tt >> 5, vq = (tt & 31) << 2;
                    qvs[it] = g2_row_ok<M>(j, cl)
                        ? *reinterpret_cast<const v4bh*>(wa(p.q, j, vq)) : v4bh{0, 0, 0, 0};
                }
                __syncthreads();                            // every wave's u-MMAC slab reads done
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const v4bh qbf = g2_pack4_bf(
                        bf2f(qvs[it][0]) * egr[it][0], bf2f(qvs[it][1]) * egr[it][1],
                        bf2f(qvs[it][2]) * egr[it][2], bf2f(qvs[it][3]) * egr[it][3]);
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv)
                        tile[wu_tile_idx(ibn_of(tid + 256 * it) + 4 * dv)] = qbf[dv];
                }
#endif
            } else {
                for (int t = tid; t < 2048; t += 256) {
                    short qgv[4];
                    qg_of(t, qgv);
                    #pragma unroll
                    for (int dv = 0; dv < 4; ++dv) tile[wu_tile_idx(ibn_of(t) + 4 * dv)] = qgv[dv];
                }
            }
            __syncthreads();
            wu_emit16(p.Qn + nblk, tile, tid);              // kra L16: linear 16B pair emit
        }
        if (p.stop == 7) return;
    });
}


#if G2_ARCH_946
__device__ __forceinline__ void wu_emit16_nt(short* dst, const short* tile, int tid) {
    for (int t = tid; t < 1024; t += 256) {
        const int o0 = 512 * (t >> 6) + 4 * (t & 63);
        st16x2_nt(dst + 8 * (size_t)t, *reinterpret_cast<const v4bh*>(tile + wu_tile_idx(o0)),
                  *reinterpret_cast<const v4bh*>(tile + wu_tile_idx(o0 + 256)));
    }
}
#endif

template <bool VL>
__global__ void __launch_bounds__(256) g2_wu_946_4cta_kernel(WuParams p_) {
#if G2_ARCH_946
    const WuParams p{g2_glb(p_.k), g2_glb(p_.v), g2_glb(p_.q), g2_glb(p_.beta), g2_glb(p_.A), g2_glb(p_.g),
                     g2_glb(p_.Wn), g2_glb(p_.Wb), g2_glb(p_.Un), g2_glb(p_.KgA), g2_glb(p_.Kn), g2_glb(p_.Qn),
                     g2_glb(p_.kgB), g2_glb(p_.vB), p_.H, p_.NT, g2_glb(p_.ctok), g2_glb(p_.clen),
                     p_.stop, p_.kp, g2_glb(p_.HbN), g2_glb(p_.VnOut), p_.order, p_.order_m};
    const int L_ = blockIdx.y * gridDim.x + blockIdx.x;
    int hh, i;
    if (p_.order == 0) { hh = (int)blockIdx.y; i = (int)blockIdx.x; }
    else if (p_.order == 3) {
        const int M_ = p_.order_m, r_ = L_ / M_;
        hh = (r_ / p_.NT) * M_ + L_ % M_; i = r_ % p_.NT;
    } else { hh = L_ % p_.H; i = p_.order == 1 ? L_ / p_.H : (L_ / p_.H + hh) % p_.NT; }
    const int tid = threadIdx.x;
    const int wv = __builtin_amdgcn_readfirstlane(tid >> 6), l = tid & 63;
    const int m = l & 15, q4 = l >> 4;
    __shared__ __align__(16) short wu_lds[16384];   // 32,768 B exact -> 4 CTAs/CU on 128 KB LDS!
    short* const slab = wu_lds;                     // [0..8191]     (16,384 B)
    short* const tile_qn = wu_lds + 8192;           // [8192..16383] (16,384 B)
    const int cl = g2_row_len<VL>(p.clen, i);
    if constexpr (VL) if (cl == 0) return;

    g2_vl_dispatch<VL>(cl, [&](auto mode_) {
        constexpr int M = decltype(mode_)::value;
        const size_t rstride = (size_t)p.H * kK;
        const long tok0 = g2_row_tok<VL>(p.ctok, i);
        const size_t sbase = ((size_t)tok0 * p.H + hh) * kK;
        const uint32_t rs32 = (uint32_t)p.H * kK;
        auto wa = [&](auto* base, int j, int vq_) {
            using E = std::remove_pointer_t<decltype(base)>;
            return reinterpret_cast<E*>(reinterpret_cast<std::conditional_t<std::is_const_v<E>, const char*, char*>>(base + sbase)
                                        + (uint32_t)((uint32_t)j * rs32 + (uint32_t)vq_) * (uint32_t)sizeof(E));
        };
        const size_t nblk  = g2_nat_blk(i, hh, p.H, p.NT, false, 8192);
        const size_t nblk3 = g2_nat_blk(i, hh, p.H, 0, true, 8192);
        const int vq = (tid & 31) << 2;
        const int j0 = tid >> 5;

        v4bh aF[4];
        {
            const int r = 16 * wv + m;
            const size_t ab = g2_rm_tok(tok0 + r, hh, p.H, kBT);
            const bool rok = g2_row_ok<M>(r, cl);
            #pragma unroll
            for (int js = 0; js < 4; ++js)
                aF[js] = rok ? *reinterpret_cast<const v4bh*>(p.A + ab + 16 * js + q4 * 4) : v4bh{0, 0, 0, 0};
        }
        const f4 gl_reg = ld16f(wa(p.g, g2_row_g<M>(kBT - 1, cl), vq));
        const float* const beta_base = p.beta + (size_t)tok0 * p.H + hh;

        // Phase 1 (2x4 sub-batches -> <= 128 VGPR = TRUE 4 CTAs/CU on 128 KB LDS!):
        // Cached 8B stores on kgB & KgA (avoids 2x NT write amplification = -420 MB WrMB!)
        float br[8];
        auto ibn_of = [](int j, int vq_) -> int {
            return (j & 3) + 4 * (vq_ & 15) + 64 * ((j >> 2) & 3) + 256 * (j >> 4) + 1024 * (vq_ >> 4);
        };
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            v4bh kgr[4], qgr[4];
            f4 gfr[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int it = 4 * half + s;
                const int j = j0 + 8 * it;
                const bool ok = g2_row_ok<M>(j, cl);
                kgr[s] = ok ? *reinterpret_cast<const v4bh*>(wa(p.k, j, vq)) : v4bh{0, 0, 0, 0};
                qgr[s] = ok ? *reinterpret_cast<const v4bh*>(wa(p.q, j, vq)) : v4bh{0, 0, 0, 0};
                gfr[s] = ld16f(wa(p.g, g2_row_g<M>(j, cl), vq));
                br[it] = ok ? beta_base[(size_t)j * p.H] : 0.f;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int it = 4 * half + s;
                const int j = j0 + 8 * it;
                const v4bh kv = kgr[s], qv = qgr[s];
                const f4 gf = gfr[s];
                const float b = br[it];
                f4 eg;
                #pragma unroll
                for (int dv = 0; dv < 4; ++dv) eg[dv] = __builtin_amdgcn_exp2f(gf[dv]);
                #pragma unroll
                for (int dv = 0; dv < 4; ++dv) {
                    const int vv = vq + dv;
                    const int sr = 16 * (vv >> 4) + pi16(vv & 15);
                    slab[(size_t)sr * 64 + wu_slab_col<true>(sr, j)] = bf_rne(bf2f(kv[dv]) * b * eg[dv]);
                }
                const v4bh gv = g2_pack4_bf(bf2f(kv[0]) * eg[0], bf2f(kv[1]) * eg[1],
                                            bf2f(kv[2]) * eg[2], bf2f(kv[3]) * eg[3]);
                const v4bh gkv = g2_pack4_bf(
                    bf2f(kv[0]) * __builtin_amdgcn_exp2f(gl_reg[0] - gf[0]),
                    bf2f(kv[1]) * __builtin_amdgcn_exp2f(gl_reg[1] - gf[1]),
                    bf2f(kv[2]) * __builtin_amdgcn_exp2f(gl_reg[2] - gf[2]),
                    bf2f(kv[3]) * __builtin_amdgcn_exp2f(gl_reg[3] - gf[3]));
                const v4bh qbf = g2_pack4_bf(bf2f(qv[0]) * eg[0], bf2f(qv[1]) * eg[1],
                                             bf2f(qv[2]) * eg[2], bf2f(qv[3]) * eg[3]);
                *reinterpret_cast<v4bh*>(p.kgB + wu_vb_quad(j, vq, nblk3)) = gv;
                *reinterpret_cast<v4bh*>(p.KgA + nat16(nblk + (size_t)(4 * (j & 15)
                    + 64 * ((vq & 15) >> 2) + 256 * (vq >> 4) + 2048 * (j >> 4)))) = gkv;
                const int ib = ibn_of(j, vq);
                #pragma unroll
                for (int dv = 0; dv < 4; ++dv) tile_qn[wu_tile_idx(ib + 4 * dv)] = qbf[dv];
            }
        }
        lds_barrier();

        // Emit Qn from tile_qn + prefetch p.v for Phase 2 + run w-MMAC from slab!
        wu_emit16_nt(p.Qn + nblk, tile_qn, tid);
        v4bh vvr[8];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int j = j0 + 8 * it;
            vvr[it] = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.v, j, vq)) : v4bh{0, 0, 0, 0};
        }

        v4bh wA[8];
        {
            f4 acc[8];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) acc[vt] = f4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int js = 0; js < 4; ++js) {
                const v4bh af = aF[js];
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    const int br_ = 16 * vt + m;
                    const size_t lo = (size_t)br_ * 64 + wu_slab_col<true>(br_, 16 * js + q4 * 4);
                    acc[vt] = mmac(af, *reinterpret_cast<const v4bh*>(slab + lo), acc[vt]);
                }
            }
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt)
                wA[vt] = g2_pack4_bf(acc[vt][0], acc[vt][1], acc[vt][2], acc[vt][3]);
        }
        lds_barrier();

        // Scatter Wb -> tile_qn AND vbT -> slab simultaneously!
        #pragma unroll
        for (int vt = 0; vt < 8; ++vt) {
            const int ib = (m & 3) + 16 * q4 + 64 * (m >> 2) + 256 * wv + 1024 * vt;
            #pragma unroll
            for (int e = 0; e < 4; ++e) tile_qn[wu_tile_idx(ib + 4 * e)] = wA[vt][e];
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int j = j0 + 8 * it;
            const float b = br[it];
            *reinterpret_cast<v4bh*>(slab + wu_nat<128>(j, vq)) =
                g2_pack4_bf(bf2f(vvr[it][0]) * b, bf2f(vvr[it][1]) * b, bf2f(vvr[it][2]) * b, bf2f(vvr[it][3]) * b);
        }
        lds_barrier();

        // Emit Wb from tile_qn + run u-MMAC from slab via ds_read_m32x16_bf16!
        wu_emit16_nt(p.Wb + nblk, tile_qn, tid);
        v4bh we8[8];
        {
            f4 acc[8];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) acc[vt] = f4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const v4bh af0 = aF[2 * jp], af1 = aF[2 * jp + 1];
                const int mr = wu_mls_row(l, jp);
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    const v8bh_l16 r = __builtin_hcu_ds_read_m32x16_bf16(slab + wu_nat<128>(mr, 16 * vt + 8 * (l & 1)));
                    acc[vt] = mmac(af0, __builtin_shufflevector(r, r, 0, 1, 2, 3), acc[vt]);
                    acc[vt] = mmac(af1, __builtin_shufflevector(r, r, 4, 5, 6, 7), acc[vt]);
                }
            }
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt)
                we8[vt] = g2_pack4_bf(acc[vt][0], acc[vt][1], acc[vt][2], acc[vt][3]);
        }
        // Prefetch first half (16 KB) of p.HbN BEFORE lds_barrier() to overlap with u-MMAC drain!
        const size_t hbn_base = ((size_t)i * p.H + hh) * 16384;
        v4bh h_pf[8];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int jj = tid + 256 * it;
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            h_pf[it] = *reinterpret_cast<const v4bh*>(p.HbN + hbn_base + ((kb * 8 + (2 * vs + vt)) * 256 + ln * 4));
        }
        lds_barrier();

        // Write prefetched first half while issuing second half (16 KB) of p.HbN into full wu_lds[0..16383]!
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int jj = tid + 256 * it;
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            const int qq = ln >> 4, mm = ln & 15;
            *reinterpret_cast<v4bh*>(wu_lds + wu_hbn_idx(vs, 16 * kb + pi16(mm), 16 * vt + 4 * qq)) = h_pf[it];
        }
        #pragma unroll
        for (int it = 8; it < 16; ++it) {
            const int jj = tid + 256 * it;
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            const v4bh val = *reinterpret_cast<const v4bh*>(p.HbN + hbn_base + ((kb * 8 + (2 * vs + vt)) * 256 + ln * 4));
            const int qq = ln >> 4, mm = ln & 15;
            *reinterpret_cast<v4bh*>(wu_lds + wu_hbn_idx(vs, 16 * kb + pi16(mm), 16 * vt + 4 * qq)) = val;
        }
        lds_barrier();

        #pragma unroll
        for (int vs = 0; vs < 4; ++vs) {
            f4 acc0 = f4{0.f, 0.f, 0.f, 0.f}, acc1 = f4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                const int kr = wu_mls_row(l, jp);
                const v8bh_l16 r0 = __builtin_hcu_ds_read_m32x16_bf16(wu_lds + wu_hbn_idx(vs, kr, 8 * (l & 1)));
                const v8bh_l16 r1 = __builtin_hcu_ds_read_m32x16_bf16(wu_lds + wu_hbn_idx(vs, kr, 16 + 8 * (l & 1)));
                acc0 = mmac(wA[2 * jp], __builtin_shufflevector(r0, r0, 0, 1, 2, 3), acc0);
                acc1 = mmac(wA[2 * jp], __builtin_shufflevector(r1, r1, 0, 1, 2, 3), acc1);
                acc0 = mmac(wA[2 * jp + 1], __builtin_shufflevector(r0, r0, 4, 5, 6, 7), acc0);
                acc1 = mmac(wA[2 * jp + 1], __builtin_shufflevector(r1, r1, 4, 5, 6, 7), acc1);
            }
            const v4bh x0 = g2_pack4_bf(
                bf2f(we8[2 * vs][0]) - acc0[0], bf2f(we8[2 * vs][1]) - acc0[1],
                bf2f(we8[2 * vs][2]) - acc0[2], bf2f(we8[2 * vs][3]) - acc0[3]);
            const v4bh x1 = g2_pack4_bf(
                bf2f(we8[2 * vs + 1][0]) - acc1[0], bf2f(we8[2 * vs + 1][1]) - acc1[1],
                bf2f(we8[2 * vs + 1][2]) - acc1[2], bf2f(we8[2 * vs + 1][3]) - acc1[3]);
            *reinterpret_cast<v4bh*>(p.VnOut + nblk + (size_t)(8 * wv + 2 * vs + 0) * 256 + l * 4) = x0;
            *reinterpret_cast<v4bh*>(p.VnOut + nblk + (size_t)(8 * wv + 2 * vs + 1) * 256 + l * 4) = x1;
        }
    });
#endif
}


struct WuFgParams {
    WuParams wu;
    const short* g_raw;
    const float* A_log;
    const float* dt_bias;
    float* g_out;
    float* gn_raw;
    float* gn;
    float* gn_nat;
    float lower_bound;
    float scale;
    int vn_aform;
};

template <bool VL, bool VNA = true>
__global__ void __launch_bounds__(256) g2_wu_946_4cta_fg_kernel(WuFgParams fp_) {
#if G2_ARCH_946 && KDA_B1_SIG
    const WuParams p{g2_glb(fp_.wu.k), g2_glb(fp_.wu.v), g2_glb(fp_.wu.q), g2_glb(fp_.wu.beta), g2_glb(fp_.wu.A),
                     nullptr, nullptr, g2_glb(fp_.wu.Wb), nullptr, g2_glb(fp_.wu.KgA), nullptr, g2_glb(fp_.wu.Qn),
                     g2_glb(fp_.wu.kgB), nullptr, fp_.wu.H, fp_.wu.NT, g2_glb(fp_.wu.ctok), g2_glb(fp_.wu.clen),
                     0, fp_.wu.kp, g2_glb(fp_.wu.HbN), g2_glb(fp_.wu.VnOut), fp_.wu.order, fp_.wu.order_m};
    const short* const g_raw = g2_glb(fp_.g_raw);
    const float* const A_log = g2_glb(fp_.A_log);
    const float* const dt_bias = g2_glb(fp_.dt_bias);
    float* const g_out = g2_glb(fp_.g_out);
    float* const gn_raw = g2_glb(fp_.gn_raw);
    float* const gn = g2_glb(fp_.gn);
    float* const gn_nat = g2_glb(fp_.gn_nat);
    const float lower_bound = fp_.lower_bound;
    const float gscale = fp_.scale;

    const int L_ = blockIdx.y * gridDim.x + blockIdx.x;
    int hh, i;
    if (p.order == 0) { hh = (int)blockIdx.y; i = (int)blockIdx.x; }
    else if (p.order == 3) {
        const int M_ = p.order_m, r_ = L_ / M_;
        hh = (r_ / p.NT) * M_ + L_ % M_; i = r_ % p.NT;
    } else { hh = L_ % p.H; i = p.order == 1 ? L_ / p.H : (L_ / p.H + hh) % p.NT; }
    const int tid = threadIdx.x;
    const int wv = __builtin_amdgcn_readfirstlane(tid >> 6), l = tid & 63;
    const int m = l & 15, q4 = l >> 4;
    __shared__ __align__(16) short wu_lds[16384];   // 32,768 B exact -> 4 CTAs/CU on 128 KB LDS!
    short* const slab = wu_lds;                     // [0..8191]     (16,384 B)
    short* const tile_qn = wu_lds + 8192;           // [8192..16383] (16,384 B)
    const int cl = g2_row_len<VL>(p.clen, i);
    if constexpr (VL) if (cl == 0) return;

    g2_vl_dispatch<VL>(cl, [&](auto mode_) {
        constexpr int M = decltype(mode_)::value;
        const size_t rstride = (size_t)p.H * kK;
        const long tok0 = g2_row_tok<VL>(p.ctok, i);
        const size_t sbase = ((size_t)tok0 * p.H + hh) * kK;
        const uint32_t rs32 = (uint32_t)p.H * kK;
        auto wa = [&](auto* base, int j, int vq_) {
            using E = std::remove_pointer_t<decltype(base)>;
            return reinterpret_cast<E*>(reinterpret_cast<std::conditional_t<std::is_const_v<E>, const char*, char*>>(base + sbase)
                                        + (uint32_t)((uint32_t)j * rs32 + (uint32_t)vq_) * (uint32_t)sizeof(E));
        };
        const size_t nblk  = g2_nat_blk(i, hh, p.H, p.NT, false, 8192);
        const size_t nblk3 = g2_nat_blk(i, hh, p.H, 0, true, 8192);
        const int c32 = tid & 31;
        const int b8  = tid >> 5;
        const int vq  = c32 << 2;
        const int r0  = b8 << 3;

        // ---- Phase 0: fused gate + 8-row Kahan prefix scan in registers (zero L.g read, zero gate launch!)
        typedef float pf2 __attribute__((ext_vector_type(2)));
        auto ps = [](pf2 a, pf2 b) {
            #pragma clang fp contract(off)
            return __builtin_elementwise_fma(b, pf2{-1.f, -1.f}, a);
        };
        const float A_val = expf(A_log[hh]);
        const f4 dt4 = ld16f(dt_bias + hh * 128 + vq);
        const pf2 dt_lo = {dt4[0], dt4[1]}, dt_hi = {dt4[2], dt4[3]};
        const pf2 mA_rln2 = {-A_val * 1.4426950408889634f, -A_val * 1.4426950408889634f};
        const pf2 lb2 = {lower_bound, lower_bound};

        pf2 rn_lo = {0.f, 0.f}, cm_lo = {0.f, 0.f};
        pf2 rn_hi = {0.f, 0.f}, cm_hi = {0.f, 0.f};
        pf2 vp_lo[8], vp_hi[8];
        #pragma unroll
        for (int gh = 0; gh < 2; ++gh) {
            v4bh gr[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = r0 + 4 * gh + s;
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
                pf2 gt_lo = lb2 * pf2{__builtin_amdgcn_rcpf(ex_lo.x), __builtin_amdgcn_rcpf(ex_lo.y)};
                pf2 gt_hi = lb2 * pf2{__builtin_amdgcn_rcpf(ex_hi.x), __builtin_amdgcn_rcpf(ex_hi.y)};
                if constexpr (M == 2) {
                    if (r0 + u < cl) {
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
        f4* const sTot = reinterpret_cast<f4*>(wu_lds);   // 8 * 32 * 16B = 4 KB
        sTot[b8 * 32 + c32] = f4{tot_lo.x, tot_lo.y, tot_hi.x, tot_hi.y};
        lds_barrier();

        const int last_b = (M == 2 ? (cl - 1) : 63) >> 3;
        const pf2 gsc2 = {gscale, gscale};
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
                const f4 st = sTot[b * 32 + c32];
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
                const f4 st = sTot[b * 32 + c32];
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
        const f4 gl_reg = {cy_lo.x, cy_lo.y, cy_hi.x, cy_hi.y};
        if (b8 == 7 && gn != nullptr) {
            const size_t gn_base = ((size_t)hh * p.NT + i) * 128;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int d = vq + e;
                const float x = gl_reg[e];
                const float ev = exp2f(x);
                const int a = d >> 4, b_ = (d >> 2) & 3, cc = d & 3;
                const size_t go = gn_base + (size_t)a * 16 + cc * 4 + b_;
                gn[go] = ev;
                if (p.kp) {
                    const size_t gj = gn_base + d;
                    gn_nat[gj] = ev;
                    gn_raw[gj] = x;
                } else {
                    gn_raw[go] = x;
                }
            }
        }
        lds_barrier();   // sTot consumed; wu_lds (slab + tile_qn) free for Phase 1!

        // ---- Phase 1: 2x4 sub-batches using in-register gf (writes L.g via 16B NT store, 0 L.g read!)
        const float* const beta_base = p.beta + (size_t)tok0 * p.H + hh;
        float br[8];
        auto wu_emit_bform_946 = [&](short* dst, const short* src_nat) {
            const int mr0_ = wu_mls_row(l, 0), mr1_ = wu_mls_row(l, 1);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int g_ = 4 * wv + it;
                const int kt_ = g_ >> 1, jp_ = g_ & 1;
                const v8bh_l16 rv = __builtin_hcu_ds_read_m32x16_bf16(src_nat + g2_hb_idx946(jp_ ? mr1_ : mr0_, 16 * kt_ + 8 * (l & 1)));
                st16x2_nt(dst + 8 * (size_t)(64 * g_ + l),
                          __builtin_shufflevector(rv, rv, 0, 1, 2, 3),
                          __builtin_shufflevector(rv, rv, 4, 5, 6, 7));
            }
        };
        auto wave_lds_order = []() {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        };
        const pf2 gl_2lo = {gl_reg[0], gl_reg[1]}, gl_2hi = {gl_reg[2], gl_reg[3]};
        v4bh gv_reg[8], qbf_reg[8];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            v4bh kgr[4], qgr[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int it = 4 * half + s;
                const int j = r0 + it;
                const bool ok = g2_row_ok<M>(j, cl);
                kgr[s] = ok ? *reinterpret_cast<const v4bh*>(wa(p.k, j, vq)) : v4bh{0, 0, 0, 0};
                qgr[s] = ok ? *reinterpret_cast<const v4bh*>(wa(p.q, j, vq)) : v4bh{0, 0, 0, 0};
                br[it] = ok ? beta_base[(size_t)j * p.H] : 0.f;
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                #pragma clang fp contract(off)
                const int it = 4 * half + s;
                const int j = r0 + it;
                const bool ok = g2_row_ok<M>(j, cl);
                const pf2 glo = (vp_lo[it] + carry_lo) * gsc2;
                const pf2 ghi = (vp_hi[it] + carry_hi) * gsc2;
                const f4 gf = {glo.x, glo.y, ghi.x, ghi.y};
                if (ok) {
                    __builtin_nontemporal_store(gf, reinterpret_cast<f4*>(wa(g_out, j, vq)));
                }
                const v4bh kv = kgr[s];
                const pf2 b2 = {br[it], br[it]};
                const pf2 k_lo = {bf2f(kv[0]), bf2f(kv[1])}, k_hi = {bf2f(kv[2]), bf2f(kv[3])};
                const pf2 e_lo = {__builtin_amdgcn_exp2f(glo.x), __builtin_amdgcn_exp2f(glo.y)};
                const pf2 e_hi = {__builtin_amdgcn_exp2f(ghi.x), __builtin_amdgcn_exp2f(ghi.y)};
                const int nat_off = g2_hb_idx946(j, vq);
                {
                    const pf2 kb_lo = (k_lo * b2) * e_lo, kb_hi = (k_hi * b2) * e_hi;
                    *reinterpret_cast<v4bh*>(slab + nat_off) = g2_pack4_bf(kb_lo.x, kb_lo.y, kb_hi.x, kb_hi.y);
                }
                {
                    const pf2 ke_lo = k_lo * e_lo, ke_hi = k_hi * e_hi;
                    gv_reg[it] = g2_pack4_bf(ke_lo.x, ke_lo.y, ke_hi.x, ke_hi.y);
                }
                {
                    const pf2 d_lo = ps(gl_2lo, glo), d_hi = ps(gl_2hi, ghi);
                    const pf2 gk_lo = k_lo * pf2{__builtin_amdgcn_exp2f(d_lo.x), __builtin_amdgcn_exp2f(d_lo.y)};
                    const pf2 gk_hi = k_hi * pf2{__builtin_amdgcn_exp2f(d_hi.x), __builtin_amdgcn_exp2f(d_hi.y)};
                    *reinterpret_cast<v4bh*>(tile_qn + nat_off) = g2_pack4_bf(gk_lo.x, gk_lo.y, gk_hi.x, gk_hi.y);
                }
                {
                    const v4bh qv = qgr[s];
                    const pf2 qe_lo = pf2{bf2f(qv[0]), bf2f(qv[1])} * e_lo;
                    const pf2 qe_hi = pf2{bf2f(qv[2]), bf2f(qv[3])} * e_hi;
                    qbf_reg[it] = g2_pack4_bf(qe_lo.x, qe_lo.y, qe_hi.x, qe_hi.y);
                }
            }
        }
        // Wave-local 100% coalesced KgA (st16x2_nt) and kgB (st8_nt) through tile_qn (0 extra barriers, 0% BC!)
        wave_lds_order();
        {
            const int r_t = 16 * wv + m;
            #pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                const v4bh a = *reinterpret_cast<const v4bh*>(tile_qn + g2_hb_idx946(r_t, 32 * jp + 4 * q4));
                const v4bh b = *reinterpret_cast<const v4bh*>(tile_qn + g2_hb_idx946(r_t, 32 * jp + 16 + 4 * q4));
                st16x2_nt(p.KgA + nblk + (size_t)(4 * wv + jp) * 512 + l * 8, a, b);
            }
        }
        wave_lds_order();
        #pragma unroll
        for (int it = 0; it < 8; ++it)
            *reinterpret_cast<v4bh*>(tile_qn + g2_hb_idx946(r0 + it, vq)) = gv_reg[it];
        wave_lds_order();
        {
            const int r_pi = 16 * wv + pi16(m);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const v4bh v = *reinterpret_cast<const v4bh*>(tile_qn + g2_hb_idx946(r_pi, 16 * kt + 4 * q4));
                st8_nt(p.kgB + nblk3 + (size_t)(8 * wv + kt) * 256 + l * 4, v);
            }
        }
        wave_lds_order();
        #pragma unroll
        for (int it = 0; it < 8; ++it)
            *reinterpret_cast<v4bh*>(tile_qn + g2_hb_idx946(r0 + it, vq)) = qbf_reg[it];
        // Load aF[4] AFTER Phase 1 (vp_lo/vp_hi/carry/gl_reg are dead -> keeps VGPR <= 128!)
        v4bh aF[4];
        {
            const int r = 16 * wv + m;
            const size_t ab = g2_rm_tok(tok0 + r, hh, p.H, kBT);
            const bool rok = g2_row_ok<M>(r, cl);
            #pragma unroll
            for (int js = 0; js < 4; ++js)
                aF[js] = rok ? *reinterpret_cast<const v4bh*>(p.A + ab + 16 * js + q4 * 4) : v4bh{0, 0, 0, 0};
        }
        lds_barrier();

        // Emit Qn from tile_qn + prefetch first 4 rows of p.v (frees 8 VGPRs -> <= 128 VGPR / 4 CTAs/CU!)
        wu_emit_bform_946(p.Qn + nblk, tile_qn);
        v4bh vvr_lo[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = r0 + it;
            vvr_lo[it] = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.v, j, vq)) : v4bh{0, 0, 0, 0};
        }

        v4bh wA[8];
        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
            f4 acc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) acc[u] = f4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const v4bh af0 = aF[2 * jp], af1 = aF[2 * jp + 1];
                const int mr = wu_mls_row(l, jp);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int vt = 4 * vh + u;
                    const v8bh_l16 r = __builtin_hcu_ds_read_m32x16_bf16(slab + g2_hb_idx946(mr, 16 * vt + 8 * (l & 1)));
                    acc[u] = mmac_row4(af0, __builtin_shufflevector(r, r, 0, 1, 2, 3), acc[u]);
                    acc[u] = mmac_row4(af1, __builtin_shufflevector(r, r, 4, 5, 6, 7), acc[u]);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u)
                wA[4 * vh + u] = g2_pack4_bf(acc[u][0], acc[u][1], acc[u][2], acc[u][3]);
            __builtin_amdgcn_sched_barrier(0);
        }
        v4bh vvr_hi[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = r0 + 4 + it;
            vvr_hi[it] = g2_row_ok<M>(j, cl) ? *reinterpret_cast<const v4bh*>(wa(p.v, j, vq)) : v4bh{0, 0, 0, 0};
        }
        lds_barrier();

        // Vectorized 8x b64 Wb -> tile_qn AND vbT -> slab simultaneously (V_MMAC LIT=1: 0 permlane, exact q4=0..3 match!)
        {
            const int gcol4 = q4 << 2;
            const int r_t = 16 * wv + m;
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt)
                *reinterpret_cast<v4bh*>(tile_qn + g2_hb_idx946(r_t, 16 * vt + gcol4)) = wA[vt];
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = r0 + it;
            const float b = br[it];
            *reinterpret_cast<v4bh*>(slab + g2_hb_idx946(j, vq)) =
                g2_pack4_bf(bf2f(vvr_lo[it][0]) * b, bf2f(vvr_lo[it][1]) * b, bf2f(vvr_lo[it][2]) * b, bf2f(vvr_lo[it][3]) * b);
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = r0 + 4 + it;
            const float b = br[4 + it];
            *reinterpret_cast<v4bh*>(slab + g2_hb_idx946(j, vq)) =
                g2_pack4_bf(bf2f(vvr_hi[it][0]) * b, bf2f(vvr_hi[it][1]) * b, bf2f(vvr_hi[it][2]) * b, bf2f(vvr_hi[it][3]) * b);
        }
        lds_barrier();

        // Emit Wb from tile_qn (ds_read_m32x16 -> st16x2_nt) + run u-MMAC from slab via ds_read_m32x16_bf16!
        wu_emit_bform_946(p.Wb + nblk, tile_qn);
        v4bh we8[8];
        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
            f4 acc[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) acc[u] = f4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                const v4bh af0 = aF[2 * jp], af1 = aF[2 * jp + 1];
                const int mr = wu_mls_row(l, jp);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int vt = 4 * vh + u;
                    const v8bh_l16 r = __builtin_hcu_ds_read_m32x16_bf16(slab + g2_hb_idx946(mr, 16 * vt + 8 * (l & 1)));
                    if constexpr (VNA) {
                        acc[u] = mmac_row4(af0, __builtin_shufflevector(r, r, 0, 1, 2, 3), acc[u]);
                        acc[u] = mmac_row4(af1, __builtin_shufflevector(r, r, 4, 5, 6, 7), acc[u]);
                    } else {
                        acc[u] = mmac(af0, __builtin_shufflevector(r, r, 0, 1, 2, 3), acc[u]);
                        acc[u] = mmac(af1, __builtin_shufflevector(r, r, 4, 5, 6, 7), acc[u]);
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u)
                we8[4 * vh + u] = g2_pack4_bf(acc[u][0], acc[u][1], acc[u][2], acc[u][3]);
            __builtin_amdgcn_sched_barrier(0);
        }
        // Prefetch first half (16 KB) of p.HbN BEFORE lds_barrier()!
        const size_t hbn_base = ((size_t)i * p.H + hh) * 16384;
        v4bh h_pf[8];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int jj = tid + 256 * it;
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            h_pf[it] = *reinterpret_cast<const v4bh*>(p.HbN + hbn_base + ((kb * 8 + (2 * vs + vt)) * 256 + ln * 4));
        }
        lds_barrier();

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int jj = tid + 256 * it;
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            const int qq = ln >> 4, mm = ln & 15;
            *reinterpret_cast<v4bh*>(wu_lds + wu_hbn_idx(vs, 16 * kb + pi16(mm), 16 * vt + 4 * qq)) = h_pf[it];
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int jj = tid + 256 * (8 + it);
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            h_pf[it] = *reinterpret_cast<const v4bh*>(p.HbN + hbn_base + ((kb * 8 + (2 * vs + vt)) * 256 + ln * 4));
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int jj = tid + 256 * (8 + it);
            const int ln = jj & 63, vt = (jj >> 6) & 1, kb = (jj >> 7) & 7, vs = jj >> 10;
            const int qq = ln >> 4, mm = ln & 15;
            *reinterpret_cast<v4bh*>(wu_lds + wu_hbn_idx(vs, 16 * kb + pi16(mm), 16 * vt + 4 * qq)) = h_pf[it];
        }
        lds_barrier();

        #pragma unroll
        for (int vs = 0; vs < 4; ++vs) {
            f4 acc0 = f4{0.f, 0.f, 0.f, 0.f}, acc1 = f4{0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                const int kr = wu_mls_row(l, jp);
                const v8bh_l16 r0 = __builtin_hcu_ds_read_m32x16_bf16(wu_lds + wu_hbn_idx(vs, kr, 8 * (l & 1)));
                const v8bh_l16 r1 = __builtin_hcu_ds_read_m32x16_bf16(wu_lds + wu_hbn_idx(vs, kr, 16 + 8 * (l & 1)));
                if constexpr (VNA) {
                    acc0 = mmac_row4(wA[2 * jp], __builtin_shufflevector(r0, r0, 0, 1, 2, 3), acc0);
                    acc1 = mmac_row4(wA[2 * jp], __builtin_shufflevector(r1, r1, 0, 1, 2, 3), acc1);
                    acc0 = mmac_row4(wA[2 * jp + 1], __builtin_shufflevector(r0, r0, 4, 5, 6, 7), acc0);
                    acc1 = mmac_row4(wA[2 * jp + 1], __builtin_shufflevector(r1, r1, 4, 5, 6, 7), acc1);
                } else {
                    acc0 = mmac(wA[2 * jp], __builtin_shufflevector(r0, r0, 0, 1, 2, 3), acc0);
                    acc1 = mmac(wA[2 * jp], __builtin_shufflevector(r1, r1, 0, 1, 2, 3), acc1);
                    acc0 = mmac(wA[2 * jp + 1], __builtin_shufflevector(r0, r0, 4, 5, 6, 7), acc0);
                    acc1 = mmac(wA[2 * jp + 1], __builtin_shufflevector(r1, r1, 4, 5, 6, 7), acc1);
                }
            }
            const v4bh x0 = g2_pack4_bf(
                bf2f(we8[2 * vs][0]) - acc0[0], bf2f(we8[2 * vs][1]) - acc0[1],
                bf2f(we8[2 * vs][2]) - acc0[2], bf2f(we8[2 * vs][3]) - acc0[3]);
            const v4bh x1 = g2_pack4_bf(
                bf2f(we8[2 * vs + 1][0]) - acc1[0], bf2f(we8[2 * vs + 1][1]) - acc1[1],
                bf2f(we8[2 * vs + 1][2]) - acc1[2], bf2f(we8[2 * vs + 1][3]) - acc1[3]);
            if constexpr (VNA) {
                st16x2_nt(p.VnOut + nblk + (size_t)(4 * wv + vs) * 512 + l * 8, x0, x1);
            } else {
                *reinterpret_cast<v4bh*>(p.VnOut + nblk + (size_t)(8 * wv + 2 * vs + 0) * 256 + l * 4) = x0;
                *reinterpret_cast<v4bh*>(p.VnOut + nblk + (size_t)(8 * wv + 2 * vs + 1) * 256 + l * 4) = x1;
            }
        }
    });
#endif
}

}  // namespace g2

extern "C" int g2_wu(const void* k, const void* v, const void* q, const void* beta,
                     const void* A, const void* g,
                     void* Wn, void* Wb, void* Un, void* KgA, void* Kn, void* Qn,
                     void* kgB, void* vB,
                     int B, int T, int H, const int* ctok, const int* clen,
                     const void* hbn, void* vn_out, hipStream_t s) {   // kra P-82
    // T = chunk-padded rows (NT = T/64); with ctok/clen the row inputs are packed.
    if (B != 1 || T % 64 || ((ctok == nullptr) != (clen == nullptr))) return -1;
    int stop = 0;
    if (const char* e = g2::g2_getenv("G2_WU_STOP")) stop = atoi(e);
    g2::WuParams p{(const short*)k, (const short*)v, (const short*)q, (const float*)beta,
                   (const short*)A, (const float*)g,
                   (short*)Wn, (short*)Wb, (short*)Un, (short*)KgA, (short*)Kn, (short*)Qn,
                   (short*)kgB, (short*)vB,
                   H, T / 64, ctok, clen, stop};
    p.kp = g2::g2_kp_layout(H);   // kra P-61e
    p.HbN = (const short*)hbn; p.VnOut = (short*)vn_out;      // kra P-82
    // kra P-95: the diagonal order whenever the chunk row stride H * 16 KiB is a multiple of 512 KiB
    // (H % 32 == 0): chunk-fastest CTAs then step through k / v / q / g / kgB in lock-step on the same
    // HBM channels (measured on gfx936: wu 1.1-1.5x at H = 64 / 32, 0.85-1.0x at H = 16 / 8).
    // kra P-97: 4 adjacent heads per chunk for the remaining multiples of 8 (wu 1.06-1.09x at H = 16 / 48,
    // 1.01-1.03x at H = 8 / 24; 0.95-0.99x at H = 12 / 20 / 36 / 60, so not there).
    p.order = (int)g2::g2_env_long("KDA_G2_WU_ORDER", H % 32 == 0 ? 2 : (H % 8 == 0 ? 3 : 0));
    p.order_m = (int)g2::g2_env_long("KDA_G2_WU_ORDER_M", 4);
    if (p.order == 3 && (p.order_m < 1 || H % p.order_m)) p.order = 0;
    const bool ks = g2::g2_env_long("KDA_G2_WU_KS", 1) != 0;   // kra P-84b (default on)
    const bool qs = g2::g2_env_long("KDA_G2_WU_QS", 1) != 0;   // kra P-84c (default on)
    // kra P-938w4 (gfx938): the 16 KB layout at grids of <= 288 CTAs (wu 1.21x at 256 CTAs: 1024/16, 2048/8; at
    // 512+ CTAs it measured 0.97-0.98x, so the padded layout stays there)
    const bool wu_4cta = g2::g2_cur_gfx946() && stop == 0 && ks && qs && Kn == nullptr && Wn == nullptr && Un == nullptr
                         && vB == nullptr && hbn != nullptr && vn_out != nullptr && g2::g2_env_long("KDA_G2_WU_4CTA", 1) != 0;
    if (wu_4cta) {
        if (ctok) hipLaunchKernelGGL((g2::g2_wu_946_4cta_kernel<true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else      hipLaunchKernelGGL((g2::g2_wu_946_4cta_kernel<false>), dim3(T / 64, H), dim3(256), 0, s, p);
        return (int)hipGetLastError();
    }
    const bool l16 = (long)(T / 64) * H <= g2::g2_env_long("KDA_G2_WU_L16_MAX_CTAS", g2::g2_cur_gfx946() ? 384 : 288);
    if (ctok) {
        if (ks && qs && Kn == nullptr && g2::g2_cur_gfx938() && l16)   // kra P-938w4
                      hipLaunchKernelGGL((g2::g2_wu_kernel<true, true, true, 0, true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else if (ks && qs && Kn == nullptr && g2::g2_cur_gfx938())   // kra P-938k
                      hipLaunchKernelGGL((g2::g2_wu_kernel<true, true, true, 0>), dim3(T / 64, H), dim3(256), 0, s, p);
        else if (ks && qs) hipLaunchKernelGGL((g2::g2_wu_kernel<true, true, true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else if (ks)  hipLaunchKernelGGL((g2::g2_wu_kernel<true, true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else          hipLaunchKernelGGL(g2::g2_wu_kernel<true>, dim3(T / 64, H), dim3(256), 0, s, p);
    } else {
        if (ks && qs && Kn == nullptr && g2::g2_cur_gfx938() && l16)   // kra P-938w4
                      hipLaunchKernelGGL((g2::g2_wu_kernel<false, true, true, 0, true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else if (ks && qs && Kn == nullptr && g2::g2_cur_gfx938())   // kra P-938k
                      hipLaunchKernelGGL((g2::g2_wu_kernel<false, true, true, 0>), dim3(T / 64, H), dim3(256), 0, s, p);
        else if (ks && qs) hipLaunchKernelGGL((g2::g2_wu_kernel<false, true, true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else if (ks)  hipLaunchKernelGGL((g2::g2_wu_kernel<false, true>), dim3(T / 64, H), dim3(256), 0, s, p);
        else          hipLaunchKernelGGL(g2::g2_wu_kernel<false>, dim3(T / 64, H), dim3(256), 0, s, p);
    }
    return (int)hipGetLastError();
}


extern "C" int g2_wu_fg_946(const void* k, const void* v, const void* q, const void* beta,
                            const void* A, const void* g_raw, const void* A_log, const void* dt_bias,
                            void* g_out, void* gn_raw, void* gn, void* gn_nat,
                            double lower_bound, double scale,
                            void* Wb, void* KgA, void* Qn, void* kgB,
                            int B, int T, int H, const int* ctok, const int* clen,
                            const void* hbn, void* vn_out, int vn_aform, hipStream_t s) {
    if (B != 1 || T % 64 || ((ctok == nullptr) != (clen == nullptr))) return -1;
    if (!g2::g2_cur_gfx946()) return -1;
    g2::WuFgParams fp{};
    fp.wu = {(const short*)k, (const short*)v, (const short*)q, (const float*)beta,
             (const short*)A, nullptr, nullptr, (short*)Wb, nullptr, (short*)KgA, nullptr, (short*)Qn,
             (short*)kgB, nullptr, H, T / 64, ctok, clen, 0};
    fp.wu.kp = g2::g2_kp_layout(H);
    fp.wu.HbN = (const short*)hbn;
    fp.wu.VnOut = (short*)vn_out;
    fp.wu.order = (int)g2::g2_env_long("KDA_G2_WU_ORDER", H % 32 == 0 ? 2 : (H % 8 == 0 ? 3 : 0));
    fp.wu.order_m = (int)g2::g2_env_long("KDA_G2_WU_ORDER_M", 4);
    if (fp.wu.order == 3 && (fp.wu.order_m < 1 || H % fp.wu.order_m)) fp.wu.order = 0;
    fp.g_raw = (const short*)g_raw;
    fp.A_log = (const float*)A_log;
    fp.dt_bias = (const float*)dt_bias;
    fp.g_out = (float*)g_out;
    fp.gn_raw = (float*)gn_raw;
    fp.gn = (float*)gn;
    fp.gn_nat = (float*)gn_nat;
    fp.lower_bound = (float)lower_bound;
    fp.scale = (float)scale;
    fp.vn_aform = vn_aform;
    if (ctok) {
        if (vn_aform) hipLaunchKernelGGL((g2::g2_wu_946_4cta_fg_kernel<true, true>), dim3(T / 64, H), dim3(256), 0, s, fp);
        else          hipLaunchKernelGGL((g2::g2_wu_946_4cta_fg_kernel<true, false>), dim3(T / 64, H), dim3(256), 0, s, fp);
    } else {
        if (vn_aform) hipLaunchKernelGGL((g2::g2_wu_946_4cta_fg_kernel<false, true>), dim3(T / 64, H), dim3(256), 0, s, fp);
        else          hipLaunchKernelGGL((g2::g2_wu_946_4cta_fg_kernel<false, false>), dim3(T / 64, H), dim3(256), 0, s, fp);
    }
    return (int)hipGetLastError();
}

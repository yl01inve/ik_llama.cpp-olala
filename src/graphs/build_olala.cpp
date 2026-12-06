// Olala (OVHai 7A1B) support for ik_llama.cpp.
// Ported from OVHai-LLM/llama.cpp (Apache-2.0): Mamba3-MIMO recurrent mixer,
// Differential-TPA-V2 attention, latent-MoE, geodesic residuals.

#include "../llama-impl.h"
#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <immintrin.h>
// the tail loop usually runs zero iterations.

// Fused: out1[i] += a1*in1[i] ; out2[i] += a2*in2[i]
// Used to update curr_kv and prev_kv in one pass (shared p, d iteration).
static inline float olala_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Storage precision of the recurrent state cache. Working precision in the
// kernel is always f32; this only affects the cache-resident bytes.
//   F32  — default: plain f32 everywhere. Long generations drift into
//          repetition loops with a reduced-precision state, so this is what
//          the reference stacks (training, vLLM) run.
//   BF16 — OLALA_BF16_STATE=1 (opt-in). K/V trapezoid sections packed to bf16
//          (low half of their f32 sections); the ssm S-matrix and angle scalars
//          stay f32. Ignored by the paths that read the cache as raw f32
//          (prim/chunked/mega/colsplit).
//   Q8   — OLALA_STATE_Q8=1 (experiment). ssm S-matrix AND K/V trapezoids
//          stored as per-32-block int8 with an f32 scale ([scale][32xint8]
//          in each 32-float slot); angles stay f32. Recurrent feedback of the
//          quantization error accumulates over t — validate before adopting.
enum olala_state_prec { OLALA_STATE_F32, OLALA_STATE_BF16, OLALA_STATE_Q8 };
static olala_state_prec olala_state_mode() {
    static const olala_state_prec v = [] {
        if (std::getenv("OLALA_F32_STATE"))     return OLALA_STATE_F32;
        if (std::getenv("OLALA_M_PRIM"))        return OLALA_STATE_F32;
        if (std::getenv("OLALA_M_DECODE_PRIM")) return OLALA_STATE_F32;
        if (std::getenv("OLALA_M_CHUNK_SIZE"))  return OLALA_STATE_F32;
        if (std::getenv("OLALA_MEGA_DECODE"))   return OLALA_STATE_F32;
        if (std::getenv("OLALA_M_COLSPLIT"))    return OLALA_STATE_F32; // q8/bf16 slots assume unsplit 32-aligned runs
        if (std::getenv("OLALA_STATE_Q8"))      return OLALA_STATE_Q8;
        if (std::getenv("OLALA_BF16_STATE"))    return OLALA_STATE_BF16;
        return OLALA_STATE_F32;
    }();
    return v;
}
static bool olala_state_bf16() { return olala_state_mode() != OLALA_STATE_F32; }

// Backend selection, decided per layer while the graph is built. Layers whose
// weights live on the CPU use the fused CPU custom ops (fastest there, CPU-only);
// layers on a GPU (CUDA, Metal, ...) use standard ggml ops + GGML_OP_MAMBA3_MIMO
// so the whole layer stays on that device. The OLALA_GGML_OP / OLALA_NO_FUSED_*
// env vars still force parts of the portable path on CPU; OLALA_PORTABLE=1
// forces all of it (validates the GPU graph against the CPU one).
static thread_local bool olala_layer_cpu = true;
// the layer runs on the Metal backend, which implements GGML_OP_OLALA_MOE (3 dispatches)

// factored TPA cache: batches above this many tokens per sequence expand the cache for the attention
static constexpr int64_t OLALA_TPA_FACTORED_MAX_T = 8;

static ggml_tensor * f32c_static(ggml_context * ctx, ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
}

static bool olala_env_on(const char * name) {
    const char * e = std::getenv(name);
    return e && e[0] && e[0] != '0';
}

static inline void olala_simd_fma_inplace_dual(
        float * GGML_RESTRICT out1, const float * GGML_RESTRICT in1, float a1,
        float * GGML_RESTRICT out2, const float * GGML_RESTRICT in2, float a2,
        int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512 va1z = _mm512_set1_ps(a1);
    const __m512 va2z = _mm512_set1_ps(a2);
    for (; i + 16 <= n; i += 16) {
        __m512 o1 = _mm512_loadu_ps(out1 + i);
        __m512 o2 = _mm512_loadu_ps(out2 + i);
        __m512 v1 = _mm512_loadu_ps(in1  + i);
        __m512 v2 = _mm512_loadu_ps(in2  + i);
        o1 = _mm512_fmadd_ps(va1z, v1, o1);
        o2 = _mm512_fmadd_ps(va2z, v2, o2);
        _mm512_storeu_ps(out1 + i, o1);
        _mm512_storeu_ps(out2 + i, o2);
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va1 = _mm256_set1_ps(a1);
    const __m256 va2 = _mm256_set1_ps(a2);
    for (; i + 8 <= n; i += 8) {
        __m256 o1 = _mm256_loadu_ps(out1 + i);
        __m256 o2 = _mm256_loadu_ps(out2 + i);
        __m256 v1 = _mm256_loadu_ps(in1  + i);
        __m256 v2 = _mm256_loadu_ps(in2  + i);
        o1 = _mm256_fmadd_ps(va1, v1, o1);
        o2 = _mm256_fmadd_ps(va2, v2, o2);
        _mm256_storeu_ps(out1 + i, o1);
        _mm256_storeu_ps(out2 + i, o2);
    }
#endif
    for (; i < n; ++i) {
        out1[i] += a1 * in1[i];
        out2[i] += a2 * in2[i];
    }
}

// state[i] = alpha * state[i] + beta * prev[i] + gamma * curr[i]
static inline void olala_simd_state_update(float * GGML_RESTRICT state,
                                            const float * GGML_RESTRICT prev,
                                            const float * GGML_RESTRICT curr,
                                            float alpha, float beta, float gamma,
                                            int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512 vaz = _mm512_set1_ps(alpha);
    const __m512 vbz = _mm512_set1_ps(beta);
    const __m512 vgz = _mm512_set1_ps(gamma);
    for (; i + 16 <= n; i += 16) {
        __m512 s = _mm512_loadu_ps(state + i);
        __m512 p = _mm512_loadu_ps(prev + i);
        __m512 c = _mm512_loadu_ps(curr + i);
        s = _mm512_mul_ps(vaz, s);
        s = _mm512_fmadd_ps(vbz, p, s);
        s = _mm512_fmadd_ps(vgz, c, s);
        _mm512_storeu_ps(state + i, s);
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vb = _mm256_set1_ps(beta);
    const __m256 vg = _mm256_set1_ps(gamma);
    for (; i + 8 <= n; i += 8) {
        __m256 s = _mm256_loadu_ps(state + i);
        __m256 p = _mm256_loadu_ps(prev + i);
        __m256 c = _mm256_loadu_ps(curr + i);
        s = _mm256_mul_ps(va, s);
        s = _mm256_fmadd_ps(vb, p, s);
        s = _mm256_fmadd_ps(vg, c, s);
        _mm256_storeu_ps(state + i, s);
    }
#endif
    for (; i < n; ++i) {
        state[i] = alpha * state[i] + beta * prev[i] + gamma * curr[i];
    }
}

// Fused per-(h, t) state step over one unit's row slice. For each state row p:
//   curr[d] = Σ_r v[p,r]·k_rot[d,r]      prev[d] = Σ_r V_st[p,r]·K_st[d,r]
//   st[p,d] = α·st[p,d] + β·prev[d] + γ·curr[d]
//   o[r]    = Σ_d st[p,d]·q_rot[d,r];  o[r] += D·v[p,r];  o[r] *= z·σ(z)
//   y[p]   += Σ_r o[r]·mimo_o[p,r]
// Single pass per row: curr/prev/o live in registers. The previous buffered
// version streamed two (Dv_sl, D_qk) scratch matrices (~3× the state traffic)
// per (h, t), which dominated kernel time. Accumulation order matches the
// buffered helpers exactly (per-element fma chains over r; α-mul then β-, γ-
// fma; chunk-sequential dot with one final reduce), so results are
// bit-identical on the AVX-512 path.
template <int RC>
static inline void olala_simd_fused_step_r(
        float * GGML_RESTRICT st,           // (Dv_sl, D_qk)
        const float * GGML_RESTRICT K_st,   // (RC, D_qk)  previous-step k_rot
        const float * GGML_RESTRICT V_st,   // (RC, Dv_sl) previous-step v
        const float * GGML_RESTRICT k_rot,  // (RC, D_qk)
        const float * GGML_RESTRICT q_rot,  // (RC, D_qk)
        const float * GGML_RESTRICT v_loc,  // (RC, Dv_sl)
        const float * GGML_RESTRICT z_loc,  // (RC, Dv_sl)
        const float * GGML_RESTRICT mo,     // mimo_o at (p0, ·, h): stride m_s1 per r
        int64_t m_s1,
        float * GGML_RESTRICT y_row,        // (Dv_sl)
        float alpha, float beta, float gamma, float D_h,
        int64_t D_qk, int64_t Dv_sl) {
#if defined(__AVX512F__)
    if ((D_qk % 16) == 0) {
        const __m512 va = _mm512_set1_ps(alpha);
        const __m512 vb = _mm512_set1_ps(beta);
        const __m512 vg = _mm512_set1_ps(gamma);
        for (int64_t p = 0; p < Dv_sl; ++p) {
            float * st_row = st + p * D_qk;
            __m512 qacc[RC];
            __m512 vp[RC], Vp[RC];
            for (int r = 0; r < RC; ++r) {
                qacc[r] = _mm512_setzero_ps();
                vp[r]   = _mm512_set1_ps(v_loc[r * Dv_sl + p]);
                Vp[r]   = _mm512_set1_ps(V_st[r * Dv_sl + p]);
            }
            for (int64_t d = 0; d < D_qk; d += 16) {
                __m512 c_acc = _mm512_setzero_ps();
                __m512 p_acc = _mm512_setzero_ps();
                for (int r = 0; r < RC; ++r) {
                    c_acc = _mm512_fmadd_ps(vp[r], _mm512_loadu_ps(k_rot + r * D_qk + d), c_acc);
                    p_acc = _mm512_fmadd_ps(Vp[r], _mm512_loadu_ps(K_st  + r * D_qk + d), p_acc);
                }
                __m512 s = _mm512_loadu_ps(st_row + d);
                s = _mm512_mul_ps(va, s);
                s = _mm512_fmadd_ps(vb, p_acc, s);
                s = _mm512_fmadd_ps(vg, c_acc, s);
                _mm512_storeu_ps(st_row + d, s);
                for (int r = 0; r < RC; ++r) {
                    qacc[r] = _mm512_fmadd_ps(s, _mm512_loadu_ps(q_rot + r * D_qk + d), qacc[r]);
                }
            }
            float yp = y_row[p];
            for (int r = 0; r < RC; ++r) {
                float acc = _mm512_reduce_add_ps(qacc[r]);
                acc += D_h * v_loc[r * Dv_sl + p];
                const float zv = z_loc[r * Dv_sl + p];
                acc *= zv * olala_sigmoidf(zv);
                yp += acc * mo[r * m_s1 + p];
            }
            y_row[p] = yp;
        }
        return;
    }
#endif
    // Portable fallback (same r/d accumulation order, scalar).
    for (int64_t p = 0; p < Dv_sl; ++p) {
        float * st_row = st + p * D_qk;
        for (int64_t d = 0; d < D_qk; ++d) {
            float c_acc = 0.0f, p_acc = 0.0f;
            for (int r = 0; r < RC; ++r) {
                c_acc += v_loc[r * Dv_sl + p] * k_rot[r * D_qk + d];
                p_acc += V_st[r * Dv_sl + p]  * K_st[r * D_qk + d];
            }
            st_row[d] = alpha * st_row[d] + beta * p_acc + gamma * c_acc;
        }
        float yp = y_row[p];
        for (int r = 0; r < RC; ++r) {
            float acc = 0.0f;
            for (int64_t d = 0; d < D_qk; ++d) {
                acc += st_row[d] * q_rot[r * D_qk + d];
            }
            acc += D_h * v_loc[r * Dv_sl + p];
            const float zv = z_loc[r * Dv_sl + p];
            acc *= zv * olala_sigmoidf(zv);
            yp += acc * mo[r * m_s1 + p];
        }
        y_row[p] = yp;
    }
}

static inline void olala_simd_fused_step(
        float * st, const float * K_st, const float * V_st,
        const float * k_rot, const float * q_rot,
        const float * v_loc, const float * z_loc,
        const float * mo, int64_t m_s1, float * y_row,
        float alpha, float beta, float gamma, float D_h,
        int64_t R, int64_t D_qk, int64_t Dv_sl) {
    switch (R) {
        case 4:  olala_simd_fused_step_r<4>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_row, alpha, beta, gamma, D_h, D_qk, Dv_sl); break;
        case 2:  olala_simd_fused_step_r<2>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_row, alpha, beta, gamma, D_h, D_qk, Dv_sl); break;
        case 1:  olala_simd_fused_step_r<1>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_row, alpha, beta, gamma, D_h, D_qk, Dv_sl); break;
        case 8:  olala_simd_fused_step_r<8>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_row, alpha, beta, gamma, D_h, D_qk, Dv_sl); break;
        default: GGML_ABORT("olala: unsupported MIMO rank %d", (int) R);
    }
}

// Temporal-blocked variant: applies TB consecutive tokens' updates in a single
// pass over the state rows — the state (32 KB/head) is by far the dominant
// traffic of the scan, so TB tokens per sweep cuts it ~TB×. Per state element
// the op sequence is identical to TB sequential calls of the single-token
// version (the running value just stays in a register between tokens), so
// results are bit-identical on the AVX-512 path. prev_kv for token tt comes
// from K_st/V_st for tt==0 and from token tt-1's k/v buffers otherwise.
template <int RC, int TB>
static inline void olala_simd_fused_step_tb(
        float * GGML_RESTRICT st,
        const float * K_st, const float * V_st,
        const float * const * k_rot,   // TB pointers, each (RC, D_qk)
        const float * const * q_rot,
        const float * const * v_loc,   // TB pointers, each (RC, Dv_sl)
        const float * const * z_loc,
        const float * mo, int64_t m_s1,
        float * const * y_rows,        // TB pointers, each (Dv_sl)
        const float * alpha, const float * beta, const float * gamma, float D_h,
        int64_t D_qk, int64_t Dv_sl) {
#if defined(__AVX512F__)
    if ((D_qk % 16) == 0) {
        for (int64_t p = 0; p < Dv_sl; ++p) {
            float * st_row = st + p * D_qk;
            __m512 qacc[TB][RC];
            for (int tt = 0; tt < TB; ++tt) {
                for (int r = 0; r < RC; ++r) {
                    qacc[tt][r] = _mm512_setzero_ps();
                }
            }
            for (int64_t d = 0; d < D_qk; d += 16) {
                __m512 s = _mm512_loadu_ps(st_row + d);
                for (int tt = 0; tt < TB; ++tt) {
                    const float * kp = (tt == 0) ? K_st : k_rot[tt - 1];
                    const float * vp = (tt == 0) ? V_st : v_loc[tt - 1];
                    __m512 c_acc = _mm512_setzero_ps();
                    __m512 p_acc = _mm512_setzero_ps();
                    for (int r = 0; r < RC; ++r) {
                        c_acc = _mm512_fmadd_ps(_mm512_set1_ps(v_loc[tt][r * Dv_sl + p]),
                                                _mm512_loadu_ps(k_rot[tt] + r * D_qk + d), c_acc);
                        p_acc = _mm512_fmadd_ps(_mm512_set1_ps(vp[r * Dv_sl + p]),
                                                _mm512_loadu_ps(kp + r * D_qk + d), p_acc);
                    }
                    s = _mm512_mul_ps(_mm512_set1_ps(alpha[tt]), s);
                    s = _mm512_fmadd_ps(_mm512_set1_ps(beta[tt]),  p_acc, s);
                    s = _mm512_fmadd_ps(_mm512_set1_ps(gamma[tt]), c_acc, s);
                    for (int r = 0; r < RC; ++r) {
                        qacc[tt][r] = _mm512_fmadd_ps(s, _mm512_loadu_ps(q_rot[tt] + r * D_qk + d), qacc[tt][r]);
                    }
                }
                _mm512_storeu_ps(st_row + d, s);
            }
            for (int tt = 0; tt < TB; ++tt) {
                float yp = y_rows[tt][p];
                for (int r = 0; r < RC; ++r) {
                    float acc = _mm512_reduce_add_ps(qacc[tt][r]);
                    acc += D_h * v_loc[tt][r * Dv_sl + p];
                    const float zv = z_loc[tt][r * Dv_sl + p];
                    acc *= zv * olala_sigmoidf(zv);
                    yp += acc * mo[r * m_s1 + p];
                }
                y_rows[tt][p] = yp;
            }
        }
        return;
    }
#endif
    // Portable fallback: TB sequential single-token steps (extra state sweeps,
    // same results).
    for (int tt = 0; tt < TB; ++tt) {
        const float * kp = (tt == 0) ? K_st : k_rot[tt - 1];
        const float * vp = (tt == 0) ? V_st : v_loc[tt - 1];
        olala_simd_fused_step_r<RC>(st, kp, vp, k_rot[tt], q_rot[tt], v_loc[tt], z_loc[tt],
                                     mo, m_s1, y_rows[tt], alpha[tt], beta[tt], gamma[tt], D_h,
                                     D_qk, Dv_sl);
    }
}

// Runtime dispatch over TB (1/2/4) for rank 4 (Olala); other ranks fall back
// to sequential single-token steps.
static inline void olala_simd_fused_step_group(
        float * st, const float * K_st, const float * V_st,
        const float * const * k_rot, const float * const * q_rot,
        const float * const * v_loc, const float * const * z_loc,
        const float * mo, int64_t m_s1, float * const * y_rows,
        const float * alpha, const float * beta, const float * gamma, float D_h,
        int64_t R, int64_t TB, int64_t D_qk, int64_t Dv_sl) {
    if (R == 4) {
        switch (TB) {
            case 4: olala_simd_fused_step_tb<4, 4>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_rows, alpha, beta, gamma, D_h, D_qk, Dv_sl); return;
            case 3: olala_simd_fused_step_tb<4, 3>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_rows, alpha, beta, gamma, D_h, D_qk, Dv_sl); return;
            case 2: olala_simd_fused_step_tb<4, 2>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_rows, alpha, beta, gamma, D_h, D_qk, Dv_sl); return;
            case 1: olala_simd_fused_step_tb<4, 1>(st, K_st, V_st, k_rot, q_rot, v_loc, z_loc, mo, m_s1, y_rows, alpha, beta, gamma, D_h, D_qk, Dv_sl); return;
            default: break;
        }
    }
    for (int64_t tt = 0; tt < TB; ++tt) {
        const float * kp = (tt == 0) ? K_st : k_rot[tt - 1];
        const float * vp = (tt == 0) ? V_st : v_loc[tt - 1];
        olala_simd_fused_step(st, kp, vp, k_rot[tt], q_rot[tt], v_loc[tt], z_loc[tt],
                               mo, m_s1, y_rows[tt], alpha[tt], beta[tt], gamma[tt], D_h,
                               R, D_qk, Dv_sl);
    }
}

// ---- vector math for the M-kernel prep (AVX-512, scalar elsewhere) ----
#if defined(__AVX512F__)
// same polynomial as ggml_v_expf (ggml-cpu/vec.h)
static inline __m512 olala_v_expf(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f),
                     _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0f)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) {
        return res;
    }
    const __m512 alt = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, _mm512_setzero_ps(), _CMP_LE_OQ),
                                            _mm512_set1_ps(INFINITY), _mm512_setzero_ps());
    return _mm512_mask_blend_ps(d, res, alt);
}

// sin/cos for |x| <= ~pi (Cephes minimax on [-pi/4, pi/4] + quadrant fix-up)
static inline void olala_v_sincos(__m512 x, __m512 * s_out, __m512 * c_out) {
    const __m512 j  = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.63661977236758134f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(j, _mm512_set1_ps(1.5703125f), x);
    r = _mm512_fnmadd_ps(j, _mm512_set1_ps(4.837512969970703125e-4f), r);
    r = _mm512_fnmadd_ps(j, _mm512_set1_ps(7.54978995489188216e-8f), r);
    const __m512 r2 = _mm512_mul_ps(r, r);
    __m512 sp = _mm512_fmadd_ps(_mm512_set1_ps(-1.9515295891e-4f), r2, _mm512_set1_ps(8.3321608736e-3f));
    sp = _mm512_fmadd_ps(sp, r2, _mm512_set1_ps(-1.6666654611e-1f));
    sp = _mm512_fmadd_ps(_mm512_mul_ps(sp, r2), r, r);
    __m512 cp = _mm512_fmadd_ps(_mm512_set1_ps(2.443315711809948e-5f), r2, _mm512_set1_ps(-1.388731625493765e-3f));
    cp = _mm512_fmadd_ps(cp, r2, _mm512_set1_ps(4.166664568298827e-2f));
    cp = _mm512_fmadd_ps(_mm512_mul_ps(cp, r2), r2, _mm512_fnmadd_ps(_mm512_set1_ps(0.5f), r2, _mm512_set1_ps(1.0f)));
    const __m512i q = _mm512_and_si512(_mm512_cvtps_epi32(j), _mm512_set1_epi32(3));
    const __mmask16 swap = _mm512_test_epi32_mask(q, _mm512_set1_epi32(1));            // q = 1, 3
    const __mmask16 sneg = _mm512_test_epi32_mask(q, _mm512_set1_epi32(2));            // q = 2, 3
    const __mmask16 cneg = _mm512_cmp_epi32_mask(_mm512_add_epi32(q, _mm512_set1_epi32(1)),
                                                 _mm512_set1_epi32(1), _MM_CMPINT_NLE) &
                           _mm512_cmp_epi32_mask(q, _mm512_set1_epi32(3), _MM_CMPINT_LT); // q = 1, 2
    __m512 s = _mm512_mask_blend_ps(swap, sp, cp);
    __m512 c = _mm512_mask_blend_ps(swap, cp, sp);
    const __m512 sign = _mm512_set1_ps(-0.0f);
    s = _mm512_mask_xor_ps(s, sneg, s, sign);
    c = _mm512_mask_xor_ps(c, cneg, c, sign);
    *s_out = s;
    *c_out = c;
}
#endif

static inline void olala_sincos_n(const float * x, float * s, float * c, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m512 vs, vc;
        olala_v_sincos(_mm512_loadu_ps(x + i), &vs, &vc);
        _mm512_storeu_ps(s + i, vs);
        _mm512_storeu_ps(c + i, vc);
    }
#endif
    for (; i < n; ++i) {
        s[i] = sinf(x[i]);
        c[i] = cosf(x[i]);
    }
}

// out[i] = silu(a[i]*b[i]) * m[i]
static inline void olala_silu_mul_n(const float * a, const float * b, const float * m, float * out, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        const __m512 z = _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 e = olala_v_expf(_mm512_sub_ps(_mm512_setzero_ps(), z));
        const __m512 g = _mm512_div_ps(z, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(g, _mm512_loadu_ps(m + i)));
    }
#endif
    for (; i < n; ++i) {
        const float z = a[i] * b[i];
        out[i] = z / (1.0f + expf(-z)) * m[i];
    }
}

// ---- state step, gate-folded form (main M-kernel) ----
// w_loc[r*Dv_sl + p] = silu(z_r[p]) * mimo_o[r, p] and y_rows pre-seeded with
// sum_r w*D*v, so the output is y[p] += sum_d S[p, d] * (sum_r w[r, p] q_r[d]):
// one horizontal reduction per row instead of one per rank, and no gate math
// in the sweep. Within a token group, token tt's kv is token tt+1's kv_prev.
template <int RC, int TB>
static inline void olala_step_v2(
        float * GGML_RESTRICT st,
        const float * K_st, const float * V_st,
        const float * const * k_rot, const float * const * q_rot,
        const float * const * v_loc, const float * const * w_loc,
        float * const * y_rows,
        const float * alpha, const float * beta, const float * gamma,
        int64_t D_qk, int64_t Dv_sl) {
#if defined(__AVX512F__)
    if ((D_qk % 16) == 0) {
        for (int64_t p = 0; p < Dv_sl; ++p) {
            float * st_row = st + p * D_qk;
            __m512 acc[TB];
            for (int tt = 0; tt < TB; ++tt) {
                acc[tt] = _mm512_setzero_ps();
            }
            for (int64_t d = 0; d < D_qk; d += 16) {
                __m512 s = _mm512_loadu_ps(st_row + d);
                __m512 kv_prev = _mm512_setzero_ps();
                for (int r = 0; r < RC; ++r) {
                    kv_prev = _mm512_fmadd_ps(_mm512_set1_ps(V_st[r * Dv_sl + p]), _mm512_loadu_ps(K_st + r * D_qk + d), kv_prev);
                }
                for (int tt = 0; tt < TB; ++tt) {
                    __m512 kv = _mm512_setzero_ps();
                    __m512 qw = _mm512_setzero_ps();
                    for (int r = 0; r < RC; ++r) {
                        kv = _mm512_fmadd_ps(_mm512_set1_ps(v_loc[tt][r * Dv_sl + p]), _mm512_loadu_ps(k_rot[tt] + r * D_qk + d), kv);
                        qw = _mm512_fmadd_ps(_mm512_set1_ps(w_loc[tt][r * Dv_sl + p]), _mm512_loadu_ps(q_rot[tt] + r * D_qk + d), qw);
                    }
                    s = _mm512_mul_ps(_mm512_set1_ps(alpha[tt]), s);
                    s = _mm512_fmadd_ps(_mm512_set1_ps(beta[tt]),  kv_prev, s);
                    s = _mm512_fmadd_ps(_mm512_set1_ps(gamma[tt]), kv, s);
                    acc[tt] = _mm512_fmadd_ps(s, qw, acc[tt]);
                    kv_prev = kv;
                }
                _mm512_storeu_ps(st_row + d, s);
            }
            for (int tt = 0; tt < TB; ++tt) {
                y_rows[tt][p] += _mm512_reduce_add_ps(acc[tt]);
            }
        }
        return;
    }
#endif
    for (int64_t p = 0; p < Dv_sl; ++p) {
        float * st_row = st + p * D_qk;
        float acc[TB] = {};
        for (int64_t d = 0; d < D_qk; ++d) {
            float s = st_row[d];
            float kv_prev = 0.0f;
            for (int r = 0; r < RC; ++r) {
                kv_prev += V_st[r * Dv_sl + p] * K_st[r * D_qk + d];
            }
            for (int tt = 0; tt < TB; ++tt) {
                float kv = 0.0f, qw = 0.0f;
                for (int r = 0; r < RC; ++r) {
                    kv += v_loc[tt][r * Dv_sl + p] * k_rot[tt][r * D_qk + d];
                    qw += w_loc[tt][r * Dv_sl + p] * q_rot[tt][r * D_qk + d];
                }
                s = alpha[tt] * s + beta[tt] * kv_prev + gamma[tt] * kv;
                acc[tt] += s * qw;
                kv_prev = kv;
            }
            st_row[d] = s;
        }
        for (int tt = 0; tt < TB; ++tt) {
            y_rows[tt][p] += acc[tt];
        }
    }
}

template <int RC>
static inline void olala_step_v2_group(
        float * st, const float * K_st, const float * V_st,
        const float * const * k_rot, const float * const * q_rot,
        const float * const * v_loc, const float * const * w_loc,
        float * const * y_rows, const float * alpha, const float * beta, const float * gamma,
        int64_t TB, int64_t D_qk, int64_t Dv_sl) {
    switch (TB) {
        case 4: olala_step_v2<RC, 4>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, D_qk, Dv_sl); break;
        case 3: olala_step_v2<RC, 3>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, D_qk, Dv_sl); break;
        case 2: olala_step_v2<RC, 2>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, D_qk, Dv_sl); break;
        case 1: olala_step_v2<RC, 1>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, D_qk, Dv_sl); break;
        default: GGML_ABORT("olala: unsupported token group %d", (int) TB);
    }
}

static inline void olala_step_v2_dispatch(
        float * st, const float * K_st, const float * V_st,
        const float * const * k_rot, const float * const * q_rot,
        const float * const * v_loc, const float * const * w_loc,
        float * const * y_rows, const float * alpha, const float * beta, const float * gamma,
        int64_t R, int64_t TB, int64_t D_qk, int64_t Dv_sl) {
    switch (R) {
        case 4: olala_step_v2_group<4>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, TB, D_qk, Dv_sl); break;
        case 2: olala_step_v2_group<2>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, TB, D_qk, Dv_sl); break;
        case 1: olala_step_v2_group<1>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, TB, D_qk, Dv_sl); break;
        case 8: olala_step_v2_group<8>(st, K_st, V_st, k_rot, q_rot, v_loc, w_loc, y_rows, alpha, beta, gamma, TB, D_qk, Dv_sl); break;
        default: GGML_ABORT("olala: unsupported MIMO rank %d", (int) R);
    }
}

// dot product
static inline float olala_simd_dot(const float * GGML_RESTRICT a,
                                    const float * GGML_RESTRICT b,
                                    int64_t n) {
    int64_t i = 0;
    float acc = 0.0f;
#if defined(__AVX512F__)
    __m512 vaccz = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        vaccz = _mm512_fmadd_ps(va, vb, vaccz);
    }
    acc += _mm512_reduce_add_ps(vaccz);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        vacc = _mm256_fmadd_ps(va, vb, vacc);
    }
    // horizontal sum
    __m128 lo = _mm256_castps256_ps128(vacc);
    __m128 hi = _mm256_extractf128_ps(vacc, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    acc += _mm_cvtss_f32(s);
#endif
    for (; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

struct olala_geodesic_userdata {
    int il;
};

static void olala_geodesic_kernel(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * ud = (const olala_geodesic_userdata *) userdata;
    const float kPi4 = 0.785398163f; // π/4

    const ggml_tensor * x_t = dst->src[0]; // (n_embd, T)
    const ggml_tensor * g_t = dst->src[1]; // (n_embd, T)

    GGML_ASSERT(x_t->type == GGML_TYPE_F32 && x_t->nb[0] == sizeof(float));
    GGML_ASSERT(g_t->type == GGML_TYPE_F32 && g_t->nb[0] == sizeof(float));
    GGML_ASSERT(dst->src[2]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[3]->type == GGML_TYPE_F32);

    const float scale = ((const float *) dst->src[2]->data)[0];
    const float bias  = ((const float *) dst->src[3]->data)[0];
    const float il_div = 1.0f / (float) (ud->il + 1);

    const int64_t n = x_t->ne[0];
    const int64_t T = x_t->ne[1];

    for (int64_t t = ith; t < T; t += nth) {
        const float * x = (const float *) ((const char *) x_t->data + t*x_t->nb[1]);
        const float * g = (const float *) ((const char *) g_t->data + t*g_t->nb[1]);
        float       * y = (float *)       ((char *)       dst->data + t*dst->nb[1]);

        float xx = 0.0f, xg = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            xx += x[i]*x[i];
            xg += x[i]*g[i];
        }
        const float x_norm_sq  = std::max(xx, 1e-12f);
        const float proj_coeff = xg / x_norm_sq;

        // g_⊥ = g − proj·x; stash it in dst while accumulating ||g_⊥||²
        float tn2 = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float d = g[i] - proj_coeff*x[i];
            y[i] = d;
            tn2 += d*d;
        }
        const float tan_norm = std::max(sqrtf(tn2), 1e-8f);
        const float R        = sqrtf(x_norm_sq);
        const float R_min    = std::max(R, 1e-6f);

        float theta = std::min(tan_norm / R_min, kPi4);
        theta = std::min((theta*scale + bias) * il_div, kPi4);

        const float c = cosf(theta);
        const float s = sinf(theta) * R / tan_norm;
        for (int64_t i = 0; i < n; ++i) {
            y[i] = x[i]*c + y[i]*s;
        }
    }
}

static ggml_tensor * build_olala_geodesic_fused(
        ggml_context * ctx,
        ggml_tensor  * x,
        ggml_tensor  * g,
        ggml_tensor  * scale_scalar,
        ggml_tensor  * bias_scalar,
        int            il) {
    ggml_tensor * args[4] = { x, g, scale_scalar, bias_scalar };
    auto * ud = (olala_geodesic_userdata *) std::malloc(sizeof(olala_geodesic_userdata));
    ud->il = il;
    ggml_tensor * geo = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1,
                          args, 4, olala_geodesic_kernel,
                          /*n_tasks=*/ GGML_N_TASKS_MAX, ud);
    ggml_set_name(geo, "geodesic");
    return geo;
}


struct olala_packed_weights {
    std::vector<float> buf;
    const float * bias;   // (D_qk, 2R, H)  rows [b_bias | c_bias]
    const float * mxz;    // (D_v, 2R, H)   rows [mimo_x | mimo_z]
    const float * mimo_o; // (D_v, R, H)
    const float * norms;  // (D_qk, 2)      cols [b_norm | c_norm]
    const float * misc;   // (H, 2)         cols [dt_bias | D_skip]
};

static float olala_weight_f32(const ggml_tensor * t, int64_t i) {
    switch (t->type) {
        case GGML_TYPE_F32:  return ((const float *) t->data)[i];
        case GGML_TYPE_BF16: {
            // same bit-shift conversion ggml_cast does
            const uint32_t u = (uint32_t) (((const uint16_t *) t->data)[i]) << 16;
            float f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(((const ggml_fp16_t *) t->data)[i]);
        default: GGML_ABORT("olala: unsupported weight type %s", ggml_type_name(t->type));
    }
}

static const olala_packed_weights * olala_get_packed_weights(
        const llama_layer & layer, int64_t D_qk, int64_t D_v, int64_t R, int64_t H) {
    static std::mutex mtx;
    static std::unordered_map<const void *, std::unique_ptr<olala_packed_weights>> cache;

    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(layer.ssm_b_bias->data);
    if (it != cache.end()) {
        // the key is a data address: a model loaded later in the same process
        // (server model swap) may reuse it, so check the contents still match
        const olala_packed_weights * pw = it->second.get();
        if (pw->bias[0] == olala_weight_f32(layer.ssm_b_bias, 0) &&
            pw->bias[R*D_qk] == olala_weight_f32(layer.ssm_c_bias, 0) &&
            pw->mimo_o[0] == olala_weight_f32(layer.ssm_mimo_o, 0) &&
            pw->misc[H] == olala_weight_f32(layer.ssm_d, 0)) {
            return pw;
        }
        cache.erase(it);
    }

    auto pw = std::make_unique<olala_packed_weights>();
    const int64_t n_bias = D_qk*2*R*H, n_mxz = D_v*2*R*H, n_mo = D_v*R*H;
    pw->buf.resize((size_t) (n_bias + n_mxz + n_mo + 2*D_qk + 2*H));
    float * p = pw->buf.data();

    pw->bias = p;  // (D_qk, R, H) pairs interleaved to (D_qk, [b·R | c·R], H)
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t d = 0; d < D_qk; ++d) {
                const int64_t src = d + r*D_qk + h*R*D_qk;
                p[d + r*D_qk       + h*2*R*D_qk] = olala_weight_f32(layer.ssm_b_bias, src);
                p[d + (R + r)*D_qk + h*2*R*D_qk] = olala_weight_f32(layer.ssm_c_bias, src);
            }
        }
    }
    p += n_bias;
    pw->mxz = p;
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t d = 0; d < D_v; ++d) {
                const int64_t src = d + r*D_v + h*R*D_v;
                p[d + r*D_v       + h*2*R*D_v] = olala_weight_f32(layer.ssm_mimo_x, src);
                p[d + (R + r)*D_v + h*2*R*D_v] = olala_weight_f32(layer.ssm_mimo_z, src);
            }
        }
    }
    p += n_mxz;
    pw->mimo_o = p;
    for (int64_t i = 0; i < n_mo; ++i) {
        p[i] = olala_weight_f32(layer.ssm_mimo_o, i);
    }
    p += n_mo;
    pw->norms = p;
    for (int64_t d = 0; d < D_qk; ++d) {
        p[d]        = olala_weight_f32(layer.ssm_b_norm, d);
        p[D_qk + d] = olala_weight_f32(layer.ssm_c_norm, d);
    }
    p += 2*D_qk;
    pw->misc = p;
    for (int64_t h = 0; h < H; ++h) {
        p[h]     = olala_weight_f32(layer.ssm_dt_bias, h);
        p[H + h] = olala_weight_f32(layer.ssm_d, h);
    }

    const olala_packed_weights * ret = pw.get();
    cache.emplace(layer.ssm_b_bias->data, std::move(pw));
    return ret;
}

// Userdata struct passed via ggml_custom_4d. NULL → n_seqs = 1 (legacy).
struct olala_m_kernel_userdata {
    int64_t n_seqs;
    float   rms_eps;
    int64_t D_qk, D_v, R, H;
    const olala_packed_weights * w;   // null when built without weight data (dry runs)
    const llama_layer * layer;
    int il = 0;                       // layer index (debug dumps)
    // in-place mode: src[2] is the whole recurrent cache (n_embd_s, rs_size),
    // src[4] the I32 source-row ids of the n_seqs sequences, src[3] the
    // destination rows; the state is updated directly in the destination rows
    bool inplace = false;
    // raw bf16 projection weights for the decode mega-kernel
    const ggml_tensor * w_in = nullptr;
    const ggml_tensor * w_wo = nullptr;
};

// ---- Decode MIMO mega-kernel ----
// Decode-only (one token per sequence): fuses the per-head in_proj GEMV, the
// Mamba3-MIMO state step and the per-head out_proj GEMV into one pass, so the
// big projection weights stream from DRAM *while* the state math runs, and
// each head's weight slice is streamed ONCE for all concurrent sequences
// (multi-user M-layer weight traffic becomes independent of user count).
// Each head accumulates into its own output slab (dst is (n_embd, L, H));
// a small follow-up custom op reduces the slabs.


static bool olala_tensor_repacked(const ggml_tensor * w) {
    return w != nullptr && w->buffer != nullptr &&
        std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_REPACK") == 0;
}

// Low-memory mode (--lazy-mode on): RAM budget of the expert cache in MiB:
// --lazy-cache, else OLALA_EXPERT_CACHE_MB, else 1 GiB (~70-80% of the experts
// a token needs are then already resident: 25-45 MB read per token in Q8_0).
static int olala_expert_cache_mib(const llama_model & model) {
    static const int v = [] {
        const char * e = std::getenv("OLALA_EXPERT_CACHE_MB");
        return e ? std::max(0, std::atoi(e)) : 1024;
    }();
    return v;
}

static int64_t olala_fused_moe_max_tokens() {
    // The fused CPU MoE op (ported from the OVHai/llama.cpp fork) runs the
    // whole MoE block — latent down, fp32 router, top-k, routed experts,
    // latent up, shared expert — as one op with 3 barriers instead of ~14
    // graph nodes. Disabled by default: this model's K/R/US sections are
    // Q5_K, whose vec_dot pair in both stacks is q5_K x q8_K, and the
    // 384-wide latent rows are not a multiple of QK_K=256 — the same reason
    // the fork's own runs use OLALA_NO_FUSED_MOE=1 (its op benchmarks were
    // taken on the graph path too). The q8_0 dot the op needs for Q8_0
    // weights is provided locally (ik's IQK build stubs the generic one),
    // so OLALA_FUSED_MOE_MAX_T can still enable it for shapes where every
    // row width is a multiple of 256.
    static const int64_t v = [] {
        const char * e = std::getenv("OLALA_FUSED_MOE_MAX_T");
        return e ? std::max<int64_t>(0, std::atoll(e)) : (int64_t) 0;
    }();
    return v;
}


// and writes each seq's pre-shift last K/V back into the recurrent cache.
// Replaces ~19 small graph nodes (conts/concats/sigmoid/muls/cpy) per V-layer.
struct olala_vshift_userdata {
    int64_t n_seqs;
};

static void olala_v_shift_kernel(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * K    = dst->src[0]; // (head_dim, n_kv, L) f32, pre-shift
    const ggml_tensor * V    = dst->src[1];
    const ggml_tensor * ak   = dst->src[2]; // (n_kv, L) raw gate logits
    const ggml_tensor * av   = dst->src[3];
    const ggml_tensor * pos  = dst->src[4]; // (L) i32
    const ggml_tensor * prev = dst->src[5]; // (n_embd_r, n_seqs) gathered [K_prev | V_prev]
    ggml_tensor * cache      = dst->src[6]; // (n_embd_r, n_seqs) cache view, written in-place

    const int64_t hd    = K->ne[0];
    const int64_t n_kv  = K->ne[1];
    const int64_t L     = K->ne[2];
    const int64_t n_kp  = hd * n_kv;
    const int64_t n_seqs   = ((const olala_vshift_userdata *) userdata)->n_seqs;
    const int64_t n_seq_t  = L / n_seqs;

    const float   * K_d   = (const float *) K->data;
    const float   * V_d   = (const float *) V->data;
    const float   * ak_d  = (const float *) ak->data;
    const float   * av_d  = (const float *) av->data;
    const int32_t * pos_d = (const int32_t *) pos->data;
    const float   * pv_d  = (const float *) prev->data;
    const int64_t   pv_s1 = prev->nb[1] / sizeof(float);
    float * cache_d       = (float *) cache->data;
    const int64_t cache_s1 = cache->nb[1] / sizeof(float);
    float * y_d           = (float *) dst->data;       // (hd, n_kv, L, 2): [K̃ | Ṽ]
    const int64_t y_s2 = hd * n_kv, y_s3 = hd * n_kv * L;

    const int64_t per = (L + nth - 1) / nth;
    const int64_t t0  = std::min<int64_t>((int64_t) ith * per, L);
    const int64_t t1  = std::min<int64_t>(t0 + per, L);

    for (int64_t t = t0; t < t1; ++t) {
        const int64_t seq = t / n_seq_t;
        const int64_t tt  = t % n_seq_t;   // index within this sequence's block
        // α-zero mask at sequence position 0 — same cast+clamp as the graph did
        float pmask = (float) pos_d[t];
        pmask = pmask < 0.0f ? 0.0f : (pmask > 1.0f ? 1.0f : pmask);
        for (int64_t j = 0; j < n_kv; ++j) {
            const float a_k = olala_sigmoidf(ak_d[j + t * n_kv]) * pmask;
            const float a_v = olala_sigmoidf(av_d[j + t * n_kv]) * pmask;
            const float b_k = a_k * -1.0f + 1.0f;  // same scale_bias form
            const float b_v = a_v * -1.0f + 1.0f;
            const float * Kt = K_d + j * hd + t * y_s2;
            const float * Vt = V_d + j * hd + t * y_s2;
            const float * Kp = (tt == 0) ? pv_d + seq * pv_s1        + j * hd
                                         : K_d  + j * hd + (t - 1) * y_s2;
            const float * Vp = (tt == 0) ? pv_d + seq * pv_s1 + n_kp + j * hd
                                         : V_d  + j * hd + (t - 1) * y_s2;
            float * Ko = y_d + j * hd + t * y_s2;
            float * Vo = y_d + j * hd + t * y_s2 + y_s3;
            for (int64_t d = 0; d < hd; ++d) {
                Ko[d] = Kp[d] * a_k + Kt[d] * b_k;
                Vo[d] = Vp[d] * a_v + Vt[d] * b_v;
            }
        }
        // pre-shift writeback: last token of each seq → cache column
        if (tt == n_seq_t - 1) {
            float * col = cache_d + seq * cache_s1;
            std::memcpy(col,        K_d + t * y_s2, (size_t) n_kp * sizeof(float));
            std::memcpy(col + n_kp, V_d + t * y_s2, (size_t) n_kp * sizeof(float));
        }
    }
}



// Per-thread scratch reused across kernel calls: the M-kernel runs ~29x per
// token, and fresh zero-filled std::vectors (some past the mmap threshold) cost
// more than the decode-step math itself.
struct olala_span {
    float * p; size_t n;
    float * data()  const { return p; }
    float * begin() const { return p; }
    float * end()   const { return p + n; }
    size_t  size()  const { return n; }
    float & operator[](size_t i) const { return p[i]; }
};
static olala_span olala_scratch(int slot, size_t n) {
    static thread_local std::vector<float> bufs[16];
    std::vector<float> & b = bufs[slot];
    if (b.size() < n) {
        b.resize(n);
    }
    return { b.data(), n };
}


// ---- Closed-form Mamba3-MIMO prefill (ported from the OVHai/llama.cpp fork,
// ggml-cpu/ops.cpp m3_prefill_token / m3_prefill_epilogue) ----
// U is the d-major (D_qk, D_v) working state; per token:
//   U[d][p] = alpha*U[d][p] + c*sum_r k[r][d]*v[r][p]
//   o[r][p] += sum_d q[r][d]*U[d][p]      (fresh o per token)
// epilogue:
//   y[p] = sum_r w[r][p]*(o[r][p] + D*v[r][p] - delta*sum_r' v[r'][p]*G[r'][r])
//   with G[r'][r] = sum_d k[r'][d]*q[r][d] (only needed when delta != 0)
template <int RC>
static void olala_m3_prefill_step(
        float * GGML_RESTRICT U, const float * k, const float * q, const float * v, float * o,
        float alpha, float c, int64_t D_qk, int64_t D_v) {
#if defined(__AVX512F__)
    constexpr int NVB = 2;
    if (D_v % (NVB*16) == 0) {
        const __m512 av = _mm512_set1_ps(alpha);
        const __m512 cv = _mm512_set1_ps(c);
        for (int64_t p0 = 0; p0 < D_v; p0 += NVB*16) {
            __m512 vb[RC][NVB], acc[RC][NVB];
            for (int r = 0; r < RC; ++r) {
                for (int j = 0; j < NVB; ++j) {
                    vb[r][j]  = _mm512_loadu_ps(v + r*D_v + p0 + j*16);
                    acc[r][j] = _mm512_setzero_ps();
                }
            }
            for (int64_t d = 0; d < D_qk; ++d) {
                float * Ud = U + d*D_v + p0;
                __m512 kb[RC], qb[RC];
                for (int r = 0; r < RC; ++r) {
                    kb[r] = _mm512_set1_ps(k[r*D_qk + d]);
                    qb[r] = _mm512_set1_ps(q[r*D_qk + d]);
                }
                for (int j = 0; j < NVB; ++j) {
                    __m512 s  = _mm512_loadu_ps(Ud + j*16);
                    __m512 kv = _mm512_mul_ps(kb[0], vb[0][j]);
                    for (int r = 1; r < RC; ++r) {
                        kv = _mm512_fmadd_ps(kb[r], vb[r][j], kv);
                    }
                    s = _mm512_fmadd_ps(cv, kv, _mm512_mul_ps(av, s));
                    _mm512_storeu_ps(Ud + j*16, s);
                    for (int r = 0; r < RC; ++r) {
                        acc[r][j] = _mm512_fmadd_ps(qb[r], s, acc[r][j]);
                    }
                }
            }
            for (int r = 0; r < RC; ++r) {
                for (int j = 0; j < NVB; ++j) {
                    _mm512_storeu_ps(o + r*D_v + p0 + j*16, acc[r][j]);
                }
            }
        }
        return;
    }
#endif
    for (int r = 0; r < RC; ++r) {
        for (int64_t p = 0; p < D_v; ++p) {
            o[r*D_v + p] = 0.0f;
        }
    }
    for (int64_t d = 0; d < D_qk; ++d) {
        float * Ud = U + d*D_v;
        for (int64_t p = 0; p < D_v; ++p) {
            float kv = 0.0f;
            for (int r = 0; r < RC; ++r) {
                kv += k[r*D_qk + d]*v[r*D_v + p];
            }
            const float sn = alpha*Ud[p] + c*kv;
            Ud[p] = sn;
            for (int r = 0; r < RC; ++r) {
                o[r*D_v + p] += q[r*D_qk + d]*sn;
            }
        }
    }
}

static void olala_m3_prefill_dispatch(
        float * U, const float * k, const float * q, const float * v, float * o,
        float alpha, float c, int64_t R, int64_t D_qk, int64_t D_v) {
    switch (R) {
        case 1: olala_m3_prefill_step<1>(U, k, q, v, o, alpha, c, D_qk, D_v); break;
        case 2: olala_m3_prefill_step<2>(U, k, q, v, o, alpha, c, D_qk, D_v); break;
        case 4: olala_m3_prefill_step<4>(U, k, q, v, o, alpha, c, D_qk, D_v); break;
        case 8: olala_m3_prefill_step<8>(U, k, q, v, o, alpha, c, D_qk, D_v); break;
        default: GGML_ABORT("olala mamba3: unsupported MIMO rank %d", (int) R);
    }
}

static void olala_m3_prefill_epilogue(
        float * yr, const float * o, const float * k, const float * q, const float * v, const float * w,
        float * G, float D_h, float delta, int64_t R, int64_t D_qk, int64_t D_v) {
#if defined(__AVX512F__)
    if (D_qk % 16 == 0 && D_v % 16 == 0) {
        float accG[8][8];
        if (delta != 0.0f && R <= 8) {
            for (int64_t r2 = 0; r2 < R; ++r2) {
                for (int64_t r = 0; r < R; ++r) {
                    __m512 a = _mm512_setzero_ps();
                    for (int64_t d = 0; d < D_qk; d += 16) {
                        a = _mm512_fmadd_ps(_mm512_loadu_ps(k + r2*D_qk + d),
                                            _mm512_loadu_ps(q + r*D_qk + d), a);
                    }
                    accG[r2][r] = _mm512_reduce_add_ps(a);
                }
            }
        }
        const __m512 Dv = _mm512_set1_ps(D_h);
        for (int64_t p = 0; p < D_v; p += 16) {
            __m512 y = _mm512_setzero_ps();
            for (int64_t r = 0; r < R; ++r) {
                __m512 t = _mm512_fmadd_ps(Dv, _mm512_loadu_ps(v + r*D_v + p), _mm512_loadu_ps(o + r*D_v + p));
                if (delta != 0.0f) {
                    __m512 corr = _mm512_setzero_ps();
                    for (int64_t r2 = 0; r2 < R; ++r2) {
                        corr = _mm512_fmadd_ps(_mm512_loadu_ps(v + r2*D_v + p), _mm512_set1_ps(accG[r2][r]), corr);
                    }
                    t = _mm512_fnmadd_ps(_mm512_set1_ps(delta), corr, t);
                }
                y = _mm512_fmadd_ps(_mm512_loadu_ps(w + r*D_v + p), t, y);
            }
            _mm512_storeu_ps(yr + p, y);
        }
        return;
    }
#endif
    if (delta != 0.0f) {
        for (int64_t r2 = 0; r2 < R; ++r2) {
            for (int64_t r = 0; r < R; ++r) {
                float g = 0.0f;
                for (int64_t d = 0; d < D_qk; ++d) {
                    g += k[r2*D_qk + d]*q[r*D_qk + d];
                }
                G[r2*R + r] = g;
            }
        }
    }
    for (int64_t p = 0; p < D_v; ++p) {
        float y = 0.0f;
        for (int64_t r = 0; r < R; ++r) {
            float corr = 0.0f;
            if (delta != 0.0f) {
                for (int64_t r2 = 0; r2 < R; ++r2) {
                    corr += v[r2*D_v + p]*G[r2*R + r];
                }
            }
            y += w[r*D_v + p]*(o[r*D_v + p] + D_h*v[r*D_v + p] - delta*corr);
        }
        yr[p] = y;
    }
}

static void olala_mamba3_mimo_kernel(ggml_tensor * dst, int ith, int nth, void * userdata) {
    // Raw-input kernel (CuteDSL-step style): consumes the two projection GEMM
    // outputs directly and folds B/C RMS-norm (+weight), per-head bias, x/z
    // MIMO scaling and the softplus/exp/sigmoid discretisation into the
    // per-(h, t) loop — no packing/cont/norm glue nodes in the graph.
    const ggml_tensor * pdyn  = dst->src[0]; // (2·R·D_qk + num_angles, L)  [B | C | ang]
    const ggml_tensor * pstat = dst->src[1]; // ((2·D_v + 3)·H, L)  per head [z | x | dt | A | trap]
    // src[2] state_in is OPTIONAL. (n_embd_s, n_seqs) packed as
    // ssm_state / K_state / V_state / angle_state. NULL → zero-init.
    const ggml_tensor * state_in = dst->src[2];
    // src[3] state_dst is OPTIONAL: a view of the recurrent cache the kernel
    // writes the new packed state into directly (column-contiguous).
    ggml_tensor * state_dst = dst->src[3];

    // Per-layer constants come pre-packed (once per process) via userdata —
    // see olala_get_packed_weights.
    const auto * ud = (const olala_m_kernel_userdata *) userdata;
    GGML_ASSERT(ud != nullptr);
    const olala_packed_weights * W = ud->w ? ud->w : olala_get_packed_weights(*ud->layer, ud->D_qk, ud->D_v, ud->R, ud->H);
    const int64_t n_seqs_kernel = ud->n_seqs;
    const float   rms_eps       = ud->rms_eps;

    const int64_t D_qk = ud->D_qk;
    const int64_t R    = ud->R;
    const int64_t H    = ud->H;
    const int64_t D_v  = ud->D_v;
    const int64_t L    = pdyn->ne[1];

    const int64_t num_angles = pdyn->ne[0] - 2 * R * D_qk; // num_rope_angles (= 32 in Olala 7A1B)
    const int64_t per_head   = 2 * D_v + 3;
    GGML_ASSERT(pstat->ne[0] == per_head * H);
    GGML_ASSERT(pstat->ne[1] == L);

    // Activations are fp32; weights come from the f32 packed cache.
    const float * pdyn_d  = (const float *) pdyn->data;
    const float * pstat_d = (const float *) pstat->data;
    const float * bias_d  = W->bias;
    const float * mxz_d   = W->mxz;
    const float * norms_d = W->norms;
    const float * misc_d  = W->misc;
    const float * mimo_d  = W->mimo_o;
    float       * y_d     = (float       *) dst->data;
    const float * state_in_d = state_in ? (const float *) state_in->data : nullptr;

    const int64_t quarter    = D_qk / 4;           // rotary_dim_divisor = 4 → pair (i, i+D_qk/2)
    const bool    do_rotary  = (num_angles == quarter) && (D_qk >= 4);

    // Strides in elements (row-major; ne[0] innermost).
    const int64_t pdyn_s1  = pdyn->ne[0];                      // t-stride of proj_dyn
    const int64_t pstat_s1 = pstat->ne[0];                     // t-stride of proj_static
    const int64_t kq_s2    = D_qk * 2 * R;                     // bias h-stride; bc_norm size
    const int64_t mxz_s2   = D_v * 2 * R;                      // mxz: (D_v, 2R, H) h-stride
    const int64_t m_s1 = D_v, m_s2 = D_v * R;                  // mimo_o: (D_v, R, H)
    const int64_t y_s1 = D_v, y_s2 = D_v * H;                  // y:     (D_v, H, L)

    // softplus(x) = max(x, 0) + log(1 + exp(-|x|)) — numerically stable form
    auto sp = [](float x) {
        const float pos = x > 0.0f ? x : 0.0f;
        return pos + logf(expf(-fabsf(x)) + 1.0f);
    };

    // State-cache storage codec (see olala_state_mode()). Working precision
    // in-kernel remains f32. vLLM runs the state in bf16 as well, so the
    // default also matches the reference serving stack.
    // section_base points at the start of a section in the packed cache row;
    // elt_off is the LOGICAL element offset within that section. `is_ssm`
    // marks the big S-matrix section: kept f32 in BF16 mode (validated
    // config), packed like the rest in the Q8 experiment.
    const olala_state_prec st_mode = olala_state_mode();
    auto load_kv = [&](float * dstp, const float * section_base, int64_t elt_off, int64_t n, bool is_ssm = false) {
        const olala_state_prec m = (is_ssm && st_mode == OLALA_STATE_BF16) ? OLALA_STATE_F32 : st_mode;
        switch (m) {
        case OLALA_STATE_F32:
            std::memcpy(dstp, section_base + elt_off, (size_t) n * sizeof(float));
            return;
        case OLALA_STATE_BF16: {
            const uint16_t * s16 = (const uint16_t *) section_base + elt_off;
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t u = (uint32_t) s16[i] << 16;
                std::memcpy(&dstp[i], &u, 4);
            }
            return;
        }
        case OLALA_STATE_Q8: {
            GGML_ASSERT(elt_off % 32 == 0 && n % 32 == 0);
            for (int64_t b = 0; b < n / 32; ++b) {
                const char  * slot  = (const char *) (section_base + elt_off + b * 32);
                float         scale;
                std::memcpy(&scale, slot, 4);
                const int8_t * qi = (const int8_t *) (slot + 4);
                for (int64_t i = 0; i < 32; ++i) {
                    dstp[b * 32 + i] = scale * (float) qi[i];
                }
            }
            return;
        }
        }
    };
    auto store_kv = [&](float * section_base, int64_t elt_off, const float * srcp, int64_t n, bool is_ssm = false) {
        const olala_state_prec m = (is_ssm && st_mode == OLALA_STATE_BF16) ? OLALA_STATE_F32 : st_mode;
        switch (m) {
        case OLALA_STATE_F32:
            std::memcpy(section_base + elt_off, srcp, (size_t) n * sizeof(float));
            return;
        case OLALA_STATE_BF16: {
            uint16_t * d16 = (uint16_t *) section_base + elt_off;
            for (int64_t i = 0; i < n; ++i) {
                uint32_t u;
                std::memcpy(&u, &srcp[i], 4);
                u += 0x7fff + ((u >> 16) & 1);  // round-to-nearest-even
                d16[i] = (uint16_t) (u >> 16);
            }
            return;
        }
        case OLALA_STATE_Q8: {
            GGML_ASSERT(elt_off % 32 == 0 && n % 32 == 0);
            for (int64_t b = 0; b < n / 32; ++b) {
                const float * s = srcp + b * 32;
                float amax = 0.0f;
                for (int64_t i = 0; i < 32; ++i) {
                    amax = std::max(amax, fabsf(s[i]));
                }
                const float scale = amax / 127.0f;
                const float inv   = scale != 0.0f ? 1.0f / scale : 0.0f;
                char * slot = (char *) (section_base + elt_off + b * 32);
                std::memcpy(slot, &scale, 4);
                int8_t * qi = (int8_t *) (slot + 4);
                for (int64_t i = 0; i < 32; ++i) {
                    qi[i] = (int8_t) lrintf(s[i] * inv);
                }
            }
            return;
        }
        }
    };

    // Parallelize over (head × state-column-slice) units. With H=48 heads and
    // nth=32 threads, plain head-parallelism gives 24 threads 2 heads and 8
    // threads none (wall = 2·L head-scans vs the ideal 1.5·L). Splitting each
    // head's D_v state rows into S slices yields H·S balanced units with NO
    // synchronisation or recompute: every state element (h, p, d) still sees
    // exactly the serial op sequence, so results are bit-identical. Only the
    // small per-(h, t) prep (k/q bias add, rotary, angles) is duplicated per
    // slice. (An L-chunked scan à la the tilelang mamba3 kernel was evaluated
    // but its cross-chunk carry recompute costs more than the imbalance it
    // removes at CPU-scale thread counts.)
    // Opt-in (OLALA_M_COLSPLIT=1): measured neutral-to-slightly-negative at
    // nth=32 on EPYC 9334 — the duplicated per-(h, t) prep eats the balance
    // gain — but kept for experimentation at other H/nth ratios.
    int64_t S = 1;
    if (const char * cs_env = std::getenv("OLALA_M_COLSPLIT"); cs_env && cs_env[0] && cs_env[0] != '0') {
        auto imbalance = [&](int64_t s) {
            const double u = (double) (H * s);
            return std::ceil(u / nth) * nth / u;
        };
        for (int64_t cand : {2, 4}) {
            if (D_v % cand == 0 && imbalance(cand) + 1e-9 < imbalance(S)) {
                S = cand;
            }
        }
    }
    const int64_t Dv_sl   = D_v / S;
    const int64_t n_units = H * S;          // unit u = h·S + s → rows [s·Dv_sl, (s+1)·Dv_sl)
    const int64_t u_per_thread = (n_units + nth - 1) / nth;
    const int64_t u_begin = std::min<int64_t>((int64_t) ith * u_per_thread, n_units);
    const int64_t u_end   = std::min<int64_t>(u_begin + u_per_thread, n_units);
    const int64_t my_U    = u_end - u_begin;
    if (my_U <= 0) {
        return;
    }

    // Local SSM state for this thread's units: (my_U, Dv_sl, D_qk) fp32.
    olala_span ssm_state = olala_scratch(0, (size_t) my_U * Dv_sl * D_qk);
    // Per-unit previous-step K and V (for trapezoid β term). K is duplicated
    // across the S slices of a head (identical values); V is row-sliced.
    olala_span K_state = olala_scratch(1, (size_t) my_U * R * D_qk);
    olala_span V_state = olala_scratch(2, (size_t) my_U * R * Dv_sl);
    // Cumulative rotary angle per unit (duplicated across slices of a head).
    olala_span angle_state = olala_scratch(3, (size_t) my_U * num_angles);

    // Offsets into the packed (n_embd_s,) state blob — must match the layout
    // computed by llama_hparams::n_embd_s() for Olala.
    const int64_t off_K_glob   = H * D_v * D_qk;
    const int64_t off_V_glob   = off_K_glob + H * R * D_qk;
    const int64_t off_ang_glob = off_V_glob + H * R * D_v;
    const int64_t n_state_per_seq = off_ang_glob + H * num_angles;


    // Per-step rotated q, k scratch: (D_qk, R) × token-group (TB_MAX = 4).
    olala_span q_rot = olala_scratch(4, (size_t) 4 * D_qk * R);
    olala_span k_rot = olala_scratch(5, (size_t) 4 * D_qk * R);
    // Per-(unit, t) materialized v/z rows: (Dv_sl, R) × token-group.
    olala_span v_loc = olala_scratch(6, (size_t) 4 * Dv_sl * R);
    olala_span z_loc = olala_scratch(7, (size_t) 4 * Dv_sl * R);

    // L is laid out as n_seqs blocks of n_seq_tokens consecutive tokens.
    const int64_t n_seqs       = std::max<int64_t>(1, n_seqs_kernel);
    const int64_t n_seq_tokens = L / n_seqs;
    GGML_ASSERT(n_seq_tokens * n_seqs == L && "L must be divisible by n_seqs");
    const int64_t n_y          = D_v * H * L;
    float * state_out = nullptr;
    if (state_dst != nullptr) {
        // direct write into the recurrent cache; columns must be contiguous so
        // the seq * n_state_per_seq addressing below holds
        GGML_ASSERT(state_dst->nb[1] == (size_t) n_state_per_seq * sizeof(float));
        state_out = (float *) state_dst->data;
    } else if (state_in_d) {
        state_out = y_d + n_y;  // legacy: packed state appended to y in dst
    }

    // In-place mode: each sequence's destination row is updated directly. A
    // sequence whose source row differs (new sequence -> shared zero row, moved
    // or swapped cell) is first snapshotted: all slices of one head, across all
    // sequences, belong to this thread, so taking every snapshot before the
    // first write makes the in-place update race-free.
    const bool inplace = ud->inplace;
    GGML_ASSERT(!inplace || (st_mode == OLALA_STATE_F32 && S == 1 && state_out != nullptr));
    const int32_t * src_ids = inplace ? (const int32_t *) dst->src[4]->data : nullptr;
    auto src_row = [&](int64_t seq) -> const float * {
        return (const float *) ((const char *) state_in->data + (int64_t) src_ids[seq] * state_in->nb[1]);
    };
    const int64_t per_unit = D_v * D_qk + R * D_qk + R * D_v + num_angles;
    olala_span snap = { nullptr, 0 };
    if (inplace) {
        snap = olala_scratch(12, (size_t) (n_seqs * my_U * per_unit));
        for (int64_t seq = 0; seq < n_seqs; ++seq) {
            const float * src = src_row(seq);
            if (src == state_out + seq * n_state_per_seq) {
                continue;
            }
            for (int64_t u = u_begin; u < u_end; ++u) {
                const int64_t h = u;
                float * sp = snap.data() + (seq * my_U + (u - u_begin)) * per_unit;
                std::memcpy(sp,                                       src + h * D_v * D_qk,             (size_t) D_v * D_qk * sizeof(float));
                std::memcpy(sp + D_v * D_qk,                          src + off_K_glob + h * R * D_qk,  (size_t) R * D_qk * sizeof(float));
                std::memcpy(sp + D_v * D_qk + R * D_qk,               src + off_V_glob + h * R * D_v,   (size_t) R * D_v * sizeof(float));
                std::memcpy(sp + D_v * D_qk + R * D_qk + R * D_v,     src + off_ang_glob + h * num_angles, (size_t) num_angles * sizeof(float));
            }
        }
    }

    // Zero output rows owned by this thread (we accumulate y over R).
    for (int64_t u = u_begin; u < u_end; ++u) {
        const int64_t h  = u / S;
        const int64_t p0 = (u % S) * Dv_sl;
        for (int64_t t = 0; t < L; ++t) {
            std::memset(y_d + h * y_s1 + p0 + t * y_s2, 0,
                        (size_t) Dv_sl * sizeof(float));
        }
    }

    for (int64_t seq = 0; seq < n_seqs; ++seq) {
        // Reset / seed state for this sequence.
        float * row_seq = inplace ? state_out + seq * n_state_per_seq : nullptr;
        if (inplace) {
            if (src_row(seq) != row_seq) {
                for (int64_t u = u_begin; u < u_end; ++u) {
                    const int64_t h = u;
                    const float * sp = snap.data() + (seq * my_U + (u - u_begin)) * per_unit;
                    std::memcpy(row_seq + h * D_v * D_qk,             sp,                                   (size_t) D_v * D_qk * sizeof(float));
                    std::memcpy(row_seq + off_K_glob + h * R * D_qk,  sp + D_v * D_qk,                      (size_t) R * D_qk * sizeof(float));
                    std::memcpy(row_seq + off_V_glob + h * R * D_v,   sp + D_v * D_qk + R * D_qk,           (size_t) R * D_v * sizeof(float));
                    std::memcpy(row_seq + off_ang_glob + h * num_angles, sp + D_v * D_qk + R * D_qk + R * D_v, (size_t) num_angles * sizeof(float));
                }
            }
        } else if (state_in_d) {
            const float * state_in_seq = state_in_d + seq * n_state_per_seq;
            for (int64_t u = u_begin; u < u_end; ++u) {
                const int64_t ul = u - u_begin;
                const int64_t h  = u / S;
                const int64_t p0 = (u % S) * Dv_sl;
                load_kv(ssm_state.data() + ul * Dv_sl * D_qk,
                        state_in_seq, h * D_v * D_qk + p0 * D_qk,
                        Dv_sl * D_qk, /*is_ssm=*/true);
                load_kv(K_state.data() + ul * R * D_qk,
                        state_in_seq + off_K_glob, h * R * D_qk,
                        R * D_qk);
                for (int64_t r = 0; r < R; ++r) {
                    load_kv(V_state.data() + (ul * R + r) * Dv_sl,
                            state_in_seq + off_V_glob, h * R * D_v + r * D_v + p0,
                            Dv_sl);
                }
                std::memcpy(angle_state.data() + ul * num_angles,
                            state_in_seq + off_ang_glob + h * num_angles,
                            (size_t) num_angles * sizeof(float));
            }
        } else {
            std::fill(ssm_state.begin(),  ssm_state.end(),  0.0f);
            std::fill(K_state.begin(),    K_state.end(),    0.0f);
            std::fill(V_state.begin(),    V_state.end(),    0.0f);
            std::fill(angle_state.begin(),angle_state.end(),0.0f);
        }

    // Per-token scratch reused across heads in this thread's slice. Tokens are
    // processed in groups of up to TB_MAX so the state sweep (the dominant
    // memory traffic) runs once per group — see olala_simd_fused_step_tb.
    constexpr int64_t TB_MAX = 4;
    olala_span tanh_ang_pi = olala_scratch(8, (size_t) TB_MAX * num_angles);
    olala_span cs_buf = olala_scratch(9, (size_t) num_angles);
    olala_span ss_buf = olala_scratch(10, (size_t) num_angles);
    olala_span bc_norm = olala_scratch(11, (size_t) TB_MAX * 2 * R * D_qk); // per-t RMS-normed [B | C]
    const int64_t seq_t0  = seq * n_seq_tokens;
    const int64_t seq_t1  = (seq + 1) * n_seq_tokens;

    // Closed-form prefill (fork-style, d-major U working state): for long
    // token runs the per-token group sweep below re-reads the state per
    // 4-token group and keeps the state in (p, d) order; the prefill form
    // walks the state once per token in (d, p) order with a fully fused
    // o/G accumulation, which measures ~2x faster at T >= 64.
    if (n_seq_tokens >= 4 && S == 1 && !inplace) {
        olala_span Ubuf  = olala_scratch(13, (size_t) my_U * D_qk * D_v);
        olala_span o_buf = olala_scratch(14, (size_t) my_U * R * D_v);
        olala_span Gb    = olala_scratch(15, 64);
        float * tan0 = tanh_ang_pi.data();
        float * bcn0 = bc_norm.data();
        for (int64_t t = seq_t0; t < seq_t1; ++t) {
            // head-independent per-token prep (same math as the group path)
            {
                const float * ang_t = pdyn_d + t * pdyn_s1 + 2 * R * D_qk;
                for (int64_t i = 0; i < num_angles; ++i) {
                    tan0[i] = tanhf(ang_t[i]) * (float) M_PI;
                }
                const float * bc_t = pdyn_d + t * pdyn_s1;
                for (int64_t g = 0; g < 2 * R; ++g) {
                    const float * src = bc_t + g * D_qk;
                    const float * wn  = norms_d + (g < R ? 0 : D_qk);
                    float       * out = bcn0 + g * D_qk;
                    double sum = 0.0;
                    for (int64_t d = 0; d < D_qk; ++d) {
                        sum += (double) src[d] * (double) src[d];
                    }
                    const float scale = 1.0f / sqrtf((float) (sum / D_qk) + rms_eps);
                    for (int64_t d = 0; d < D_qk; ++d) {
                        out[d] = (src[d] * scale) * wn[d];
                    }
                }
            }
            // next-token scalars for the trapezoid delta (fork convention:
            // U carries the *next* token's trap contribution; last token = 0)
            float dt_n = 0.0f, trap_n = 0.0f;
            if (t + 1 < seq_t1) {
                const float * phn = pstat_d + (t + 1) * pstat_s1 + u_begin * per_head; // any head works; recomputed per unit below
                (void) phn;
                dt_n = 0.0f; // placeholder — delta is computed per unit inside the loop
                trap_n = 0.0f;
            }
            const bool has_next = (t + 1 < seq_t1);
            (void) dt_n; (void) trap_n;

            for (int64_t u = u_begin; u < u_end; ++u) {
                const int64_t ul = u - u_begin;
                const int64_t h  = u;
                float * Uu = Ubuf.data()  + ul * D_qk * D_v;
                float * o_u = o_buf.data() + ul * R * D_v;
                const float * bias_h = bias_d + h * kq_s2;
                const float * mx_h   = mxz_d + h * mxz_s2;
                const float * mz_h   = mx_h + R * D_v;
                float * ang_st = angle_state.data() + ul * num_angles;

                // per-(h, t) scalars: [z | x | dt | A | trap]
                const float * ph  = pstat_d + t * pstat_s1 + h * per_head;
                const float * x_t = ph + D_v;
                const float dt_sp = sp(ph[2*D_v + 0] + misc_d[h]);
                float a_neg = -sp(ph[2*D_v + 1]);
                if (a_neg > -1e-4f) a_neg = -1e-4f;
                const float alpha_t = expf(a_neg * dt_sp);
                const float trap_t  = olala_sigmoidf(ph[2*D_v + 2]);
                const float gamma_t = trap_t * dt_sp;
                float delta_t = 0.0f;
                if (t + 1 < seq_t1) {
                    const float * phn = pstat_d + (t + 1) * pstat_s1 + h * per_head;
                    const float dt_nn = sp(phn[2*D_v + 0] + misc_d[h]);
                    delta_t = (1.0f - olala_sigmoidf(phn[2*D_v + 2])) * dt_nn;
                }

                // rotary angle update (wrapped)
                for (int64_t i = 0; i < num_angles; ++i) {
                    const float a = ang_st[i] + tan0[i] * dt_sp;
                    ang_st[i] = a - (float) (2.0 * M_PI) * rintf(a * (float) (0.5 / M_PI));
                }
                // raw k/q from shared normed B/C plus per-head bias
                float * krt = k_rot.data();
                float * qrt = q_rot.data();
                {
                    const int64_t half = R * D_qk;
                    for (int64_t j = 0; j < half; ++j) {
                        krt[j] = bcn0[j] + bias_h[j];
                    }
                    for (int64_t j = 0; j < half; ++j) {
                        qrt[j] = bcn0[half + j] + bias_h[half + j];
                    }
                }
                // v = x * mimo_x ; w = silu(z * mimo_z) * mimo_o
                float * vlt = v_loc.data();
                float * wlt = z_loc.data();
                {
                    const float * xs = x_t;
                    const float * zs = ph;
                    for (int64_t r = 0; r < R; ++r) {
                        float * vr = vlt + r * D_v;
                        const float * mxr = mx_h + r * D_v;
                        for (int64_t p = 0; p < D_v; ++p) {
                            vr[p] = xs[p] * mxr[p];
                        }
                        olala_silu_mul_n(zs, mz_h + r * D_v, mimo_d + h * m_s2 + r * m_s1,
                                          wlt + r * D_v, D_v);
                    }
                }
                if (do_rotary) {
                    olala_sincos_n(ang_st, ss_buf.data(), cs_buf.data(), num_angles);
                    const int64_t i2_off = 2 * quarter;
                    for (int64_t r = 0; r < R; ++r) {
                        float * qr = qrt + r * D_qk;
                        float * kr = krt + r * D_qk;
                        int64_t i = 0;
#if defined(__AVX512F__)
                        for (; i + 16 <= quarter; i += 16) {
                            __m512 c = _mm512_loadu_ps(cs_buf.data() + i);
                            __m512 s = _mm512_loadu_ps(ss_buf.data() + i);
                            __m512 q0 = _mm512_loadu_ps(qr + i);
                            __m512 q2 = _mm512_loadu_ps(qr + i + i2_off);
                            __m512 k0 = _mm512_loadu_ps(kr + i);
                            __m512 k2 = _mm512_loadu_ps(kr + i + i2_off);
                            _mm512_storeu_ps(qr + i,           _mm512_fnmadd_ps(q2, s, _mm512_mul_ps(q0, c)));
                            _mm512_storeu_ps(qr + i + i2_off,  _mm512_fmadd_ps (q0, s, _mm512_mul_ps(q2, c)));
                            _mm512_storeu_ps(kr + i,           _mm512_fnmadd_ps(k2, s, _mm512_mul_ps(k0, c)));
                            _mm512_storeu_ps(kr + i + i2_off,  _mm512_fmadd_ps (k0, s, _mm512_mul_ps(k2, c)));
                        }
#endif
                        for (; i < quarter; ++i) {
                            const float c = cs_buf.data()[i], s = ss_buf.data()[i];
                            const float q0 = qr[i], q2 = qr[i + i2_off];
                            const float k0 = kr[i], k2 = kr[i + i2_off];
                            qr[i]           = q0*c - q2*s;
                            qr[i + i2_off]  = q0*s + q2*c;
                            kr[i]           = k0*c - k2*s;
                            kr[i + i2_off]  = k0*s + k2*c;
                        }
                    }
                }

                // U init on the first token: U_0 = S_0^T + delta_0 * k_0 v_0^T
                if (t == seq_t0) {
                    const float * Kst = K_state.data() + ul * R * D_qk;
                    const float * Vst = V_state.data() + ul * R * D_v;
                    const float * Sst = ssm_state.data() + ul * Dv_sl * D_qk;
                    for (int64_t p = 0; p < D_v; ++p) {
                        for (int64_t d = 0; d < D_qk; ++d) {
                            float kv = 0.0f;
                            for (int64_t r = 0; r < R; ++r) {
                                kv += Vst[r*D_v + p]*Kst[r*D_qk + d];
                            }
                            Uu[d*D_v + p] = Sst[p*D_qk + d] + delta_t*kv;
                        }
                    }
                }

                olala_m3_prefill_dispatch(Uu, krt, qrt, vlt, o_u, alpha_t, gamma_t + delta_t, R, D_qk, D_v);

                float * yr = y_d + h * y_s1 + t * y_s2;
                olala_m3_prefill_epilogue(yr, o_u, krt, qrt, vlt, wlt,
                                          Gb.data(), misc_d[H + h], delta_t, R, D_qk, D_v);

                if (t == seq_t1 - 1) {
                    std::memcpy(K_state.data() + ul * R * D_qk, krt, (size_t) R * D_qk * sizeof(float));
                    std::memcpy(V_state.data() + ul * R * D_v,  vlt, (size_t) R * D_v  * sizeof(float));
                }
            }
        }
        // S_T = U_T^T back into the (p, d) local state buffer
        for (int64_t u = u_begin; u < u_end; ++u) {
            const int64_t ul = u - u_begin;
            const float * Uu = Ubuf.data() + ul * D_qk * D_v;
            float * Sst = ssm_state.data() + ul * Dv_sl * D_qk;
            for (int64_t p = 0; p < D_v; ++p) {
                for (int64_t d = 0; d < D_qk; ++d) {
                    Sst[p*D_qk + d] = Uu[d*D_v + p];
                }
            }
        }
    } else
    for (int64_t tg = seq_t0; tg < seq_t1; tg += TB_MAX) {
        const int64_t TB = std::min<int64_t>(TB_MAX, seq_t1 - tg);
        // --- head-independent per-token prep for the group ---
        for (int64_t tt = 0; tt < TB; ++tt) {
            const int64_t t = tg + tt;
            // tanh(ang[i, t]) · π — depends only on t, not h.
            const float * ang_t = pdyn_d + t * pdyn_s1 + 2 * R * D_qk;
            float * tan_tt = tanh_ang_pi.data() + tt * num_angles;
            for (int64_t i = 0; i < num_angles; ++i) {
                tan_tt[i] = tanhf(ang_t[i]) * (float) M_PI;
            }
            // RMS-norm B and C rows of proj_dyn (per (r, t) group of D_qk), then
            // apply the per-channel norm weights — same math/accumulator as
            // ggml_rms_norm (double sum) followed by the broadcast ggml_mul.
            const float * bc_t = pdyn_d + t * pdyn_s1;     // (D_qk, 2R): [B | C]
            float * bcn_tt = bc_norm.data() + tt * 2 * R * D_qk;
            for (int64_t g = 0; g < 2 * R; ++g) {
                const float * src = bc_t + g * D_qk;
                const float * w   = norms_d + (g < R ? 0 : D_qk); // b_norm | c_norm
                float       * out = bcn_tt + g * D_qk;
                double sum = 0.0;
                for (int64_t d = 0; d < D_qk; ++d) {
                    sum += (double) src[d] * (double) src[d];
                }
                const float scale = 1.0f / sqrtf((float) (sum / D_qk) + rms_eps);
                for (int64_t d = 0; d < D_qk; ++d) {
                    out[d] = (src[d] * scale) * w[d];
                }
            }
        }
        for (int64_t u = u_begin; u < u_end; ++u) {
            const int64_t ul = u - u_begin;
            const int64_t h  = u / S;
            const int64_t p0 = (u % S) * Dv_sl;
            const float * bias_h = bias_d + h * kq_s2;
            const float * mx_h   = mxz_d + h * mxz_s2 + p0;          // (D_v, 2R): [mimo_x | mimo_z]
            const float * mz_h   = mx_h + R * D_v;
            const float   D_h    = misc_d[H + h];
            float * ang_st = inplace ? row_seq + off_ang_glob + h * num_angles : angle_state.data() + ul * num_angles;

            float alpha_g[TB_MAX], beta_g[TB_MAX], gamma_g[TB_MAX];
            const float * kpv[TB_MAX], * qpv[TB_MAX], * vpv[TB_MAX], * zpv[TB_MAX];
            float * ypv[TB_MAX];

            for (int64_t tt = 0; tt < TB; ++tt) {
                const int64_t t = tg + tt;
                // Per-(h, t) raw scalars from proj_static: [z | x | dt | A | trap]
                const float * ph    = pstat_d + t * pstat_s1 + h * per_head;
                const float * z_t   = ph;                 // length D_v
                const float * x_t   = ph + D_v;           // length D_v
                const float dt_sp   = sp(ph[2*D_v + 0] + misc_d[h]);
                float a_neg         = -sp(ph[2*D_v + 1]);
                if (a_neg > -1e-4f) a_neg = -1e-4f;       // clamp(max = -A_floor)
                alpha_g[tt]         = expf(a_neg * dt_sp);
                const float dt_h    = dt_sp;
                const float trap_h  = olala_sigmoidf(ph[2*D_v + 2]);
                beta_g[tt]          = (1.0f - trap_h) * dt_h * alpha_g[tt];
                gamma_g[tt]         = trap_h * dt_h;

                // --- Rotary update ---
                // angle_state[h, i] += (precomputed tanh(ang_t[i]) · π) · dt_h
                // Kept wrapped to [-pi, pi]: the phase grows without bound over a
                // generation and an unwrapped f32 angle loses ~ulp(|angle|) per
                // step (vLLM/mamba wrap mod 2*pi for the same reason).
                const float * tan_tt = tanh_ang_pi.data() + tt * num_angles;
                for (int64_t i = 0; i < num_angles; ++i) {
                    const float a = ang_st[i] + tan_tt[i] * dt_h;
                    ang_st[i] = a - (float) (2.0 * M_PI) * rintf(a * (float) (0.5 / M_PI));
                }

                // Materialize raw q, k for this (h, t) into the group scratch:
                // shared normed B/C row plus the per-head bias.
                float * krt = k_rot.data() + tt * R * D_qk;
                float * qrt = q_rot.data() + tt * R * D_qk;
                {
                    const float * bcn_tt = bc_norm.data() + tt * 2 * R * D_qk;
                    const int64_t half = R * D_qk;
                    for (int64_t j = 0; j < half; ++j) {
                        krt[j] = bcn_tt[j] + bias_h[j];
                    }
                    for (int64_t j = 0; j < half; ++j) {
                        qrt[j] = bcn_tt[half + j] + bias_h[half + j];
                    }
                }
                // Materialize this unit's v, z rows for (h, t).
                float * vlt = v_loc.data() + tt * R * Dv_sl;
                float * zlt = z_loc.data() + tt * R * Dv_sl;
                {
                    const float * xs = x_t + p0;                          // length Dv_sl
                    const float * zs = z_t + p0;
                    // zlt holds the folded output weight w = silu(z*mimo_z) * mimo_o
                    for (int64_t r = 0; r < R; ++r) {
                        float * vr = vlt + r * Dv_sl;
                        const float * mxr = mx_h + r * D_v;
                        for (int64_t p = 0; p < Dv_sl; ++p) {
                            vr[p] = xs[p] * mxr[p];
                        }
                        olala_silu_mul_n(zs, mz_h + r * D_v, mimo_d + h * m_s2 + p0 + r * m_s1,
                                          zlt + r * Dv_sl, Dv_sl);
                    }
                    // D skip: y = sum_r w * D * v, seeded before the state sweep adds S.q
                    float * yrow = y_d + h * y_s1 + p0 + t * y_s2;
                    for (int64_t r = 0; r < R; ++r) {
                        const float * vr = vlt + r * Dv_sl;
                        const float * wr = zlt + r * Dv_sl;
                        for (int64_t p = 0; p < Dv_sl; ++p) {
                            yrow[p] += D_h * wr[p] * vr[p];
                        }
                    }
                }
                if (do_rotary) {
                    // cos / sin per angle once for this (h, t); reused across R.
                    olala_sincos_n(ang_st, ss_buf.data(), cs_buf.data(), num_angles);
                    const int64_t i2_off = 2 * quarter;
                    for (int64_t r = 0; r < R; ++r) {
                        float * qr = qrt + r * D_qk;
                        float * kr = krt + r * D_qk;
                        int64_t i = 0;
#if defined(__AVX512F__)
                        for (; i + 16 <= quarter; i += 16) {
                            __m512 c = _mm512_loadu_ps(cs_buf.data() + i);
                            __m512 s = _mm512_loadu_ps(ss_buf.data() + i);
                            __m512 q0 = _mm512_loadu_ps(qr + i);
                            __m512 q2 = _mm512_loadu_ps(qr + i + i2_off);
                            __m512 k0 = _mm512_loadu_ps(kr + i);
                            __m512 k2 = _mm512_loadu_ps(kr + i + i2_off);
                            // q0_new = q0*c - q2*s ; q2_new = q0*s + q2*c
                            _mm512_storeu_ps(qr + i,           _mm512_fnmadd_ps(q2, s, _mm512_mul_ps(q0, c)));
                            _mm512_storeu_ps(qr + i + i2_off,  _mm512_fmadd_ps (q0, s, _mm512_mul_ps(q2, c)));
                            _mm512_storeu_ps(kr + i,           _mm512_fnmadd_ps(k2, s, _mm512_mul_ps(k0, c)));
                            _mm512_storeu_ps(kr + i + i2_off,  _mm512_fmadd_ps (k0, s, _mm512_mul_ps(k2, c)));
                        }
#endif
                        for (; i < quarter; ++i) {
                            const float c = cs_buf[i];
                            const float s = ss_buf[i];
                            const int64_t i0 = i;
                            const int64_t i2 = i + i2_off;
                            const float q0 = qr[i0], q2 = qr[i2];
                            qr[i0] = q0 * c - q2 * s;
                            qr[i2] = q0 * s + q2 * c;
                            const float kk0 = kr[i0], kk2 = kr[i2];
                            kr[i0] = kk0 * c - kk2 * s;
                            kr[i2] = kk0 * s + kk2 * c;
                        }
                    }
                }
                kpv[tt] = krt;
                qpv[tt] = qrt;
                vpv[tt] = vlt;
                zpv[tt] = zlt;
                ypv[tt] = y_d + h * y_s1 + p0 + t * y_s2;
            }

            // --- Fused group: TB tokens' updates in one pass over the state ---
            float * K_st = inplace ? row_seq + off_K_glob + h * R * D_qk : K_state.data() + ul * R * D_qk;
            float * V_st = inplace ? row_seq + off_V_glob + h * R * D_v  : V_state.data() + ul * R * Dv_sl;
            float * st   = inplace ? row_seq + h * D_v * D_qk            : ssm_state.data() + ul * Dv_sl * D_qk;
            olala_step_v2_dispatch(st, K_st, V_st, kpv, qpv, vpv, zpv,
                                    ypv, alpha_g, beta_g, gamma_g,
                                    R, TB, D_qk, Dv_sl);

            // Save K_state / V_state = last token of the group.
            std::memcpy(K_st, kpv[TB - 1], (size_t) R * D_qk * sizeof(float));
            std::memcpy(V_st, vpv[TB - 1], (size_t) R * Dv_sl * sizeof(float));
        }
    }

        // Per-seq state writeback. Each unit writes only its own row slice;
        // the head-wide K/angle sections (duplicated across slices) are
        // written by slice 0 only.
        if (state_out && !inplace) {
            float * state_out_seq = state_out + seq * n_state_per_seq;
            for (int64_t u = u_begin; u < u_end; ++u) {
                const int64_t ul = u - u_begin;
                const int64_t h  = u / S;
                const int64_t s  = u % S;
                const int64_t p0 = s * Dv_sl;
                store_kv(state_out_seq, h * D_v * D_qk + p0 * D_qk,
                         ssm_state.data() + ul * Dv_sl * D_qk,
                         Dv_sl * D_qk, /*is_ssm=*/true);
                for (int64_t r = 0; r < R; ++r) {
                    store_kv(state_out_seq + off_V_glob, h * R * D_v + r * D_v + p0,
                             V_state.data() + (ul * R + r) * Dv_sl,
                             Dv_sl);
                }
                if (s == 0) {
                    store_kv(state_out_seq + off_K_glob, h * R * D_qk,
                             K_state.data() + ul * R * D_qk,
                             R * D_qk);
                    std::memcpy(state_out_seq + off_ang_glob + h * num_angles,
                                angle_state.data() + ul * num_angles,
                                (size_t) num_angles * sizeof(float));
                }
            }
        }
    }  // end per-seq loop
}

// OLALA_GGML_OP=1 routes the recurrence core of the primitive path through
// the first-class GGML_OP_MAMBA3_MIMO op instead of the closed-form


// ---- per-block hidden-state dump (OLALA_DUMP_DIR env var to enable) -------
// Matches OVHai/llama.cpp: {dir}/block_{il}_in.bin and {dir}/final.bin;
// header: 4x int32 shape, then fp32 data.
struct olala_dump_userdata {
    char filename[1024];
};
static void olala_dump_kernel(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) return;
    if (dst != dst->src[0] && dst->data && dst->src[0]->data) {
        std::memcpy(dst->data, dst->src[0]->data, ggml_nbytes(dst));
    }
    auto * ud = (olala_dump_userdata *) userdata;
    FILE * f = std::fopen(ud->filename, "wb");
    if (!f) return;
    int32_t hdr[4] = { (int32_t) dst->ne[0], (int32_t) dst->ne[1],
                       (int32_t) dst->ne[2], (int32_t) dst->ne[3] };
    std::fwrite(hdr, sizeof(hdr), 1, f);
    std::fwrite(dst->data, ggml_nbytes(dst), 1, f);
    std::fclose(f);
}

static const char * olala_dump_dir() {
    const char * d = std::getenv("OLALA_DUMP_DIR");
    return (d && d[0]) ? d : nullptr;
}

static void olala_dump_convert_kernel(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) return;
    const ggml_tensor * src = dst->src[0];
    auto * ud = (olala_dump_userdata *) userdata;
    FILE * f = std::fopen(ud->filename, "wb");
    if (!f) return;
    int32_t hdr[4] = { (int32_t) dst->ne[0], (int32_t) dst->ne[1],
                       (int32_t) dst->ne[2], (int32_t) dst->ne[3] };
    std::fwrite(hdr, sizeof(hdr), 1, f);
    if (src->type == GGML_TYPE_I32) {
        // respect strides: src may be a strided VIEW (e.g. ggml_top_k output)
        for (int64_t i3 = 0; i3 < src->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
            const char * row = (const char *) src->data + i3*src->nb[3] + i2*src->nb[2] + i1*src->nb[1];
            for (int64_t i0 = 0; i0 < src->ne[0]; ++i0) {
                float v = (float) *(const int32_t *)(row + i0*src->nb[0]);
                std::fwrite(&v, sizeof(float), 1, f);
            }
        }
    }
    std::fclose(f);
}

// Optional input-restore for bisecting against OVHai/llama.cpp dumps: when
// OLALA_RESTORE_DIR is set, the hidden state entering block OLALA_RESTORE_BLOCK
// is overwritten from {dir}/block_{il}_in.bin (matches the fork's dump format).
static void olala_restore_kernel(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) return;
    auto * ud = (olala_dump_userdata *) userdata;
    FILE * f = std::fopen(ud->filename, "rb");
    if (!f) return;
    int32_t hdr[4];
    if (std::fread(hdr, sizeof(hdr), 1, f) != 1) { std::fclose(f); return; }
    const int64_t n = (int64_t) hdr[0]*hdr[1]*hdr[2]*hdr[3];
    if (n != ggml_nelements(dst)) { std::fclose(f); return; }  // self-gate: only the matching ubatch
    { static std::atomic<int> printed{0}; if (printed++ == 0) fprintf(stderr, "(olala) RESTORED block state n=%lld\n", (long long) n); }
    std::vector<float> buf((size_t) n);
    if (std::fread(buf.data(), sizeof(float), (size_t) n, f) == (size_t) n) {
        ggml_tensor * t = dst;   // the graph consumes dst
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            float * row = (float *) ((char *) t->data + r*t->nb[1]);
            std::memcpy(row, buf.data() + r*t->ne[0], (size_t) t->ne[0]*sizeof(float));
        }
        // keep src[0] in sync in case it is consumed elsewhere
        ggml_tensor * s = dst->src[0];
        if (s && s != dst && ggml_nelements(s) == n) {
            for (int64_t r = 0; r < s->ne[1]; ++r) {
                float * row = (float *) ((char *) s->data + r*s->nb[1]);
                std::memcpy(row, buf.data() + r*s->ne[0], (size_t) s->ne[0]*sizeof(float));
            }
        }
    }
    std::fclose(f);
}

static const char * ud2fname(void * userdata);
static ggml_tensor * olala_maybe_restore(ggml_context * ctx, ggml_tensor * t, int il) {
    const char * dir = std::getenv("OLALA_RESTORE_DIR");
    if (!dir || !dir[0]) return t;
    const char * blk = std::getenv("OLALA_RESTORE_BLOCK");
    if (!blk || std::atoi(blk) != il) return t;
    auto * ud = (olala_dump_userdata *) std::malloc(sizeof(olala_dump_userdata));
    std::snprintf(ud->filename, sizeof(ud->filename), "%s/block_%02d_in.bin", dir, il);
    ggml_tensor * args[1] = { t };
    return ggml_custom_4d(ctx, t->type,
                          t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                          args, 1, olala_restore_kernel, /*n_tasks=*/1, ud);
}

static const char * ud2fname(void * userdata) {
    return userdata ? ((olala_dump_userdata *) userdata)->filename : "(null)";
}

static ggml_tensor * olala_maybe_dump_gf(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * t,
                                      const char * name_fmt, int il) {
    const char * dir = olala_dump_dir();
    if (!dir) return t;
    auto * ud = (olala_dump_userdata *) std::malloc(sizeof(olala_dump_userdata));
    std::snprintf(ud->filename, sizeof(ud->filename), "%s/", dir);
    int n = (int) std::strlen(ud->filename);
    std::snprintf(ud->filename + n, sizeof(ud->filename) - n, name_fmt, il);
    ggml_tensor * node;
    if (t->type == GGML_TYPE_F32) {
        ggml_tensor * t32 = ggml_cont(ctx, t);
        ggml_tensor * args[1] = { t32 };
        node = ggml_custom_4d(ctx, GGML_TYPE_F32,
                              t32->ne[0], t32->ne[1], t32->ne[2], t32->ne[3],
                              args, 1, olala_dump_kernel, /*n_tasks=*/1, ud);
    } else {
        // generic (e.g. I32 top-k indices): convert while dumping
        ggml_tensor * args[1] = { t };
        node = ggml_custom_4d(ctx, GGML_TYPE_F32,
                              t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                              args, 1, olala_dump_convert_kernel, /*n_tasks=*/1, ud);
    }
    // the dump node's output may not be consumed downstream — make sure the
    // node still runs by expanding it into the graph
    if (gf) ggml_build_forward_expand(gf, node);
    return node;
}
static ggml_tensor * olala_maybe_dump(ggml_context * ctx, ggml_tensor * t,
                                      const char * name_fmt, int il) {
    return olala_maybe_dump_gf(ctx, nullptr, t, name_fmt, il);
}

static ggml_tensor * build_olala_geodesic_sel(
        ggml_context * ctx,
        ggml_tensor  * x, ggml_tensor * g,
        ggml_tensor  * scale_scalar, ggml_tensor * bias_scalar,
        int il) {
    ggml_tensor * args[4] = { x, g, scale_scalar, bias_scalar };
    auto * ud = (olala_geodesic_userdata *) std::malloc(sizeof(olala_geodesic_userdata));
    ud->il = il;
    ggml_tensor * geo = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1,
                          args, 4, olala_geodesic_kernel,
                          /*n_tasks=*/ GGML_N_TASKS_MAX, ud);
    ggml_set_name(geo, "geodesic");
    return geo;
}



// ======================= graph builders (ik_llama.cpp style) =======================

static ggml_tensor * olala_state_row(ggml_context * ctx, ggml_tensor * s_l,
        uint32_t slot, uint32_t row_w, bool reset, bool contiguous_copy) {
    ggml_tensor * row = ggml_view_2d(ctx, s_l, row_w, 1, s_l->nb[1],
            (size_t) slot * s_l->nb[1]);
    ggml_tensor * in = reset ? ggml_scale(ctx, row, 0.0f) : row;
    return contiguous_copy ? ggml_cont(ctx, in) : in;
}

static ggml_tensor * olala_build_m_mixer(
        llm_build_context & llm, ggml_cgraph * gf,
        ggml_tensor * cur, int64_t n_tokens, int il) {
    auto & ctx0    = llm.ctx0;
    auto & lctx    = llm.lctx;
    auto & model   = llm.model;
    auto & hparams = llm.model.hparams;
    auto & kv_self = lctx.kv_self;
    auto & batch   = llm.batch;
    auto & cb      = llm.cb;

    const int64_t H_ssm   = hparams.ssm_d_inner / hparams.ssm_dt_rank; // 48
    const int64_t D_v     = hparams.ssm_dt_rank;                       // 64
    const int64_t D_qk    = hparams.ssm_d_state;                       // 128
    const int64_t R       = hparams.olala_mamba_mimo_dim;              // 4
    const auto  & layer   = model.layers[il];

    GGML_ASSERT(kv_self.s_l[il] != nullptr);

    std::vector<llama_seq_id> seq_ids((size_t) n_tokens, 0);
    if (batch.seq_id != nullptr) {
        for (int64_t i = 0; i < batch.n_tokens && i < n_tokens; ++i) {
            seq_ids[(size_t) i] = batch.seq_id[i][0];
        }
    }

    ggml_tensor * out = nullptr;
    int64_t t0 = 0;
    while (t0 < n_tokens) {
        const llama_seq_id seq = seq_ids[(size_t) t0];
        int64_t t1 = t0 + 1;
        while (t1 < n_tokens && seq_ids[(size_t) t1] == seq) { ++t1; }
        const int64_t n_tok = t1 - t0;

        ggml_tensor * cur_seq = n_tok == n_tokens ? cur :
            ggml_view_2d(ctx0, cur, cur->ne[0], n_tok, cur->nb[1], (size_t) t0 * cur->nb[1]);

        const bool reset_state = batch.pos != nullptr && batch.pos[t0] == 0;
        const uint32_t slot    = (uint32_t) seq;
        const uint32_t row_w   = hparams.olala_n_embd_s();

        ggml_tensor * state_in  = olala_state_row(ctx0, kv_self.s_l[il], slot, row_w, reset_state, false);
        ggml_tensor * state_dst = ggml_view_2d(ctx0, kv_self.s_l[il], row_w, 1,
                kv_self.s_l[il]->nb[1], (size_t) slot * kv_self.s_l[il]->nb[1]);

        ggml_tensor * proj_static = ggml_mul_mat(ctx0, layer.ssm_in, cur_seq);
        ggml_set_name(proj_static, "m_in_proj");
        ggml_tensor * proj_dyn    = ggml_mul_mat(ctx0, layer.ssm_in_dyn, cur_seq);
        ggml_set_name(proj_dyn, "m_proj_dyn");
        if (il == 0 && olala_dump_dir()) {
            char nb[64];
            std::snprintf(nb, sizeof(nb), "m_%%02d_00b_pstat.bin", il);
            proj_static = olala_maybe_dump_gf(ctx0, gf, proj_static, nb, il);
            std::snprintf(nb, sizeof(nb), "m_%%02d_00c_pdyn.bin", il);
            proj_dyn    = olala_maybe_dump_gf(ctx0, gf, proj_dyn, nb, il);
        }

        // Raw-input fast kernel (folded norms/bias/softplus/rotary/SSM/MIMO/silu).
        // state_in aliases state_dst: the kernel reads all state units into
        // per-thread locals before the token loop and writes them back at the
        // end; units are disjoint across threads, so aliasing is race-free
        // (non-inplace path, which does not need the src_ids tensor).
        auto * ud = (olala_m_kernel_userdata *) std::malloc(sizeof(olala_m_kernel_userdata));
        ud->inplace = false;
        ud->n_seqs  = 1;
        ud->rms_eps = hparams.f_norm_rms_eps;
        ud->D_qk = D_qk; ud->D_v = D_v; ud->R = R; ud->H = H_ssm;
        ud->layer = &layer;
        ud->il = il;
        ud->w = layer.ssm_b_bias->data ? olala_get_packed_weights(layer, D_qk, D_v, R, H_ssm) : nullptr;

        ggml_tensor * args[4] = { proj_dyn, proj_static, state_in, state_dst };
        ggml_tensor * y = ggml_custom_4d(ctx0, GGML_TYPE_F32,
                D_v, H_ssm, n_tok, 1,
                args, 4, olala_mamba3_mimo_kernel, GGML_N_TASKS_MAX, ud);
        ggml_set_name(y, "m_kernel");
        if (il == 0) {
            char nb[64]; std::snprintf(nb, sizeof(nb), "m_%%02d_06_kernel_out.bin", il);
            y = olala_maybe_dump_gf(ctx0, gf, y, nb, il);
        }

        ggml_tensor * y_flat = ggml_reshape_2d(ctx0, y, D_v * H_ssm, n_tok);
        ggml_tensor * o = ggml_mul_mat(ctx0, layer.wo, y_flat);
        ggml_set_name(o, "m_out_proj");
        cb(o, "m_out", il);

        out = out == nullptr ? o : ggml_concat(ctx0, out, o, 1);
        t0 = t1;
    }
    GGML_ASSERT(out != nullptr);
    ggml_build_forward_expand(gf, out);
    return out;
}

static ggml_tensor * olala_build_v_mixer(
        llm_build_context & llm, ggml_cgraph * gf,
        ggml_tensor * cur,
        ggml_tensor * KQ_mask, ggml_tensor * inp_pos,
        int64_t n_tokens, int il) {
    auto & ctx0    = llm.ctx0;
    auto & lctx    = llm.lctx;
    auto & model   = llm.model;
    auto & hparams = llm.model.hparams;
    auto & kv_self = lctx.kv_self;
    auto & batch   = llm.batch;
    auto & cb      = llm.cb;

    const int64_t head_dim = hparams.n_embd_head_k_full;
    const int64_t n_head   = hparams.olala_n_signal_heads + hparams.olala_n_noise_heads;
    const int64_t n_kv_ola = hparams.olala_n_noise_heads;
    const int64_t n_signal = hparams.olala_n_signal_heads;
    const int64_t snr      = n_signal / n_kv_ola;
    const int64_t rank     = hparams.olala_tpa_rank;
    const float   gate_b   = hparams.olala_gate_bias;
    const auto  & layer    = model.layers[il];

    GGML_ASSERT(kv_self.olala_shift_l.size() > (size_t) il && kv_self.olala_shift_l[il] != nullptr);

    // Q projection
    auto dump_v_stage = [&](ggml_tensor * t, const char * tag) -> ggml_tensor * {
        if (il != 4 || !olala_dump_dir()) return t;
        char nb[64];
        std::snprintf(nb, sizeof(nb), "v_%%02d_%s.bin", tag);
        return olala_maybe_dump_gf(ctx0, gf, t, nb, il);
    };
    ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.wq, cur);
    ggml_set_name(Qcur, "v_q_proj");
    Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
    Qcur = dump_v_stage(Qcur, "01_q");

    // TPA factorization: K/V[L,h,d] = (1/rank) * sum_r A[L,h,r] * B[L,r,d]
    auto build_tpa = [&](ggml_tensor * Wa, ggml_tensor * Wb) {
        ggml_tensor * Aflat = ggml_mul_mat(ctx0, Wa, cur);
        ggml_set_name(Aflat, "v_tpa_proj");
        ggml_tensor * Bflat = ggml_mul_mat(ctx0, Wb, cur);
        ggml_set_name(Bflat, "v_tpa_proj");
        ggml_tensor * A     = ggml_reshape_3d(ctx0, Aflat, rank, n_kv_ola, n_tokens);
        ggml_tensor * Btmp  = ggml_reshape_3d(ctx0, Bflat, head_dim, rank, n_tokens);
        ggml_tensor * B     = ggml_cont(ctx0, ggml_permute(ctx0, Btmp, 1, 0, 2, 3));
        ggml_tensor * kv_exp = ggml_scale(ctx0, ggml_mul_mat(ctx0, B, A), 1.0f / (float) rank);
        ggml_set_name(kv_exp, "v_tpa_expand");
        return kv_exp;
    };
    ggml_tensor * Kcur = build_tpa(layer.attn_wa_k, layer.attn_wb_k);      // (head_dim, n_kv, L)
    ggml_tensor * Vcur = build_tpa(layer.attn_wa_v, layer.attn_wb_v);
    Kcur = dump_v_stage(Kcur, "02_kpre");
    Vcur = dump_v_stage(Vcur, "03_vpre");

    // token-shift on K/V via the fused CPU kernel (carry in olala_shift_l)
    {
        const uint32_t row_w = hparams.olala_n_embd_r();

        std::vector<llama_seq_id> seq_ids((size_t) n_tokens, 0);
        if (batch.seq_id != nullptr) {
            for (int64_t i = 0; i < batch.n_tokens && i < n_tokens; ++i) {
                seq_ids[(size_t) i] = batch.seq_id[i][0];
            }
        }
        const llama_seq_id seq = seq_ids[0];
        const bool reset_state = batch.pos != nullptr && batch.pos[0] == 0;
        GGML_ASSERT(std::all_of(seq_ids.begin(), seq_ids.end(), [seq](llama_seq_id s){ return s == seq; }) &&
                "olala V token-shift: multi-sequence ubatches are not supported yet");

        ggml_tensor * shift_in = olala_state_row(ctx0, kv_self.olala_shift_l[il], (uint32_t) seq, row_w, reset_state, true);

        ggml_tensor * ak = ggml_mul_mat(ctx0, layer.attn_shift_k, cur);
        ggml_set_name(ak, "v_shift_gate");
        ggml_tensor * av = ggml_mul_mat(ctx0, layer.attn_shift_v, cur);
        ggml_set_name(av, "v_shift_gate");
        ggml_tensor * cache_view = ggml_view_2d(ctx0, kv_self.olala_shift_l[il], row_w, 1,
                kv_self.olala_shift_l[il]->nb[1], (size_t) seq * kv_self.olala_shift_l[il]->nb[1]);
        ggml_tensor * args[7] = { Kcur, Vcur, ak, av, inp_pos, shift_in, cache_view };
        auto * sud = (olala_vshift_userdata *) std::malloc(sizeof(olala_vshift_userdata));
        sud->n_seqs = 1;
        ggml_tensor * kv_new = ggml_custom_4d(ctx0, GGML_TYPE_F32,
                head_dim, n_kv_ola, n_tokens, 2,
                args, 7, olala_v_shift_kernel, GGML_N_TASKS_MAX, sud);
        ggml_set_name(kv_new, "v_shift_fused");
        Kcur = ggml_view_3d(ctx0, kv_new, head_dim, n_kv_ola, n_tokens,
                            kv_new->nb[1], kv_new->nb[2], 0);
        Vcur = ggml_view_3d(ctx0, kv_new, head_dim, n_kv_ola, n_tokens,
                            kv_new->nb[1], kv_new->nb[2], kv_new->nb[3]);
        Kcur = dump_v_stage(Kcur, "04_kshifted");
        Vcur = dump_v_stage(Vcur, "05_vshifted");
    }

    // QK-norm (over head_dim)
    Qcur = ggml_mul(ctx0, ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps), layer.attn_q_norm);
    Kcur = ggml_mul(ctx0, ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps), layer.attn_k_norm);

    // scalable softmax: Q *= scaler[h] * log(min(pos+1, slw_wsize))
    {
        const float slw_wsize_f = (float) std::max<uint32_t>(hparams.olala_slw_wsize, 1u);
        ggml_tensor * pos_f32      = ggml_cast(ctx0, inp_pos, GGML_TYPE_F32);
        ggml_tensor * pos_plus_one = ggml_scale_bias(ctx0, pos_f32, 1.0f, 1.0f);
        ggml_tensor * pos_clamped  = ggml_clamp(ctx0, pos_plus_one, 1.0f, slw_wsize_f);
        ggml_tensor * log_pos      = ggml_reshape_3d(ctx0, ggml_log(ctx0, pos_clamped), 1, 1, n_tokens);
        ggml_tensor * scaler       = ggml_reshape_3d(ctx0, layer.attn_softmax_scaler, 1, n_head, 1);
        Qcur = ggml_mul(ctx0, Qcur, log_pos);
        Qcur = ggml_mul(ctx0, Qcur, scaler);
        Qcur = dump_v_stage(Qcur, "06_qfinal");
        Kcur = dump_v_stage(Kcur, "07_kfinal");
    }

    // sliding-window attention with softcap; softmax_scale = 1/head_dim
    const float kq_scale = 1.0f / (float) head_dim;
    // wo must NOT be applied inside llm_build_kv: the differential combine
    // reduces 48 raw heads (36 signal + 12 noise) to 36 before the output proj.
    ggml_tensor * attn_out = llm_build_context::llm_build_kv(ctx0, lctx, kv_self, gf,
            nullptr, nullptr,
            Kcur, Vcur, Qcur, KQ_mask, n_tokens, llm.kv_head, llm.n_kv, kq_scale, cb, il);
    attn_out = ggml_reshape_3d(ctx0, attn_out, head_dim, n_head, n_tokens);
    attn_out = dump_v_stage(attn_out, "08_attnout");

    // differential combine: out = signal - sigmoid(lambda_proj(x)) * noise
    ggml_tensor * reshaped = ggml_reshape_4d(ctx0, attn_out, head_dim, snr + 1, n_kv_ola, n_tokens);
    ggml_tensor * sig = ggml_view_4d(ctx0, reshaped, head_dim, snr, n_kv_ola, n_tokens,
                                     reshaped->nb[1], reshaped->nb[2], reshaped->nb[3], 0);
    ggml_tensor * noi = ggml_view_4d(ctx0, reshaped, head_dim, 1, n_kv_ola, n_tokens,
                                     reshaped->nb[1], reshaped->nb[2], reshaped->nb[3],
                                     (size_t) snr * reshaped->nb[1]);
    ggml_tensor * lam = ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, layer.attn_lambda, cur));
    lam = ggml_reshape_4d(ctx0, lam, 1, 1, n_kv_ola, n_tokens);
    ggml_tensor * combined = ggml_sub(ctx0, ggml_cont(ctx0, sig), ggml_mul(ctx0, noi, lam));
    ggml_tensor * y_attn   = ggml_reshape_2d(ctx0, ggml_cont(ctx0, combined),
                                             head_dim * n_signal, n_tokens);

    // block-level gate: silu(gate_proj(x) + gate_bias)
    ggml_tensor * g = ggml_silu(ctx0, ggml_scale_bias(ctx0, ggml_mul_mat(ctx0, layer.attn_gate, cur),
                                                    1.0f, gate_b));
    y_attn = ggml_mul(ctx0, y_attn, g);

    ggml_tensor * v_out = ggml_mul_mat(ctx0, layer.wo, y_attn);
    ggml_set_name(v_out, "v_out_proj");
    y_attn = dump_v_stage(y_attn, "09_yattn");
    v_out = dump_v_stage(v_out, "10_vout");
    cb(v_out, "v_out", il);
    return v_out;
}

ggml_cgraph * llm_build_context::build_olala() {
    ggml_cgraph * gf = new_graph_custom();

    ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);
    // each token's embedding row is L2-normalised before entering the first block
    inpL = ggml_l2_norm(ctx0, inpL, 1e-12f);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * KQ_mask  = build_inp_KQ_mask();
    ggml_tensor * inp_pos  = build_inp_pos();
    ggml_tensor * inp_out_ids = n_tokens > 1 ? build_inp_out_ids() : nullptr;

    ggml_tensor * cur = nullptr;
    for (int il = 0; il < n_layer; ++il) {
        inpL = olala_maybe_restore(ctx0, inpL, il);
        inpL = olala_maybe_dump_gf(ctx0, gf, inpL, "block_%02d_in.bin", il);
        ggml_tensor * residual = inpL;
        ggml_tensor * y_mixer;
        if (hparams.is_recurrent(il)) {
            y_mixer = olala_build_m_mixer(*this, gf, residual, n_tokens, il);
        } else {
            y_mixer = olala_build_v_mixer(*this, gf, residual, KQ_mask, inp_pos, n_tokens, il);
        }
        cb(y_mixer, "mixer_out", il);

        // geodesic residual #1
        cur = build_olala_geodesic_sel(ctx0, residual, y_mixer,
                model.layers[il].geo_mixer_scale, model.layers[il].geo_mixer_bias, il);
        cb(cur, "post_mixer", il);
        if (il == 4 && olala_dump_dir()) {
            cur = olala_maybe_dump_gf(ctx0, gf, cur, "v_04_11_geo1.bin", il);
        }

        // MoE + shared expert (latent bottleneck)
        {
            ggml_tensor * residual_moe = cur;
            const int64_t moe_max_tokens = olala_fused_moe_max_tokens();
            ggml_tensor * y_mlp = nullptr;
            if (cur->ne[1] <= moe_max_tokens) {
                // whole MoE block as one fused op (decode)
                y_mlp = ggml_olala_moe(ctx0, cur,
                        model.layers[il].ffn_latent_down,
                        model.layers[il].ffn_gate_inp,
                        model.layers[il].ffn_exp_probs_b,
                        model.layers[il].ffn_up_exps,
                        model.layers[il].ffn_down_exps,
                        model.layers[il].ffn_latent_up,
                        model.layers[il].ffn_up_shexp,
                        model.layers[il].ffn_down_shexp,
                        (int) n_expert_used, hparams.expert_weights_scale, -1);
                cb(y_mlp, "mlp_out", il);
            } else {
                // n_embd -> moe_latent_size bottleneck before the routed experts
                ggml_tensor * inp_latent = ggml_mul_mat(ctx0, model.layers[il].ffn_latent_down, cur);
                cb(inp_latent, "moe_inp_latent", il);
                // fp32 router: sigmoid + bias + top-k in fp32
                ggml_tensor * cur_f32 = ggml_cont(ctx0, ggml_cast(ctx0, cur, GGML_TYPE_F32));
                ggml_tensor * router_logits = llm_build_lora_mm(lctx, ctx0, model.layers[il].ffn_gate_inp, cur_f32);
                cb(router_logits, "moe_router_logits", il);
                if (il == 4 && olala_dump_dir()) {
                    router_logits = olala_maybe_dump_gf(ctx0, gf, router_logits, "v_04_12_router.bin", il);
                }
                if (olala_dump_dir()) {
                    // top-k selection dump (matches OVHai/llama.cpp for debugging)
                    ggml_tensor * probs    = ggml_sigmoid(ctx0, router_logits);
                    ggml_tensor * probs_b  = ggml_add(ctx0, probs, model.layers[il].ffn_exp_probs_b);
                    if (il == 4) {
                        probs   = olala_maybe_dump_gf(ctx0, gf, probs,   "v_04_13_probs.bin", il);
                        probs_b = olala_maybe_dump_gf(ctx0, gf, probs_b, "v_04_14_probsb.bin", il);
                    }
                    ggml_tensor * topk_idx = ggml_top_k(ctx0, probs_b, n_expert_used);
                    char nb[64]; std::snprintf(nb, sizeof(nb), "moe_topk_blk%02d.bin", il);
                    ggml_tensor * topk_f32 = olala_maybe_dump_gf(ctx0, gf, topk_idx, nb, il);
                    cur = ggml_add(ctx0, cur, ggml_scale(ctx0, ggml_sum_rows(ctx0, topk_f32), 0.0f));
                }

                ggml_tensor * routed = llm_build_moe_ffn(ctx0, lctx,
                        inp_latent,
                        nullptr, // router already computed above in fp32
                        model.layers[il].ffn_up_exps,
                        nullptr, // no gate (ungated ReLU^2)
                        model.layers[il].ffn_down_exps,
                        model.layers[il].ffn_exp_probs_b,
                        n_expert, n_expert_used,
                        LLM_FFN_RELU_SQR, /*norm_w=*/true, /*scale_w=*/true, hparams.expert_weights_scale,
                        (llm_expert_gating_func_type) hparams.expert_gating_func,
                        cb, il, gf, false, nullptr, nullptr, router_logits);
                ggml_tensor * routed_up = ggml_mul_mat(ctx0, model.layers[il].ffn_latent_up, routed);
                // shared expert (dense): up → ReLU² → down (no gate) — matches fork LLM_FFN_RELU_SQR
                ggml_tensor * shexp_up = ggml_mul_mat(ctx0, model.layers[il].ffn_up_shexp, cur);
                ggml_tensor * shexp = ggml_mul_mat(ctx0, model.layers[il].ffn_down_shexp,
                        ggml_sqr(ctx0, ggml_relu(ctx0, shexp_up)));
                y_mlp = ggml_add(ctx0, routed_up, shexp);
                cb(y_mlp, "mlp_out", il);
                if (il == 4 && olala_dump_dir()) {
                    routed     = olala_maybe_dump_gf(ctx0, gf, routed,     "v_04_15_routed.bin", il);
                    shexp      = olala_maybe_dump_gf(ctx0, gf, shexp,      "v_04_16_shexp.bin", il);
                    routed_up  = olala_maybe_dump_gf(ctx0, gf, routed_up,  "v_04_17_routedup.bin", il);
                    inp_latent = olala_maybe_dump_gf(ctx0, gf, inp_latent, "v_04_19_latent.bin", il);
                    y_mlp      = olala_maybe_dump_gf(ctx0, gf, y_mlp,      "v_04_18_ymlp.bin", il);
                }
            }

            // geodesic residual #2
            cur = build_olala_geodesic_sel(ctx0, residual_moe, y_mlp,
                    model.layers[il].geo_mlp_scale, model.layers[il].geo_mlp_bias, il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
        cb(cur, "l_out", il);
        inpL = cur;
    }

    cur = olala_maybe_dump_gf(ctx0, gf, inpL, "final_hidden.bin", 0);
    cb(cur, "result_norm", -1); // no final norm in Olala

    // tied output embeddings, no final norm in Olala
    if (model.output_norm != nullptr) {
        LLAMA_LOG_WARN("(olala) unexpected output_norm present, skipping it\n");
    }
    cur = build_output(lctx, ctx0, cur, model.output, cb);
    cb(cur, "result_output", -1);
    ggml_build_forward_expand(gf, cur);

    return gf;
}

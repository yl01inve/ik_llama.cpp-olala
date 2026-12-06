#pragma once
// Olala ops: interface between ggml.c (C) and the out-of-line C++ kernels
// in ggml-olala.cpp. Ported from OVHai-LLM/llama.cpp (Apache-2.0).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

// thread params for the Olala kernels (shared points at ggml's compute state,
// cast back and used only through ggml_olala_barrier)
struct ggml_olala_compute_params {
    int    ith, nth;
    size_t wsize;
    void * wdata;
    void * shared;
};

// ggml.c provides the barrier over its private compute-state
void ggml_olala_barrier(void * shared);
void ggml_olala_vec_silu_f32(const int n, float * y, const float * x);

// N-ary custom op params (persisted in op_params, shared with ggml_custom_4d)
struct ggml_custom_op_params {
    void (*fun)(struct ggml_tensor * dst, int ith, int nth, void * userdata);
    int    n_tasks;
    void * userdata;
};

// forward entry points (called from ggml.c dispatch)
void ggml_compute_forward_mamba3_mimo   (const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_geodesic      (const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_moe     (const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_mmv     (const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_tpa_prep(const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_diff_gate(const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_tpa_attn(const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_tpa_expand(const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_olala_custom  (const struct ggml_olala_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif

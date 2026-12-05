// out = x with each row normalized by its root mean square and scaled by a
// weight, the rows taking the `streams` rows of the weight in turn: one
// threadgroup per row. The row is read in a loop, so that a row of any
// length is handled.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint dim;
    uint streams;
    float eps;
};

kernel void norm_streams(
    device float* out [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[32];
    const device float* v = x + row * p.dim;
    const device float* w = weight + (row % p.streams) * p.dim;
    float ss = 0.0f;
    for (uint i = lid; i < p.dim; i += 256) {
        float a = v[i];
        ss += a * a;
    }
    ss = simd_sum(ss);
    if (lane == 0) {
        partial[sid] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < nsg; i++) {
        total += partial[i];
    }
    float scale = rsqrt(total / float(p.dim) + p.eps);
    for (uint i = lid; i < p.dim; i += 256) {
        out[row * p.dim + i] = v[i] * scale * w[i];
    }
}

// x = silu(scale * x)

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint len;
    float scale;
};

kernel void silu_scaled(
    device float* x [[buffer(0)]],
    constant Params& p [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.len) {
        return;
    }
    float v = x[i] * p.scale;
    x[i] = v / (1.0f + exp(-v));
}

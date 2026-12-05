// Scales each row of x, `width` long, by the sigmoid of its logit.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint len;
    uint width;
};

kernel void sigmoid_scale_rows(
    device float* x [[buffer(0)]],
    const device float* logits [[buffer(1)]],
    constant Params& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.len) {
        x[i] /= 1.0f + exp(-logits[i / p.width]);
    }
}

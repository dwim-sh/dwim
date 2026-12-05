// x += y * 2 sigmoid(scale * inject), for every stream of a token's row of
// x: y is a row of `dim` per token, and inject a share per stream of it. A
// thread an element of x.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint len;
    uint dim;
    uint streams;
    float scale;
};

kernel void add_to_streams(
    device float* x [[buffer(0)]],
    const device float* y [[buffer(1)]],
    const device float* inject [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.len) {
        return;
    }
    uint stream = i / p.dim;
    uint token = stream / p.streams;
    float share = 2.0f / (1.0f + exp(-p.scale * inject[stream]));
    x[i] += share * y[token * p.dim + i % p.dim];
}

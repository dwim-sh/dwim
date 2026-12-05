// out = the mean over a token's streams of x * sigmoid(gate): a thread an
// element of the token's row, `dim` long, the streams side by side in x
// and in gate.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint len;
    uint dim;
    uint streams;
};

kernel void mix_streams(
    device float* out [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device float* gate [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.len) {
        return;
    }
    uint at = (i / p.dim) * p.streams * p.dim + i % p.dim;
    float sum = 0.0f;
    for (uint s = 0; s < p.streams; s++) {
        uint e = at + s * p.dim;
        sum += x[e] / (1.0f + exp(-gate[e]));
    }
    out[i] = sum / float(p.streams);
}

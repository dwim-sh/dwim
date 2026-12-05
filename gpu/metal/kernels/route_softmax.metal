// Picks each token's experts: the k whose logit is highest, the lower
// number first of two the same. ids gets the experts' numbers, the highest
// logit first, and weights what each one's output counts for: the softmax
// of the logits of the k. One SIMD group per token, as `route.metal` has
// it: its lanes hold the experts' logits in registers and pick the best
// across the group with shuffles.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint n;
    uint experts;
    uint k;
};

// Most experts there are, and most a lane takes.
constant uint EXPERTS = 256;
constant uint PER_LANE = EXPERTS / 32;
// A logit below any an expert has.
constant float NONE = -3.0e38f;

kernel void route_softmax(
    device float* ids [[buffer(0)]],
    device float* weights [[buffer(1)]],
    const device float* logits [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.n) {
        return;
    }
    float scores[PER_LANE];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < PER_LANE; i++) {
        uint e = lane + i * 32;
        scores[i] = e < p.experts ? logits[t * p.experts + e] : NONE;
    }
    // The exponentials are taken against the first pick, the highest.
    float top = 0.0f;
    float sum = 0.0f;
    float picked = 0.0f;
    for (uint j = 0; j < p.k; j++) {
        float most = NONE;
        uint best = 0xffffffffu;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < PER_LANE; i++) {
            if (scores[i] > most) {
                most = scores[i];
                best = lane + i * 32;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort s = 16; s > 0; s >>= 1) {
            float other = simd_shuffle_xor(most, s);
            uint theirs = simd_shuffle_xor(best, s);
            if (other > most || (other == most && theirs < best)) {
                most = other;
                best = theirs;
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < PER_LANE; i++) {
            if (lane + i * 32 == best) {
                scores[i] = NONE;
            }
        }
        if (j == 0) {
            top = most;
        }
        float share = exp(most - top);
        sum += share;
        if (lane == j) {
            picked = share;
            ids[t * p.k + j] = float(best);
        }
    }
    if (lane < p.k) {
        weights[t * p.k + lane] = picked / sum;
    }
}

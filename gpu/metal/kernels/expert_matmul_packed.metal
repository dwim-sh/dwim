// out[i][r] = scale[e] * (w[e][r] · x[i]) for pair i of a token and one of
// its experts, e, as expert_matmul.metal has it, over weights packed as a
// file has them: llama.cpp's Q4_K, Q5_K or Q6_K, as BITS says, laid out as
// `quant.rs` says. Each SIMD group takes one row of one pair, its lanes a
// group of 32 of the row's weights each in turn.
//
// A block is 256 weights. In Q4_K and Q5_K it is eight groups of 32, each
// with a 6-bit scale and a 6-bit minimum that two f16s scale for the
// block: a weight is its group's scale times its 4 or 5 bits, less the
// group's minimum, so a group's dot product is the scale times the dot
// product of the bits, less the minimum times the sum of the input. In
// Q6_K it is sixteen groups of 16 with an 8-bit scale each, which one f16
// scales, and a weight is its 6 bits less 32: a group of 32 here is two of
// those. The blocks are 144, 176 and 210 bytes, so they are read a byte at
// a time: the last is not whole words.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint rows;
    uint cols;
    // Experts per token, and whether the input is a row per token.
    uint k;
    uint shared;
    // Where the weights start in their buffer, in bytes: past its start
    // where the buffer is the pages of a mapped file they are in.
    uint offset;
};

// The f16 at two bytes, which need not be aligned.
static float half_at(const device uchar* p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}

#if BITS == 6

constant uint BYTES = 210;

// The dot product of group g of a block's eight groups of 32 with the same
// 32 of the input. The group is weights `l + 32k` of half `h` of the
// block, for `l` up to 32: their low four bits are a nibble of low byte
// `l + 32 (k % 2)` of the half, their high two are bits `2k` and `2k + 1`
// of its high byte `l`, and their scales are `2k` and `2k + 1` of its
// eight, for the first sixteen and the last.
static float group_dot(const device uchar* block, const device float4* x, uint g) {
    uint h = g / 4;
    uint k = g % 4;
    const device uchar* low = block + h * 64 + 32 * (k % 2);
    const device uchar* high = block + 128 + h * 32;
    const device uchar* scales = block + 192 + h * 8 + 2 * k;
    uint shift = 4 * (k / 2);
    float sums[2] = {0.0f, 0.0f};
    for (uint j = 0; j < 8; j++) {
        float4 q;
        for (uint i = 0; i < 4; i++) {
            uint l = j * 4 + i;
            uint bits = ((uint(low[l]) >> shift) & 0xfu) | (((uint(high[l]) >> (2 * k)) & 3u) << 4);
            q[i] = float(int(bits) - 32);
        }
        sums[j / 4] += dot(q, x[j]);
    }
    float d = half_at(block + 208);
    return d * (float(char(scales[0])) * sums[0] + float(char(scales[1])) * sums[1]);
}

#else

#if BITS == 4
constant uint BYTES = 144;
// Where a block's low four bits start.
constant uint QUANTS = 16;
#else
constant uint BYTES = 176;
constant uint QUANTS = 48;
#endif

// The scale and the minimum of group g, out of a block's twelve bytes of
// them: the first four groups' are the low six bits of bytes `g` and
// `g + 4`, and the last four's have their low four bits in the nibbles of
// byte `g + 4` and their high two in the top of bytes `g - 4` and `g`.
static float2 scale_min(const device uchar* s, uint g) {
    if (g < 4) {
        return float2(float(s[g] & 63u), float(s[g + 4] & 63u));
    }
    uint scale = (uint(s[g + 4]) & 0xfu) | ((uint(s[g - 4]) >> 6) << 4);
    uint minimum = (uint(s[g + 4]) >> 4) | ((uint(s[g]) >> 6) << 4);
    return float2(float(scale), float(minimum));
}

// The dot product of group g of a block's eight with the same 32 of the
// input: the group's low four bits are the low nibbles of quant bytes
// `32 (g / 2)` on if `g` is even, and their high nibbles if it is odd,
// and in Q5_K weight `l` has its fifth in bit `g` of high byte `l`.
static float group_dot(const device uchar* block, const device float4* x, uint g) {
    const device uchar* quants = block + QUANTS + 32 * (g / 2);
    uint shift = 4 * (g % 2);
    float sum = 0.0f;
    float4 total = float4(0.0f);
    for (uint j = 0; j < 8; j++) {
        float4 q;
        for (uint i = 0; i < 4; i++) {
            uint l = j * 4 + i;
            uint bits = (uint(quants[l]) >> shift) & 0xfu;
#if BITS == 5
            bits |= ((uint(block[16 + l]) >> g) & 1u) << 4;
#endif
            q[i] = float(bits);
        }
        sum += dot(q, x[j]);
        total += x[j];
    }
    float2 sm = scale_min(block + 4, g);
    return half_at(block) * sm.x * sum - half_at(block + 2) * sm.y * (total.x + total.y + total.z + total.w);
}

#endif

kernel void expert_matmul_packed(
    device float* out [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device float4* x [[buffer(2)]],
    const device float* ids [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    constant Params& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]])
{
    uint r = group.x * nsg + sid;
    uint pair = group.y;
    if (r >= p.rows) {
        return;
    }
    uint expert = uint(ids[pair]);
    ulong row = ulong(expert) * p.rows + r;
    const device float4* xr = x + (p.shared != 0 ? pair / p.k : pair) * (p.cols / 4);
    const device uchar* wr = w + p.offset + row * (p.cols / 256) * BYTES;
    uint groups = p.cols / 32;
    float acc = 0.0f;
    for (uint g = lane; g < groups; g += width) {
        acc += group_dot(wr + (g / 8) * BYTES, xr + g * 8, g % 8);
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        out[pair * p.rows + r] = scale[expert] * total;
    }
}

// Causal attention over some of the positions of 8-bit caches, as
// `attention.metal` has it over all of them: the positions come in blocks
// of `block`, and a token attends over the blocks listed in its row of
// `blocks`, `listed` of them, a negative one being none, and over the
// positions after the last block it ends or is past, as far as itself.
//
// One threadgroup per (token, key/value head), for every query head that
// shares the key/value head. The positions a token attends over are few
// next to a context, so the threadgroup takes them CHUNK at a time, one
// chunk after another, and keeps the softmax as it goes: each chunk's
// scores are taken against the chunk's own maximum, and what the chunks
// before it came to is rescaled to the higher of the two.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint n_heads;
    uint head_dim;
    uint n_kv_heads;
    uint pos;
    uint listed;
    uint block;
};

constant uint CHUNK = 128;
constant uint THREADS = 256;
// Most query heads to a key/value head, and rounds of four elements to a
// lane the widest head takes.
constant uint GROUP = 8;
constant uint ROUNDS = 2;
// No position, and a score below any.
constant uint NOWHERE = 0xffffffffu;
constant float NONE = -1e30f;

// The position that is number `j` of those token `t`, at position `at`,
// attends over: the listed blocks' first, then the token's own tail.
static uint place(const device float* blocks, constant Params& p, uint t, uint at, uint j) {
    uint whole = p.listed * p.block;
    if (j < whole) {
        float b = blocks[t * p.listed + j / p.block];
        return b < 0.0f ? NOWHERE : uint(b) * p.block + j % p.block;
    }
    uint position = (at + 1) / p.block * p.block + (j - whole);
    return position <= at ? position : NOWHERE;
}

kernel void attention_blocks(
    device float* out [[buffer(0)]],
    const device float4* q [[buffer(1)]],
    const device char4* k_quants [[buffer(2)]],
    const device half* k_scales [[buffer(3)]],
    const device char4* v_quants [[buffer(4)]],
    const device half* v_scales [[buffer(5)]],
    const device float* blocks [[buffer(6)]],
    constant Params& p [[buffer(7)]],
    uint wg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[THREADS / 8][GROUP];
    threadgroup float scores[GROUP][CHUNK];

    uint t = wg / p.n_kv_heads;
    uint kvh = wg % p.n_kv_heads;
    uint at = p.pos + t;
    // Every token's positions number the same: the listed blocks', and a
    // tail one short of a block.
    uint count = p.listed * p.block + p.block - 1;
    uint chunks = (count + CHUNK - 1) / CHUNK;
    uint group = p.n_heads / p.n_kv_heads;
    uint kv = kvh * p.head_dim;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    float scale = rsqrt(float(p.head_dim));
    uint quads = p.head_dim / 4;
    uint qbase = (t * p.n_heads + kvh * group) * quads;

    // The queries' elements a lane takes, as `attention.metal` has them.
    float4 query[GROUP][ROUNDS];
    for (uint g = 0; g < GROUP; g++) {
        for (uint r = 0; r < ROUNDS; r++) {
            uint d = r * 32 + lane;
            query[g][r] = g < group && d < quads ? q[qbase + g * quads + d] * scale : float4(0.0f);
        }
    }
    uint head = (lane & 16 ? 4 : 0) + (lane & 8 ? 2 : 0) + (lane & 4 ? 1 : 0);
    // The elements of the head a thread sums the values of.
    uint lanes = min(32u, 1u << (31 - clz(THREADS / quads)));
    uint d = lid / lanes;
    uint vlane = lid % lanes;

    // What the chunks so far came to, for every head: the maximum the
    // exponentials are against, their sum, and the values they weigh.
    float most[GROUP];
    float total[GROUP];
    float4 acc[GROUP];
    for (uint g = 0; g < GROUP; g++) {
        most[g] = NONE;
        total[g] = 0.0f;
        acc[g] = float4(0.0f);
    }

    for (uint c = 0; c < chunks; c++) {
        uint start = c * CHUNK;
        // A SIMD group scores one position at a time.
        for (uint i = sid; i < CHUNK; i += nsg) {
            uint position = start + i < count ? place(blocks, p, t, at, start + i) : NOWHERE;
            float v[GROUP] = {};
            if (position != NOWHERE) {
                for (uint r = 0; r < ROUNDS; r++) {
                    uint e4 = r * 32 + lane;
                    if (e4 < quads) {
                        uint e = position * kv_dim + kv + 4 * e4;
                        float4 key = float4(k_quants[e / 4]) * float(k_scales[e / 32]);
                        for (uint g = 0; g < GROUP; g++) {
                            v[g] += dot(query[g][r], key);
                        }
                    }
                }
            }
            float a[4];
            for (uint k = 0; k < 4; k++) {
                bool hi = lane & 16;
                a[k] = (hi ? v[k + 4] : v[k]) + simd_shuffle_xor(hi ? v[k] : v[k + 4], 16);
            }
            float b[2];
            for (uint k = 0; k < 2; k++) {
                bool hi = lane & 8;
                b[k] = (hi ? a[k + 2] : a[k]) + simd_shuffle_xor(hi ? a[k] : a[k + 2], 8);
            }
            bool hi = lane & 4;
            float sum = (hi ? b[1] : b[0]) + simd_shuffle_xor(hi ? b[0] : b[1], 4);
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 1);
            if ((lane & 3) == 0 && head < group) {
                scores[head][i] = position != NOWHERE ? sum : NONE;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each head's maximum over the chunk, and its exponentials against
        // it: none for a position that is nowhere.
        for (uint g = 0; g < group; g++) {
            float s = lid < CHUNK ? scores[g][lid] : NONE;
            float sm = simd_max(s);
            if (lane == 0) {
                partial[sid][g] = sm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m[GROUP];
        float e[GROUP];
        for (uint g = 0; g < GROUP; g++) {
            m[g] = NONE;
            e[g] = 0.0f;
        }
        for (uint g = 0; g < group; g++) {
            for (uint i = 0; i < nsg; i++) {
                m[g] = max(m[g], partial[i][g]);
            }
            float s = lid < CHUNK ? scores[g][lid] : NONE;
            e[g] = s > 0.5f * NONE ? exp(s - m[g]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < GROUP; g++) {
            if (lid < CHUNK) {
                scores[g][lid] = e[g];
            }
            float sum = simd_sum(e[g]);
            if (lane == 0) {
                partial[sid][g] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The values the chunk's exponentials weigh, four elements of the
        // head to a thread, summed across the lanes that share them.
        float4 sums[GROUP];
        for (uint g = 0; g < GROUP; g++) {
            sums[g] = float4(0.0f);
        }
        if (d < quads) {
            for (uint i = vlane; i < CHUNK; i += lanes) {
                uint position = start + i < count ? place(blocks, p, t, at, start + i) : NOWHERE;
                if (position == NOWHERE) {
                    continue;
                }
                uint e4 = position * kv_dim + kv + 4 * d;
                float4 v = float4(v_quants[e4 / 4]) * float(v_scales[e4 / 32]);
                for (uint g = 0; g < GROUP; g++) {
                    sums[g] += scores[g][i] * v;
                }
            }
        }
        for (uint g = 0; g < GROUP; g++) {
            for (ushort s = 1; s < lanes; s <<= 1) {
                sums[g] += simd_shuffle_xor(sums[g], s);
            }
        }
        // The chunk joins the ones before it, both against the higher
        // maximum.
        for (uint g = 0; g < group; g++) {
            float chunk_total = 0.0f;
            for (uint i = 0; i < nsg; i++) {
                chunk_total += partial[i][g];
            }
            float higher = max(most[g], m[g]);
            float before = exp(most[g] - higher);
            float now = exp(m[g] - higher);
            total[g] = total[g] * before + chunk_total * now;
            acc[g] = acc[g] * before + sums[g] * now;
            most[g] = higher;
        }
        // The scores are the next chunk's to write.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (vlane != 0 || d >= quads) {
        return;
    }
    for (uint g = 0; g < group; g++) {
        uint h = kvh * group + g;
        device float4* dst = (device float4*)(out + (t * p.n_heads + h) * p.head_dim);
        dst[d] = acc[g] / total[g];
    }
}

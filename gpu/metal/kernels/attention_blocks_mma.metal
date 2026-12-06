// Causal attention over some of the positions of 8-bit caches, as
// `attention_blocks.metal` has it, on the GPU's matrix accelerators
// through Metal 4's tensor operations, as `attention_mma.metal` has
// attention over all of them: the positions come in blocks of `block`,
// and a token attends over the blocks listed in its row of `blocks`,
// `listed` of them, a negative one being none, and over the positions
// after the last block it ends or is past, as far as itself.
//
// The tokens of a batch attend over positions of their own, so a
// threadgroup takes one token's rows, its query heads of one key/value
// head, padded with rows of zeros to ROWS, over a chunk of `chunk` of the
// token's positions, in rounds of ROUND. The queries come packed by
// `pack_queries.metal`, half floats scaled for the softmax, ROWS rows to
// a token. A round is as in `attention_mma.metal`: the threads dequantize
// its keys into threadgroup memory, the accelerators multiply the queries
// into them, the threads mask the scores of the positions that are
// nowhere and take the exponentials of the rest against the rows' running
// maxima, and the accelerators add the exponentials' products with the
// round's values to the rows' weighted values. A token's chunks come out
// as partials for `attention_combine.metal`, or where there is one chunk,
// as the result.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Params {
    uint n_heads;
    uint head_dim;
    uint n_kv_heads;
    uint pos;
    // The first token of the dispatch, and how many it has.
    uint first;
    uint tokens;
    // Chunks a token's positions are taken in, and the positions of one.
    uint chunks;
    uint chunk;
    // Blocks listed for a token, and the positions of a block.
    uint listed;
    uint block;
};

#ifndef DIM
#define DIM 256
#endif
// Positions a round takes, rows a threadgroup takes, and its threads:
// eight to a row.
#ifndef ROUND
#define ROUND 16
#endif
#ifndef ROWS
#define ROWS 16
#endif
#ifndef THREADS
#define THREADS 128
#endif
constant uint PER_ROW = THREADS / ROWS;
// Half floats a position of the dequantized keys or values takes, and of
// a row of the exponentials, padded so that the threads writing different
// positions hit different banks.
constant uint STRIDE = DIM + 8;
constant uint PSTRIDE = ROUND + 8;
// No position.
constant uint NOWHERE = 0xffffffffu;

// The quads of four 8-bit keys or values a thread takes of a round's
// positions, with their blocks' scales: fetched into registers a round
// ahead, so that their latency hides behind the round's multiplies, and
// then dequantized into threadgroup memory as half floats.
constant uint QUADS = DIM / 4;
constant uint FETCHED = ROUND * QUADS / THREADS;

struct Fetched {
    char4 quads[FETCHED];
    half scales[FETCHED];
};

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

// Fetches the thread's quads of the round's positions, which are the
// token's from number `start` on: one that is nowhere is fetched as the
// token's own, which only masked scores meet.
static Fetched fetch(const device char4* quants, const device half* scales,
                     const device float* blocks, constant Params& p, uint t, uint at,
                     uint start, uint kv_dim, uint base, uint lid) {
    Fetched f;
    for (uint k = 0; k < FETCHED; k++) {
        uint i = lid + k * THREADS;
        uint position = place(blocks, p, t, at, start + i / QUADS);
        uint d = (i % QUADS) * 4;
        uint e = (position == NOWHERE ? at : position) * kv_dim + base + d;
        f.quads[k] = quants[e / 4];
        f.scales[k] = scales[e / 32];
    }
    return f;
}

// Dequantizes the thread's fetched quads into `kv`.
static void put(threadgroup half* kv, thread const Fetched& f, uint lid) {
    for (uint k = 0; k < FETCHED; k++) {
        uint i = lid + k * THREADS;
        uint p = i / QUADS;
        uint d = (i % QUADS) * 4;
        *(threadgroup half4*)(kv + p * STRIDE + d) = half4(float4(f.quads[k]) * float(f.scales[k]));
    }
}

kernel void attention_blocks_mma(
    device float* out [[buffer(0)]],
    device half* q [[buffer(1)]],
    const device char4* k_quants [[buffer(2)]],
    const device half* k_scales [[buffer(3)]],
    const device char4* v_quants [[buffer(4)]],
    const device half* v_scales [[buffer(5)]],
    device float* partials [[buffer(6)]],
    const device float* blocks [[buffer(7)]],
    constant Params& p [[buffer(8)]],
    uint2 wg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup half kv[ROUND * STRIDE];
    threadgroup float sm[ROWS * ROUND];
    threadgroup half pm[ROWS * PSTRIDE];
    // The factor each row's weighted values are rescaled by this round,
    // and at the end the sum of its exponentials.
    threadgroup float row_f[ROWS];
    threadgroup float row_l[ROWS];

    uint kvh = wg.y % p.n_kv_heads;
    uint c = wg.y / p.n_kv_heads;
    uint group = p.n_heads / p.n_kv_heads;
    uint kv_dim = p.n_kv_heads * DIM;
    uint base = kvh * DIM;
    uint t = p.first + wg.x;
    uint at = p.pos + t;
    uint r0 = wg.x * ROWS;
    // Every token's positions number the same: the listed blocks', and a
    // tail one short of a block. The chunk's are its share of them.
    uint count = p.listed * p.block + p.block - 1;
    uint start = c * p.chunk;
    uint end = min(start + p.chunk, count);

    // The thread's row and its positions of each round, and the row's
    // running maximum and sum, which its threads all keep.
    uint my = lid / PER_ROW;
    uint c0 = (lid % PER_ROW) * (ROUND / PER_ROW);
    float m = -1e30f;
    float l = 0.0f;

    // Scores: the queries (ROWS x DIM) by the keys (ROUND x DIM)
    // transposed; weighted values: the exponentials (ROWS x ROUND) by the
    // values (ROUND x DIM), summed over the rounds.
    constexpr auto qk_desc = matmul2d_descriptor(
        ROWS, ROUND, DIM, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        ROWS, DIM, ROUND, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<THREADS / 32>> qk;
    matmul2d<pv_desc, execution_simdgroups<THREADS / 32>> pv;
    // The head's queries, ROWS rows to a token of the dispatch: the rows
    // past the token's heads are zeros, and their results are not kept.
    uint padded = p.tokens * ROWS;
    auto qa = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        q + kvh * padded * DIM, dextents<int32_t, 2>(DIM, padded));
    auto qs = qa.slice<DIM, ROWS>(0, r0);
    auto ks = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        kv, dextents<int32_t, 2>(DIM, ROUND), array<int32_t, 2>{1, int32_t(STRIDE)});
    auto vs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        kv, dextents<int32_t, 2>(DIM, ROUND), array<int32_t, 2>{1, int32_t(STRIDE)});
    auto ss = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        sm, dextents<int32_t, 2>(ROUND, ROWS));
    auto ps = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        pm, dextents<int32_t, 2>(ROUND, ROWS), array<int32_t, 2>{1, int32_t(PSTRIDE)});
    auto st = qk.get_destination_cooperative_tensor<decltype(qs), decltype(ks), float>();
    auto ot = pv.get_destination_cooperative_tensor<decltype(ps), decltype(vs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ot.get_capacity(); i++) {
        if (ot.is_valid_element(i)) {
            ot[i] = 0.0f;
        }
    }

    // The round's keys are fetched during the round before, and its values
    // during its scores.
    Fetched keys = fetch(k_quants, k_scales, blocks, p, t, at, start, kv_dim, base, lid);
    for (uint r = start; r < end; r += ROUND) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        put(kv, keys, lid);
        Fetched values = fetch(v_quants, v_scales, blocks, p, t, at, r, kv_dim, base, lid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk.run(qs, ks, st);
        st.store(ss);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The thread's positions of its row, masked where they are
        // nowhere, against the row's new maximum.
        float sv[ROUND / PER_ROW];
        bool valid[ROUND / PER_ROW];
        float mx = -1e30f;
        for (uint i = 0; i < ROUND / PER_ROW; i++) {
            uint j = r + c0 + i;
            valid[i] = j < end && place(blocks, p, t, at, j) != NOWHERE;
            sv[i] = valid[i] ? sm[my * ROUND + c0 + i] : -1e30f;
            mx = max(mx, sv[i]);
        }
        for (ushort s = 1; s < PER_ROW; s <<= 1) {
            mx = max(mx, simd_shuffle_xor(mx, s));
        }
        float m_new = max(m, mx);
        float factor = exp(m - m_new);
        float sum = 0.0f;
        for (uint i = 0; i < ROUND / PER_ROW; i++) {
            float e = valid[i] ? exp(sv[i] - m_new) : 0.0f;
            sum += e;
            pm[my * PSTRIDE + c0 + i] = half(e);
        }
        for (ushort s = 1; s < PER_ROW; s <<= 1) {
            sum += simd_shuffle_xor(sum, s);
        }
        l = l * factor + sum;
        m = m_new;
        if (lid % PER_ROW == 0) {
            row_f[my] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // What the rows have summed, rescaled to the new maxima.
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ot.get_capacity(); i++) {
            if (ot.is_valid_element(i)) {
                ot[i] *= row_f[ot.get_multidimensional_index(i)[1]];
            }
        }
        put(kv, values, lid);
        if (r + ROUND < end) {
            keys = fetch(k_quants, k_scales, blocks, p, t, at, r + ROUND, kv_dim, base, lid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pv.run(ps, vs, ot);
    }
    if (lid % PER_ROW == 0) {
        row_l[my] = l;
        row_f[my] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The rows' weighted values, divided by the exponentials' sums where
    // this is the only chunk, and otherwise as partials for
    // `attention_combine.metal` with the row's maximum and sum.
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ot.get_capacity(); i++) {
        if (ot.is_valid_element(i)) {
            auto ids = ot.get_multidimensional_index(i);
            uint rr = ids[1];
            uint d = ids[0];
            if (rr < group) {
                uint h = kvh * group + rr;
                if (p.chunks == 1) {
                    out[(t * p.n_heads + h) * DIM + d] = ot[i] / row_l[rr];
                } else {
                    uint pb = ((wg.x * p.n_heads + h) * p.chunks + c) * (DIM + 2);
                    if (d == 0) {
                        partials[pb] = row_f[rr];
                        partials[pb + 1] = row_l[rr];
                    }
                    partials[pb + 2 + d] = ot[i];
                }
            }
        }
    }
}

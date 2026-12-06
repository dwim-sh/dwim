// The experts' matrix multiplication for a batch over weights packed as a
// file has them, as tiled matrix products on the GPU's matrix
// accelerators: what `expert_matmul_mma.metal` does for NVFP4 and Q8_0,
// for llama.cpp's Q4_K, Q5_K and Q6_K, as BITS says, laid out as
// `quant.rs` says. `expert_matmul_packed.metal` multiplies each pair of a
// token and one of its experts apart, which reads an expert's matrix once
// for every token that goes through it, and a batch through it is bound by
// that reading. Here a threadgroup takes 64 rows of an expert's matrix for
// a tile of the expert's pairs, unpacks them once, 128 columns at a time,
// and multiplies the tile's inputs into them.
//
// A step's 128 columns are half a block of 256 weights, and each of a
// row's two threads unpacks 64 of them. In Q4_K and Q5_K those are two of
// the block's eight groups of 32, which share 32 bytes of low bits, one
// group in the low nibbles and the next in the high ones. In Q6_K they are
// two of the half's four groups of 32, which read the same nibble of the
// half's 64 low bytes and two bits each of its 32 high ones. The blocks
// are 144, 176 and 210 bytes, and the weights start wherever in their
// buffer the file has them, so the words are read unaligned.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Params {
    uint rows;
    uint cols;
    // The inputs' rows with the padding past the last tile.
    uint padded;
    // Where the weights start in their buffer, in bytes: past its start
    // where the buffer is the pages of a mapped file they are in.
    uint offset;
};

#ifndef BITS
#define BITS 4
#endif

// Rows and pairs of a tile, and the columns a step takes.
constant uint ROWS = 64;
#ifndef TOKENS
#define TOKENS 16
#endif
constant uint COLS = 128;
constant uint THREADS = 128;
// Half floats a row of the unpacked weights takes, padded so that the
// threads writing the same columns of different rows hit different banks.
constant uint STRIDE = 132;
// Threads that unpack a row, and the weights of a step each takes.
constant uint PER_ROW = THREADS / ROWS;
constant uint UNIT = COLS / PER_ROW;

// The `n` 32-bit words from byte `at` of the weights on, which need not be
// aligned: each is put together from the two words it lies across.
static void words_at(const device uint* w, ulong at, thread uint* out, uint n) {
    ulong i = at >> 2;
    uint shift = uint(at & 3) * 8;
    if (shift == 0) {
        for (uint k = 0; k < n; k++) {
            out[k] = w[i + k];
        }
        return;
    }
    uint low = w[i];
    for (uint k = 0; k < n; k++) {
        uint high = w[i + k + 1];
        out[k] = (low >> shift) | (high << (32 - shift));
        low = high;
    }
}

// The four bytes of a word as floats, in memory order.
static float4 bytes(uint word) {
    return float4(as_type<uchar4>(word));
}

#if BITS == 6

constant uint BYTES = 210;

// A thread's weights for a step, a half of a block: the half's 64 low
// bytes and 32 high ones, the thread's four scales, and the block's.
struct Fetch {
    uint low[16];
    uint high[8];
    uint scales;
    float d;
};

// The thread's weights of the half `half_` of the block at byte `block`,
// of which the thread takes the first two groups of 32 or the last two,
// as `share` says.
static Fetch fetch(const device uint* w, ulong block, uint half_, uint share) {
    Fetch f;
    words_at(w, block + half_ * 64, f.low, 16);
    words_at(w, block + 128 + half_ * 32, f.high, 8);
    words_at(w, block + 192 + half_ * 8 + share * 4, &f.scales, 1);
    // The block's last two bytes, read with the two before them: a word
    // from them on would reach past the block.
    uint tail;
    words_at(w, block + 206, &tail, 1);
    f.d = float(as_type<half>(ushort(tail >> 16)));
    return f;
}

// Unpacks the thread's weights into its part of its row, scaled: group
// `j` of the thread's two has its low four bits in the thread's nibble of
// low bytes `32 j` on, its high two in bits `2j` on of the thread's nibble
// of the high bytes, and a scale for its first sixteen and one for its
// last.
static void unpack(thread const Fetch& f, float scale, uint share, threadgroup half* mine) {
    for (uint j = 0; j < 2; j++) {
        for (uint v = 0; v < 8; v++) {
            uint low = (f.low[j * 8 + v] >> (4 * share)) & 0x0f0f0f0fu;
            uint high = (f.high[v] >> (4 * share + 2 * j)) & 0x03030303u;
            int by = int(as_type<char4>(f.scales)[2 * j + v / 4]);
            float d = f.d * float(by) * scale;
            float4 q = bytes(low | (high << 4)) - 32.0f;
            *(threadgroup half4*)(mine + 32 * j + 4 * v) = half4(q * d);
        }
    }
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

// A thread's weights for a step: the block's sixteen bytes of scales, the
// 32 bytes of low bits its two groups share, and in Q5_K the block's 32
// bytes of fifth bits; and the first of its two groups.
struct Fetch {
    uint head[4];
    uint low[8];
#if BITS == 5
    uint high[8];
#endif
    uint g;
};

static Fetch fetch(const device uint* w, ulong block, uint half_, uint share) {
    Fetch f;
    uint pair = half_ * 2 + share;
    words_at(w, block, f.head, 4);
    words_at(w, block + QUANTS + pair * 32, f.low, 8);
#if BITS == 5
    words_at(w, block + 16, f.high, 8);
#endif
    f.g = pair * 2;
    return f;
}

// Byte `i` of a block's first sixteen.
static uint head_byte(thread const Fetch& f, uint i) {
    return (f.head[i / 4] >> (8 * (i % 4))) & 0xffu;
}

// The scale and the minimum of group g, out of the twelve bytes of them
// after a block's first four: the first four groups' are the low six bits
// of bytes `g` and `g + 4`, and the last four's have their low four bits
// in the nibbles of byte `g + 4` and their high two in the top of bytes
// `g - 4` and `g`.
static float2 scale_min(thread const Fetch& f, uint g) {
    if (g < 4) {
        return float2(float(head_byte(f, 4 + g) & 63u), float(head_byte(f, 8 + g) & 63u));
    }
    uint both = head_byte(f, 8 + g);
    uint scale = (both & 0xfu) | ((head_byte(f, g) >> 6) << 4);
    uint minimum = (both >> 4) | ((head_byte(f, 4 + g) >> 6) << 4);
    return float2(float(scale), float(minimum));
}

// Unpacks the thread's weights into its part of its row, scaled: the
// first of its two groups is the low nibbles of its bytes and the second
// the high ones, and in Q5_K weight `l` of group `g` has its fifth bit in
// bit `g` of high byte `l`. A weight is its group's scale times its bits,
// less the group's minimum.
static void unpack(thread const Fetch& f, float scale, uint share, threadgroup half* mine) {
    float d = float(as_type<half>(ushort(f.head[0] & 0xffffu))) * scale;
    float dmin = float(as_type<half>(ushort(f.head[0] >> 16))) * scale;
    for (uint j = 0; j < 2; j++) {
        float2 sm = scale_min(f, f.g + j);
        float by = d * sm.x;
        float less = dmin * sm.y;
        for (uint v = 0; v < 8; v++) {
            uint q = (f.low[v] >> (4 * j)) & 0x0f0f0f0fu;
#if BITS == 5
            q |= ((f.high[v] >> (f.g + j)) & 0x01010101u) << 4;
#endif
            *(threadgroup half4*)(mine + 32 * j + 4 * v) = half4(bytes(q) * by - less);
        }
    }
}

#endif

kernel void expert_matmul_packed_mma(
    device float* out [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    device half* x [[buffer(2)]],
    const device uint* tiles [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    constant Params& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup half wt[ROWS * STRIDE];

    // The tile: its expert, its first pair in the order of the tiles, and
    // how many pairs it has.
    uint expert = tiles[3 * group.y];
    uint t0 = tiles[3 * group.y + 1];
    uint count = tiles[3 * group.y + 2];
    float by = scale[expert];

    uint r0 = group.x * ROWS;
    uint steps = p.cols / COLS;
    // The row the thread unpacks, clamped into the expert's matrix, and
    // its share of the row. A row past the end gives results that are not
    // kept.
    uint row = lid / PER_ROW;
    uint share = lid % PER_ROW;
    ulong wrow = ulong(expert) * p.rows + min(r0 + row, p.rows - 1);
    // Where the row's first block starts, in bytes: a step is half a block.
    ulong first = p.offset + wrow * (p.cols / 256) * BYTES;
    threadgroup half* mine = wt + row * STRIDE + share * UNIT;

    // The inputs by pair, padded past the last tile; the weights by row;
    // and the results by pair, up to the tile's last, so that the pairs
    // of the tiles after it are cut off.
    auto xs = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x, dextents<int32_t, 2>(p.cols, p.padded));
    auto ws = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        wt, dextents<int32_t, 2>(COLS, ROWS), array<int32_t, 2>{1, int32_t(STRIDE)});
    auto results = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(p.rows, t0 + count));
    constexpr auto desc = matmul2d_descriptor(
        TOKENS, ROWS, COLS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<THREADS / 32>> op;
    using Xs = decltype(xs.slice<COLS, TOKENS>(0, 0));
    auto acc = op.get_destination_cooperative_tensor<Xs, decltype(ws), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); i++) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    Fetch f = fetch(w, first, 0, share);
    for (uint s = 0; s < steps; s++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack(f, by, share, mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1 < steps) {
            f = fetch(w, first + ((s + 1) / 2) * BYTES, (s + 1) % 2, share);
        }
        auto xb = xs.slice<COLS, TOKENS>(s * COLS, t0);
        op.run(xb, ws, acc);
    }
    auto tile = results.slice(r0, t0);
    acc.store(tile);
}

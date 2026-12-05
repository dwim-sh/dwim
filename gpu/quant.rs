//! Weights quantized as llama.cpp's `Q4_0` and `Q8_0` types are: blocks of
//! 32 values sharing one f16 scale, each value a 4-bit or an 8-bit integer
//! multiple of it. The devices keep a matrix's quants and its scales apart,
//! each row-major, so that a block's quants are whole 32-bit words (four
//! for `Q4_0`, eight for `Q8_0`) and its scale is half a word, rather than
//! llama.cpp's interleaving of an 18- or 34-byte block that leaves most of
//! them unaligned.
//!
//! A `Q4_0` block's 16 bytes hold element `j` in the low nibble of byte `j`
//! and element `j + 16` in its high nibble, each as a value from 0 to 15
//! that stands for 8 less; a `Q8_0` block's 32 bytes hold its elements in
//! order as signed integers.
//!
//! Weights in NVFP4, the format some models are trained in, are 4-bit
//! floats in blocks of 16 sharing an 8-bit scale: each weight a sign, two
//! bits of exponent and one of mantissa, which come to 0, 0.5, 1, 1.5, 2,
//! 3, 4 or 6 either way, and the scale an unsigned float of four bits of
//! exponent and three of mantissa. A block's 8 bytes hold element `j` in
//! the low nibble of byte `j` and element `j + 8` in its high nibble, and
//! the devices keep the quants and the scales apart here too.
//!
//! Weights in llama.cpp's `Q4_K`, `Q5_K` and `Q6_K` types are kept packed
//! as a file has them, a [`Packing`] each, where a device takes them so:
//! blocks of 256 weights, in 144, 176 and 210 bytes. A `Q4_K` or `Q5_K`
//! block is eight groups of 32 weights with a 6-bit scale and a 6-bit
//! minimum each, which two f16s scale for the block: a weight is its
//! group's scale times its 4 or 5 bits, less the group's minimum. The
//! block's bytes are the two f16s, twelve bytes of scales and minimums,
//! for `Q5_K` the fifth bit of each weight in 32 bytes, and then the low
//! four bits of each. A `Q6_K` block is sixteen groups of 16 with an 8-bit
//! scale each, which one f16 scales: the low four bits of each weight,
//! the high two of each packed four to a byte, the scales, and the f16.

use crate::gpu::{
    CACHE_BLOCK,
    float::{from_f16, to_f16},
};

/// Weights per block.
pub const BLOCK: usize = 32;

/// Blocks in a row of `cols` weights.
pub fn blocks(cols: usize) -> usize {
    assert!(
        cols.is_multiple_of(BLOCK),
        "rows must be a whole number of blocks"
    );
    cols / BLOCK
}

/// Quantizes a row of weights to `Q8_0`: each block's scale is its largest
/// magnitude over 127, and each weight the nearest multiple of it, as
/// [`quantize`] does for the caches.
pub fn quantize_q8_0_row(x: &[f32], scales: &mut [u16], quants: &mut [i8]) {
    assert_eq!(scales.len(), blocks(x.len()));
    assert_eq!(quants.len(), x.len());
    for ((block, scale), quants) in x
        .chunks_exact(BLOCK)
        .zip(scales)
        .zip(quants.chunks_exact_mut(BLOCK))
    {
        let (bits, q) = quantize(block);
        *scale = bits;
        quants.copy_from_slice(&q);
    }
}

/// Reconstructs a row of `Q8_0` weights.
pub fn dequantize_q8_0_row(scales: &[u16], quants: &[i8], out: &mut [f32]) {
    assert_eq!(scales.len(), blocks(out.len()));
    assert_eq!(quants.len(), out.len());
    for ((&scale, quants), out) in scales
        .iter()
        .zip(quants.chunks_exact(BLOCK))
        .zip(out.chunks_exact_mut(BLOCK))
    {
        let d = from_f16(scale);
        for (o, &q) in out.iter_mut().zip(quants) {
            *o = q as f32 * d;
        }
    }
}

/// Dot product of a row of `Q8_0` weights with activations.
pub fn dot_q8_0(scales: &[u16], quants: &[i8], x: &[f32]) -> f32 {
    assert_eq!(scales.len(), blocks(x.len()));
    assert_eq!(quants.len(), x.len());
    let mut acc = 0.0;
    for ((&scale, quants), x) in scales
        .iter()
        .zip(quants.chunks_exact(BLOCK))
        .zip(x.chunks_exact(BLOCK))
    {
        let mut sum = [0.0f32; 8];
        for (q, x) in quants.chunks_exact(8).zip(x.chunks_exact(8)) {
            for i in 0..8 {
                sum[i] += q[i] as f32 * x[i];
            }
        }
        acc += from_f16(scale) * sum.iter().sum::<f32>();
    }
    acc
}

/// Quantizes a row of weights to `Q4_0` as llama.cpp does: each block's
/// scale is the weight of largest magnitude, sign and all, over -8, so that
/// weight comes out as exactly -8 times the scale, and each weight rounds to
/// the nearest multiple of it from -8 to 7.
pub fn quantize_q4_0_row(x: &[f32], scales: &mut [u16], quants: &mut [u8]) {
    assert_eq!(scales.len(), blocks(x.len()));
    assert_eq!(quants.len(), x.len() / 2);
    for ((block, scale), quants) in x
        .chunks_exact(BLOCK)
        .zip(scales)
        .zip(quants.chunks_exact_mut(BLOCK / 2))
    {
        let max = block
            .iter()
            .fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        *scale = to_f16(d);
        for (j, q) in quants.iter_mut().enumerate() {
            let lo = (block[j] * id + 8.5).clamp(0.0, 15.0) as u8;
            let hi = (block[j + BLOCK / 2] * id + 8.5).clamp(0.0, 15.0) as u8;
            *q = lo | (hi << 4);
        }
    }
}

/// Reconstructs a row of `Q4_0` weights.
pub fn dequantize_q4_0_row(scales: &[u16], quants: &[u8], out: &mut [f32]) {
    assert_eq!(scales.len(), blocks(out.len()));
    assert_eq!(quants.len(), out.len() / 2);
    for ((&scale, quants), out) in scales
        .iter()
        .zip(quants.chunks_exact(BLOCK / 2))
        .zip(out.chunks_exact_mut(BLOCK))
    {
        let d = from_f16(scale);
        for (j, &q) in quants.iter().enumerate() {
            out[j] = ((q & 0xf) as f32 - 8.0) * d;
            out[j + BLOCK / 2] = ((q >> 4) as f32 - 8.0) * d;
        }
    }
}

/// Dot product of a row of `Q4_0` weights with activations.
pub fn dot_q4_0(scales: &[u16], quants: &[u8], x: &[f32]) -> f32 {
    assert_eq!(scales.len(), blocks(x.len()));
    assert_eq!(quants.len(), x.len() / 2);
    let mut acc = 0.0;
    for ((&scale, quants), x) in scales
        .iter()
        .zip(quants.chunks_exact(BLOCK / 2))
        .zip(x.chunks_exact(BLOCK))
    {
        let (lo, hi) = x.split_at(BLOCK / 2);
        let mut sum = [0.0f32; 8];
        for ((q, lo), hi) in quants
            .chunks_exact(8)
            .zip(lo.chunks_exact(8))
            .zip(hi.chunks_exact(8))
        {
            for i in 0..8 {
                sum[i] += ((q[i] & 0xf) as f32 - 8.0) * lo[i] + ((q[i] >> 4) as f32 - 8.0) * hi[i];
            }
        }
        acc += from_f16(scale) * sum.iter().sum::<f32>();
    }
    acc
}

/// Weights per NVFP4 block.
pub const NVFP4_BLOCK: usize = 16;

/// What the sixteen values of an NVFP4 weight stand for, doubled: the
/// scale is halved to match, so that the values are whole numbers.
pub const NVFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The scale of an NVFP4 block from its bits, halved, as
/// [`NVFP4_VALUES`] are doubled: an unsigned float of four bits of
/// exponent, biased by 7, over three of mantissa. Zero and the bits of a
/// NaN scale a block to nothing, as llama.cpp reads them.
pub fn nvfp4_scale(bits: u8) -> f32 {
    if bits == 0 || bits == 0x7f {
        return 0.0;
    }
    let (exp, mantissa) = ((bits >> 3) & 0xf, (bits & 7) as f32);
    let raw = if exp == 0 {
        mantissa * 2.0f32.powi(-9)
    } else {
        (1.0 + mantissa / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    raw * 0.5
}

/// Reconstructs a row of NVFP4 weights.
pub fn dequantize_nvfp4_row(scales: &[u8], quants: &[u8], out: &mut [f32]) {
    assert_eq!(scales.len() * NVFP4_BLOCK, out.len());
    assert_eq!(quants.len(), out.len() / 2);
    for ((&scale, quants), out) in scales
        .iter()
        .zip(quants.chunks_exact(NVFP4_BLOCK / 2))
        .zip(out.chunks_exact_mut(NVFP4_BLOCK))
    {
        let d = nvfp4_scale(scale);
        for (j, &q) in quants.iter().enumerate() {
            out[j] = NVFP4_VALUES[(q & 0xf) as usize] as f32 * d;
            out[j + NVFP4_BLOCK / 2] = NVFP4_VALUES[(q >> 4) as usize] as f32 * d;
        }
    }
}

/// Dot product of a row of NVFP4 weights with activations.
pub fn dot_nvfp4(scales: &[u8], quants: &[u8], x: &[f32]) -> f32 {
    assert_eq!(scales.len() * NVFP4_BLOCK, x.len());
    assert_eq!(quants.len(), x.len() / 2);
    let mut acc = 0.0;
    for ((&scale, q), x) in scales
        .iter()
        .zip(quants.chunks_exact(NVFP4_BLOCK / 2))
        .zip(x.chunks_exact(NVFP4_BLOCK))
    {
        let (lo, hi) = x.split_at(NVFP4_BLOCK / 2);
        let mut sum = [0.0f32; 8];
        for i in 0..8 {
            sum[i] = NVFP4_VALUES[(q[i] & 0xf) as usize] as f32 * lo[i]
                + NVFP4_VALUES[(q[i] >> 4) as usize] as f32 * hi[i];
        }
        acc += nvfp4_scale(scale) * sum.iter().sum::<f32>();
    }
    acc
}

/// Weights per block of the packed formats.
pub const K_BLOCK: usize = 256;

/// How a matrix kept as a file has it is packed: llama.cpp's `Q4_K`,
/// `Q5_K` or `Q6_K`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packing {
    Q4K,
    Q5K,
    Q6K,
}

impl Packing {
    /// Bytes of a block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Packing::Q4K => 144,
            Packing::Q5K => 176,
            Packing::Q6K => 210,
        }
    }

    /// Bytes of a row of `cols` weights, which is whole blocks.
    pub fn row_bytes(self, cols: usize) -> usize {
        assert!(
            cols.is_multiple_of(K_BLOCK),
            "rows must be a whole number of blocks"
        );
        cols / K_BLOCK * self.block_bytes()
    }
}

/// Reconstructs a row of packed weights.
pub fn dequantize_packed_row(packing: Packing, row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), packing.row_bytes(out.len()));
    for (block, out) in row
        .chunks_exact(packing.block_bytes())
        .zip(out.chunks_exact_mut(K_BLOCK))
    {
        match packing {
            Packing::Q4K => dequantize_q4_k_block(block, out),
            Packing::Q5K => dequantize_q5_k_block(block, out),
            Packing::Q6K => dequantize_q6_k_block(block, out),
        }
    }
}

/// Dot product of a row of packed weights with activations.
pub fn dot_packed(packing: Packing, row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(row.len(), packing.row_bytes(x.len()));
    let mut weights = [0.0f32; K_BLOCK];
    let mut acc = 0.0;
    for (block, x) in row
        .chunks_exact(packing.block_bytes())
        .zip(x.chunks_exact(K_BLOCK))
    {
        dequantize_packed_row(packing, block, &mut weights);
        let mut sum = [0.0f32; 8];
        for (w, x) in weights.chunks_exact(8).zip(x.chunks_exact(8)) {
            for i in 0..8 {
                sum[i] += w[i] * x[i];
            }
        }
        acc += sum.iter().sum::<f32>();
    }
    acc
}

/// Reconstructs a block of `Q4_K` weights, as llama.cpp's
/// `dequantize_row_q4_K` does: group `g` of a block's eight has the low
/// nibbles of quant bytes `32 (g / 2)` on if `g` is even, and their high
/// nibbles if it is odd.
fn dequantize_q4_k_block(block: &[u8], out: &mut [f32]) {
    let (d, min) = (f16_at(block, 0), f16_at(block, 2));
    let (scales, quants) = block[4..].split_at(K_SCALES);
    for (g, out) in out.chunks_exact_mut(32).enumerate() {
        let (scale, minimum) = k_scale_min(scales, g);
        let (d, min) = (d * scale as f32, min * minimum as f32);
        let quants = &quants[32 * (g / 2)..][..32];
        for (o, &q) in out.iter_mut().zip(quants) {
            *o = d * (q >> (4 * (g % 2)) & 0xf) as f32 - min;
        }
    }
}

/// Reconstructs a block of `Q5_K` weights, as llama.cpp's
/// `dequantize_row_q5_K` does: the groups' low four bits are laid out as
/// `Q4_K` has them, and weight `l` of group `g` has its fifth in bit `g`
/// of high byte `l`.
fn dequantize_q5_k_block(block: &[u8], out: &mut [f32]) {
    let (d, min) = (f16_at(block, 0), f16_at(block, 2));
    let (scales, rest) = block[4..].split_at(K_SCALES);
    let (high, quants) = rest.split_at(32);
    for (g, out) in out.chunks_exact_mut(32).enumerate() {
        let (scale, minimum) = k_scale_min(scales, g);
        let (d, min) = (d * scale as f32, min * minimum as f32);
        let quants = &quants[32 * (g / 2)..][..32];
        for (l, (o, &q)) in out.iter_mut().zip(quants).enumerate() {
            let q = (q >> (4 * (g % 2)) & 0xf) | (high[l] >> g & 1) << 4;
            *o = d * q as f32 - min;
        }
    }
}

/// Reconstructs a block of `Q6_K` weights, as llama.cpp's
/// `dequantize_row_q6_K` does: each half of a block's 128 weights has its
/// low bits in 64 bytes and its high bits in 32, and the 32 weights
/// `l + 32k` of the half, for `k` from 0 to 3, come from nibble `k / 2` of
/// low byte `l + 32 (k % 2)` and bits `2k` and `2k + 1` of high byte `l`,
/// with scale `2k + l / 16` of the half's eight.
fn dequantize_q6_k_block(block: &[u8], out: &mut [f32]) {
    let (ql, rest) = block.split_at(128);
    let (qh, rest) = rest.split_at(64);
    let (scales, d) = rest.split_at(16);
    let d = f16_at(d, 0);
    for half in 0..2 {
        let ql = &ql[half * 64..][..64];
        let qh = &qh[half * 32..][..32];
        let scales = &scales[half * 8..][..8];
        let out = &mut out[half * 128..][..128];
        for l in 0..32 {
            for k in 0..4 {
                let low = ql[l + 32 * (k % 2)] >> (4 * (k / 2)) & 0xf;
                let high = qh[l] >> (2 * k) & 3;
                let q = (low | high << 4) as i32 - 32;
                out[l + 32 * k] = d * scales[2 * k + l / 16] as i8 as f32 * q as f32;
            }
        }
    }
}

/// Bytes of a `Q4_K` or `Q5_K` block's scales and minimums.
const K_SCALES: usize = 12;

/// The 6-bit scale and minimum of group `g` of a `Q4_K` or `Q5_K` block,
/// out of its twelve bytes of them, as llama.cpp's `get_scale_min_k4`
/// reads them: the first four groups' are the low six bits of bytes `g`
/// and `g + 4`, and the last four's have their low four bits in the
/// nibbles of byte `g + 4` and their high two in the top of bytes `g - 4`
/// and `g`.
pub fn k_scale_min(scales: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (scales[g] & 63, scales[g + 4] & 63)
    } else {
        (
            (scales[g + 4] & 0xf) | (scales[g - 4] >> 6) << 4,
            (scales[g + 4] >> 4) | (scales[g] >> 6) << 4,
        )
    }
}

/// The f16 at byte `at` of a block.
fn f16_at(bytes: &[u8], at: usize) -> f32 {
    from_f16(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// Quantizes a block of [`CACHE_BLOCK`] activations as caches hold them: the
/// scale is the largest magnitude over 127 rounded to f16, and each
/// activation the nearest multiple of it, ties away from zero. Returns the
/// scale's bits and the multiples. Every device gets the same bits: the
/// multiples are settled by comparing with the midpoints between them,
/// which are exact in f32, so a division that is not correctly rounded, as
/// on a GPU, does not change them.
pub fn quantize(block: &[f32]) -> (u16, [i8; CACHE_BLOCK]) {
    assert_eq!(block.len(), CACHE_BLOCK);
    let amax = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let bits = to_f16(amax * (1.0 / 127.0));
    let d = from_f16(bits);
    let mut q = [0; CACHE_BLOCK];
    if d > 0.0 {
        for (q, &x) in q.iter_mut().zip(block) {
            let a = x.abs();
            let mut n = (a / d).round().min(128.0);
            if a >= (n + 0.5) * d {
                n += 1.0;
            } else if n > 0.0 && a < (n - 0.5) * d {
                n -= 1.0;
            }
            *q = (n.min(127.0) as i8) * if x < 0.0 { -1 } else { 1 };
        }
    }
    (bits, q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn q8_0_round_trips_within_a_step() {
        let x = row(256, 1);
        let (mut scales, mut quants) = (vec![0; 8], vec![0; 256]);
        quantize_q8_0_row(&x, &mut scales, &mut quants);
        let mut back = vec![0.0; 256];
        dequantize_q8_0_row(&scales, &quants, &mut back);
        for (block, back) in x.chunks_exact(BLOCK).zip(back.chunks_exact(BLOCK)) {
            let step = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            for (a, b) in block.iter().zip(back) {
                assert!((a - b).abs() <= step * 0.51, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn q4_0_puts_the_largest_weight_at_minus_eight() {
        let mut x = vec![0.0f32; BLOCK];
        x[5] = -0.5;
        x[20] = 0.25;
        x[31] = 0.125;
        let (mut scales, mut quants) = (vec![0; 1], vec![0; 16]);
        quantize_q4_0_row(&x, &mut scales, &mut quants);
        // The scale is 0.0625: -0.5 is -8 of it, 0.25 is 4, 0.125 is 2.
        assert_eq!(from_f16(scales[0]), 0.0625);
        assert_eq!(quants[5] & 0xf, 0);
        assert_eq!(quants[4] >> 4, 12);
        assert_eq!(quants[15] >> 4, 10);
        assert_eq!(quants[0], 0x88);
        let mut back = vec![0.0; BLOCK];
        dequantize_q4_0_row(&scales, &quants, &mut back);
        assert_eq!(back, x);
    }

    #[test]
    fn nvfp4_reads_values_and_scales_as_llama_cpp_does() {
        // A scale of exponent 8 and mantissa 0 is 2, halved; one of
        // exponent 0 is a multiple of 2^-9; NaN bits scale to nothing.
        assert_eq!(nvfp4_scale(8 << 3), 1.0);
        assert_eq!(nvfp4_scale((7 << 3) | 4), 0.75);
        assert_eq!(nvfp4_scale(3), 3.0 / 1024.0);
        assert_eq!(nvfp4_scale(0x7f), 0.0);
        // Byte j holds element j low and element j + 8 high: 0x1f is the
        // value 15, which is -6, under the value 1, which is 0.5.
        let mut quants = [0u8; 8];
        quants[0] = 0x1f;
        quants[7] = 0x70;
        let mut out = [0.0; 16];
        dequantize_nvfp4_row(&[8 << 3], &quants, &mut out);
        assert_eq!((out[0], out[8], out[15]), (-12.0, 1.0, 12.0));
        let x: Vec<f32> = (0..16).map(|i| i as f32).collect();
        assert_eq!(dot_nvfp4(&[8 << 3], &quants, &x), 8.0 + 15.0 * 12.0);
    }

    #[test]
    fn packed_dots_match_dequantized() {
        // Any bytes are blocks; the f16s that scale them are set small.
        let x = row(512, 5);
        for (packing, scales) in [
            (Packing::Q4K, [0, 2]),
            (Packing::Q5K, [0, 2]),
            (Packing::Q6K, [208, 208]),
        ] {
            let mut bytes: Vec<u8> = row(packing.row_bytes(512), 6)
                .iter()
                .map(|v| ((v + 1.0) * 127.0) as u8)
                .collect();
            for block in bytes.chunks_exact_mut(packing.block_bytes()) {
                for at in scales {
                    block[at..at + 2].copy_from_slice(&to_f16(0.002).to_le_bytes());
                }
            }
            let mut back = vec![0.0; 512];
            dequantize_packed_row(packing, &bytes, &mut back);
            assert!(back.iter().any(|&w| w != 0.0));
            let want: f32 = back.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = dot_packed(packing, &bytes, &x);
            assert!((got - want).abs() < 1e-3, "{packing:?}: {got} vs {want}");
        }
    }

    #[test]
    fn dots_match_dequantized() {
        for cols in [32, 1024, 5120] {
            let w = row(cols, 2);
            let x = row(cols, 3);
            let mut back = vec![0.0; cols];

            let (mut scales, mut quants) = (vec![0; cols / BLOCK], vec![0; cols]);
            quantize_q8_0_row(&w, &mut scales, &mut quants);
            dequantize_q8_0_row(&scales, &quants, &mut back);
            let want: f32 = back.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!(
                (dot_q8_0(&scales, &quants, &x) - want).abs() < 1e-4 * cols as f32,
                "q8_0 cols {cols}"
            );

            let (mut scales, mut quants) = (vec![0; cols / BLOCK], vec![0; cols / 2]);
            quantize_q4_0_row(&w, &mut scales, &mut quants);
            dequantize_q4_0_row(&scales, &quants, &mut back);
            let want: f32 = back.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!(
                (dot_q4_0(&scales, &quants, &x) - want).abs() < 1e-4 * cols as f32,
                "q4_0 cols {cols}"
            );
        }
    }
}

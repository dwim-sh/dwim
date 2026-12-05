//! The block formats llama.cpp's quantizations ship in, as the file lays
//! them out, read into the formats the devices take. `Q4_0` and `Q8_0`
//! blocks are an f16 scale then their quants, 18 and 34 bytes; the devices
//! keep the same quants and scales apart, as `quant.rs` says. `Q4_1` blocks
//! add an f16 minimum after the scale, 20 bytes, and `Q6_K` blocks hold 256
//! weights in 210 bytes: the low four bits of each, the high two bits of
//! each packed four to a byte, sixteen 8-bit scales for sixteen weights
//! each, and an f16 scale for the block. The last two are not given to a
//! device: their weights are reconstructed and quantized again as `Q8_0`,
//! which keeps them to within a 254th of each block's largest magnitude,
//! finer than either format's own steps. NVFP4 blocks hold 64 weights in
//! 36 bytes: four 8-bit scales, one for sixteen weights each, then each
//! sixteen's 4-bit floats in eight bytes; they go to a device as they are.

use crate::gpu::{Tensor, float::from_f16, quant};

/// Bytes of a file block of each format.
pub const Q4_0_BYTES: usize = 18;
pub const Q4_1_BYTES: usize = 20;
pub const Q8_0_BYTES: usize = 34;
pub const Q6_K_BYTES: usize = 210;

pub const Q4_K_BYTES: usize = 144;
pub const Q5_K_BYTES: usize = 176;
pub const IQ4_NL_BYTES: usize = 18;

/// Weights in a block of `Q4_K`, `Q5_K` or `Q6_K`.
pub const K_BLOCK: usize = 256;
pub const Q6_K_BLOCK: usize = K_BLOCK;

/// What the four bits of an `IQ4_NL` weight stand for.
pub const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Bytes of a file block of NVFP4, the weights in it, and the scales
/// ahead of them, one for each [`quant::NVFP4_BLOCK`].
pub const NVFP4_BYTES: usize = 36;
pub const NVFP4_FILE_BLOCK: usize = 64;
const NVFP4_SCALES: usize = NVFP4_FILE_BLOCK / quant::NVFP4_BLOCK;

fn f16(bytes: &[u8]) -> f32 {
    from_f16(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Reconstructs a row of `Q4_0` weights from the file.
pub fn dequantize_q4_0(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / quant::BLOCK * Q4_0_BYTES);
    for (block, out) in row
        .chunks_exact(Q4_0_BYTES)
        .zip(out.chunks_exact_mut(quant::BLOCK))
    {
        let d = f16(block);
        for (j, &q) in block[2..].iter().enumerate() {
            out[j] = ((q & 0xf) as f32 - 8.0) * d;
            out[j + quant::BLOCK / 2] = ((q >> 4) as f32 - 8.0) * d;
        }
    }
}

/// Reconstructs a row of `Q4_1` weights from the file.
pub fn dequantize_q4_1(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / quant::BLOCK * Q4_1_BYTES);
    for (block, out) in row
        .chunks_exact(Q4_1_BYTES)
        .zip(out.chunks_exact_mut(quant::BLOCK))
    {
        let d = f16(block);
        let m = f16(&block[2..]);
        for (j, &q) in block[4..].iter().enumerate() {
            out[j] = (q & 0xf) as f32 * d + m;
            out[j + quant::BLOCK / 2] = (q >> 4) as f32 * d + m;
        }
    }
}

/// Reconstructs a row of `Q8_0` weights from the file.
pub fn dequantize_q8_0(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / quant::BLOCK * Q8_0_BYTES);
    for (block, out) in row
        .chunks_exact(Q8_0_BYTES)
        .zip(out.chunks_exact_mut(quant::BLOCK))
    {
        let d = f16(block);
        for (o, &q) in out.iter_mut().zip(&block[2..]) {
            *o = q as i8 as f32 * d;
        }
    }
}

/// Reconstructs a row of `Q6_K` weights from the file, as llama.cpp's
/// `dequantize_row_q6_K` does: each half of a block's 128 weights has its
/// low bits in 64 bytes and its high bits in 32, and the 32 weights
/// `l + 32k` of the half, for `k` from 0 to 3, come from nibble `k / 2` of
/// low byte `l + 32 (k % 2)` and bits `2k` and `2k + 1` of high byte `l`,
/// with scale `2k + l / 16` of the half's eight.
pub fn dequantize_q6_k(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / Q6_K_BLOCK * Q6_K_BYTES);
    for (block, out) in row
        .chunks_exact(Q6_K_BYTES)
        .zip(out.chunks_exact_mut(Q6_K_BLOCK))
    {
        let (ql, rest) = block.split_at(128);
        let (qh, rest) = rest.split_at(64);
        let (scales, d) = rest.split_at(16);
        let d = f16(d);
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
}

/// Reconstructs a row of `Q4_K` weights from the file, as llama.cpp's
/// `dequantize_row_q4_K` does: group `g` of a block's eight has the low
/// nibbles of quant bytes `32 (g / 2)` on if `g` is even, and their high
/// nibbles if it is odd.
pub fn dequantize_q4_k(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / K_BLOCK * Q4_K_BYTES);
    for (block, out) in row
        .chunks_exact(Q4_K_BYTES)
        .zip(out.chunks_exact_mut(K_BLOCK))
    {
        let (d, min) = (f16(block), f16(&block[2..]));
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
}

/// Reconstructs a row of `Q5_K` weights from the file, as llama.cpp's
/// `dequantize_row_q5_K` does: the groups' low four bits are laid out as
/// `Q4_K` has them, and weight `l` of group `g` has its fifth in bit `g`
/// of high byte `l`.
pub fn dequantize_q5_k(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / K_BLOCK * Q5_K_BYTES);
    for (block, out) in row
        .chunks_exact(Q5_K_BYTES)
        .zip(out.chunks_exact_mut(K_BLOCK))
    {
        let (d, min) = (f16(block), f16(&block[2..]));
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

/// Reconstructs a row of `IQ4_NL` weights from the file.
pub fn dequantize_iq4_nl(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / quant::BLOCK * IQ4_NL_BYTES);
    for (block, out) in row
        .chunks_exact(IQ4_NL_BYTES)
        .zip(out.chunks_exact_mut(quant::BLOCK))
    {
        let d = f16(block);
        for (j, &q) in block[2..].iter().enumerate() {
            out[j] = d * IQ4_NL_VALUES[(q & 0xf) as usize] as f32;
            out[j + quant::BLOCK / 2] = d * IQ4_NL_VALUES[(q >> 4) as usize] as f32;
        }
    }
}

/// Reconstructs a row of NVFP4 weights from the file.
pub fn dequantize_nvfp4(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), out.len() / NVFP4_FILE_BLOCK * NVFP4_BYTES);
    for (block, out) in row
        .chunks_exact(NVFP4_BYTES)
        .zip(out.chunks_exact_mut(NVFP4_FILE_BLOCK))
    {
        let (scales, quants) = block.split_at(NVFP4_SCALES);
        quant::dequantize_nvfp4_row(scales, quants, out);
    }
}

/// An NVFP4 matrix from the file, its quants and scales parted.
pub fn nvfp4(data: &[u8], rows: usize, cols: usize) -> Tensor {
    assert_eq!(data.len(), rows * cols / NVFP4_FILE_BLOCK * NVFP4_BYTES);
    let mut scales = Vec::with_capacity(rows * cols / quant::NVFP4_BLOCK);
    let mut quants = Vec::with_capacity(rows * cols / 2);
    for block in data.chunks_exact(NVFP4_BYTES) {
        scales.extend_from_slice(&block[..NVFP4_SCALES]);
        quants.extend_from_slice(&block[NVFP4_SCALES..]);
    }
    Tensor::Nvfp4 {
        shape: vec![rows, cols],
        scales,
        quants,
    }
}

/// A `Q4_0` matrix from the file, its quants and scales parted.
pub fn q4_0(data: &[u8], rows: usize, cols: usize) -> Tensor {
    let blocks = quant::blocks(cols);
    assert_eq!(data.len(), rows * blocks * Q4_0_BYTES);
    let mut scales = Vec::with_capacity(rows * blocks);
    let mut quants = Vec::with_capacity(rows * cols / 2);
    for block in data.chunks_exact(Q4_0_BYTES) {
        scales.push(u16::from_le_bytes([block[0], block[1]]));
        quants.extend_from_slice(&block[2..]);
    }
    Tensor::Q4_0 {
        shape: vec![rows, cols],
        scales,
        quants,
    }
}

/// A `Q8_0` matrix from the file, its quants and scales parted.
pub fn q8_0(data: &[u8], rows: usize, cols: usize) -> Tensor {
    let blocks = quant::blocks(cols);
    assert_eq!(data.len(), rows * blocks * Q8_0_BYTES);
    let mut scales = Vec::with_capacity(rows * blocks);
    let mut quants = Vec::with_capacity(rows * cols);
    for block in data.chunks_exact(Q8_0_BYTES) {
        scales.push(u16::from_le_bytes([block[0], block[1]]));
        quants.extend(block[2..].iter().map(|&q| q as i8));
    }
    Tensor::Q8_0 {
        shape: vec![rows, cols],
        scales,
        quants,
    }
}

/// A `Q8_0` matrix made of rows of weights, quantized again.
pub fn requantize_q8_0(rows: usize, cols: usize, mut row: impl FnMut(usize, &mut [f32])) -> Tensor {
    let blocks = quant::blocks(cols);
    let mut scales = vec![0; rows * blocks];
    let mut quants = vec![0; rows * cols];
    let mut values = vec![0.0; cols];
    for (r, (scales, quants)) in scales
        .chunks_exact_mut(blocks)
        .zip(quants.chunks_exact_mut(cols))
        .enumerate()
    {
        row(r, &mut values);
        quant::quantize_q8_0_row(&values, scales, quants);
    }
    Tensor::Q8_0 {
        shape: vec![rows, cols],
        scales,
        quants,
    }
}

/// Packs a row of `Q4_0` weights as the file lays them out, for tests.
#[cfg(test)]
pub fn pack_q4_0(x: &[f32]) -> Vec<u8> {
    let blocks = quant::blocks(x.len());
    let (mut scales, mut quants) = (vec![0; blocks], vec![0; x.len() / 2]);
    quant::quantize_q4_0_row(x, &mut scales, &mut quants);
    let mut out = Vec::with_capacity(blocks * Q4_0_BYTES);
    for (scale, quants) in scales.iter().zip(quants.chunks_exact(quant::BLOCK / 2)) {
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(quants);
    }
    out
}

/// Packs a row of `Q8_0` weights as the file lays them out, for tests.
#[cfg(test)]
pub fn pack_q8_0(x: &[f32]) -> Vec<u8> {
    let blocks = quant::blocks(x.len());
    let (mut scales, mut quants) = (vec![0; blocks], vec![0; x.len()]);
    quant::quantize_q8_0_row(x, &mut scales, &mut quants);
    let mut out = Vec::with_capacity(blocks * Q8_0_BYTES);
    for (scale, quants) in scales.iter().zip(quants.chunks_exact(quant::BLOCK)) {
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend(quants.iter().map(|&q| q as u8));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::float::to_f16;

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
    fn packed_blocks_read_back_the_same_in_either_layout() {
        let x = row(256, 1);
        let mut from_file = vec![0.0; 256];
        let packed = pack_q4_0(&x);
        dequantize_q4_0(&packed, &mut from_file);
        assert_eq!(q4_0(&packed, 2, 128).dequantize(), from_file);
        assert!(x.iter().zip(&from_file).all(|(a, b)| (a - b).abs() < 0.15));
        let packed = pack_q8_0(&x);
        dequantize_q8_0(&packed, &mut from_file);
        assert_eq!(q8_0(&packed, 2, 128).dequantize(), from_file);
        assert!(x.iter().zip(&from_file).all(|(a, b)| (a - b).abs() < 0.005));
    }

    #[test]
    fn nvfp4_blocks_read_back_the_same_in_either_layout() {
        // Two rows of a block each: the scales of the second differ from
        // the first's, and every byte of quants is different.
        let mut data = Vec::new();
        for r in 0..2u8 {
            data.extend((0..4).map(|s| ((6 + r + s) << 3) | s));
            data.extend((0..32u8).map(|j| j * 7 + r * 30));
        }
        let mut from_file = vec![0.0; 128];
        dequantize_nvfp4(&data, &mut from_file);
        assert_eq!(nvfp4(&data, 2, 64).dequantize(), from_file);
        // Weight 16 + 8 + 3 of the first row is the high nibble of byte
        // 8 + 3 of the quants, under the second scale: 1.125 halved.
        let nibble = ((8 + 3) * 7u8) >> 4;
        assert_eq!(
            from_file[16 + 8 + 3],
            quant::NVFP4_VALUES[nibble as usize] as f32 * 0.5625
        );
    }

    #[test]
    fn q4_1_adds_the_minimum() {
        // One block: scale 0.5, minimum -2, and nibbles 0 to 15 twice over.
        let mut block = Vec::new();
        block.extend_from_slice(&to_f16(0.5).to_le_bytes());
        block.extend_from_slice(&to_f16(-2.0).to_le_bytes());
        block.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let mut out = vec![0.0; 32];
        dequantize_q4_1(&block, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], j as f32 * 0.5 - 2.0);
            assert_eq!(out[j + 16], (15 - j) as f32 * 0.5 - 2.0);
        }
    }

    #[test]
    fn q6_k_places_bits_and_scales_as_llama_cpp_does() {
        // A block of zeros but for weight 37 of the first half: l = 5,
        // k = 1, so its low nibble is the low one of byte 37, its high two
        // bits are bits 2 and 3 of high byte 5, and its scale is the third.
        let mut block = vec![0u8; Q6_K_BYTES];
        block[37] = 0b1010; // low nibble: 10
        block[128 + 5] = 0b1100; // bits 2 and 3: 3, so q = 58 - 32 = 26
        block[128 + 64 + 2] = 3; // scale: 3
        block[128 + 64 + 16..].copy_from_slice(&to_f16(0.25).to_le_bytes());
        let mut out = vec![0.0; Q6_K_BLOCK];
        dequantize_q6_k(&block, &mut out);
        assert_eq!(out[37], 0.25 * 3.0 * 26.0);
        // The scale's other fifteen weights, 32 to 47, have all bits clear,
        // which is -32; every other scale is zero.
        for (i, &v) in out.iter().enumerate() {
            let want = match i {
                37 => 19.5,
                32..48 => 0.25 * 3.0 * -32.0,
                _ => 0.0,
            };
            assert_eq!(v, want, "weight {i}");
        }
        // And the same in the second half, at weight 128 + 100: l = 4,
        // k = 3, high nibble of byte 64 + 36, bits 6 and 7 of high byte
        // 32 + 4, scale 8 + 6.
        let mut block = vec![0u8; Q6_K_BYTES];
        block[64 + 36] = 0b0111_0000;
        block[128 + 32 + 4] = 0b0100_0000;
        block[128 + 64 + 14] = 0xff; // -1
        block[128 + 64 + 16..].copy_from_slice(&to_f16(1.0).to_le_bytes());
        dequantize_q6_k(&block, &mut out);
        for (i, &v) in out.iter().enumerate() {
            let want = match i {
                228 => -(7.0 + 16.0 - 32.0),
                224..240 => -1.0 * -32.0,
                _ => 0.0,
            };
            assert_eq!(v, want, "weight {i}");
        }
    }

    /// The twelve bytes of scales and minimums that give group `g` the
    /// scale `10 + g` and the minimum `40 + g`, packed as llama.cpp packs
    /// them.
    fn k_scales() -> [u8; 12] {
        let mut bytes = [0u8; 12];
        for g in 0..8u8 {
            let (scale, min) = (10 + g, 40 + g);
            let g = g as usize;
            if g < 4 {
                bytes[g] = scale;
                bytes[g + 4] = min;
            } else {
                bytes[g + 4] = (scale & 0xf) | (min & 0xf) << 4;
                bytes[g - 4] |= (scale >> 4) << 6;
                bytes[g] |= (min >> 4) << 6;
            }
        }
        bytes
    }

    #[test]
    fn q4_k_and_q5_k_scale_each_group_and_take_its_minimum() {
        assert_eq!(k_scale_min(&k_scales(), 2), (12, 42));
        assert_eq!(k_scale_min(&k_scales(), 7), (17, 47));
        // Weight 5 of group 3 is the high nibble of quant byte 32 + 5, and
        // weight 9 of group 6 the low nibble of byte 96 + 9.
        let mut block = vec![0u8; Q4_K_BYTES];
        block[..2].copy_from_slice(&to_f16(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&to_f16(0.25).to_le_bytes());
        block[4..16].copy_from_slice(&k_scales());
        block[16 + 32 + 5] = 0xb0;
        block[16 + 96 + 9] = 0x07;
        let mut out = vec![0.0; K_BLOCK];
        dequantize_q4_k(&block, &mut out);
        assert_eq!(out[3 * 32 + 5], 0.5 * 13.0 * 11.0 - 0.25 * 43.0);
        assert_eq!(out[6 * 32 + 9], 0.5 * 16.0 * 7.0 - 0.25 * 46.0);
        assert_eq!(out[0], -0.25 * 40.0);

        // The same with fifth bits: bit 3 of high byte 5 and bit 6 of 9.
        let mut block = vec![0u8; Q5_K_BYTES];
        block[..2].copy_from_slice(&to_f16(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&to_f16(0.25).to_le_bytes());
        block[4..16].copy_from_slice(&k_scales());
        block[16 + 5] = 1 << 3;
        block[16 + 9] = 1 << 6;
        block[48 + 32 + 5] = 0xb0;
        block[48 + 96 + 9] = 0x07;
        dequantize_q5_k(&block, &mut out);
        assert_eq!(out[3 * 32 + 5], 0.5 * 13.0 * 27.0 - 0.25 * 43.0);
        assert_eq!(out[6 * 32 + 9], 0.5 * 16.0 * 23.0 - 0.25 * 46.0);
        assert_eq!(out[6 * 32 + 5], -0.25 * 46.0);
    }

    #[test]
    fn iq4_nl_picks_its_uneven_values() {
        let mut block = Vec::new();
        block.extend_from_slice(&to_f16(0.5).to_le_bytes());
        block.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let mut out = vec![0.0; 32];
        dequantize_iq4_nl(&block, &mut out);
        assert_eq!((out[0], out[8], out[15]), (-63.5, 0.5, 56.5));
        assert_eq!((out[16], out[31]), (56.5, -63.5));
    }

    #[test]
    fn requantizing_keeps_weights_within_a_step() {
        let x = row(2 * 64, 2);
        let t = requantize_q8_0(2, 64, |r, out| out.copy_from_slice(&x[r * 64..][..64]));
        for (a, b) in x.iter().zip(t.dequantize()) {
            assert!((a - b).abs() < 1.0 / 127.0, "{a} vs {b}");
        }
    }
}

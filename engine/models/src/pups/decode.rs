//! Decoding and block-encoding primitives for the Pack-of-Pups weight pack.
//!
//! The pack stores three-valued experts (trits, one fp16 scale per 256 values, one
//! 2-bit step code per 4 values), an Engram lookup table (trits plus one fp16 scale
//! per row) and 8-bit dense weights (`q` bytes plus one fp16 scale per 128 values).
//! This module turns them into the ggml block layouts used by the fork:
//! `pups_e` (256 values, 70 bytes), `pups_l` (128 values, 28 bytes) and `Q8_0`
//! (32 values, 34 bytes). All floating point arithmetic is float32 in the order
//! of the reference decoder (`scratch/pack-of-pups/ref_decoder/decoder.py`).

use anyhow::{bail, Result};

pub const TERNARY_PER_BYTE: usize = 5;
pub const CODES_PER_BYTE: usize = 4;
pub const SCALE_GROUP: usize = 256;
pub const STEP_GROUP: usize = 4;
pub const Q8_GROUP: usize = 128;
pub const ROTATION_BLOCK: usize = 512;
pub const EPS: f32 = 1e-8;
pub const STEP_MIN: f32 = 0.125;
pub const STEP_MAX: f32 = 2.0;

/// ggml block sizes and byte sizes of the types this importer writes.
pub const PUPS_E_VALUES: usize = 256;
pub const PUPS_E_BYTES: usize = 70;
pub const PUPS_L_VALUES: usize = 128;
pub const PUPS_L_BYTES: usize = 28;
pub const Q8_0_VALUES: usize = 32;
pub const Q8_0_BYTES: usize = 34;

/// Base-3 digit table: `TRIT_LUT[byte][i] = ((byte / 3^i) % 3) - 1`, lowest digit first.
const fn build_trit_lut() -> [[i8; TERNARY_PER_BYTE]; 256] {
    let mut table = [[0i8; TERNARY_PER_BYTE]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut value = byte as u32;
        let mut i = 0;
        while i < TERNARY_PER_BYTE {
            table[byte][i] = (value % 3) as i8 - 1;
            value /= 3;
            i += 1;
        }
        byte += 1;
    }
    table
}

static TRIT_LUT: [[i8; TERNARY_PER_BYTE]; 256] = build_trit_lut();

/// Five base-3 digits per byte, lowest digit first; digit - 1 gives -1, 0 or +1.
pub fn ternary(packed: &[u8], count: usize) -> Result<Vec<i8>> {
    if packed.len() * TERNARY_PER_BYTE < count {
        bail!(
            "{} ternary digits available, {} requested",
            packed.len() * TERNARY_PER_BYTE,
            count
        );
    }
    let mut out = Vec::with_capacity(count);
    for &byte in packed {
        if out.len() == count {
            break;
        }
        let take = (count - out.len()).min(TERNARY_PER_BYTE);
        out.extend_from_slice(&TRIT_LUT[byte as usize][..take]);
    }
    Ok(out)
}

/// Trits for values `[start_value, start_value + count)` from raw bytes that start
/// at the byte holding trit `start_value / 5`.
pub fn ternary_range(raw: &[u8], start_value: usize, count: usize) -> Result<Vec<i8>> {
    let first_digit = start_value % TERNARY_PER_BYTE;
    let need = first_digit + count;
    let nbytes = need.div_ceil(TERNARY_PER_BYTE);
    if raw.len() < nbytes {
        bail!("ternary window too short: {} < {}", raw.len(), nbytes);
    }
    let all = ternary(&raw[..nbytes], need)?;
    Ok(all[first_digit..first_digit + count].to_vec())
}

/// Pack trits (-1, 0, +1) five per byte, lowest digit first. Unused digits are zero.
pub fn pack_ternary(trits: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(trits.len().div_ceil(TERNARY_PER_BYTE));
    for chunk in trits.chunks(TERNARY_PER_BYTE) {
        let mut byte = 0u8;
        let mut mul = 1u8;
        for &trit in chunk {
            debug_assert!((-1..=1).contains(&trit));
            byte += ((trit + 1) as u8) * mul;
            mul *= 3;
        }
        out.push(byte);
    }
    out
}

/// Pack `trits` multiplied elementwise by `signs` (each -1 or +1) five per byte.
pub fn pack_ternary_signed(trits: &[i8], signs: &[i8]) -> Vec<u8> {
    assert_eq!(trits.len(), signs.len());
    let mut out = Vec::with_capacity(trits.len().div_ceil(TERNARY_PER_BYTE));
    for (chunk, sign_chunk) in trits.chunks(TERNARY_PER_BYTE).zip(signs.chunks(TERNARY_PER_BYTE)) {
        let mut byte = 0u8;
        let mut mul = 1u8;
        for (&trit, &sign) in chunk.iter().zip(sign_chunk.iter()) {
            debug_assert!((-1..=1).contains(&trit) && (sign == 1 || sign == -1));
            byte += ((trit as i16 * sign as i16 + 1) as u8) * mul;
            mul *= 3;
        }
        out.push(byte);
    }
    out
}

/// Four 2-bit codes per byte, lowest two bits first.
pub fn ratio_codes(ratio: &[u8], count: usize) -> Result<Vec<u8>> {
    if ratio.len() * CODES_PER_BYTE < count {
        bail!(
            "{} step codes available, {} requested",
            ratio.len() * CODES_PER_BYTE,
            count
        );
    }
    let mut out = Vec::with_capacity(count);
    for &byte in ratio {
        for i in 0..CODES_PER_BYTE {
            if out.len() == count {
                break;
            }
            out.push((byte >> (2 * i)) & 3);
        }
    }
    Ok(out)
}

/// IEEE 754 binary16 bits to float32, exact.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x3ff) as u32;
    let value = match exp {
        0 => {
            if mant == 0 {
                0
            } else {
                let mut m = mant;
                let mut e = 127 - 15 + 1;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                ((e as u32) << 23) | ((m & 0x3ff) << 13)
            }
        }
        0x1f => (0xff << 23) | (mant << 13),
        _ => (((exp as u32) + (127 - 15)) << 23) | (mant << 13),
    };
    f32::from_bits(sign | value)
}

/// Little-endian fp16 bytes to float32. The bytes are copied, never viewed in place.
pub fn f16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        bail!("odd number of fp16 bytes: {}", bytes.len());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| f16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
        .collect())
}

/// Round float32 to bfloat16 with round-to-nearest-even, return the uint16 bits.
/// NaN becomes 0x7FC0, as in the reference decoder and torch.
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7f80_0000) == 0x7f80_0000 {
        if (u & 0x007f_ffff) != 0 {
            return 0x7fc0;
        }
        return (u >> 16) as u16;
    }
    let lsb = (u >> 16) & 1;
    let r = u.wrapping_add(0x7fff + lsb);
    (r >> 16) as u16
}

/// Interpret a bfloat16 bit pattern as float32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Interpret little-endian bfloat16 bytes as float32 values.
pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        bail!("odd number of bf16 bytes: {}", bytes.len());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
        .collect())
}

/// Encode one 128-value 8-bit group as four Q8_0 blocks.
/// The pack scale is kept as raw fp16 bytes and repeated for all four blocks.
pub fn encode_q8_group(q: &[u8], scale_f16: [u8; 2], out: &mut Vec<u8>) -> Result<()> {
    if q.len() != Q8_GROUP {
        bail!("8-bit group has {} values, expected {}", q.len(), Q8_GROUP);
    }
    let scale = f16_to_f32(u16::from_le_bytes(scale_f16));
    if !(scale > EPS) {
        bail!("8-bit scale {scale} is not greater than 1e-8");
    }
    for block in 0..4 {
        out.extend_from_slice(&scale_f16);
        for &value in &q[block * Q8_0_VALUES..(block + 1) * Q8_0_VALUES] {
            if value == 255 {
                bail!("8-bit code 255 cannot be represented in Q8_0");
            }
            out.push((value as i16 - 127) as i8 as u8);
        }
    }
    Ok(())
}

/// Encode a whole flat 8-bit tensor (or a row) as Q8_0 blocks.
pub fn encode_q8_flat(q: &[u8], s: &[u8]) -> Result<Vec<u8>> {
    if q.len() % Q8_GROUP != 0 {
        bail!("{} values are not a multiple of {}", q.len(), Q8_GROUP);
    }
    let groups = q.len() / Q8_GROUP;
    if s.len() != groups * 2 {
        bail!("{} scale bytes for {} groups", s.len(), groups);
    }
    let mut out = Vec::with_capacity(groups * 4 * Q8_0_BYTES);
    for g in 0..groups {
        encode_q8_group(
            &q[g * Q8_GROUP..(g + 1) * Q8_GROUP],
            [s[2 * g], s[2 * g + 1]],
            &mut out,
        )?;
    }
    Ok(out)
}

/// Encode one expert row (n a multiple of 256) as `pups_e` blocks.
///
/// `trits` and `signs` hold n values each; `scales` is `n / 256` raw fp16 scales;
/// `ratios` is `n / 16` bytes, one 2-bit step code per 4 values. Each block is
/// `d (2) | qs (52) | steps (16)` with `trit' = trit * signs[column]`.
pub fn encode_pups_e_row(
    trits: &[i8],
    signs: &[i8],
    scales: &[u8],
    ratios: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let n = trits.len();
    if n == 0 || n % PUPS_E_VALUES != 0 {
        bail!("expert row width {n} is not a positive multiple of {PUPS_E_VALUES}");
    }
    if signs.len() != n {
        bail!("{} signs for a row of {n} values", signs.len());
    }
    if scales.len() != (n / SCALE_GROUP) * 2 {
        bail!("{} scale bytes for a row of {n} values", scales.len());
    }
    if ratios.len() != n / (STEP_GROUP * CODES_PER_BYTE) {
        bail!("{} ratio bytes for a row of {n} values", ratios.len());
    }
    for &sign in signs {
        if sign != 1 && sign != -1 {
            bail!("sign {sign} is not -1 or +1");
        }
    }
    let blocks = n / PUPS_E_VALUES;
    out.reserve(blocks * PUPS_E_BYTES);
    for block in 0..blocks {
        let base = block * PUPS_E_VALUES;
        out.extend_from_slice(&scales[2 * block..2 * block + 2]);
        let trit_block = &trits[base..base + PUPS_E_VALUES];
        let sign_block = &signs[base..base + PUPS_E_VALUES];
        let qs = pack_ternary_signed(trit_block, sign_block);
        out.extend_from_slice(&qs);
        debug_assert_eq!(qs.len(), 52);
        let ratio_at = block * (PUPS_E_VALUES / (STEP_GROUP * CODES_PER_BYTE));
        out.extend_from_slice(&ratios[ratio_at..ratio_at + 16]);
    }
    Ok(())
}

/// Encode one lookup row (128 trits) as a `pups_l` block: `d (2) | qs (26)`.
/// The scale is written unchanged; the kernel clamps it to 1e-8 at read time.
pub fn encode_pups_l_row(trits: &[i8], scale_f16: [u8; 2], out: &mut Vec<u8>) -> Result<()> {
    if trits.len() != PUPS_L_VALUES {
        bail!("lookup row has {} values, expected {PUPS_L_VALUES}", trits.len());
    }
    out.extend_from_slice(&scale_f16);
    let qs = pack_ternary(trits);
    debug_assert_eq!(qs.len(), 26);
    out.extend_from_slice(&qs);
    Ok(())
}

/// Decode one `pups_e` block to 256 float32 values (for self-checks and tests).
pub fn dequantize_pups_e_block(block: &[u8; PUPS_E_BYTES], levels: &[f32; 4]) -> [f32; PUPS_E_VALUES] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..2 + 52];
    let steps = &block[2 + 52..PUPS_E_BYTES];
    let trits = ternary(qs, PUPS_E_VALUES).expect("52 bytes hold 256 trits");
    let mut out = [0.0f32; PUPS_E_VALUES];
    for (group, chunk) in trits.chunks_exact(STEP_GROUP).enumerate() {
        let byte = steps[group / CODES_PER_BYTE];
        let code = (byte >> (2 * (group % CODES_PER_BYTE))) & 3;
        let nonzero = chunk.iter().filter(|&&t| t != 0).count();
        let used = (nonzero.max(1) as f32).sqrt();
        let step = (1.0f32 + levels[code as usize] / used).clamp(STEP_MIN, STEP_MAX);
        let factor = d * step;
        for (i, &trit) in chunk.iter().enumerate() {
            out[group * STEP_GROUP + i] = trit as f32 * factor;
        }
    }
    out
}

/// Decode one `pups_l` block to 128 float32 values (for self-checks and tests).
pub fn dequantize_pups_l_block(block: &[u8; PUPS_L_BYTES]) -> [f32; PUPS_L_VALUES] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scale = d.max(EPS);
    let trits = ternary(&block[2..], PUPS_L_VALUES).expect("26 bytes hold 128 trits");
    let mut out = [0.0f32; PUPS_L_VALUES];
    for (i, &trit) in trits.iter().enumerate() {
        out[i] = trit as f32 * scale;
    }
    out
}

/// Decode a Q8_0 block row back to float32 (for self-checks and tests).
pub fn dequantize_q8_0(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % Q8_0_BYTES != 0 {
        bail!("{} bytes are not a multiple of a Q8_0 block", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / Q8_0_BYTES * Q8_0_VALUES);
    for block in bytes.chunks_exact(Q8_0_BYTES) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &q in &block[2..] {
            out.push(d * (q as i8) as f32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_round_trip_matches_the_reference_digits() {
        let raw: Vec<u8> = (0..=255).collect();
        let trits = ternary(&raw, 256 * TERNARY_PER_BYTE).unwrap();
        assert_eq!(trits.len(), 1280);
        for (i, &trit) in trits.iter().enumerate() {
            let byte = raw[i / 5];
            let digit = (byte as usize / 3usize.pow((i % 5) as u32)) % 3;
            assert_eq!(trit as i32, digit as i32 - 1);
        }
        // 0xAA = 170 has base-3 digits 2,2,0,0,2 -> +1,+1,-1,-1,+1.
        assert_eq!(
            ternary(&[0xAA], 5).unwrap(),
            vec![1, 1, -1, -1, 1]
        );
        for start in 0..7 {
            for count in [1usize, 2, 5, 13] {
                let slice = &raw[start / TERNARY_PER_BYTE..];
                let got = ternary_range(slice, start, count).unwrap();
                assert_eq!(got, &trits[start..start + count], "start {start} count {count}");
            }
        }
    }

    #[test]
    fn pack_ternary_is_the_inverse_of_ternary() {
        let trits: Vec<i8> = (0..517).map(|i| ((i % 3) as i8) - 1).collect();
        let packed = pack_ternary(&trits);
        assert_eq!(packed.len(), 517usize.div_ceil(5));
        assert_eq!(ternary(&packed, trits.len()).unwrap(), trits);
        // Unused digits of the last byte are zero.
        assert_eq!(packed.last().unwrap() >> 6, 0);

        let signs: Vec<i8> = (0..517).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let signed = pack_ternary_signed(&trits, &signs);
        let got = ternary(&signed, trits.len()).unwrap();
        let want: Vec<i8> = trits.iter().zip(&signs).map(|(t, s)| t * s).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn ratio_codes_unpack_low_bits_first() {
        let raw = [0b11_10_01_00u8, 0b00_00_00_11];
        assert_eq!(ratio_codes(&raw, 8).unwrap(), vec![0, 1, 2, 3, 3, 0, 0, 0]);
        assert!(ratio_codes(&raw, 9).is_err());
    }

    #[test]
    fn f16_conversion_handles_normals_subnormals_and_specials() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0200), 2f32.powi(-15));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        assert!(f16_bytes_to_f32(&[0, 0x3C]).is_ok());
        assert!(f16_bytes_to_f32(&[0]).is_err());
    }

    #[test]
    fn bf16_rounding_matches_the_reference_bits() {
        let x = [
            1.0f32,
            1.0 + 2f32.powi(-8),
            1.0 + 1.5 * 2f32.powi(-8),
            1.0 + 2.5 * 2f32.powi(-8),
            1.0 + 3.0 * 2f32.powi(-8),
            -1.0,
            -1.0 - 2f32.powi(-8),
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let got: Vec<u16> = x.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        assert_eq!(
            got,
            vec![0x3F80, 0x3F80, 0x3F81, 0x3F81, 0x3F82, 0xBF80, 0xBF80, 0x0000, 0x8000, 0x7F80, 0xFF80]
        );
        assert_eq!(f32_to_bf16_bits(f32::NAN), 0x7FC0);
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert!(bf16_to_f32(0x7FC0).is_nan());
        assert_eq!(bf16_bytes_to_f32(&[0x80, 0x3F]).unwrap(), vec![1.0]);
    }

    #[test]
    fn q8_encoding_writes_four_blocks_per_128_values() {
        let mut q = vec![127u8; Q8_GROUP];
        q[0] = 0;
        q[1] = 254;
        q[64] = 128;
        let s = 0.5f32;
        let scale_bytes = [0x00u8, 0x38]; // fp16 0.5
        let mut out = Vec::new();
        encode_q8_group(&q, scale_bytes, &mut out).unwrap();
        assert_eq!(out.len(), 4 * Q8_0_BYTES);
        for block in 0..4 {
            let start = block * Q8_0_BYTES;
            assert_eq!(&out[start..start + 2], &scale_bytes);
        }
        assert_eq!(out[2] as i8, -127);
        assert_eq!(out[3] as i8, 127);
        assert_eq!(out[2 * Q8_0_BYTES + 2] as i8, 1);
        assert_eq!(out[2 + 32], 0);
        let values = dequantize_q8_0(&out).unwrap();
        assert_eq!(values[0], -127.0 * s);
        assert_eq!(values[1], 127.0 * s);
        assert_eq!(values[64], 1.0 * s);

        let flat_q: Vec<u8> = (0..256).map(|i| (i % 255) as u8).collect();
        let flat_s = [0x00u8, 0x38, 0x00, 0x40];
        let flat = encode_q8_flat(&flat_q, &flat_s).unwrap();
        assert_eq!(flat.len(), 8 * Q8_0_BYTES);

        // The clamp is an error, never silently applied.
        let mut bad = Vec::new();
        assert!(encode_q8_group(&q, [0x00, 0x00], &mut bad).is_err());
        let mut bad_code = q.clone();
        bad_code[5] = 255;
        assert!(encode_q8_group(&bad_code, scale_bytes, &mut bad).is_err());
    }

    #[test]
    fn expert_row_blocks_follow_the_pack_formula() {
        // 512 values: 2 blocks, 2 scales, 32 ratio bytes.
        let n = 512usize;
        let trits: Vec<i8> = (0..n).map(|i| match i % 3 { 0 => 1, 1 => -1, _ => 0 }).collect();
        let signs: Vec<i8> = (0..n).map(|i| if i % 5 == 0 { -1 } else { 1 }).collect();
        let scales = [0x00u8, 0x3C, 0x00, 0x40]; // 1.0, 2.0
        let ratios: Vec<u8> = (0..32).map(|i| ((i * 7) % 256) as u8).collect();
        let mut out = Vec::new();
        encode_pups_e_row(&trits, &signs, &scales, &ratios, &mut out).unwrap();
        assert_eq!(out.len(), 2 * PUPS_E_BYTES);

        // Block 0 keeps its scale first, then 52 qs bytes, then 16 raw ratio bytes.
        assert_eq!(&out[0..2], &scales[0..2]);
        assert_eq!(&out[2 + 52..PUPS_E_BYTES], &ratios[0..16]);
        assert_eq!(&out[PUPS_E_BYTES..PUPS_E_BYTES + 2], &scales[2..4]);
        assert_eq!(&out[PUPS_E_BYTES + 2 + 52..], &ratios[16..32]);

        let levels = [-0.478715181350708f32, -0.10835796594619751, 0.3102559745311737, 0.83894282579422];
        let block0: [u8; PUPS_E_BYTES] = out[..PUPS_E_BYTES].try_into().unwrap();
        let block1: [u8; PUPS_E_BYTES] = out[PUPS_E_BYTES..].try_into().unwrap();
        let values0 = dequantize_pups_e_block(&block0, &levels);
        let values1 = dequantize_pups_e_block(&block1, &levels);
        let mut got = values0.to_vec();
        got.extend_from_slice(&values1);

        // Independent expected w_pre: trit * (scale * step) * signs.
        let codes = ratio_codes(&ratios, n / 4).unwrap();
        for (i, value) in got.iter().enumerate() {
            let scale = f16_to_f32(u16::from_le_bytes([scales[(i / 256) * 2], scales[(i / 256) * 2 + 1]]));
            let group = i / 4;
            let nonzero = trits[group * 4..group * 4 + 4].iter().filter(|&&t| t != 0).count();
            let used = (nonzero.max(1) as f32).sqrt();
            let step = (1.0f32 + levels[codes[group] as usize] / used).clamp(STEP_MIN, STEP_MAX);
            let want = (trits[i] * signs[i]) as f32 * (scale * step);
            assert_eq!(value.to_bits(), want.to_bits(), "value {i}");
        }

        // 0xAA block: trits +1,+1,-1,-1,+1, code 0, scale 1.0 -> step = 1 + levels[0]/2.
        let mut block = [0u8; PUPS_E_BYTES];
        block[0] = 0x00;
        block[1] = 0x3C;
        for b in &mut block[2..54] {
            *b = 0xAA;
        }
        let values = dequantize_pups_e_block(&block, &levels);
        let want_step = 1.0f32 + levels[0] / 2.0f32;
        assert_eq!(values[0], 1.0 * (1.0 * want_step));
        assert_eq!(values[2], -1.0 * (1.0 * want_step));
        assert_eq!(values[5], 1.0 * (1.0 * want_step));
    }

    #[test]
    fn lookup_blocks_keep_the_raw_scale_and_clamp_in_the_decoder() {
        let trits: Vec<i8> = (0..128).map(|i| ((i % 3) as i8) - 1).collect();
        let mut out = Vec::new();
        encode_pups_l_row(&trits, [0x00, 0x3C], &mut out).unwrap();
        assert_eq!(out.len(), PUPS_L_BYTES);
        let block: [u8; PUPS_L_BYTES] = out.as_slice().try_into().unwrap();
        let values = dequantize_pups_l_block(&block);
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(v.to_bits(), (trits[i] as f32).to_bits());
        }
        assert_eq!(ternary(&out[2..], 128).unwrap(), trits);

        // A zero scale stays zero on disk and decodes as trit * 1e-8.
        let mut zero = Vec::new();
        encode_pups_l_row(&trits, [0x00, 0x00], &mut zero).unwrap();
        assert_eq!(&zero[0..2], &[0, 0]);
        let block: [u8; PUPS_L_BYTES] = zero.as_slice().try_into().unwrap();
        let values = dequantize_pups_l_block(&block);
        assert_eq!(values[0], -1.0 * EPS);
        assert_eq!(values[1], 0.0);
        assert_eq!(values[2], 1.0 * EPS);
    }
}

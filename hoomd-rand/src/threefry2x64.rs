// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! PRNG using the `ThreeFish` cipher with a reduced number of rounds for performance.
//!
//! Requires the feature `extras`.

use core::convert::Infallible;

use rand::{
    SeedableRng,
    rand_core::{
        TryRng,
        block::{BlockRng, Generator},
    },
};
use serde::{Deserialize, Serialize};

use crate::util::read_le_u64;

/// Key schedule constant C240.
///
/// This increases the randomness of outputs when keys are mostly zero. C240 is the AES
/// encryption of the plaintext "240" (in decimal), under the all 0 AES256 key.
/// In the Random123 library, this constant is named ``SKEIN_KS_PARITY64``
const C240: u64 = 0x1_bd1_1bd_aa9_fc1_a22;
/// Key schedule for ``ThreeFry2x64``.
const ROTATION_2X64: [u32; 8] = [16, 42, 12, 31, 16, 32, 24, 21];

/// PRNG using the `ThreeFish` cipher with a reduced number of rounds for performance.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeFry2x64Core<const R: usize> {
    /// Internal seed to initialize the PRNG.
    seed: [u64; 3],
    /// Counter storing progress through the state space.
    counter: [u64; 2],
}
/// Mixing function for the `ThreeFry2x64` PRNG.
#[inline]
pub(crate) const fn mix2x64(state: &mut [u64; 2], round_key: u32) {
    state[0] = state[0].wrapping_add(state[1]);
    state[1] = state[1].rotate_left(round_key) ^ state[0];
}
impl<const R: usize> Generator for ThreeFry2x64Core<R> {
    type Output = [u64; 2];

    #[inline]
    fn generate(&mut self, output: &mut Self::Output) {
        (0..R).for_each(|d| {
            if d % 4 == 0 {
                let s = d / 4;
                self.counter[0] = self.counter[0].wrapping_add(self.seed[s % 3]);
                self.counter[1] = self.counter[1].wrapping_add(self.seed[(s + 1) % 3] + s as u64);
            }
            mix2x64(&mut self.counter, ROTATION_2X64[d % 8]);
        });
        if R.is_multiple_of(4) {
            let s = R / 4;
            self.counter[0] = self.counter[0].wrapping_add(self.seed[s % 3]);
            self.counter[1] = self.counter[1].wrapping_add(self.seed[(s + 1) % 3] + s as u64);
        }
        *output = self.counter;
    }
}

impl<const R: usize> SeedableRng for ThreeFry2x64Rng<R> {
    type Seed = [u8; 16];
    #[inline]
    fn from_seed(seed: Self::Seed) -> Self {
        let seed = &mut seed.as_slice();
        let (k0, k1) = (read_le_u64(seed), read_le_u64(seed));
        Self(BlockRng::new(ThreeFry2x64Core {
            seed: [k0, k1, C240 ^ k0 ^ k1],
            counter: [0_u64, 0_u64],
        }))
    }
    #[inline]
    fn seed_from_u64(state: u64) -> Self {
        Self(BlockRng::new(ThreeFry2x64Core {
            seed: [0, state, C240 ^ state],
            counter: [0_u64, 0_u64],
        }))
    }
}

/// Reduced-round Threefish based cypher, originally described in the Random123 paper.
pub struct ThreeFry2x64Rng<const R: usize>(BlockRng<ThreeFry2x64Core<R>>);
impl<const R: usize> ThreeFry2x64Rng<R> {
    /// Set the full 128 bytes of the counter to a stream.
    #[inline]
    pub fn set_stream(&mut self, stream: [u8; 16]) {
        let stream = &mut stream.as_slice();
        self.0.core.counter[0] = read_le_u64(stream);
        self.0.core.counter[1] = read_le_u64(stream);
    }
    /// Set the lowest 64 bytes of the counter to a stream.
    #[inline]
    pub const fn set_stream_from_u64(&mut self, stream: u64) {
        self.0.core.counter = [0, stream];
    }
}
impl<const R: usize> TryRng for ThreeFry2x64Rng<R> {
    type Error = Infallible;

    #[inline]
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.0.next_word())
    }
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the truncation is intended"
    )]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.0.next_word() as u32)
    }
    #[inline]
    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.0.fill_bytes(dst);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    // Data generated from the Random123 ThreeFry2x64_rN

    const THREEFRY_ZEROS_R13_OUTPUT: [u64; 17] = [
        17_395_065_817_820_070_077,
        16_798_320_980_932_587_445,
        2_652_519_131_407_607_297,
        13_161_320_466_366_176_746,
        17_030_694_613_443_170_302,
        4_344_906_048_248_695_035,
        5_179_954_432_202_753_853,
        5_285_716_355_519_551_071,
        18_008_838_412_780_928_950,
        11_882_322_564_036_187_161,
        4_029_351_837_281_676_536,
        8_970_127_999_437_897_612,
        2_632_576_919_458_191_698,
        17_148_268_545_001_954_552,
        10_276_295_674_570_553_388,
        7_194_263_575_669_194_817,
        6_906_374_478_066_415_370,
    ];

    const THREEFRY_ZEROS_R20_OUTPUT: [u64; 17] = [
        14_030_652_003_081_164_901,
        8_034_964_082_011_408_461,
        18_186_675_445_314_987_089,
        5_866_305_986_487_634_629,
        12_288_944_918_058_316_875,
        3_922_498_236_977_998_704,
        7_911_565_321_056_494_501,
        2_372_175_586_207_549_487,
        11_068_699_058_490_897_680,
        14_886_644_074_691_433_069,
        7_284_550_854_486_178_372,
        9_417_633_656_741_876_096,
        6_018_047_158_176_981_823,
        7_535_311_300_315_424_768,
        3_924_435_617_810_241_325,
        7_359_613_376_437_193_302,
        12_611_337_494_571_985_063,
    ];

    #[test]
    fn test_threefry2x64_r13_zeros() {
        let mut x = ThreeFry2x64Rng::<13>::seed_from_u64(0);
        x.set_stream_from_u64(0);
        (0..17).for_each(|i| assert_eq!(x.next_u64(), THREEFRY_ZEROS_R13_OUTPUT[i], "Index {i}"));
    }
    #[test]
    fn test_threefry2x64_r20_zeros() {
        let mut x = ThreeFry2x64Rng::<20>::seed_from_u64(0);
        x.set_stream_from_u64(0);
        (0..17).for_each(|i| assert_eq!(x.next_u64(), THREEFRY_ZEROS_R20_OUTPUT[i], "Index {i}"));
    }
}

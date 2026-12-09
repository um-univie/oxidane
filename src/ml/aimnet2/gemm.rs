//! Dense matrix products for the AIMNet2 layers: `out = a · b` with both
//! operands row-major.
//!
//! The kernel is the textbook register-blocked outer product (Goto and van
//! de Geijn, *ACM Trans. Math. Softw.* 34, 12, 2008, without the packing):
//! a tile of [`ROW_TILE`] rows by one or two vector registers of columns
//! stays in registers while the shared dimension streams past, each step one
//! broadcast of `a` and one fused multiply-add per accumulator. The layers
//! are small enough (at most 762 by 512) that a column panel of `b` stays in
//! cache across all row tiles, which is what packing would otherwise buy.
//!
//! Every output element is the same sequence of fused multiply-adds over
//! the shared index, in order, whatever the vector width, the tile it falls
//! in or the thread that computes it; pulp's scalar backend fuses too. The
//! result is therefore bit-identical on every CPU and thread count.

use rayon::prelude::*;

/// Rows of `a` per register tile. Six rows by two registers is the BLIS
/// Haswell kernel's shape: twelve accumulators, two loads of `b` and one
/// broadcast fill the sixteen vector registers of AVX2.
const ROW_TILE: usize = 6;
/// The length of shared index one sweep covers: a 16-column panel of `b`
/// over this many rows is 16 KB in single precision, which stays in L1
/// while every row tile passes over it. The partial sums wait in `out`
/// between sweeps, so each element still sees its multiply-adds in order.
const K_BLOCK: usize = 256;
/// Multiply-adds below which a product runs on the calling thread: about a
/// tenth of a millisecond of work, against the few microseconds a rayon
/// hand-off costs.
const PARALLEL_WORK: usize = 1 << 22;
/// Rows per parallel task, a multiple of [`ROW_TILE`].
const PARALLEL_ROWS: usize = 6 * ROW_TILE;

macro_rules! matmul_impl {
    ($name:ident, $kernel:ident, $t:ty, $lanes:ident, $splat:ident, $fma:ident, $as_simd:ident, $as_mut_simd:ident) => {
        struct $kernel<'a> {
            a: &'a [$t],
            b: &'a [$t],
            m: usize,
            k: usize,
            p: usize,
            out: &'a mut [$t],
            /// The block of the shared index the current sweep covers.
            k0: usize,
            k1: usize,
        }

        impl $kernel<'_> {
            /// One `MR`-row by `NR`-register tile at row `i0` and column `j0`.
            #[inline(always)]
            fn tile<S: pulp::Simd, const MR: usize, const NR: usize>(
                &mut self,
                simd: S,
                i0: usize,
                j0: usize,
            ) {
                let width = NR * S::$lanes;
                let mut acc = [[simd.$splat(0.0); NR]; MR];
                if self.k0 > 0 {
                    for (r, acc) in acc.iter_mut().enumerate() {
                        let (out, _) = S::$as_simd(&self.out[(i0 + r) * self.p + j0..][..width]);
                        acc.copy_from_slice(out);
                    }
                }
                for kk in self.k0..self.k1 {
                    let (b, _) = S::$as_simd(&self.b[kk * self.p + j0..][..width]);
                    for (r, acc) in acc.iter_mut().enumerate() {
                        let a = simd.$splat(self.a[(i0 + r) * self.k + kk]);
                        for (acc, &b) in acc.iter_mut().zip(b) {
                            *acc = simd.$fma(a, b, *acc);
                        }
                    }
                }
                for (r, acc) in acc.iter().enumerate() {
                    let (out, _) =
                        S::$as_mut_simd(&mut self.out[(i0 + r) * self.p + j0..][..width]);
                    out.copy_from_slice(acc);
                }
            }

            /// Every row tile of the column panel at `j0`.
            #[inline(always)]
            fn panel<S: pulp::Simd, const NR: usize>(&mut self, simd: S, j0: usize) {
                let mut i0 = 0;
                while i0 + ROW_TILE <= self.m {
                    self.tile::<S, ROW_TILE, NR>(simd, i0, j0);
                    i0 += ROW_TILE;
                }
                match self.m - i0 {
                    5 => self.tile::<S, 5, NR>(simd, i0, j0),
                    4 => self.tile::<S, 4, NR>(simd, i0, j0),
                    3 => self.tile::<S, 3, NR>(simd, i0, j0),
                    2 => self.tile::<S, 2, NR>(simd, i0, j0),
                    1 => self.tile::<S, 1, NR>(simd, i0, j0),
                    _ => {}
                }
            }
        }

        impl pulp::WithSimd for $kernel<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: pulp::Simd>(mut self, simd: S) {
                loop {
                    self.k1 = (self.k0 + K_BLOCK).min(self.k);
                    self.sweep(simd);
                    if self.k1 >= self.k {
                        break;
                    }
                    self.k0 = self.k1;
                }
            }
        }

        impl $kernel<'_> {
            /// Every column panel over the current block of the shared index.
            #[inline(always)]
            fn sweep<S: pulp::Simd>(&mut self, simd: S) {
                let lanes = S::$lanes;
                let mut j0 = 0;
                while j0 + 2 * lanes <= self.p {
                    self.panel::<S, 2>(simd, j0);
                    j0 += 2 * lanes;
                }
                while j0 + lanes <= self.p {
                    self.panel::<S, 1>(simd, j0);
                    j0 += lanes;
                }
                let scalar = pulp::Scalar::new();
                while j0 < self.p {
                    self.panel::<pulp::Scalar, 1>(scalar, j0);
                    j0 += 1;
                }
            }
        }

        /// `out = a · b` for row-major `a` `(m, k)` and `b` `(k, p)`;
        /// `out` is `(m, p)` and overwritten. Large products split their
        /// rows over the rayon pool.
        pub(super) fn $name(a: &[$t], b: &[$t], m: usize, k: usize, p: usize, out: &mut [$t]) {
            assert!(
                a.len() >= m * k && b.len() >= k * p && out.len() >= m * p,
                "matrix sizes disagree"
            );
            if p == 0 || m == 0 {
                return;
            }
            let out = &mut out[..m * p];
            if m * k * p < PARALLEL_WORK || m <= PARALLEL_ROWS {
                pulp::Arch::new().dispatch($kernel {
                    a,
                    b,
                    m,
                    k,
                    p,
                    out,
                    k0: 0,
                    k1: 0,
                });
                return;
            }
            out.par_chunks_mut(PARALLEL_ROWS * p)
                .zip(a[..m * k].par_chunks(PARALLEL_ROWS * k))
                .for_each(|(out, a)| {
                    let m = out.len() / p;
                    pulp::Arch::new().dispatch($kernel {
                        a,
                        b,
                        m,
                        k,
                        p,
                        out,
                        k0: 0,
                        k1: 0,
                    });
                });
        }
    };
}

matmul_impl!(
    matmul_f32,
    MatMulF32,
    f32,
    F32_LANES,
    splat_f32s,
    mul_add_f32s,
    as_simd_f32s,
    as_mut_simd_f32s
);
matmul_impl!(
    matmul_f64,
    MatMulF64,
    f64,
    F64_LANES,
    splat_f64s,
    mul_add_f64s,
    as_simd_f64s,
    as_mut_simd_f64s
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The same fused multiply-adds in the same order, one element at a time.
    fn reference(a: &[f64], b: &[f64], m: usize, k: usize, p: usize) -> Vec<f64> {
        let mut out = vec![0.0; m * p];
        for i in 0..m {
            for j in 0..p {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc = a[i * k + kk].mul_add(b[kk * p + j], acc);
                }
                out[i * p + j] = acc;
            }
        }
        out
    }

    fn values(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn every_shape_matches_the_scalar_order_bit_for_bit() {
        for &(m, k, p) in &[
            (1, 1, 1),
            (3, 5, 7),
            (4, 8, 16),
            (5, 17, 33),
            (13, 31, 65),
            (37, 9, 3),
            (0, 4, 4),
            (4, 0, 4),
        ] {
            let a = values(m * k, 1);
            let b = values(k * p, 2);
            let mut out = vec![f64::NAN; m * p];
            matmul_f64(&a, &b, m, k, p, &mut out);
            assert_eq!(out, reference(&a, &b, m, k, p), "f64 {m}x{k}x{p}");

            let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            let mut out32 = vec![f32::NAN; m * p];
            matmul_f32(&a32, &b32, m, k, p, &mut out32);
            for i in 0..m {
                for j in 0..p {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc = a32[i * k + kk].mul_add(b32[kk * p + j], acc);
                    }
                    assert_eq!(out32[i * p + j], acc, "f32 {m}x{k}x{p} at ({i}, {j})");
                }
            }
        }
    }

    #[test]
    fn the_parallel_split_changes_nothing() {
        let (m, k, p) = (230, 380, 512);
        assert!(m * k * p >= PARALLEL_WORK);
        let a = values(m * k, 3);
        let b = values(k * p, 4);
        let mut out = vec![0.0; m * p];
        matmul_f64(&a, &b, m, k, p, &mut out);
        assert_eq!(out, reference(&a, &b, m, k, p));
    }
}

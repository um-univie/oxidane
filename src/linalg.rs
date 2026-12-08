//! Small dense linear algebra: Cholesky solves, symmetric eigenpairs by
//! Jacobi rotations, and optimal superposition of point sets.
//!
//! All routines are deterministic (fixed summation order) and allocate
//! nothing beyond their return values.

use std::fmt;

/// Error from the routines in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinalgError {
    /// An input slice has the wrong length.
    DimensionMismatch {
        /// Length the other arguments imply.
        expected: usize,
        /// Length that was passed.
        found: usize,
    },
    /// The matrix is not numerically symmetric positive definite: the pivot
    /// of `row` was not positive and finite.
    NotPositiveDefinite {
        /// Row at which the bad pivot appeared.
        row: usize,
    },
}

impl fmt::Display for LinalgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, found } => {
                write!(f, "expected length {expected}, found {found}")
            }
            Self::NotPositiveDefinite { row } => {
                write!(f, "matrix is not positive definite (pivot of row {row})")
            }
        }
    }
}

impl std::error::Error for LinalgError {}

fn check_len(found: usize, expected: usize) -> Result<(), LinalgError> {
    if found == expected {
        Ok(())
    } else {
        Err(LinalgError::DimensionMismatch { expected, found })
    }
}

/// Dot product with four independent partial sums so the compiler can keep
/// them in SIMD lanes; the summation order is fixed, so results are
/// reproducible across runs and targets.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, a_rest) = a.as_chunks::<4>();
    let (b4, b_rest) = b.as_chunks::<4>();
    let mut acc = [0.0f64; 4];
    for (x, y) in a4.iter().zip(b4) {
        for lane in 0..4 {
            acc[lane] += x[lane] * y[lane];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in a_rest.iter().zip(b_rest) {
        sum += x * y;
    }
    sum
}

/// Solves `A x = b` for symmetric positive definite `A` by Cholesky
/// factorisation `A = L Lᵀ`.
///
/// `a` is the `n × n` matrix in row-major order; only its lower triangle is
/// read, and it is overwritten with `L`. `b` is overwritten with `x`.
/// Uses the row-oriented Cholesky–Crout form (Golub & Van Loan, *Matrix
/// Computations*, 4th ed., Alg. 4.2.1), whose inner products run over
/// contiguous rows. Cost `n³/3` flops, no allocation.
///
/// ```
/// use oxidane::linalg::cholesky_solve_in_place;
///
/// let mut a = [4.0, 2.0, 2.0, 3.0];
/// let mut b = [2.0, 1.0];
/// cholesky_solve_in_place(&mut a, 2, &mut b).unwrap();
/// assert!((b[0] - 0.5).abs() < 1e-15 && b[1].abs() < 1e-15);
/// ```
///
/// # Errors
/// [`LinalgError::DimensionMismatch`] if `a.len() != n * n` or
/// `b.len() != n`; [`LinalgError::NotPositiveDefinite`] if a pivot is not
/// positive and finite, in which case `a` holds a partial factor.
pub fn cholesky_solve_in_place(a: &mut [f64], n: usize, b: &mut [f64]) -> Result<(), LinalgError> {
    check_len(a.len(), n * n)?;
    check_len(b.len(), n)?;

    for i in 0..n {
        let (done, rest) = a.split_at_mut(i * n);
        let row_i = &mut rest[..n];
        for j in 0..i {
            let row_j = &done[j * n..j * n + j];
            let s = row_i[j] - dot(&row_i[..j], row_j);
            row_i[j] = s / done[j * n + j];
        }
        let pivot = row_i[i] - dot(&row_i[..i], &row_i[..i]);
        if !(pivot > 0.0 && pivot.is_finite()) {
            return Err(LinalgError::NotPositiveDefinite { row: i });
        }
        row_i[i] = pivot.sqrt();
    }

    // Forward substitution L y = b.
    for i in 0..n {
        let row = &a[i * n..i * n + i];
        b[i] = (b[i] - dot(row, &b[..i])) / a[i * n + i];
    }
    // Back substitution Lᵀ x = y, column by column so L is read by rows.
    for i in (0..n).rev() {
        b[i] /= a[i * n + i];
        let xi = b[i];
        let row = &a[i * n..i * n + i];
        for (bk, lik) in b[..i].iter_mut().zip(row) {
            *bk -= lik * xi;
        }
    }
    Ok(())
}

/// Most cyclic Jacobi sweeps [`symmetric_eigen`] performs. Convergence is
/// quadratic once off-diagonal entries are small (Golub & Van Loan §8.5.5),
/// so small matrices converge in well under ten sweeps.
const MAX_JACOBI_SWEEPS: usize = 50;

/// Eigenvalues and eigenvectors of a symmetric `N × N` matrix by the cyclic
/// Jacobi method (Golub & Van Loan, *Matrix Computations*, 4th ed.,
/// Alg. 8.5.3).
///
/// Returns `(values, vectors)` with eigenvector `k` in column `k` of
/// `vectors`, unsorted. Only the upper triangle of `a` is read. Accurate to
/// a small multiple of machine precision relative to `‖A‖_F`. Cost
/// `O(N³)` per sweep; meant for small `N`.
// Index loops mirror the textbook algorithm's notation.
#[allow(clippy::needless_range_loop)]
pub fn symmetric_eigen<const N: usize>(a: &[[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut m = *a;
    for i in 0..N {
        for j in 0..i {
            m[i][j] = m[j][i];
        }
    }
    let mut v = [[0.0; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let frobenius_sq: f64 = m.iter().flatten().map(|x| x * x).sum();
    let tolerance_sq = (f64::EPSILON * f64::EPSILON) * frobenius_sq;

    for _ in 0..MAX_JACOBI_SWEEPS {
        let off_sq: f64 = (0..N)
            .flat_map(|i| (0..N).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i][j] * m[i][j])
            .sum();
        if off_sq <= tolerance_sq {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                if m[p][q] == 0.0 {
                    continue;
                }
                // Symmetric 2×2 Schur decomposition (G&VL Alg. 8.5.1).
                let tau = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for k in 0..N {
                    let (mkp, mkq) = (m[k][p], m[k][q]);
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for k in 0..N {
                    let (mpk, mqk) = (m[p][k], m[q][k]);
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    (std::array::from_fn(|i| m[i][i]), v)
}

/// Rotation matrix `R` that best superimposes `mobile` onto `reference`,
/// both already centred at their centroids: it minimises
/// `Σ_i ‖reference_i − R · mobile_i‖²` over proper rotations.
///
/// Uses Horn's closed-form quaternion solution (B. K. P. Horn, *J. Opt. Soc.
/// Am. A* **4**, 629 (1987)): the optimal unit quaternion is the eigenvector
/// of the largest eigenvalue of a symmetric 4 × 4 matrix built from the
/// cross-covariance. This solves the same problem as the SVD-based Kabsch
/// algorithm and never returns a reflection. When the largest eigenvalue is
/// degenerate (collinear atoms, fewer than three atoms) every rotation in the
/// eigenspace is optimal and one of them is returned. Cost `O(n)`.
///
/// ```
/// use oxidane::linalg::{optimal_rotation, rotate};
///
/// let mobile = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]];
/// // The same points turned 90 degrees about z.
/// let reference = mobile.map(|[x, y, z]| [-y, x, z]);
/// let r = optimal_rotation(&reference, &mobile).unwrap();
/// let moved = rotate(&r, mobile[2]);
/// assert!((moved[0] + 2.0).abs() < 1e-12 && moved[1].abs() < 1e-12);
/// ```
///
/// # Errors
/// [`LinalgError::DimensionMismatch`] if the slices differ in length.
pub fn optimal_rotation(
    reference: &[[f64; 3]],
    mobile: &[[f64; 3]],
) -> Result<[[f64; 3]; 3], LinalgError> {
    check_len(mobile.len(), reference.len())?;
    // s[a][b] = Σ mobile_a · reference_b
    let mut s = [[0.0; 3]; 3];
    for (x, y) in mobile.iter().zip(reference) {
        for a in 0..3 {
            for b in 0..3 {
                s[a][b] += x[a] * y[b];
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (values, vectors) = symmetric_eigen(&n);
    let mut best = 0;
    for k in 1..4 {
        if values[k] > values[best] {
            best = k;
        }
    }
    let q: [f64; 4] = std::array::from_fn(|i| vectors[i][best]);
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [q0, q1, q2, q3] = q.map(|x| x / norm);
    Ok([
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ])
}

/// `R · x` for a 3 × 3 matrix and a 3-vector.
#[inline]
pub fn rotate(r: &[[f64; 3]; 3], x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| r[i][0] * x[0] + r[i][1] * x[1] + r[i][2] * x[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers in [-1, 1) for test inputs.
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn centroid(points: &[[f64; 3]]) -> [f64; 3] {
        let mut c = [0.0; 3];
        for p in points {
            for k in 0..3 {
                c[k] += p[k];
            }
        }
        c.map(|x| x / points.len() as f64)
    }

    #[test]
    fn rejects_mismatched_lengths() {
        let mut a = [1.0; 4];
        let mut b = [1.0; 3];
        assert_eq!(
            cholesky_solve_in_place(&mut a, 2, &mut b),
            Err(LinalgError::DimensionMismatch {
                expected: 2,
                found: 3
            })
        );
        assert!(optimal_rotation(&[[0.0; 3]; 2], &[[0.0; 3]; 3]).is_err());
    }

    fn rotation_about(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let [x, y, z] = axis.map(|a| a / n);
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    }

    #[test]
    fn cholesky_solves_spd_system() {
        let mut seed = 7;
        let n = 37;
        let b_mat: Vec<f64> = (0..n * n).map(|_| noise(&mut seed)).collect();
        // A = Bᵀ B + n I is symmetric positive definite.
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (0..n)
                    .map(|k| b_mat[k * n + i] * b_mat[k * n + j])
                    .sum::<f64>()
                    + if i == j { n as f64 } else { 0.0 };
            }
        }
        let x_true: Vec<f64> = (0..n).map(|_| noise(&mut seed)).collect();
        let mut rhs: Vec<f64> = (0..n)
            .map(|i| dot(&a[i * n..(i + 1) * n], &x_true))
            .collect();
        let mut factor = a.clone();
        cholesky_solve_in_place(&mut factor, n, &mut rhs).unwrap();
        for (x, t) in rhs.iter().zip(&x_true) {
            assert!((x - t).abs() < 1e-12, "{x} vs {t}");
        }
    }

    #[test]
    fn cholesky_rejects_indefinite() {
        let mut a = vec![1.0, 2.0, 2.0, 1.0];
        let mut b = vec![1.0, 1.0];
        assert_eq!(
            cholesky_solve_in_place(&mut a, 2, &mut b),
            Err(LinalgError::NotPositiveDefinite { row: 1 })
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn jacobi_reconstructs_matrix() {
        let mut seed = 11;
        let mut a = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in i..4 {
                a[i][j] = noise(&mut seed);
                a[j][i] = a[i][j];
            }
        }
        let (values, v) = symmetric_eigen(&a);
        for i in 0..4 {
            for j in 0..4 {
                let rebuilt: f64 = (0..4).map(|k| v[i][k] * values[k] * v[j][k]).sum();
                assert!((rebuilt - a[i][j]).abs() < 1e-13);
                let ortho: f64 = (0..4).map(|k| v[k][i] * v[k][j]).sum();
                assert!((ortho - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn recovers_known_rotation() {
        let mut seed = 3;
        let mobile: Vec<[f64; 3]> = (0..12)
            .map(|_| [noise(&mut seed), noise(&mut seed), noise(&mut seed)])
            .collect();
        let c = centroid(&mobile);
        let mobile: Vec<[f64; 3]> = mobile
            .iter()
            .map(|p| [p[0] - c[0], p[1] - c[1], p[2] - c[2]])
            .collect();
        for (axis, angle) in [
            ([1.0, 2.0, 3.0], 0.7),
            ([0.0, 0.0, 1.0], 3.1),
            ([1.0, -1.0, 0.5], 2.0),
        ] {
            let r_true = rotation_about(axis, angle);
            let reference: Vec<[f64; 3]> = mobile.iter().map(|&p| rotate(&r_true, p)).collect();
            let r = optimal_rotation(&reference, &mobile).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    assert!((r[i][j] - r_true[i][j]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn rotation_is_proper_and_locally_optimal() {
        let mut seed = 5;
        let mobile: Vec<[f64; 3]> = (0..9)
            .map(|_| [noise(&mut seed), noise(&mut seed), noise(&mut seed)])
            .collect();
        // A mirror image: the best proper rotation must not reflect.
        let reference: Vec<[f64; 3]> = mobile
            .iter()
            .map(|p| [-p[0] + 0.1 * noise(&mut seed), p[1], p[2]])
            .collect();
        let rc = centroid(&reference);
        let mc = centroid(&mobile);
        let reference: Vec<[f64; 3]> = reference
            .iter()
            .map(|p| [p[0] - rc[0], p[1] - rc[1], p[2] - rc[2]])
            .collect();
        let mobile: Vec<[f64; 3]> = mobile
            .iter()
            .map(|p| [p[0] - mc[0], p[1] - mc[1], p[2] - mc[2]])
            .collect();
        let r = optimal_rotation(&reference, &mobile).unwrap();
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!((det - 1.0).abs() < 1e-12);
        let cost = |r: &[[f64; 3]; 3]| -> f64 {
            reference
                .iter()
                .zip(&mobile)
                .map(|(y, &x)| {
                    let rx = rotate(r, x);
                    (0..3).map(|c| (y[c] - rx[c]).powi(2)).sum::<f64>()
                })
                .sum()
        };
        let best = cost(&r);
        for axis in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ] {
            for angle in [-1e-3, 1e-3] {
                let d = rotation_about(axis, angle);
                let perturbed: [[f64; 3]; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| (0..3).map(|k| d[i][k] * r[k][j]).sum())
                });
                assert!(cost(&perturbed) >= best - 1e-12);
            }
        }
    }
}

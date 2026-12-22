//! Promolecular electron densities and point-charge electrostatic potentials.
//!
//! The promolecular density is the sum of spherical free-atom densities
//! placed at the nuclei. It has no bonding density, but its contours follow
//! the molecular shape: the 0.001 e/bohr³ contour is close to the van der
//! Waals surface (Bader et al., J. Am. Chem. Soc. 109, 7968 (1987)), and
//! promolecular densities are the basis of the NCI method (Johnson et al.,
//! J. Am. Chem. Soc. 132, 6498 (2010)).
//!
//! Free atoms H to Ar use the Hartree-Fock density fits of Johnson et al.
//! (`chemistry_consts::promolecular`). Heavier atoms use Slater-type orbitals
//! with exponents from Slater's rules (Phys. Rev. 36, 57 (1930)) and the
//! Madelung (n + l, n) filling order. The Slater model is a heuristic: it
//! ignores the roughly twenty elements whose ground states break the
//! Madelung order (Cr, Cu, Nb, Mo, Pd, ...), and against the fits for H to Ar
//! its 0.001 e/bohr³ contour radius is off by -22.5 % (Ne) to +17.0 % (Al),
//! and too small for most second-row p elements. Every atom is neutral.

use crate::portable_math::PortableMath;
use rayon::prelude::*;

use super::{Grid, positions_bohr};
use crate::molecule::molecular_geometry::MolecularGeometry;
use chemistry_consts::promolecular::PROMOLECULAR_DENSITY_FITS;
use chemistry_consts::slater::{
    SLATER_DEEP_INNER, SLATER_EFFECTIVE_N, SLATER_NEXT_INNER_SHELL, SLATER_SAME_GROUP,
    SLATER_SAME_GROUP_1S,
};

/// Density below which an atom's contribution is dropped, in e/bohr³. Ten
/// orders of magnitude below the 0.001 e/bohr³ surface contour.
pub const DENSITY_CUTOFF: f64 = 1e-13;

/// Largest radius searched for the density cutoff, in bohr.
const MAX_CUTOFF_RADIUS: f64 = 60.0;

/// Radial step of the cutoff search, in bohr.
const CUTOFF_SEARCH_STEP: f64 = 0.01;

/// Largest atomic number with a ground-state configuration here.
pub const MAX_ATOMIC_NUMBER: u8 = 118;

/// One Slater group of a free atom: its electrons share one radial function
/// `R(r) = N r^(n*-1) exp(-ζ r)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlaterShell {
    /// Principal quantum number.
    pub n: u8,
    /// Angular momentum of the group: 1 for an `sp` group, 2 for `d`, 3 for `f`.
    pub kind: u8,
    /// Number of electrons in the group.
    pub electrons: u32,
    /// Orbital exponent ζ = (Z - s) / n*, in 1/bohr.
    pub exponent: f64,
    /// Effective principal quantum number n*.
    pub effective_n: f64,
}

/// Where a free-atom density comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityModel {
    /// The Hartree-Fock fits of Johnson et al. (2010), H to Ar.
    HartreeFockFit,
    /// Slater-type orbitals with Slater's rules exponents.
    SlaterRules,
}

/// A spherical free-atom electron density `ρ(r) = Σ c r^p exp(-a r)`.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomicDensity {
    pub model: DensityModel,
    /// `(c, p, a)` per term; `c` in e/bohr^(3+p), `a` in 1/bohr.
    terms: Vec<(f64, f64, f64)>,
    /// Radius beyond which the density stays below [`DENSITY_CUTOFF`], bohr.
    pub cutoff_radius: f64,
}

impl AtomicDensity {
    fn new(model: DensityModel, terms: Vec<(f64, f64, f64)>) -> AtomicDensity {
        let mut density = AtomicDensity {
            model,
            terms,
            cutoff_radius: MAX_CUTOFF_RADIUS,
        };
        density.cutoff_radius = cutoff_radius(&density);
        density
    }

    /// Electron density at distance `r` (bohr) from the nucleus, e/bohr³.
    #[inline]
    pub fn at(&self, r: f64) -> f64 {
        self.terms
            .iter()
            .map(|&(c, p, a)| {
                if p == 0.0 {
                    c * (-a * r).exp_portable()
                } else {
                    c * r.powf_portable(p) * (-a * r).exp_portable()
                }
            })
            .sum()
    }
}

/// The free-atom density used for atomic number `z`: the Hartree-Fock fit
/// for H to Ar, the Slater model of the neutral atom above, `None` for 0
/// or above [`MAX_ATOMIC_NUMBER`].
pub fn atomic_density(z: u8) -> Option<AtomicDensity> {
    match z {
        1..=18 => {
            let terms = PROMOLECULAR_DENSITY_FITS[usize::from(z) - 1]
                .iter()
                .filter(|&&(c, _)| c != 0.0)
                .map(|&(c, length)| (c, 0.0, 1.0 / length))
                .collect();
            Some(AtomicDensity::new(DensityModel::HartreeFockFit, terms))
        }
        _ => slater_atom(z, u32::from(z)).map(|atom| atom.density),
    }
}

/// The Slater-type orbital model of one free atom or ion.
#[derive(Debug, Clone, PartialEq)]
pub struct SlaterAtom {
    /// The occupied groups, innermost first.
    pub shells: Vec<SlaterShell>,
    /// The density of all groups together.
    pub density: AtomicDensity,
}

impl SlaterAtom {
    /// Number of electrons.
    pub fn electrons(&self) -> u32 {
        self.shells.iter().map(|s| s.electrons).sum()
    }
}

/// Subshells `(n, l)` in Madelung order: increasing `n + l`, then `n`.
fn madelung_order() -> impl Iterator<Item = (u8, u8)> {
    (1u8..=8).flat_map(|sum| {
        (0..sum).rev().filter_map(move |l| {
            let n = sum - l;
            (l < n && n <= 7 && l <= 3).then_some((n, l))
        })
    })
}

/// Slater group of a subshell: `sp` groups share one entry.
fn group_of(n: u8, l: u8) -> (u8, u8) {
    (n, l.max(1))
}

/// The free atom of atomic number `z` carrying `electrons` electrons, or
/// `None` for `z` outside 1..=[`MAX_ATOMIC_NUMBER`], or no electrons.
///
/// Electrons fill subshells in Madelung order; an ion takes the neutral
/// atom's filling truncated or extended in the same order. Complexity is
/// constant per atom.
pub fn slater_atom(z: u8, electrons: u32) -> Option<SlaterAtom> {
    if z == 0 || z > MAX_ATOMIC_NUMBER || electrons == 0 {
        return None;
    }
    // Fill subshells, then merge s and p of one shell into Slater groups.
    let mut groups: Vec<((u8, u8), u32)> = Vec::new();
    let mut left = electrons;
    for (n, l) in madelung_order() {
        if left == 0 {
            break;
        }
        let take = left.min(2 * (2 * u32::from(l) + 1));
        left -= take;
        let key = group_of(n, l);
        match groups.iter_mut().find(|(g, _)| *g == key) {
            Some((_, count)) => *count += take,
            None => groups.push((key, take)),
        }
    }
    if left > 0 {
        // More electrons than the 7p shell holds.
        return None;
    }
    // Slater's ordering of groups: by n, then sp < d < f.
    groups.sort_by_key(|&(key, _)| key);

    let charge = f64::from(z);
    let mut shells = Vec::with_capacity(groups.len());
    for (index, &((n, kind), count)) in groups.iter().enumerate() {
        let same = if n == 1 {
            SLATER_SAME_GROUP_1S
        } else {
            SLATER_SAME_GROUP
        };
        let mut screening = f64::from(count - 1) * same;
        for &((inner_n, _), inner_count) in &groups[..index] {
            let per_electron = if kind == 1 {
                // s and p: one shell down screens 0.85, deeper shells 1.
                // Groups of the same n to the left of sp do not exist.
                if inner_n + 1 == n {
                    SLATER_NEXT_INNER_SHELL
                } else {
                    SLATER_DEEP_INNER
                }
            } else {
                SLATER_DEEP_INNER
            };
            screening += f64::from(inner_count) * per_electron;
        }
        let effective_n = SLATER_EFFECTIVE_N[usize::from(n) - 1];
        // A heavy anion could screen its outer group completely; keep the
        // exponent positive so the orbital stays normalisable.
        let effective_charge = (charge - screening).max(MIN_EFFECTIVE_CHARGE);
        shells.push(SlaterShell {
            n,
            kind,
            electrons: count,
            exponent: effective_charge / effective_n,
            effective_n,
        });
    }

    let terms = shells
        .iter()
        .map(|shell| {
            let two_n = 2.0 * shell.effective_n;
            let alpha = 2.0 * shell.exponent;
            let normalisation =
                (alpha.ln_portable() * (two_n + 1.0) - ln_gamma(two_n + 1.0)).exp_portable();
            let c = f64::from(shell.electrons) * normalisation / (4.0 * std::f64::consts::PI);
            (c, two_n - 2.0, alpha)
        })
        .collect();
    let density = AtomicDensity::new(DensityModel::SlaterRules, terms);
    Some(SlaterAtom { shells, density })
}

/// Smallest effective nuclear charge allowed for a group, in e.
const MIN_EFFECTIVE_CHARGE: f64 = 0.05;

/// Radius beyond which the density is below [`DENSITY_CUTOFF`]: the last
/// sampled radius above it, plus one step. The density of every group falls
/// monotonically beyond its maximum at `(n* - 1)/ζ`, so sampling outward
/// from the last maximum finds the crossing.
fn cutoff_radius(atom: &AtomicDensity) -> f64 {
    let steps = (MAX_CUTOFF_RADIUS / CUTOFF_SEARCH_STEP) as usize;
    (0..=steps)
        .rev()
        .map(|i| i as f64 * CUTOFF_SEARCH_STEP)
        .find(|&r| atom.at(r) > DENSITY_CUTOFF)
        .map_or(CUTOFF_SEARCH_STEP, |r| {
            (r + CUTOFF_SEARCH_STEP).min(MAX_CUTOFF_RADIUS)
        })
}

/// Natural logarithm of Γ(x) for x ≥ 0.5, by the Lanczos approximation
/// (C. Lanczos, SIAM J. Numer. Anal. B 1, 86 (1964)) with Godfrey's g = 7,
/// n = 9 coefficients; relative error below 1e-13 on this range.
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let series = COEFFICIENTS[1..]
        .iter()
        .enumerate()
        .fold(COEFFICIENTS[0], |sum, (i, &c)| {
            sum + c / (x + (i + 1) as f64)
        });
    let t = x + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln_portable() + (x + 0.5) * t.ln_portable() - t
        + series.ln_portable()
}

/// Promolecular electron density of `molecule` at every point of `grid`,
/// in e/bohr³, replacing the grid's values.
///
/// Atoms are neutral whatever their formal charge, as in the usual
/// definition of the promolecule. Atoms with atomic number 0 or above
/// [`MAX_ATOMIC_NUMBER`] contribute nothing. The sum runs
/// over atoms in input order for every point, so the result does not depend
/// on the number of threads. Cost is O(points within each atom's cutoff
/// radius), about O(N · (r_cut / spacing)³) for N atoms.
pub fn promolecular_density(molecule: &MolecularGeometry, grid: &mut Grid) {
    let atoms = molecule_atoms(molecule);
    let positions = positions_bohr(molecule);
    fill_density(&atoms, &positions, grid);
}

/// Promolecular density of `molecule` at arbitrary positions in bohr.
pub fn promolecular_density_at(molecule: &MolecularGeometry, points: &[[f64; 3]]) -> Vec<f64> {
    let atoms = molecule_atoms(molecule);
    let positions = positions_bohr(molecule);
    points
        .par_iter()
        .map(|&p| {
            atoms
                .iter()
                .zip(&positions)
                .filter_map(|(atom, &centre)| {
                    let atom = atom.as_ref()?;
                    let r = distance(p, centre);
                    (r < atom.cutoff_radius).then(|| atom.at(r))
                })
                .sum()
        })
        .collect()
}

fn molecule_atoms(molecule: &MolecularGeometry) -> Vec<Option<AtomicDensity>> {
    let mut cache: Vec<Option<Option<AtomicDensity>>> =
        vec![None; usize::from(MAX_ATOMIC_NUMBER) + 1];
    molecule
        .atomic_numbers
        .iter()
        .map(|&z| match cache.get_mut(usize::from(z)) {
            Some(slot) => slot.get_or_insert_with(|| atomic_density(z)).clone(),
            None => None,
        })
        .collect()
}

fn fill_density(atoms: &[Option<AtomicDensity>], positions: &[[f64; 3]], grid: &mut Grid) {
    let [ni, nj, nk] = grid.shape();
    // Per atom: fractional centre and the index ranges its cutoff sphere
    // can reach, so each slab only visits atoms that touch it.
    let reach: Vec<_> = atoms
        .iter()
        .zip(positions)
        .filter_map(|(atom, &centre)| {
            let atom = atom.as_ref()?;
            let f = grid.to_fractional(centre);
            let half = grid.steps_within(atom.cutoff_radius);
            let range = |axis: usize, n: usize| {
                let low = (f[axis] - half[axis]).ceil().max(0.0);
                let high = (f[axis] + half[axis]).floor().min(n as f64 - 1.0);
                (low <= high).then_some((low as usize, high as usize))
            };
            Some((atom, centre, range(0, ni)?, range(1, nj)?, range(2, nk)?))
        })
        .collect();
    let template = grid.clone();
    grid.values
        .par_chunks_mut(nj * nk)
        .enumerate()
        .for_each(|(i, slab)| {
            slab.fill(0.0);
            for (atom, centre, (i0, i1), (j0, j1), (k0, k1)) in &reach {
                if i < *i0 || i > *i1 {
                    continue;
                }
                let cutoff_squared = atom.cutoff_radius * atom.cutoff_radius;
                for j in *j0..=*j1 {
                    for k in *k0..=*k1 {
                        let p = template.point(i, j, k);
                        let squared = distance_squared(p, *centre);
                        if squared < cutoff_squared {
                            slab[j * nk + k] += atom.at(squared.sqrt());
                        }
                    }
                }
            }
        });
}

/// Electrostatic potential of point charges at each of `points`, in
/// hartree per elementary charge: `V(r) = Σ q_a / |r - R_a|`. Charges in
/// e, positions and points in bohr. A point on a charge gives an infinite
/// potential. Cost O(points · charges).
///
/// Multiply by `chemistry_consts::HARTREE_KCAL_PER_MOL` for kcal/(mol·e) or
/// by `HARTREE_EV` for volts.
pub fn point_charge_potential(
    charges: &[f64],
    positions: &[[f64; 3]],
    points: &[[f64; 3]],
) -> Vec<f64> {
    points
        .par_iter()
        .map(|&p| {
            charges
                .iter()
                .zip(positions)
                .map(|(&q, &r)| q / distance(p, r))
                .sum()
        })
        .collect()
}

#[inline]
fn distance_squared(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi_portable(2) + (a[1] - b[1]).powi_portable(2) + (a[2] - b[2]).powi_portable(2)
}

#[inline]
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    distance_squared(a, b).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn ln_gamma_matches_factorials_and_the_half_integer_value() {
        let mut factorial = 1.0f64;
        for n in 1..20 {
            assert!(
                (ln_gamma(n as f64) - factorial.ln_portable()).abs() < 1e-12,
                "Γ({n})"
            );
            factorial *= n as f64;
        }
        assert!((ln_gamma(0.5) - PI.sqrt().ln_portable()).abs() < 1e-12);
    }

    #[test]
    fn slater_exponents_match_textbook_effective_charges() {
        // Z_eff of carbon 2p: 6 - (3·0.35 + 2·0.85) = 3.25.
        let carbon = slater_atom(6, 6).unwrap();
        assert_eq!(carbon.shells.len(), 2);
        assert!((carbon.shells[1].exponent * 2.0 - 3.25).abs() < 1e-12);
        // Zinc: 3d Z_eff = 30 - (9·0.35 + 18·1) = 8.85,
        // 4s Z_eff = 30 - (0.35 + 18·0.85 + 10·1) = 4.35.
        let zinc = slater_atom(30, 30).unwrap();
        let d = zinc
            .shells
            .iter()
            .find(|s| s.n == 3 && s.kind == 2)
            .unwrap();
        let s4 = zinc.shells.iter().find(|s| s.n == 4).unwrap();
        assert!((d.exponent * 3.0 - 8.85).abs() < 1e-12);
        assert!((s4.exponent * 3.7 - 4.35).abs() < 1e-12);
        assert_eq!(zinc.electrons(), 30);
    }

    #[test]
    fn every_element_integrates_to_its_electron_count() {
        for z in 1..=MAX_ATOMIC_NUMBER {
            let atom = slater_atom(z, u32::from(z)).unwrap();
            // ∫ 4π r² ρ(r) dr by the trapezoidal rule on a fine radial grid.
            let step = 1e-4;
            let count = (atom.density.cutoff_radius / step) as usize;
            let integral: f64 = (1..count)
                .map(|i| {
                    let r = i as f64 * step;
                    4.0 * PI * r * r * atom.density.at(r)
                })
                .sum::<f64>()
                * step;
            let electrons = f64::from(z);
            assert!(
                (integral - electrons).abs() < 1e-3 * electrons,
                "Z = {z}: {integral}"
            );
        }
    }

    #[test]
    fn fitted_atoms_reproduce_the_published_contour_radii() {
        // Radius in bohr at which the fitted density falls to 0.001
        // e/bohr³, solved independently from the parameters of Johnson et
        // al. (2010); checks the fits are wired up as published.
        let reference = [
            (1u8, 2.983),
            (6, 3.872),
            (7, 3.498),
            (8, 3.165),
            (16, 3.956),
            (17, 4.040),
        ];
        for (z, want) in reference {
            let atom = atomic_density(z).unwrap();
            assert_eq!(atom.model, DensityModel::HartreeFockFit);
            assert!(
                atom.at(want - 0.001) > 0.001 && atom.at(want + 0.001) < 0.001,
                "Z = {z}"
            );
        }
        assert_eq!(atomic_density(35).unwrap().model, DensityModel::SlaterRules);
    }

    #[test]
    fn unsupported_atoms_are_none() {
        assert!(slater_atom(0, 1).is_none());
        assert!(atomic_density(0).is_none());
        assert!(atomic_density(119).is_none());
        assert!(slater_atom(119, 119).is_none());
        assert!(slater_atom(1, 0).is_none());
        assert!(slater_atom(1, 200).is_none());
    }

    #[test]
    fn point_charge_potential_is_coulombic() {
        let v = point_charge_potential(
            &[1.0, -0.5],
            &[[0.0; 3], [0.0, 0.0, 2.0]],
            &[[0.0, 0.0, 4.0]],
        );
        assert!((v[0] - (1.0 / 4.0 - 0.5 / 2.0)).abs() < 1e-15);
    }
}

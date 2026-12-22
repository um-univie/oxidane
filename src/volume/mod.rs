//! Volumetric data: scalar fields on regular grids, the Gaussian cube file
//! format, approximate electron densities and electrostatic potentials, and
//! isosurfaces.
//!
//! Lengths are in bohr and fields in atomic units throughout, as in cube
//! files. [`Grid::enclosing_molecule`] and [`promolecular_density`] take a
//! [`MolecularGeometry`] in ångström and convert it.
//!
//! ```
//! use oxidane::prelude::*;
//! use oxidane::volume::{isosurface, promolecular_density, Grid};
//!
//! let water = MolecularGraph::from_smiles_single("O").unwrap().embed_3d().unwrap();
//! let mut grid = Grid::enclosing_molecule(&water, 0.3, 4.0).unwrap();
//! promolecular_density(&water, &mut grid);
//! // The 0.001 e/bohr³ contour is a common choice of molecular surface.
//! let surface = isosurface(&grid, 0.001);
//! assert!(surface.triangles.len() > 100);
//! ```

mod cube;
mod density;
mod isosurface;

pub use cube::{Cube, CubeAtom, CubeError};
pub use density::{
    AtomicDensity, DENSITY_CUTOFF, DensityModel, MAX_ATOMIC_NUMBER, SlaterAtom, SlaterShell,
    atomic_density, point_charge_potential, promolecular_density, promolecular_density_at,
    slater_atom,
};
pub use isosurface::{Mesh, isosurface};

use crate::molecule::molecular_geometry::MolecularGeometry;
use chemistry_consts::BOHR_RADIUS_ANGSTROM;

/// The most points a grid may hold: 2^27 values take 1 GiB as `f64`.
pub const MAX_GRID_POINTS: usize = 1 << 27;

/// Why a grid could not be made.
#[derive(Debug, Clone, PartialEq)]
pub enum GridError {
    /// A dimension has no points.
    EmptyDimension,
    /// The grid would hold more than [`MAX_GRID_POINTS`] values.
    TooLarge { points: u128 },
    /// The origin, an axis, the spacing or the margin is not finite, or the
    /// spacing is not positive.
    InvalidGeometry,
    /// The axes do not span three dimensions.
    SingularAxes,
    /// The number of values does not match the shape.
    ValueCount { expected: usize, found: usize },
    /// There are no positions to enclose.
    NoPositions,
}

impl std::fmt::Display for GridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyDimension => write!(f, "a grid dimension has no points"),
            Self::TooLarge { points } => {
                write!(
                    f,
                    "a grid of {points} points exceeds the limit of {MAX_GRID_POINTS}"
                )
            }
            Self::InvalidGeometry => write!(f, "grid geometry is not finite or not positive"),
            Self::SingularAxes => write!(f, "grid axes do not span three dimensions"),
            Self::ValueCount { expected, found } => {
                write!(f, "expected {expected} grid values, found {found}")
            }
            Self::NoPositions => write!(f, "no positions to enclose"),
        }
    }
}

impl std::error::Error for GridError {}

/// A scalar field sampled on a regular, possibly skewed grid.
///
/// Point `(i, j, k)` lies at `origin + i·axes[0] + j·axes[1] + k·axes[2]`
/// and its value is `values[(i·shape[1] + j)·shape[2] + k]`: the last index
/// runs fastest, as in cube files. Lengths are in bohr.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    origin: [f64; 3],
    axes: [[f64; 3]; 3],
    shape: [usize; 3],
    inverse: [[f64; 3]; 3],
    /// Field values in the order described above.
    pub values: Vec<f64>,
}

impl Grid {
    /// A grid of zeros.
    ///
    /// # Errors
    /// [`GridError`] if a dimension is empty, the grid holds more than
    /// [`MAX_GRID_POINTS`] values, the geometry is not finite or the axes
    /// are linearly dependent.
    pub fn new(
        origin: [f64; 3],
        axes: [[f64; 3]; 3],
        shape: [usize; 3],
    ) -> Result<Grid, GridError> {
        if shape.contains(&0) {
            return Err(GridError::EmptyDimension);
        }
        let points = shape.iter().map(|&n| n as u128).product::<u128>();
        if points > MAX_GRID_POINTS as u128 {
            return Err(GridError::TooLarge { points });
        }
        if !origin
            .iter()
            .chain(axes.iter().flatten())
            .all(|x| x.is_finite())
        {
            return Err(GridError::InvalidGeometry);
        }
        let inverse = invert(axes).ok_or(GridError::SingularAxes)?;
        Ok(Grid {
            origin,
            axes,
            shape,
            inverse,
            values: vec![0.0; points as usize],
        })
    }

    /// A grid with the given values.
    ///
    /// # Errors
    /// As [`Grid::new`], and [`GridError::ValueCount`] if `values` does not
    /// hold one value per point.
    pub fn with_values(
        origin: [f64; 3],
        axes: [[f64; 3]; 3],
        shape: [usize; 3],
        values: Vec<f64>,
    ) -> Result<Grid, GridError> {
        let mut grid = Grid::new(origin, axes, shape)?;
        if values.len() != grid.values.len() {
            return Err(GridError::ValueCount {
                expected: grid.values.len(),
                found: values.len(),
            });
        }
        grid.values = values;
        Ok(grid)
    }

    /// An axis-aligned grid with spacing `spacing` covering every position
    /// with at least `margin` to spare on each side. All lengths in bohr.
    ///
    /// # Errors
    /// [`GridError::NoPositions`] for an empty slice, and the errors of
    /// [`Grid::new`].
    pub fn enclosing(positions: &[[f64; 3]], spacing: f64, margin: f64) -> Result<Grid, GridError> {
        if !(spacing > 0.0 && spacing.is_finite() && margin >= 0.0 && margin.is_finite()) {
            return Err(GridError::InvalidGeometry);
        }
        let first = *positions.first().ok_or(GridError::NoPositions)?;
        let (mut low, mut high) = (first, first);
        for position in positions {
            for axis in 0..3 {
                low[axis] = low[axis].min(position[axis]);
                high[axis] = high[axis].max(position[axis]);
            }
        }
        let mut origin = [0.0; 3];
        let mut shape = [0usize; 3];
        for axis in 0..3 {
            let extent = high[axis] - low[axis] + 2.0 * margin;
            if !extent.is_finite() {
                return Err(GridError::InvalidGeometry);
            }
            let intervals = (extent / spacing).ceil();
            if intervals > MAX_GRID_POINTS as f64 {
                return Err(GridError::TooLarge { points: u128::MAX });
            }
            shape[axis] = intervals as usize + 1;
            // Centre the grid on the positions.
            let covered = (shape[axis] - 1) as f64 * spacing;
            origin[axis] = low[axis] - margin - (covered - extent) / 2.0;
        }
        let axes = [
            [spacing, 0.0, 0.0],
            [0.0, spacing, 0.0],
            [0.0, 0.0, spacing],
        ];
        Grid::new(origin, axes, shape)
    }

    /// [`Grid::enclosing`] for a molecule, with spacing and margin in
    /// ångström.
    ///
    /// # Errors
    /// As [`Grid::enclosing`].
    pub fn enclosing_molecule(
        molecule: &MolecularGeometry,
        spacing_angstrom: f64,
        margin_angstrom: f64,
    ) -> Result<Grid, GridError> {
        Grid::enclosing(
            &positions_bohr(molecule),
            spacing_angstrom / BOHR_RADIUS_ANGSTROM,
            margin_angstrom / BOHR_RADIUS_ANGSTROM,
        )
    }

    /// Position of the first point, in bohr.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Step vectors between neighbouring points along each index, in bohr.
    pub fn axes(&self) -> [[f64; 3]; 3] {
        self.axes
    }

    /// Number of points along each index.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Volume of one grid cell in bohr³.
    pub fn cell_volume(&self) -> f64 {
        let [a, b, c] = self.axes;
        dot(a, cross(b, c)).abs()
    }

    /// Index of point `(i, j, k)` in [`Grid::values`].
    #[inline]
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.shape[1] + j) * self.shape[2] + k
    }

    /// Value at point `(i, j, k)`.
    #[inline]
    pub fn value(&self, i: usize, j: usize, k: usize) -> f64 {
        self.values[self.index(i, j, k)]
    }

    /// Position of point `(i, j, k)` in bohr.
    #[inline]
    pub fn point(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        self.at_fractional([i as f64, j as f64, k as f64])
    }

    /// Position at fractional grid coordinates.
    #[inline]
    pub fn at_fractional(&self, f: [f64; 3]) -> [f64; 3] {
        let mut p = self.origin;
        for (axis, &step) in self.axes.iter().zip(&f) {
            for d in 0..3 {
                p[d] += step * axis[d];
            }
        }
        p
    }

    /// Fractional grid coordinates of a position.
    #[inline]
    pub fn to_fractional(&self, position: [f64; 3]) -> [f64; 3] {
        let d = [
            position[0] - self.origin[0],
            position[1] - self.origin[1],
            position[2] - self.origin[2],
        ];
        // `inverse` maps Cartesian displacements to grid steps.
        [
            dot(self.inverse[0], d),
            dot(self.inverse[1], d),
            dot(self.inverse[2], d),
        ]
    }

    /// How many grid steps along each index a sphere of radius `radius`
    /// (bohr) spans at most from its centre.
    pub(crate) fn steps_within(&self, radius: f64) -> [f64; 3] {
        // The largest change of fractional coordinate i over a ball of
        // radius r is r times the norm of row i of the inverse.
        self.inverse.map(|row| radius * dot(row, row).sqrt())
    }

    /// Sum of the values times the cell volume: the integral of the field
    /// over the grid by the rectangle rule.
    pub fn integral(&self) -> f64 {
        self.values.iter().sum::<f64>() * self.cell_volume()
    }

    /// The grid's 3×3 matrix inverse, rows mapping Cartesian displacements
    /// to grid steps.
    pub(crate) fn inverse(&self) -> [[f64; 3]; 3] {
        self.inverse
    }
}

pub(crate) fn positions_bohr(molecule: &MolecularGeometry) -> Vec<[f64; 3]> {
    molecule
        .positions
        .iter()
        .map(|p| [p.x, p.y, p.z].map(|x| x / BOHR_RADIUS_ANGSTROM))
        .collect()
}

#[inline]
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Inverse of the matrix whose columns are the three axes, returned by rows,
/// or `None` if the axes are linearly dependent.
fn invert(axes: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [a, b, c] = axes;
    let determinant = dot(a, cross(b, c));
    let scale = dot(a, a).sqrt() * dot(b, b).sqrt() * dot(c, c).sqrt();
    // Relative to the box volume, so tiny but valid grids pass.
    if !(determinant.abs() > f64::EPSILON * scale) {
        return None;
    }
    let rows = [cross(b, c), cross(c, a), cross(a, b)];
    Some(rows.map(|row| row.map(|x| x / determinant)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_coordinates_invert_positions_on_a_skewed_grid() {
        let grid = Grid::new(
            [1.0, -2.0, 0.5],
            [[0.3, 0.0, 0.0], [0.1, 0.25, 0.0], [0.0, 0.05, 0.2]],
            [4, 5, 6],
        )
        .unwrap();
        let p = grid.point(2, 3, 4);
        let f = grid.to_fractional(p);
        for (got, want) in f.iter().zip([2.0, 3.0, 4.0]) {
            assert!((got - want).abs() < 1e-12);
        }
        assert!((grid.cell_volume() - 0.3 * 0.25 * 0.2).abs() < 1e-15);
    }

    #[test]
    fn bad_grids_are_errors() {
        let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            Grid::new([0.0; 3], unit, [0, 2, 2]),
            Err(GridError::EmptyDimension)
        );
        assert!(matches!(
            Grid::new([0.0; 3], unit, [1 << 20, 1 << 20, 2]),
            Err(GridError::TooLarge { .. })
        ));
        let flat = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            Grid::new([0.0; 3], flat, [2, 2, 2]),
            Err(GridError::SingularAxes)
        );
        assert_eq!(
            Grid::new([f64::NAN, 0.0, 0.0], unit, [2, 2, 2]),
            Err(GridError::InvalidGeometry)
        );
        assert_eq!(Grid::enclosing(&[], 0.2, 1.0), Err(GridError::NoPositions));
        assert_eq!(
            Grid::enclosing(&[[0.0; 3]], 0.0, 1.0),
            Err(GridError::InvalidGeometry)
        );
    }

    #[test]
    fn enclosing_grid_covers_the_positions_with_the_margin() {
        let positions = [[0.0, 0.0, 0.0], [3.0, -1.0, 2.0]];
        let grid = Grid::enclosing(&positions, 0.25, 2.0).unwrap();
        let [ni, nj, nk] = grid.shape();
        let far = grid.point(ni - 1, nj - 1, nk - 1);
        let near = grid.origin();
        for axis in 0..3 {
            let low = positions
                .iter()
                .map(|p| p[axis])
                .fold(f64::INFINITY, f64::min);
            let high = positions
                .iter()
                .map(|p| p[axis])
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(near[axis] <= low - 2.0 + 1e-12);
            assert!(far[axis] >= high + 2.0 - 1e-12);
        }
    }
}

#[cfg(test)]
mod molecule_tests {
    use super::*;
    use crate::portable_math::PortableMath;
    use crate::prelude::*;
    use std::collections::HashMap;

    #[test]
    fn a_molecular_surface_is_closed_and_its_edges_are_short() {
        let molecule = MolecularGraph::from_smiles_single("CC(=O)Nc1ccc(O)cc1")
            .unwrap()
            .embed_3d()
            .unwrap();
        let spacing = 0.25;
        let mut grid = Grid::enclosing_molecule(&molecule, spacing, 4.0).unwrap();
        promolecular_density(&molecule, &mut grid);
        let mesh = isosurface(&grid, 0.001);
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        let longest = (3.0f64).sqrt() * spacing / BOHR_RADIUS_ANGSTROM;
        let mut worst: f64 = 0.0;
        for t in &mesh.triangles {
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                *directed.entry((a, b)).or_default() += 1;
                let (p, q) = (mesh.positions[a as usize], mesh.positions[b as usize]);
                let d = ((p[0] - q[0]).powi_portable(2)
                    + (p[1] - q[1]).powi_portable(2)
                    + (p[2] - q[2]).powi_portable(2))
                .sqrt();
                worst = worst.max(d);
            }
        }
        assert!(
            worst <= longest * 1.0001,
            "edge of {worst} bohr, cell diagonal {longest}"
        );
        for (&(a, b), &count) in &directed {
            assert_eq!(count, 1);
            assert_eq!(directed.get(&(b, a)), Some(&1));
        }
    }
}

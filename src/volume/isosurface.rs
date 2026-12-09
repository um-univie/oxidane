//! Isosurfaces of gridded fields by marching tetrahedra.
//!
//! Every grid cell is cut into the six tetrahedra of Kuhn's triangulation
//! (H. W. Kuhn, Proc. Symp. Pure Math. 3, 1960), which share faces and edges
//! with those of neighbouring cells, and each tetrahedron is contoured on
//! its own (A. Doi and A. Koide, IEICE Trans. E74, 214 (1991)). Inside a
//! tetrahedron a linear field has exactly one contour, so the case table has
//! no ambiguous cases, unlike marching cubes (Lorensen and Cline 1987).
//! Neighbouring tetrahedra place the vertex of a shared edge at the same
//! point, and vertices are shared through their edge, so a contour that
//! does not reach the grid boundary is a closed, consistently oriented
//! triangle mesh. The cost is O(cells) time and O(surface vertices) memory;
//! the mesh has about twice the triangles of marching cubes.
//!
//! A point counts as inside when its value is above the isovalue. Points
//! exactly on the isovalue count as outside, which keeps the classification
//! consistent between cells.

use rustc_hash::FxHashMap;

use super::{Grid, cross, dot};

/// A triangle mesh in the grid's units (bohr).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f64; 3]>,
    /// Unit normals pointing from values above the isovalue to values below.
    pub normals: Vec<[f64; 3]>,
    /// Vertex indices, counter-clockwise seen from the side the normals
    /// point to.
    pub triangles: Vec<[u32; 3]>,
}

impl Mesh {
    /// Volume enclosed by a closed mesh, by the divergence theorem;
    /// positive when the normals point outward.
    pub fn enclosed_volume(&self) -> f64 {
        self.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| self.positions[i as usize]);
                dot(a, cross(b, c)) / 6.0
            })
            .sum()
    }

    /// Total area of the triangles.
    pub fn area(&self) -> f64 {
        self.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| self.positions[i as usize]);
                let n = cross(sub(b, a), sub(c, a));
                0.5 * dot(n, n).sqrt()
            })
            .sum()
    }
}

/// Corner offsets of a cell, indexed by bit 0 = i, bit 1 = j, bit 2 = k.
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Kuhn's six tetrahedra: the paths from corner 0 to corner 7 that add the
/// three unit steps in each order, as corner indices.
const TETRAHEDRA: [[usize; 4]; 6] = [
    [0, 1, 3, 7], // i, j, k
    [0, 1, 5, 7], // i, k, j
    [0, 2, 3, 7], // j, i, k
    [0, 2, 6, 7], // j, k, i
    [0, 4, 5, 7], // k, i, j
    [0, 4, 6, 7], // k, j, i
];

/// The isosurface of `grid` at `isovalue`.
///
/// NaN values count as outside. Normals come from the field gradient by
/// central differences, falling back to the triangle normals where the
/// gradient vanishes. Deterministic: the same grid gives the same mesh.
pub fn isosurface(grid: &Grid, isovalue: f64) -> Mesh {
    let [ni, nj, nk] = grid.shape();
    let [a, b, c] = grid.axes();
    let right_handed = dot(a, cross(b, c)) > 0.0;
    let mut builder = Builder {
        grid,
        isovalue,
        right_handed,
        mesh: Mesh::default(),
        edges: FxHashMap::default(),
    };
    if ni < 2 || nj < 2 || nk < 2 {
        return builder.mesh;
    }
    for i in 0..ni - 1 {
        for j in 0..nj - 1 {
            for k in 0..nk - 1 {
                let corner = CORNERS.map(|[di, dj, dk]| [i + di, j + dj, k + dk]);
                let inside = corner.map(|[a, b, c]| grid.value(a, b, c) > isovalue);
                if inside.iter().all(|&x| x) || inside.iter().all(|&x| !x) {
                    continue;
                }
                for tetrahedron in TETRAHEDRA {
                    builder.tetrahedron(
                        tetrahedron.map(|c| corner[c]),
                        tetrahedron.map(|c| inside[c]),
                    );
                }
            }
        }
    }
    builder.finish()
}

struct Builder<'a> {
    grid: &'a Grid,
    isovalue: f64,
    /// Whether the grid axes form a right-handed set.
    right_handed: bool,
    mesh: Mesh,
    /// Vertex of each crossed grid edge, keyed by its two point indices.
    edges: FxHashMap<(usize, usize), u32>,
}

impl Builder<'_> {
    fn tetrahedron(&mut self, points: [[usize; 3]; 4], inside: [bool; 4]) {
        let (ins, outs): (Vec<usize>, Vec<usize>) = (0..4).partition(|&v| inside[v]);
        // With V(a, b, c, d) > 0, a triangle on the edges a-b, a-c, a-d in
        // that order faces away from a: its vertices lie on the rays from a
        // through b, c and d, which keeps the sign of the determinant. The
        // test therefore needs only the corners' signed volume, computed
        // exactly in integer grid coordinates.
        match (ins.len(), outs.len()) {
            (1, 3) => {
                let (a, [b, c, d]) = (ins[0], [outs[0], outs[1], outs[2]]);
                let mut v = [b, c, d].map(|o| self.vertex(points[a], points[o]));
                // Normal must face away from the inside corner a.
                if !self.positive(points, [a, b, c, d]) {
                    v.swap(1, 2);
                }
                self.push(v);
            }
            (3, 1) => {
                let (d, [a, b, c]) = (outs[0], [ins[0], ins[1], ins[2]]);
                let mut v = [a, b, c].map(|i| self.vertex(points[i], points[d]));
                // Normal must face toward the outside corner d.
                if self.positive(points, [d, a, b, c]) {
                    v.swap(1, 2);
                }
                self.push(v);
            }
            (2, 2) => {
                let (a, b, c, d) = (ins[0], ins[1], outs[0], outs[1]);
                // The four crossed edges, in cyclic order around the quad.
                let ac = self.vertex(points[a], points[c]);
                let ad = self.vertex(points[a], points[d]);
                let bd = self.vertex(points[b], points[d]);
                let bc = self.vertex(points[b], points[c]);
                // With V(a, b, c, d) > 0 the cycle ac, ad, bd, bc faces c and d.
                if self.positive(points, [a, b, c, d]) {
                    self.push([ac, ad, bd]);
                    self.push([ac, bd, bc]);
                } else {
                    self.push([ac, bd, ad]);
                    self.push([ac, bc, bd]);
                }
            }
            _ => {}
        }
    }

    /// Whether the tetrahedron with corners `order` has positive volume.
    fn positive(&self, points: [[usize; 3]; 4], order: [usize; 4]) -> bool {
        let p = order.map(|v| points[v].map(|x| x as i64));
        let e = [1, 2, 3].map(|c| [0, 1, 2].map(|d| p[c][d] - p[0][d]));
        let volume = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1])
            - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0])
            + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
        // A left-handed set of axes mirrors every volume.
        (volume > 0) == self.right_handed
    }

    fn push(&mut self, v: [u32; 3]) {
        self.mesh.triangles.push(v);
    }

    /// The vertex on the edge from an inside point to an outside point.
    fn vertex(&mut self, inside: [usize; 3], outside: [usize; 3]) -> u32 {
        let a = self.grid.index(inside[0], inside[1], inside[2]);
        let b = self.grid.index(outside[0], outside[1], outside[2]);
        let key = (a.min(b), a.max(b));
        if let Some(&index) = self.edges.get(&key) {
            return index;
        }
        let fa = self.grid.values[a];
        let fb = self.grid.values[b];
        // fa > isovalue >= fb (or fb is NaN), so t lies in (0, 1].
        let t = if fb.is_finite() {
            ((fa - self.isovalue) / (fa - fb)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let pa = self.grid.point(inside[0], inside[1], inside[2]);
        let pb = self.grid.point(outside[0], outside[1], outside[2]);
        let position = [0, 1, 2].map(|d| pa[d] + t * (pb[d] - pa[d]));
        let ga = self.gradient(inside);
        let gb = self.gradient(outside);
        let gradient = [0, 1, 2].map(|d| ga[d] + t * (gb[d] - ga[d]));
        let index = self.mesh.positions.len() as u32;
        self.mesh.positions.push(position);
        self.mesh.normals.push(gradient.map(|g| -g));
        self.edges.insert(key, index);
        index
    }

    /// Field gradient at a grid point by central differences (one-sided at
    /// the boundary), in Cartesian coordinates.
    fn gradient(&self, [i, j, k]: [usize; 3]) -> [f64; 3] {
        let shape = self.grid.shape();
        let at = [i, j, k];
        let mut steps = [0.0; 3];
        for axis in 0..3 {
            let low = at[axis].saturating_sub(1);
            let high = (at[axis] + 1).min(shape[axis] - 1);
            let mut lo = at;
            let mut hi = at;
            lo[axis] = low;
            hi[axis] = high;
            let span = (high - low) as f64;
            let value = |p: [usize; 3]| self.grid.value(p[0], p[1], p[2]);
            steps[axis] = if span > 0.0 {
                (value(hi) - value(lo)) / span
            } else {
                0.0
            };
        }
        // Derivatives along the grid indices; the Cartesian gradient is
        // Jᵀ applied to them, J's rows being the inverse's rows.
        let inverse = self.grid.inverse();
        [0, 1, 2].map(|d| (0..3).map(|axis| inverse[axis][d] * steps[axis]).sum())
    }

    fn finish(mut self) -> Mesh {
        // Fall back to area-weighted triangle normals where the gradient
        // is zero or not finite.
        let mut fallback = vec![[0.0; 3]; self.mesh.positions.len()];
        for t in &self.mesh.triangles {
            let [a, b, c] = t.map(|i| self.mesh.positions[i as usize]);
            let n = cross(sub(b, a), sub(c, a));
            for &i in t {
                for d in 0..3 {
                    fallback[i as usize][d] += n[d];
                }
            }
        }
        for (normal, backup) in self.mesh.normals.iter_mut().zip(&fallback) {
            let length = dot(*normal, *normal).sqrt();
            *normal = if length > 0.0 && length.is_finite() {
                normal.map(|x| x / length)
            } else {
                let length = dot(*backup, *backup).sqrt();
                if length > 0.0 {
                    backup.map(|x| x / length)
                } else {
                    [0.0, 0.0, 1.0]
                }
            };
        }
        self.mesh
    }
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod tests {
    use crate::portable_math::PortableMath;
    use super::*;
    use std::collections::HashMap;
    use std::f64::consts::PI;

    /// A grid of `f(x) = R - |x - c|`, positive inside a sphere of radius R.
    fn sphere_grid(radius: f64, spacing: f64, centre: [f64; 3]) -> Grid {
        let mut grid = Grid::enclosing(&[centre], spacing, radius + 2.0 * spacing).unwrap();
        let [ni, nj, nk] = grid.shape();
        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    let p = grid.point(i, j, k);
                    let index = grid.index(i, j, k);
                    grid.values[index] = radius - dot(sub(p, centre), sub(p, centre)).sqrt();
                }
            }
        }
        grid
    }

    #[test]
    fn a_sphere_is_closed_oriented_and_has_the_right_size() {
        let radius = 2.0;
        let mesh = isosurface(&sphere_grid(radius, 0.1, [0.31, -0.17, 0.05]), 0.0);
        // Closed and consistently oriented: every directed edge appears
        // once and its reverse appears once.
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for t in &mesh.triangles {
            for e in 0..3 {
                *directed.entry((t[e], t[(e + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &count) in &directed {
            assert_eq!(count, 1, "edge {a}-{b} used {count} times");
            assert_eq!(
                directed.get(&(b, a)),
                Some(&1),
                "edge {a}-{b} has no partner"
            );
        }
        // Euler characteristic of a sphere.
        let edges = directed.len() / 2;
        let euler = mesh.positions.len() as i64 - edges as i64 + mesh.triangles.len() as i64;
        assert_eq!(euler, 2);
        // Normals point outward and the volume is right to the grid's
        // resolution.
        let volume = mesh.enclosed_volume();
        let exact = 4.0 / 3.0 * PI * radius.powi_portable(3);
        assert!((volume - exact).abs() < 0.01 * exact, "{volume} vs {exact}");
        let area = mesh.area();
        assert!((area - 4.0 * PI * radius * radius).abs() < 0.01 * area);
        for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
            let radial = sub(*p, [0.31, -0.17, 0.05]);
            assert!(dot(radial, *n) > 0.99 * dot(radial, radial).sqrt());
        }
    }

    #[test]
    fn two_separate_spheres_give_two_closed_components() {
        // Two unit spheres 2.6 apart: the larger of two distance fields.
        let other = [2.6, 0.0, 0.0];
        let mut wide = Grid::enclosing(&[[0.0; 3], other], 0.2, 1.5).unwrap();
        let [ni, nj, nk] = wide.shape();
        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    let p = wide.point(i, j, k);
                    let index = wide.index(i, j, k);
                    let d1 = dot(p, p).sqrt();
                    let d2 = dot(sub(p, other), sub(p, other)).sqrt();
                    wide.values[index] = (1.0 - d1).max(1.0 - d2);
                }
            }
        }
        let mesh = isosurface(&wide, 0.0);
        let mut directed = HashMap::new();
        for t in &mesh.triangles {
            for e in 0..3 {
                *directed.entry((t[e], t[(e + 1) % 3])).or_insert(0) += 1;
            }
        }
        let edges = directed.len() / 2;
        let euler = mesh.positions.len() as i64 - edges as i64 + mesh.triangles.len() as i64;
        assert_eq!(euler, 4);
    }

    #[test]
    fn constant_and_tiny_grids_have_no_surface() {
        let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let flat = Grid::with_values([0.0; 3], unit, [2, 2, 2], vec![1.0; 8]).unwrap();
        assert!(isosurface(&flat, 0.5).triangles.is_empty());
        let thin = Grid::with_values([0.0; 3], unit, [1, 2, 2], vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(isosurface(&thin, 0.5).triangles.is_empty());
    }
}

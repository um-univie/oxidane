//! The Gaussian cube format for volumetric data.
//!
//! Layout (<https://paulbourke.net/dataformats/cube/>, and the `cubegen`
//! documentation of Gaussian):
//!
//! 1. two comment lines;
//! 2. the atom count and the origin, optionally followed by the number of
//!    values per point; a negative atom count means orbital data follow;
//! 3. three lines of point count and step vector, one per index; a negative
//!    point count means the vector, the origin and the atom positions are in
//!    ångström instead of bohr;
//! 4. one line per atom: atomic number, nuclear charge and position;
//! 5. for orbital files, a line with the orbital count and their numbers;
//! 6. the values, last index fastest and, for orbital files, the orbitals
//!    of one point together.

use std::fmt::Write as _;
use std::io::BufRead;

use super::{Grid, GridError};
use chemistry_consts::BOHR_RADIUS_ANGSTROM;

/// Values written per line, as Gaussian does.
const VALUES_PER_LINE: usize = 6;

/// One atom of a cube file, in bohr.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeAtom {
    pub atomic_number: u8,
    /// Nuclear charge as written; usually equal to the atomic number.
    pub charge: f64,
    pub position: [f64; 3],
}

/// The contents of a cube file. Lengths are in bohr whatever units the
/// file used.
#[derive(Debug, Clone, PartialEq)]
pub struct Cube {
    /// The two comment lines.
    pub comments: [String; 2],
    pub atoms: Vec<CubeAtom>,
    /// Orbital numbers of an orbital file, empty otherwise.
    pub orbitals: Vec<i64>,
    /// One grid per value at each point: one for a density or potential,
    /// one per orbital for an orbital file.
    pub grids: Vec<Grid>,
}

/// Why a cube file could not be read.
#[derive(Debug)]
pub enum CubeError {
    Io(std::io::Error),
    /// The file ended before the given line was complete.
    UnexpectedEnd {
        line: usize,
    },
    /// A field of the given line is not a number of the expected kind.
    BadNumber {
        line: usize,
        text: String,
    },
    /// An atomic number outside 0..=255.
    BadAtomicNumber {
        line: usize,
    },
    /// The grid geometry or size is invalid.
    Grid(GridError),
    /// More numbers follow the last value.
    TrailingData {
        line: usize,
    },
}

impl std::fmt::Display for CubeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::UnexpectedEnd { line } => write!(f, "cube file ends early at line {line}"),
            Self::BadNumber { line, text } => {
                write!(f, "line {line}: {text:?} is not a valid number")
            }
            Self::BadAtomicNumber { line } => write!(f, "line {line}: atomic number out of range"),
            Self::Grid(error) => write!(f, "{error}"),
            Self::TrailingData { line } => write!(f, "line {line}: data after the last value"),
        }
    }
}

impl std::error::Error for CubeError {}

impl From<std::io::Error> for CubeError {
    fn from(error: std::io::Error) -> Self {
        CubeError::Io(error)
    }
}

impl From<GridError> for CubeError {
    fn from(error: GridError) -> Self {
        CubeError::Grid(error)
    }
}

/// Reads whitespace-separated fields line by line, counting lines.
struct Fields<R> {
    reader: R,
    line: usize,
    buffer: String,
    pending: std::collections::VecDeque<String>,
}

impl<R: BufRead> Fields<R> {
    fn new(reader: R) -> Self {
        Fields {
            reader,
            line: 0,
            buffer: String::new(),
            pending: Default::default(),
        }
    }

    /// The next raw line, without its line ending.
    fn raw_line(&mut self) -> Result<String, CubeError> {
        self.buffer.clear();
        if self.reader.read_line(&mut self.buffer)? == 0 {
            return Err(CubeError::UnexpectedEnd {
                line: self.line + 1,
            });
        }
        self.line += 1;
        Ok(self.buffer.trim_end_matches(['\r', '\n']).to_string())
    }

    /// The fields of the next line.
    fn line_fields(&mut self) -> Result<Vec<String>, CubeError> {
        Ok(self
            .raw_line()?
            .split_whitespace()
            .map(str::to_string)
            .collect())
    }

    /// The next field, reading further lines as needed; `None` at the end.
    fn next_field(&mut self) -> Result<Option<String>, CubeError> {
        while self.pending.is_empty() {
            match self.raw_line() {
                Ok(line) => self
                    .pending
                    .extend(line.split_whitespace().map(str::to_string)),
                Err(CubeError::UnexpectedEnd { .. }) => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        Ok(self.pending.pop_front())
    }

    fn parse<T: std::str::FromStr>(&self, text: &str) -> Result<T, CubeError> {
        text.parse().map_err(|_| CubeError::BadNumber {
            line: self.line,
            text: text.to_string(),
        })
    }

    fn field<T: std::str::FromStr>(&self, fields: &[String], index: usize) -> Result<T, CubeError> {
        let text = fields
            .get(index)
            .ok_or(CubeError::UnexpectedEnd { line: self.line })?;
        self.parse(text)
    }
}

impl Cube {
    /// Reads a cube file.
    ///
    /// # Errors
    /// [`CubeError`] for an I/O error, a truncated or malformed file, or a
    /// grid over [`super::MAX_GRID_POINTS`] points.
    pub fn read<R: BufRead>(reader: R) -> Result<Cube, CubeError> {
        let mut fields = Fields::new(reader);
        let comments = [fields.raw_line()?, fields.raw_line()?];

        let header = fields.line_fields()?;
        let atom_count: i64 = fields.field(&header, 0)?;
        let mut origin = [0.0; 3];
        for (axis, value) in origin.iter_mut().enumerate() {
            *value = fields.field(&header, axis + 1)?;
        }
        let values_per_point: usize = if header.len() > 4 {
            fields.field(&header, 4)?
        } else {
            1
        };

        let mut shape = [0usize; 3];
        let mut axes = [[0.0; 3]; 3];
        let mut angstrom = false;
        for axis in 0..3 {
            let line = fields.line_fields()?;
            let count: i64 = fields.field(&line, 0)?;
            angstrom |= count < 0;
            shape[axis] = usize::try_from(count.unsigned_abs())
                .map_err(|_| CubeError::Grid(GridError::TooLarge { points: u128::MAX }))?;
            for d in 0..3 {
                axes[axis][d] = fields.field(&line, d + 1)?;
            }
        }
        let scale = if angstrom {
            1.0 / BOHR_RADIUS_ANGSTROM
        } else {
            1.0
        };

        let mut atoms = Vec::new();
        for _ in 0..atom_count.unsigned_abs() {
            let line = fields.line_fields()?;
            let z: i64 = fields.field(&line, 0)?;
            let atomic_number =
                u8::try_from(z).map_err(|_| CubeError::BadAtomicNumber { line: fields.line })?;
            let charge: f64 = fields.field(&line, 1)?;
            let mut position = [0.0; 3];
            for (d, value) in position.iter_mut().enumerate() {
                *value = fields.field::<f64>(&line, d + 2)? * scale;
            }
            atoms.push(CubeAtom {
                atomic_number,
                charge,
                position,
            });
        }

        let mut orbitals = Vec::new();
        let mut datasets = values_per_point;
        if atom_count < 0 {
            let count_text = fields.next_field()?.ok_or(CubeError::UnexpectedEnd {
                line: fields.line + 1,
            })?;
            let count: usize = fields.parse(&count_text)?;
            for _ in 0..count {
                let text = fields.next_field()?.ok_or(CubeError::UnexpectedEnd {
                    line: fields.line + 1,
                })?;
                orbitals.push(fields.parse(&text)?);
            }
            datasets = count.max(1);
        }

        origin = origin.map(|x| x * scale);
        axes = axes.map(|axis| axis.map(|x| x * scale));
        let template = Grid::new(origin, axes, shape)?;
        let points = template.values.len();
        if (points as u128) * (datasets as u128) > super::MAX_GRID_POINTS as u128 {
            return Err(GridError::TooLarge {
                points: points as u128 * datasets as u128,
            }
            .into());
        }
        let mut grids = vec![template; datasets];
        for point in 0..points {
            for grid in &mut grids {
                let text = fields.next_field()?.ok_or(CubeError::UnexpectedEnd {
                    line: fields.line + 1,
                })?;
                grid.values[point] = fields.parse(&text)?;
            }
        }
        if fields.next_field()?.is_some() {
            return Err(CubeError::TrailingData { line: fields.line });
        }
        Ok(Cube {
            comments,
            atoms,
            orbitals,
            grids,
        })
    }

    /// Writes a single-valued cube file (a density or potential) in bohr,
    /// with values in `%13.5E` form, six to a line.
    pub fn write_grid(comments: [&str; 2], atoms: &[CubeAtom], grid: &Grid) -> String {
        let mut out = String::new();
        // A comment line must stay one line.
        for comment in comments {
            out.push_str(&comment.replace(['\n', '\r'], " "));
            out.push('\n');
        }
        let o = grid.origin();
        let _ = writeln!(
            out,
            "{:5} {:12.6} {:12.6} {:12.6}",
            atoms.len(),
            o[0],
            o[1],
            o[2]
        );
        for (n, axis) in grid.shape().iter().zip(grid.axes()) {
            let _ = writeln!(
                out,
                "{:5} {:12.6} {:12.6} {:12.6}",
                n, axis[0], axis[1], axis[2]
            );
        }
        for atom in atoms {
            let p = atom.position;
            let _ = writeln!(
                out,
                "{:5} {:12.6} {:12.6} {:12.6} {:12.6}",
                atom.atomic_number, atom.charge, p[0], p[1], p[2]
            );
        }
        let last = grid.shape()[2];
        for row in grid.values.chunks(last) {
            for line in row.chunks(VALUES_PER_LINE) {
                for value in line {
                    let _ = write!(out, " {value:12.5E}");
                }
                out.push('\n');
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::portable_math::PortableMath;
    use super::*;

    fn sample() -> (Vec<CubeAtom>, Grid) {
        let atoms = vec![
            CubeAtom {
                atomic_number: 8,
                charge: 8.0,
                position: [0.0, 0.0, 0.2],
            },
            CubeAtom {
                atomic_number: 1,
                charge: 1.0,
                position: [0.0, 1.4, -0.9],
            },
        ];
        let mut grid = Grid::new(
            [-2.0, -2.5, -3.0],
            [[0.5, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.7]],
            [3, 4, 8],
        )
        .unwrap();
        for (i, v) in grid.values.iter_mut().enumerate() {
            *v = (i as f64 * 0.37).sin_portable() * 10f64.powi_portable(i as i32 % 7 - 4);
        }
        (atoms, grid)
    }

    #[test]
    fn written_cubes_read_back() {
        let (atoms, grid) = sample();
        let text = Cube::write_grid(["title", "density"], &atoms, &grid);
        let cube = Cube::read(text.as_bytes()).unwrap();
        assert_eq!(cube.comments, ["title".to_string(), "density".to_string()]);
        assert_eq!(cube.atoms, atoms);
        assert_eq!(cube.grids.len(), 1);
        let read = &cube.grids[0];
        assert_eq!(read.shape(), grid.shape());
        for (a, b) in read.values.iter().zip(&grid.values) {
            assert!((a - b).abs() <= 1e-5 * b.abs(), "{a} vs {b}");
        }
    }

    #[test]
    fn angstrom_and_orbital_cubes_are_converted() {
        let text = "\
orbitals
two of them
   -1    0.0 0.0 0.0
   -2    1.0 0.0 0.0
   -2    0.0 1.0 0.0
   -2    0.0 0.0 1.0
    1    1.0 0.0 0.0 1.0
    2    5 6
 1 -1 2 -2 3 -3 4 -4
 5 -5 6 -6 7 -7 8 -8
";
        let cube = Cube::read(text.as_bytes()).unwrap();
        assert_eq!(cube.orbitals, vec![5, 6]);
        assert_eq!(cube.grids.len(), 2);
        assert_eq!(
            cube.grids[0].values,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        assert_eq!(cube.grids[1].values[7], -8.0);
        let step = cube.grids[0].axes()[0][0];
        assert!((step - 1.0 / BOHR_RADIUS_ANGSTROM).abs() < 1e-12);
        assert!((cube.atoms[0].position[2] - 1.0 / BOHR_RADIUS_ANGSTROM).abs() < 1e-12);
    }

    #[test]
    fn broken_cubes_are_errors() {
        let (atoms, grid) = sample();
        let text = Cube::write_grid(["a", "b"], &atoms, &grid);
        let truncated = &text[..text.len() - 20];
        assert!(matches!(
            Cube::read(truncated.as_bytes()),
            Err(CubeError::UnexpectedEnd { .. })
        ));
        let extra = format!("{text} 1.0\n");
        assert!(matches!(
            Cube::read(extra.as_bytes()),
            Err(CubeError::TrailingData { .. })
        ));
        let garbled = text.replacen("    2 ", "  two ", 1);
        assert!(matches!(
            Cube::read(garbled.as_bytes()),
            Err(CubeError::BadNumber { .. })
        ));
        assert!(matches!(
            Cube::read("".as_bytes()),
            Err(CubeError::UnexpectedEnd { line: 1 })
        ));
        let huge = "a\nb\n0 0 0 0\n100000 1 0 0\n100000 0 1 0\n100000 0 0 1\n";
        assert!(matches!(
            Cube::read(huge.as_bytes()),
            Err(CubeError::Grid(GridError::TooLarge { .. }))
        ));
    }
}

//! Periodic cell list indexed along a Z-order curve.
//!
//! <div class="warning">
//!
//! `MortonCell` is only defined for hypercubic boundary conditions!
//!
//! </div>
//!

// Cell keys fit in `u32` by construction, and particles are bounded by
// `u32::MAX`, so narrowing casts of them cannot lose bits.
#![expect(
    clippy::cast_possible_truncation,
    reason = "the narrowed values are bounded by the cell list's own limits"
)]

use hoomd_utility::valid::PositiveReal;
use hoomd_vector::{Cartesian, Metric};
use std::fmt;

/// Z-order (Morton) key of a D-dimensional cell coordinate.
///
/// Width of a [`zorder`] key, and the default `BITS` of [`MortonCell`].
pub const KEY_BITS: usize = u32::BITS as usize;

/// Z-order (Morton) key of a D-dimensional cell coordinate.
///
/// <div class="warning">
///
/// `MortonCell` is only defined for hypercubic boundary conditions!
///
/// </div>
///
/// `coords` holds one coordinate per axis, each in `[0, 2^bits)`. Bit `i` of axis `d`
/// becomes key bit `D * i + d`, so axis 0 varies fastest and sorting keys in ascending
/// order visits the `(2^bits)^D` grid in Z-order. The key is a `u32`, so
/// `D * bits` must not exceed [`KEY_BITS`].
///
/// # Panics
///
/// Panics if `bits` is zero, if `D * bits` exceeds [`KEY_BITS`], or if a
/// coordinate is out of range.
#[inline]
#[must_use]
pub fn zorder<const D: usize>(coords: [u32; D], bits: u32) -> u32 {
    assert!(
        bits > 0 && bits as usize * D <= KEY_BITS,
        "zorder: D * bits must be between 1 and KEY_BITS"
    );
    // With fewer than `u32::BITS` bits every coordinate must fit in `bits`.
    if bits < u32::BITS {
        assert!(
            coords.iter().all(|&c| c >> bits == 0),
            "zorder: coordinate outside [0, 2^bits)"
        );
    }

    let mut key = 0;
    for bit in 0..bits {
        for (d, &c) in coords.iter().enumerate() {
            key |= ((c >> bit) & 1) << (D as u32 * bit + d as u32);
        }
    }
    key
}

/// Why a [`MortonCell`] could not be constructed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellError {
    /// `half_extent` was zero, leaving no cells on any axis.
    EmptyGrid,
    /// The padded cell count would not fit in a `BITS`-wide key.
    TooManyCells,
    /// The box side length, `cells_per_axis * cell_width`, is not finite.
    BoxTooLarge,
}

impl fmt::Display for CellError {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self {
            Self::EmptyGrid => "half_extent must be at least one",
            Self::TooManyCells => "too many cells for the key width",
            Self::BoxTooLarge => "the box side length is not finite",
        };
        write!(f, "MortonCell: {reason}")
    }
}

impl std::error::Error for CellError {}

/// Periodic cell list in D dimensions whose cells are indexed along a Z-order curve.
///
/// The cubic box has side `box_length = cells_per_axis * cell_width` and periodic
/// boundaries on every axis. Each axis holds `cells_per_axis = 2 * half_extent + 1`
/// cells with integer coordinates in `[-half_extent, half_extent]`. The axis is padded
/// to `side = 2^bits` cells so that a cell's Z-order key ([`zorder`]) of its shifted
/// coordinates is also its index into `cell_offsets`; padded cells are always empty.
/// `BITS` caps `D * bits` so that a grid too large for the key is rejected by
/// [`new`](Self::new); it must not exceed [`KEY_BITS`].
///
/// Particles are stored in compressed sparse row form: `particle_ids` holds particle
/// indices grouped by cell, and cell `k` spans
/// `particle_ids[cell_offsets[k] : cell_offsets[k + 1]]`. The cell list keeps indices
/// rather than points, so `ball_query` and `neighbors` take the same `positions` that
/// were used to [`rebuild`](Self::rebuild) the neighbor list.
#[derive(Debug, Clone, PartialEq)]
pub struct MortonCell<const D: usize, const BITS: usize = KEY_BITS> {
    /// The width of each cell.
    cell_width: PositiveReal,
    /// Side length of the cubic box, `cells_per_axis * cell_width`.
    box_length: PositiveReal,
    /// The shape of `keys_map` is `(half_extent * 2 + 1).powi(D)`.
    half_extent: u32,
    /// Base-2 digits per axis in the Z-order key, `D * bits <= BITS`.
    bits: u32,
    /// Number of cells including padding, `side^D`.
    cell_count: usize,
    /// Prefix sums of particle counts per cell; length `cell_count + 1`.
    cell_offsets: Vec<u32>,
    /// Particle indices grouped by cell, ascending within each cell.
    particle_ids: Vec<u32>,
}

impl<const D: usize, const BITS: usize> MortonCell<D, BITS> {
    /// Creates an empty cell list.
    ///
    /// # Errors
    ///
    /// Returns [`CellError::EmptyGrid`] for a zero `half_extent`,
    /// [`CellError::TooManyCells`] if `D * bits` exceeds `BITS`, or
    /// [`CellError::BoxTooLarge`] if the box side length overflows.
    ///
    /// # Panics
    ///
    /// Panics if `BITS` exceeds [`KEY_BITS`].
    #[inline]
    pub fn new(cell_width: PositiveReal, half_extent: u32) -> Result<Self, CellError> {
        if half_extent == 0 {
            return Err(CellError::EmptyGrid);
        }
        // Pad the axis to a power of two so a cell's Z-order key is also its index
        // into `cell_offsets`. Refuse keys wider than `BITS`.
        assert!(
            BITS <= KEY_BITS,
            "MortonCell: BITS must not exceed KEY_BITS"
        );
        let cells_per_axis = Self::cells_per_axis_of(half_extent);
        let bits = cells_per_axis.next_power_of_two().trailing_zeros();
        if bits as usize * D > BITS {
            return Err(CellError::TooManyCells);
        }
        let cell_count = 1_usize << (bits as usize * D);
        let box_length = PositiveReal::from_f64(cells_per_axis as f64 * cell_width.get())
            .map_err(|_| CellError::BoxTooLarge)?;
        Ok(Self {
            cell_width,
            box_length,
            half_extent,
            bits,
            cell_count,
            cell_offsets: vec![0; cell_count + 1],
            particle_ids: Vec::new(),
        })
    }

    /// The width of each cell.
    #[inline]
    #[must_use]
    pub const fn cell_width(&self) -> PositiveReal {
        self.cell_width
    }

    /// Side length of the cubic box.
    #[inline]
    #[must_use]
    pub const fn box_length(&self) -> PositiveReal {
        self.box_length
    }

    /// The grid spans cells `-half_extent` to `half_extent` on every axis.
    #[inline]
    #[must_use]
    pub const fn half_extent(&self) -> u32 {
        self.half_extent
    }

    /// Cells per axis, `2 * half_extent + 1`.
    #[inline]
    #[must_use]
    pub const fn cells_per_axis(&self) -> usize {
        Self::cells_per_axis_of(self.half_extent)
    }

    /// Cells per axis, `2 * half_extent + 1`.
    #[inline]
    const fn cells_per_axis_of(half_extent: u32) -> usize {
        2 * half_extent as usize + 1
    }

    /// Cells per axis after padding to a power of two, `2^bits`.
    #[inline]
    #[must_use]
    pub const fn side(&self) -> usize {
        1 << self.bits
    }

    /// Base-2 digits per axis in the Z-order key.
    #[inline]
    #[must_use]
    pub const fn bits(&self) -> u32 {
        self.bits
    }

    /// Number of cells including padding, `side^D`.
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.cell_count
    }

    /// Number of particles, as of the last [`rebuild`](Self::rebuild)
    #[inline]
    #[must_use]
    pub const fn particle_count(&self) -> usize {
        self.particle_ids.len()
    }

    /// Prefix sums of particle counts per cell; cell `k` owns the slice from
    /// `particle_ids()[cell_offsets()[k]..cell_offsets()[k + 1]]`.
    #[inline]
    #[must_use]
    pub fn cell_offsets(&self) -> &[u32] {
        &self.cell_offsets
    }

    /// Particle indices grouped by cell, ascending within each cell.
    #[inline]
    #[must_use]
    pub fn particle_ids(&self) -> &[u32] {
        &self.particle_ids
    }

    /// Empties every cell.
    #[inline]
    pub fn clear(&mut self) {
        self.cell_offsets.fill(0);
        self.particle_ids.clear();
    }

    /// Periodic cell coordinates of `point`, wrapped into the box.
    ///
    /// # Panics
    ///
    /// Panics if a coordinate is not finite.
    #[inline]
    #[must_use]
    pub fn cell_coords(&self, point: Cartesian<D>) -> [u32; D] {
        point.coordinates.map(|x| {
            let scaled = x / self.cell_width.get();
            assert!(scaled.is_finite(), "MortonCell: coordinates must be finite");
            self.wrap_cell(scaled.floor() as i64 + i64::from(self.half_extent))
        })
    }

    /// Z-order key of a cell, which doubles as its index into `cell_offsets`.
    #[inline]
    #[must_use]
    pub fn cell_key(&self, coords: [u32; D]) -> u32 {
        zorder(coords, self.bits)
    }

    /// Key of the cell holding `point`.
    ///
    /// # Panics
    ///
    /// Panics if a coordinate of `point` is not finite.
    #[inline]
    #[must_use]
    pub fn cell_index(&self, point: Cartesian<D>) -> u32 {
        self.cell_key(self.cell_coords(point))
    }

    /// Particles in cell `cell`, in ascending order.
    ///
    /// # Panics
    ///
    /// Panics if `cell` is not a cell key.
    #[inline]
    #[must_use]
    pub fn cell_particles(&self, cell: u32) -> &[u32] {
        let cell = cell as usize;
        let run = self
            .cell_offsets
            .get(cell..=cell + 1)
            .expect("MortonCell: cell index out of range");
        &self.particle_ids[run[0] as usize..run[1] as usize]
    }

    /// Groups particle indices by the cell holding each point in `positions`.
    ///
    /// # Panics
    ///
    /// Panics if a coordinate is not finite.
    #[inline]
    pub fn rebuild(&mut self, positions: &[Cartesian<D>]) {
        assert!(
            u32::try_from(positions.len()).is_ok(),
            "MortonCell: too many particles"
        );
        // Counting sort by cell key. Count each particle one slot to the right
        // of its cell, so the prefix sum gives start offsets.
        let keys: Vec<u32> = positions.iter().map(|p| self.cell_index(*p)).collect();
        self.clear();
        for &key in &keys {
            self.cell_offsets[key as usize + 1] += 1;
        }
        for k in 1..=self.cell_count {
            self.cell_offsets[k] += self.cell_offsets[k - 1];
        }
        // Scatter each particle into the next free slot of its cell.
        let mut cursor = self.cell_offsets[..self.cell_count].to_vec();
        self.particle_ids = vec![0; positions.len()];
        for (i, &key) in keys.iter().enumerate() {
            self.particle_ids[cursor[key as usize] as usize] = i as u32;
            cursor[key as usize] += 1;
        }
    }

    /// Indices of particles within distance `r` of `point`, by minimum-image distance
    ///
    /// # Panics
    ///
    /// Panics if `r` exceeds `cell_width`, if `point` has a non-finite coordinate, or
    /// if `positions` is not the slice passed to [`rebuild`](Self::rebuild).
    #[inline]
    #[must_use]
    pub fn ball_query(
        &self,
        positions: &[Cartesian<D>],
        point: Cartesian<D>,
        r: PositiveReal,
    ) -> Vec<u32> {
        assert!(
            positions.len() == self.particle_ids.len(),
            "MortonCell: positions changed since rebuild"
        );
        assert!(
            r <= self.cell_width,
            "MortonCell: r must not exceed cell_width"
        );
        let home = self.cell_coords(point);
        let r2 = r.get().powi(2);
        let mut found = Vec::new();
        for neighbor in 0..Self::query_cells() {
            let cell = self.cell_key(self.neighbor_cell(home, neighbor)) as usize;
            let run = &self.particle_ids
                [self.cell_offsets[cell] as usize..self.cell_offsets[cell + 1] as usize];
            found.extend(run.iter().filter_map(|&id| {
                (self
                    .min_image(&point, &positions[id as usize])
                    .distance_squared(&point)
                    <= r2)
                    .then_some(id)
            }));
        }
        found
    }

    /// Indices of particles within distance `r` of `particle`, excluding itself
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`ball_query`](Self::ball_query), or if
    /// `particle` is not a particle index.
    #[inline]
    #[must_use]
    pub fn neighbors(
        &self,
        positions: &[Cartesian<D>],
        particle: u32,
        r: PositiveReal,
    ) -> Vec<u32> {
        let mut found = self.ball_query(positions, positions[particle as usize], r);
        found.retain(|&id| id != particle);
        found
    }

    /// Number of cells a ball query visits (`3^D`)
    #[inline]
    const fn query_cells() -> u64 {
        3_u64.pow(D as u32)
    }

    /// Cell number `neighbor` of the [`query_cells`](Self::query_cells) around
    ///
    /// Digit `d` of `neighbor` in base 3 offsets axis `d` by -1, 0 or 1, wrapped across
    /// the periodic boundary. `neighbor == 0` is `home`.
    #[inline]
    fn neighbor_cell(&self, home: [u32; D], mut neighbor: u64) -> [u32; D] {
        let mut cell = [0; D];
        for d in 0..D {
            let offset = i64::from(home[d]) + (neighbor % 3).cast_signed() - 1;
            cell[d] = self.wrap_cell(offset);
            neighbor /= 3;
        }
        cell
    }

    /// Wraps a displacement to its minimum image across the periodic boundary.
    #[inline]
    fn wrap(&self, displacement: Cartesian<D>) -> Cartesian<D> {
        let length = self.box_length.get();
        displacement.map(|x| x - length * (x / length).round())
    }

    /// Folds a cell coordinate into `[0, cells_per_axis)`, as across a
    /// periodic boundary.
    #[inline]
    fn wrap_cell(&self, cell: i64) -> u32 {
        let cells = i64::try_from(self.cells_per_axis()).expect("the cell count fits in u32");
        u32::try_from(cell.rem_euclid(cells)).expect("rem_euclid is non-negative")
    }

    /// The image of `b` that is closest to `a` across the periodic boundary.
    #[inline]
    fn min_image_distance2(&self, a: &Cartesian<D>, b: &Cartesian<D>) -> f64 {
        let length = self.box_length.get();
        let displacement = *a - *b;
        let image = displacement.map(|x| x - length * (x / length).round());
        image.dot(&image)
    }
}

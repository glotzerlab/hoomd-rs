// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Traits that describe boundary conditions and a selection of types that implement them.
//!
//! See the [crate-level documentation](crate) for an overview of how boundary
//! conditions interact with [`Microstate`](crate::Microstate) and model methods.
//!
//! *hoomd-rs* provides the boundary types [`Open`], [`Closed`], and [`Periodic`].
//! * [`Open`] boundaries allow bodies and sites to exist anywhere in space.
//! * [`Closed`] boundaries limit bodies and sites to the inside of a shape and
//!   are not periodic in any direction.
//! * [`Periodic`] boundaries limit bodies and sites to the inside of a shape,
//!   wrap particles anywhere outside that shape back inside, and place ghosts
//!   following the periodic tiling of the shape.
//!
//! The documentation of [`Closed`] and [`Periodic`] describes the shapes that
//! they each implement. If the shape you want is not supported, you can write
//! a custom shape type and implement `IsInside` so that it will work with
//! [`Closed`]. To implement a custom periodic boundary, create your custom
//! type and implement both [`Wrap`] and [`GenerateGhosts`] for it. You may also
//! need to implement [`IsPointInside`].
//!
//! [`IsPointInside`]: hoomd_geometry::IsPointInside

use arrayvec::ArrayVec;
use thiserror::Error;

mod closed;
mod open;
mod open_spherical;
mod periodic;

pub use closed::Closed;
pub use open::Open;
pub use open_spherical::OpenSpherical;
pub use periodic::Periodic;

/// Enumerate possible sources of error in fallible boundary methods.
#[non_exhaustive]
#[derive(Error, PartialEq, Debug)]
pub enum Error {
    /// Failed to wrap body or site properties.
    #[error("property cannot be wrapped")]
    CannotWrapProperties,
    /// The maximum interaction range is larger than the periodic boundary condition will allow.
    #[error("the requested interaction range ({0}) is larger than the boundary will allow ({1})")]
    InteractionRangeTooLarge(f64, f64),
}

/// The maximum number of possible ghosts.
///
/// This value is the capacity of the array-backed storage that [`GenerateGhosts`] fills
/// and [`Microstate`](crate::Microstate) maintains for each site.
/// Choose it at compile time by enabling the `max_ghosts_12`, `max_ghosts_16`,
/// `max_ghosts_32`, and/or `max_ghosts_64` cargo features of `hoomd-microstate`.
/// The largest enabled feature sets `MAX_GHOSTS`; with none enabled, `MAX_GHOSTS` is 8.
///
/// The default of 8 covers [`Hypercuboid`], [`Hyperparallelepiped`], [`Rhomboid`],
/// and [`Triclinic`] periodic boundaries in 2 and 3 dimensions, which place at most
/// $`2^N - 1`$ images per site (3 and 7), and the [`EightEight`] hyperbolic tiling,
/// which places 8. Choose 12 for the [`TwelveTwelve`] hyperbolic tiling (12).
/// For periodic [`Hypercuboid`] / [`Hyperparallelepiped`] boundaries, choose 16 for
/// 4-dimensional Cartesian periodic boundaries (15), 32 for 5 dimensions, and 64 for
/// 6 dimensions.
///
/// [`Hypercuboid`]: hoomd_geometry::shape::Hypercuboid
/// [`Hyperparallelepiped`]: hoomd_geometry::shape::Hyperparallelepiped
/// [`Rhomboid`]: hoomd_geometry::shape::Rhomboid
/// [`Triclinic`]: hoomd_geometry::shape::Triclinic
/// [`EightEight`]: hoomd_geometry::shape::EightEight
/// [`TwelveTwelve`]: hoomd_geometry::shape::TwelveTwelve
///
/// Boundary conditions panic when they place more images than this within the
/// interaction range.
pub const MAX_GHOSTS: usize = if cfg!(feature = "max_ghosts_64") {
    64 // Consts MUST be sorted in descending order to ensure we get the correct counts
} else if cfg!(feature = "max_ghosts_32") {
    32
} else if cfg!(feature = "max_ghosts_16") {
    16
} else if cfg!(feature = "max_ghosts_12") {
    12
} else {
    8
};

// Ideally, MAX_GHOSTS would be associated with the boundary type, but that is
// not currently possible in Rust.

/// Attempt to move any body/site properties back into the simulation boundary.
///
/// [`Wrap`] and [`GenerateGhosts`] together define the behavior of simulation
/// boundary conditions.
///
/// The **boundary** defines the subset of points where bodies and sites are
/// allowed. The [`wrap`] method takes a given body or site properties that
/// is anywhere in space and attempts to wrap it back into the boundary. This
/// process succeeds when the boundary is periodic and fails when it is not
/// (some boundaries may be periodic in some directions and not in others).
///
/// The generic type name is:
/// * `P`: The [`Body::properties`](crate::Body) or [`Site::properties`](crate::Site) type.
///
/// [`wrap`]: Self::wrap
pub trait Wrap<P> {
    /// Transform body/point properties into the boundary.
    ///
    /// `wrap` takes a body or site properties with a position that may be outside
    /// the boundary. It attempts to wrap that position back inside following the
    /// boundary's periodicity. `wrap` returns [`Ok(properties)`](Ok) when this
    /// process is successful.
    ///
    /// Nominally, `wrap` places the result so that its position will pass an
    /// `is_point_inside` check on the boundary's shape. However, that is only
    /// true in a world with infinite precision. Callers must be resilient to
    /// `wrap` results that sit exactly on or just outside the boundary
    /// (typically within a few ULPs). `hoomd-rs` at large handles this by
    /// never assuming that the output of `wrap` will pass `is_point_inside`.
    /// An `Ok` result from `wrap` is instead assumed to be inside the boundary
    /// or close enough that one of the ghosts (by [`GenerateGhosts`]) will catch
    /// the needed site-site interactions across the boundary within the limits
    /// of floating point precision.
    ///
    /// # Errors
    ///
    /// `wrap` returns [`Error::CannotWrapProperties`] when it is not possible
    /// to wrap the body into the boundary. For example, when the position is
    /// outside the radius of a cylinder that is only periodic along its axis.
    fn wrap(&self, properties: P) -> Result<P, Error>;
}

/// Place periodic images of sites within the interaction range.
///
/// [`Wrap`] and [`GenerateGhosts`] together define the behavior of simulation
/// boundary conditions.
///
/// The **boundary** defines the subset of points where bodies and sites are
/// allowed. [`generate_ghosts`] places 0 or more sites that are periodic images
/// of the given site **and** within the maximum interaction range of the boundary.
/// [`Closed`] boundary conditions place no ghosts. [`Periodic`] boundary conditions
/// may place 0, 1, 2, or more ghosts depending on the location of the site. For
/// example sites in the center of a square box will have 0 ghosts, those near the
/// center of a face will have 1, those near an edge will have 2, and those near a
/// vertex will have 3.
///
/// To avoid costly dynamic memory allocations, [`generate_ghosts`] returns an
/// array-backed storage with a maximum size of [`MAX_GHOSTS`], which is chosen
/// at compile time with cargo features.
///
/// [`generate_ghosts`]: Self::generate_ghosts
pub trait GenerateGhosts<S> {
    /// The largest interaction distance between sites.
    ///
    /// The maximum interaction range is the largest distance between two
    /// interacting sites. [`Microstate`](crate::Microstate) will place ghosts
    /// within this range outside periodic boundaries.
    fn maximum_interaction_range(&self) -> f64;

    /// Place periodic images of sites within the interaction range.
    ///
    /// Given `site_properties` inside the boundary, `generate_ghosts` places
    /// periodic images of that site. It must place all ghosts needed to compute
    /// interactions with other sites in the given [`maximum_interaction_range`].
    ///
    /// # Panics
    ///
    /// `generate_ghosts` panics when the boundary condition places more images
    /// than [`MAX_GHOSTS`] within the interaction range. Choose a larger value
    /// with the `max_ghosts_*` cargo features of `hoomd-microstate` if needed.
    ///
    /// [`maximum_interaction_range`]: Self::maximum_interaction_range
    fn generate_ghosts(&self, _site_properties: &S) -> ArrayVec<S, MAX_GHOSTS>;
}

/// Compute the largest value of the maximum interaction range.
///
/// In *hoomd-rs*, sites interact only with the *minimum images* of other sites.
/// In periodic boundary conditions, there is a maximum allowable interaction
/// range beyond which sites would start interacting with multiple images. The
/// [`MaximumAllowableInteractionRange`] trait computes that distance for a given
/// shape.
///
/// [`Periodic`] uses [`MaximumAllowableInteractionRange`] to trigger an error when
/// the caller requires an interaction range larger than is possible.
///
/// Callers, such as `BondCutoff` in `hoomd-interaction`, may call
/// `maximum_allowable_interaction_range` in inner loops. [`Periodic`] caches
/// the value of its shape's maximum allowable interaction range so that it is
/// inexpensive to call.
pub trait MaximumAllowableInteractionRange {
    /// The largest value that the maximum interaction range can take.
    fn maximum_allowable_interaction_range(&self) -> f64;
}

/// Place periodic images of sites at all candidate minimum image locations.
///
/// Like [`GenerateGhosts`], but it generates all images in the maximum
/// allowable interaction range. Useful for calculations of bonds or other
/// pairwise interactions that are not between sites and ghosts.
///
/// # Example
///
/// ```
/// use hoomd_geometry::shape::Rectangle;
/// use hoomd_microstate::{
///     boundary::{GenerateMinimumImageCandidates, Periodic},
///     property::Point,
/// };
/// use hoomd_vector::Cartesian;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let periodic =
///     Periodic::new(0.0, Rectangle::with_equal_edges(10.0.try_into()?))?;
/// let candidates = periodic.generate_minimum_image_candidates(&Point::new(
///     Cartesian::from([4.6, 4.6]),
/// ));
/// assert_eq!(candidates.len(), 3);
/// # Ok(())
/// # }
/// ```
pub trait GenerateMinimumImageCandidates<S> {
    /// Place periodic images of sites at all candidate minimum image locations
    /// within the maximum allowed interaction range.
    ///
    /// Given `site_properties` inside the boundary,
    /// `generate_minimum_image_candidates` places periodic images of that site
    /// that would be candidates for the minimum image, but only for interactions
    /// with sites inside the boundary that are within the maximum allowable
    /// interaction range (as given by [`MaximumAllowableInteractionRange`]).
    /// This is for two reasons: 1) Most interactions are short ranged
    /// to start with. 2) It would be prohibitively expensive to compute
    /// the large number of images to account for all possible interactions in
    /// highly sheared boundaries.
    ///
    /// The provided site is **not included** in the candidates, only its images.
    ///
    /// # Panics
    ///
    /// `generate_minimum_image_candidates` panics when the boundary condition places
    /// more images than [`MAX_GHOSTS`]. Choose a larger value with the
    /// `max_ghosts_*` cargo features of `hoomd-microstate` if needed.
    fn generate_minimum_image_candidates(&self, _site_properties: &S) -> ArrayVec<S, MAX_GHOSTS>;
}

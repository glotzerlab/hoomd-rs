// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

#![doc(
    html_favicon_url = "https://raw.githubusercontent.com/glotzerlab/hoomd-rs/7352214172a490cc716492e9724ff42720a0018a/doc/theme/favicon.svg"
)]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/glotzerlab/hoomd-rs/7352214172a490cc716492e9724ff42720a0018a/doc/theme/favicon.svg"
)]

//! Particle interactions and physical models that apply to microstates.
//!
//! `hoomd-interaction` defines traits that describe site and body interactions
//! needed to perform Monte Carlo and molecular dynamics simulations.
//!
//! # Hamiltonian
//!
//! A type that describes a Hamiltonian (or a single term in a multi-part Hamiltonian)
//! implements one or more of the following traits: [`TotalEnergy`], [`DeltaEnergyOne`],
//! [`DeltaEnergyInsert`], and [`DeltaEnergyRemove`]. Given a microstate, the
//! [`total_energy`] method computes the total energy of the Hamiltonian. The various
//! `delta_energy_*` methods compute the *change* in total energy when updating, inserting,
//! or removing a body (often needed for Monte Carlo simulation). Total energy
//! computations *typically* cost $` O(N) `$ while `delta_energy` methods typically cost
//! $` O(1) `$. These costs may vary based on the specific interaction type and/or the
//! microstate's spatial data structure.
//!
//! As a convenience, most Hamiltonian types also implement [`MaximumInteractionRange`],
//! so that callers can easily determine the maximum site-site interaction range in a
//! given model.
//!
//! All the Hamiltonian traits can be automatically derived using a `#[derive()]` macro
//! of the same name. The derived implementation sums over all the fields in the struct.
//!
//! [`total_energy`]: TotalEnergy::total_energy
//!
//! # Force interaction models
//!
//! Molecular dynamics simulations are driven by the forces and torques that act
//! on the *bodies* in the simulation ([`NetBodyForceAndVirial`], [`NetBodyForceVirialAndTorque`]).
//! The *body* forces and torques result from forces and torques on the *sites*
//! [`NetSiteForceAndVirial`], [`NetSiteForceVirialAndTorque`]). When an MD model is Hamiltonian,
//! the same types that implement [`DeltaEnergyOne`] (and related traits) also
//! implement [`NetSiteForceAndVirial`] and/or [`NetSiteForceVirialAndTorque`].
//! Virials are always calculated alongside forces.
//!
//! Given a microstate and the index of a site in that microstate,
//! [`NetSiteForceAndVirial`] and/or [`NetSiteForceVirialAndTorque`] compute the net force and virial
//! (and torque) acting on that site. Thus, you can use your `hamiltonian`
//! variable to compute both energy and force properties on the system.
//! Use `Rigid(hamiltonian)` with MD integration methods. The [`Rigid`]
//! type implements [`NetBodyForceAndVirial`] and/or [`NetBodyForceVirialAndTorque`] for types
//! that implement [`NetSiteForceAndVirial`] or [`NetSiteForceVirialAndTorque`] respectively.
//!
//! Not all MD models are Hamiltonian, so types may implement [`NetSiteForceAndVirial`]
//! but but not [`TotalEnergy`]. Similarly, not all Hamiltonian types are
//! differentiable and may implement [`DeltaEnergyOne`] but not [`NetSiteForceAndVirial`].
//!
//! All the force interaction model traits can be automatically derived using a
//! `#[derive()]` macro of the same name. The derived implementation sums over
//! all the fields in the struct.
//!
//! # Univariate interactions
//!
//! Many interaction potentials are a function of one variable, typically the
//! distance between two sites but sometimes the distance between a site and
//! surface, or an angle. `hoomd-interaction` implements the most commonly
//! used univariate potentials, such as [`LennardJones`] in [`univariate`].
//! These types are not Hamiltonian terms on their own, but can be combined
//! with other types to create interaction models.
//!
//! To implement your own univariate interactions, implement the
//! [`UnivariateEnergy`] and/or [`UnivariateForce`] traits.
//!
//! [`LennardJones`]: univariate::LennardJones
//! [`UnivariateEnergy`]: univariate::UnivariateEnergy
//! [`UnivariateForce`]: univariate::UnivariateForce
//!
//! # Interactions between sites and external objects
//!
//! The [`SiteEnergy`] trait describes a type that computes the contribution
//! of a single site to the total energy as a function only of that site's
//! properties along with fixed external parameters. [`SiteForceAndVirial`] and
//! [`SiteForceVirialAndTorque`] describe the force (and torque) on the site commensurate
//! with that energy. The [`External`] type implements all the Hamiltonian and force
//! interaction model traits. It applies the wrapped type's [`SiteEnergy`], [`SiteForceAndVirial`],
//! and/or [`SiteForceVirialAndTorque`] implementations to all the sites in the microstate.
//! See [`external`] for a list of built-in [`SiteEnergy`], [`SiteForceAndVirial`] and
//! [`SiteForceVirialAndTorque`] implementations.
//!
//! # Interactions between bodies and external objects
//!
//! [`PinPositions`] and [`PinOrientations`] apply harmonic springs between
//! references and body positions and orientations, respectively. These are
//! designed to facilitate Frenkel-Ladd free energy calculations but can
//! also enable other use-cases.
//!
//! [`PinPositions`]: external::PinPositions
//! [`PinOrientations`]: external::PinOrientations
//!
//! # Interactions between all pairs of sites
//!
//! The [`SitePairEnergy`] trait describes a type that computes the energy
//! that a pair of sites contributes to the Hamiltonian as a function of
//! the properties of the two sites. Similarly, [`SitePairForceAndVirial`] and
//! [`SitePairForceVirialAndTorque`] describe the force (and torque) between
//! the pair commensurate with that energy. The [`PairwiseCutoff`] type implements
//! all the Hamiltonian and force interaction model traits. It applies the wrapped
//! type's [`SitePairEnergy`], [`SitePairForceAndVirial`], and/or [`SitePairForceVirialAndTorque`]
//! to all pairs of sites that are within the maximum interaction range.
//!
//! The [`pairwise`] module provides numerous types that implement
//! [`SitePairEnergy`], [`SitePairForceAndVirial`], and [`SitePairForceVirialAndTorque`]
//! including [`Isotropic`] (which wraps any univariate potential), [`HardShape`]
//! (which wraps a shape from [`hoomd_geometry`], and many others.
//!
//! # Bond interactions
//!
//! [`BondCutoff`] follows the same generalizations as [`PairwiseCutoff`],
//! except that it applies pairwise interactions between user-defined pairs
//! of sites. Typically you would use [`BondCutoff`] with something like
//! `Isotropic<Harmonic>`, but the bond potential can be any isotropic
//! or anisotropic interaction. Bond interactions must be given a cutoff radius
//! to allow usage with the parallel Monte Carlo implementation.
//!
//! # Zero
//!
//! [`Zero`] implements all Hamiltonian and force interaction traits. It
//! represents $` H=0 `$.
//!
//! [`Isotropic`]: pairwise::Isotropic
//! [`HardShape`]: pairwise::HardShape
//!
//! # Complete documentation
//!
//! `hoomd-interaction` is is a part of *hoomd-rs*. Read the [complete documentation]
//! for more information.
//!
//! [complete documentation]: https://hoomd-rs.readthedocs.io

mod bond_cutoff;
pub mod external;
mod external_type;
pub mod pairwise;
mod pairwise_cutoff;
mod rigid;
pub mod univariate;
mod zero;

pub use external_type::External;

pub use bond_cutoff::BondCutoff;
pub use hoomd_derive::{
    DeltaEnergyInsert, DeltaEnergyOne, DeltaEnergyRemove, MaximumInteractionRange,
    NetSiteForceAndVirial, NetSiteForceVirialAndTorque, SitePairEnergy, TotalEnergy,
};
use hoomd_microstate::{Body, Microstate};
use hoomd_vector::{Outer, Wedge};
pub use pairwise_cutoff::PairwiseCutoff;
pub use rigid::Rigid;
pub use zero::Zero;

/// Compute the total energy of a potential applied to the microstate.
///
/// The `TotalEnergy` trait describes a type that can compute the energy of a
/// given microstate. Depending on the type, `total_energy` might compute the
/// total potential energy of the whole Hamiltonian or a single term, such as
/// the Lennard-Jones potential energy.
///
/// # Example
///
/// ```
/// use hoomd_interaction::{
///     PairwiseCutoff, SitePairEnergy, TotalEnergy, pairwise::Isotropic,
///     univariate::LennardJones,
/// };
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{Point, Position},
/// };
/// use hoomd_vector::{Cartesian, Vector};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([
///     Body::point(Cartesian::from([0.0, 0.0])),
///     Body::point(Cartesian::from([1.0, 0.0])),
///     Body::point(Cartesian::from([0.0, 5.0])),
///     Body::point(Cartesian::from([-1.0, 5.0])),
/// ])?;
///
/// let lennard_jones: LennardJones = LennardJones {
///     epsilon: 1.5,
///     sigma: 1.0 / 2.0_f64.powf(1.0 / 6.0),
/// };
/// let pairwise_cutoff = PairwiseCutoff(Isotropic {
///     interaction: lennard_jones,
///     r_cut: 2.5,
/// });
///
/// let total_energy = pairwise_cutoff.total_energy(&microstate);
/// assert_eq!(total_energy, -3.0);
/// # Ok(())
/// # }
/// ```
///
/// # Derive macro
///
/// Use the [`TotalEnergy`](macro@TotalEnergy) derive macro to automatically implement
/// the `TotalEnergy` trait on a type. The derived implementation sums the result of
/// `total_energy` over all fields in the struct (in the order in which fields
/// are named in the struct definition). The sum short circuits and returns
/// `f64::INFINITY` when any one field returns infinity.
/// ```
/// use hoomd_interaction::{
///     External, PairwiseCutoff, TotalEnergy, external::Linear,
///     pairwise::Isotropic, univariate::Boxcar,
/// };
/// use hoomd_microstate::{Body, Microstate, property::Point};
/// use hoomd_vector::Cartesian;
///
/// #[derive(TotalEnergy)]
/// struct Hamiltonian {
///     linear: External<Linear<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<Isotropic<Boxcar>>,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([
///     Body::point(Cartesian::from([0.0, 4.0])),
///     Body::point(Cartesian::from([1.0, 4.0])),
/// ])?;
///
/// let epsilon = 2.0;
/// let (left, right) = (0.0, 1.5);
/// let boxcar = Boxcar {
///     epsilon,
///     left,
///     right,
/// };
/// let pairwise_cutoff = PairwiseCutoff(Isotropic {
///     interaction: boxcar,
///     r_cut: right,
/// });
///
/// let linear = External(Linear {
///     alpha: 1.0,
///     plane_origin: Cartesian::default(),
///     plane_normal: [0.0, 1.0].try_into()?,
/// });
///
/// let hamiltonian = Hamiltonian {
///     pairwise_cutoff,
///     linear,
/// };
///
/// let total_energy = hamiltonian.total_energy(&microstate);
/// assert_eq!(total_energy, 10.0);
/// # Ok(())
/// # }
/// ```
pub trait TotalEnergy<M> {
    /// Compute the energy.
    #[must_use]
    fn total_energy(&self, microstate: &M) -> f64;

    /// Compute the difference in energy between two microstates.
    ///
    /// Returns $` E_\mathrm{final} - E_\mathrm{initial} `$.
    #[inline]
    #[must_use]
    fn delta_energy_total(&self, initial_microstate: &M, final_microstate: &M) -> f64 {
        self.total_energy(final_microstate) - self.total_energy(initial_microstate)
    }
}

/// Compute the energy contribution of a single site.
///
/// The `SiteEnergy` trait describes a type that can compute the energy contribution
/// of a site to the system's total energy *as a function only of that site's
/// properties*.
///
/// The [`external`] module provides a number of commonly used implementations.
/// Combine them with [`External`] newtype for use with MC and MD simulations or to
/// compute system-wide properties.
///
/// The generic type names are:
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
///
/// ## Examples
///
/// Implement a custom site energy function:
///
/// ```
/// use hoomd_interaction::{External, SiteEnergy, TotalEnergy};
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{Point, Position},
/// };
/// use hoomd_vector::Cartesian;
///
/// struct Custom {
///     a: f64,
///     b: f64,
/// }
///
/// impl<S> SiteEnergy<S> for Custom
/// where
///     S: Position<Position = Cartesian<2>>,
/// {
///     fn site_energy(&self, site_properties: &S) -> f64 {
///         self.a * (site_properties.position()[0] / self.b).cos()
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([
///     Body::point(Cartesian::from([1.0, 0.0])),
///     Body::point(Cartesian::from([-1.0, 2.0])),
/// ])?;
///
/// let custom = Custom { a: 1.0, b: 10.0 };
/// let site_energy = custom.site_energy(&microstate.sites()[0].properties);
///
/// let custom = External(custom);
/// let total_energy = custom.total_energy(&microstate);
/// # Ok(())
/// # }
/// ```
///
/// Custom method that checks for overlaps of a disk with a circular boundary.
///
/// ```
/// use hoomd_interaction::{External, SiteEnergy, TotalEnergy};
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{Point, Position},
/// };
/// use hoomd_vector::{Cartesian, Metric};
///
/// struct Custom {
///     r: f64,
/// }
///
/// impl<S> SiteEnergy<S> for Custom
/// where
///     S: Position<Position = Cartesian<2>>,
/// {
///     fn site_energy(&self, site_properties: &S) -> f64 {
///         if site_properties.position().distance(&Cartesian::default())
///             > self.r - 0.5
///         {
///             f64::INFINITY
///         } else {
///             0.0
///         }
///     }
///
///     fn is_only_infinite_or_zero() -> bool {
///         true
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([Body::point(Cartesian::from([9.6, 0.0]))])?;
///
/// let custom = Custom { r: 10.0 };
/// let site_energy = custom.site_energy(&microstate.sites()[0].properties);
/// assert_eq!(site_energy, f64::INFINITY);
///
/// let custom = External(custom);
/// let total_energy = custom.total_energy(&microstate);
/// assert_eq!(total_energy, f64::INFINITY);
/// # Ok(())
/// # }
/// ```
pub trait SiteEnergy<S> {
    /// Evaluate the energy contribution of a single site.
    #[must_use]
    fn site_energy(&self, site_properties: &S) -> f64;

    /// Evaluate the energy contribution of a single site *in the initial state*.
    ///
    /// Override this method in potentials that have both infinite or zero
    /// terms and finite terms, such as the sum of a hard site-wall interaction
    /// plus an attractive well. `site_energy` should compute both terms and
    /// `site_energy_initial` should compute only the finite terms.
    ///
    /// [`External`] calls `site_energy_initial` when evaluating the energy of
    /// the initial state in a trial move. The infinite interaction term can be
    /// assumed 0 in the initial state because no site will ever be placed in an
    /// infinite energy configuration.
    #[must_use]
    #[inline]
    fn site_energy_initial(&self, site_properties: &S) -> f64 {
        self.site_energy(site_properties)
    }

    /// Does this potential only ever return infinity or zero?
    ///
    /// Override this method and return `true` for e.g. hard site-wall
    /// interactions that always return infinity or zero and **never** any other
    /// value. When this method returns `true`, [`External`] skips the initial
    /// energy computation and assumes it is zero.
    #[must_use]
    #[inline]
    fn is_only_infinite_or_zero() -> bool {
        false
    }
}

/// Compute the energy contribution from a pair of sites.
///
/// The `SitePairEnergy` trait describes a type that can compute the energy
/// contribution from a pair of sites to the system's total energy *as a function
/// only of those sites' properties*. The energy must be symmetric under exchange
/// of the two sites. For periodic boundaries, the energy must also remain
/// unchanged when both site positions are translated by the same periodic lattice
/// vector, with all other site properties held fixed.
///
/// The [`pairwise`] module provides a number of commonly used implementations,
/// such as [`Isotropic`], [`Anisotropic`], and [`HardShape`]. Combine any
/// of them with the [`PairwiseCutoff`] for use with MC and MD simulations or to
/// compute system-wide properties.
///
/// The generic type names are:
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
///
/// [`Isotropic`]: pairwise::Isotropic
/// [`Anisotropic`]: pairwise::Anisotropic
/// [`HardShape`]: pairwise::HardShape
///
/// ## Examples
///
/// Implement a custom repulsion based on the distance between sites:
/// ```
/// use hoomd_interaction::{
///     MaximumInteractionRange, PairwiseCutoff, SitePairEnergy, TotalEnergy,
/// };
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{Point, Position},
/// };
/// use hoomd_vector::{Cartesian, Metric};
///
/// #[derive(MaximumInteractionRange)]
/// struct CustomRepulsion {
///     stiffness: f64,
///     maximum_interaction_range: f64,
/// }
///
/// impl<S> SitePairEnergy<S> for CustomRepulsion
/// where
///     S: Position<Position = Cartesian<2>>,
/// {
///     fn site_pair_energy(
///         &self,
///         site_properties_i: &S,
///         site_properties_j: &S,
///     ) -> f64 {
///         let distance = site_properties_i
///             .position()
///             .distance(site_properties_j.position());
///         let overlap = (self.maximum_interaction_range - distance).max(0.0);
///         0.5 * self.stiffness * overlap.powi(2)
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([
///     Body::point(Cartesian::from([0.0, 0.0])),
///     Body::point(Cartesian::from([1.0, 0.0])),
/// ])?;
///
/// let custom = CustomRepulsion {
///     stiffness: 4.0,
///     maximum_interaction_range: 2.0,
/// };
/// let first = &microstate.sites()[0].properties;
/// let second = &microstate.sites()[1].properties;
/// let energy = custom.site_pair_energy(first, second);
/// assert_eq!(energy, 2.0);
/// assert_eq!(custom.site_pair_energy(second, first), energy);
///
/// let shift = Cartesian::from([4.0, 0.0]);
/// let shifted_first = Point::new(*first.position() + shift);
/// let shifted_second = Point::new(*second.position() + shift);
/// assert_eq!(
///     custom.site_pair_energy(&shifted_first, &shifted_second),
///     energy
/// );
///
/// let pairwise = PairwiseCutoff(custom);
/// assert_eq!(pairwise.total_energy(&microstate), energy);
/// # Ok(())
/// # }
/// ```
///
/// Implement a custom site overlap method:
/// ```
/// use hoomd_interaction::{
///     MaximumInteractionRange, PairwiseCutoff, SitePairEnergy, TotalEnergy,
/// };
/// use hoomd_microstate::{
///     Body, Microstate, Transform,
///     property::{Point, Position},
/// };
/// use hoomd_utility::valid::PositiveReal;
/// use hoomd_vector::{Cartesian, Metric};
///
/// #[derive(Default, Position)]
/// struct CircleSiteProperties {
///     position: Cartesian<2>,
///     radius: PositiveReal,
/// }
///
/// impl Transform<CircleSiteProperties> for Point<Cartesian<2>> {
///     fn transform(
///         &self,
///         site_properties: &CircleSiteProperties,
///     ) -> CircleSiteProperties {
///         CircleSiteProperties {
///             position: self.position + site_properties.position,
///             ..*site_properties
///         }
///     }
/// }
///
/// #[derive(MaximumInteractionRange)]
/// struct PolydisperseCircleOverlap {
///     maximum_interaction_range: f64,
/// }
///
/// impl SitePairEnergy<CircleSiteProperties> for PolydisperseCircleOverlap {
///     fn site_pair_energy(
///         &self,
///         a: &CircleSiteProperties,
///         b: &CircleSiteProperties,
///     ) -> f64 {
///         let r = a.position().distance(b.position());
///
///         if r < (a.radius + b.radius).get() {
///             f64::INFINITY
///         } else {
///             0.0
///         }
///     }
///
///     fn is_only_infinite_or_zero() -> bool {
///         true
///     }
///
///     fn site_pair_energy_initial(
///         &self,
///         _a: &CircleSiteProperties,
///         _b: &CircleSiteProperties,
///     ) -> f64 {
///         0.0
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([
///     Body {
///         properties: Point::new(Cartesian::from([0.0, 0.0])),
///         sites: vec![CircleSiteProperties {
///             position: Cartesian::from([0.0, 0.0]),
///             radius: 0.5.try_into()?,
///         }],
///     },
///     Body {
///         properties: Point::new(Cartesian::from([1.4, 0.0])),
///         sites: vec![CircleSiteProperties {
///             position: Cartesian::from([0.0, 0.0]),
///             radius: 1.0.try_into()?,
///         }],
///     },
/// ])?;
///
/// let overlap = PolydisperseCircleOverlap {
///     maximum_interaction_range: 1.5,
/// };
/// let site_pair_energy = overlap.site_pair_energy(
///     &microstate.sites()[0].properties,
///     &microstate.sites()[1].properties,
/// );
/// assert_eq!(site_pair_energy, f64::INFINITY);
///
/// let pairwise_cutoff = PairwiseCutoff(overlap);
/// let total_energy = pairwise_cutoff.total_energy(&microstate);
/// assert_eq!(total_energy, f64::INFINITY);
/// # Ok(())
/// # }
/// ```
///
/// # Derive macro
///
/// Use the [`SitePairEnergy`](macro@SitePairEnergy) derive macro to
/// automatically implement the `SitePairEnergy` trait on a type.
/// The implemented `site_pair_energy` sums the result of `site_pair_energy`
/// over all fields. The implementation returns early when any one field returns
/// infinity. The implemented `site_pair_energy_initial` behaves similarly.
/// The derived `is_only_infinite_or_zero` returns true only when all fields
/// also return true for the same method.
///
/// ```
/// use hoomd_interaction::{
///     MaximumInteractionRange, SitePairEnergy,
///     pairwise::{AngularMask, Anisotropic, HardSphere},
///     univariate::Boxcar,
/// };
/// use hoomd_vector::Cartesian;
///
/// #[derive(MaximumInteractionRange, SitePairEnergy)]
/// struct SitePairInteraction {
///     hard_disk: HardSphere,
///     angular_mask: Anisotropic<AngularMask<Boxcar, Cartesian<2>>>,
/// }
/// ```
pub trait SitePairEnergy<S> {
    /// Evaluate the energy contribution from a pair of sites.
    fn site_pair_energy(&self, site_properties_i: &S, site_properties_j: &S) -> f64;

    /// Evaluate the energy contribution from a pair of sites *in the initial state*.
    ///
    /// Override this method in potentials that have both infinite or zero terms
    /// and finite terms, such as the sum of a hard site-wall interaction plus
    /// an attractive well. `site_pair_energy` should compute both terms and
    /// `site_pair_energy_initial` should compute only the finite terms.
    ///
    /// [`PairwiseCutoff`] calls `site_pair_energy_initial` when evaluating the
    /// energy of the initial state in a trial move. The infinite interaction
    /// term can be assumed 0 in the initial state because no site will ever be
    /// placed in an infinite energy configuration.
    #[must_use]
    #[inline]
    fn site_pair_energy_initial(&self, site_properties_i: &S, site_properties_j: &S) -> f64 {
        self.site_pair_energy(site_properties_i, site_properties_j)
    }

    /// Does this potential only ever return infinity or zero?
    ///
    /// Override this method and return `true` for e.g. hard particle
    /// interactions that always return infinity or zero and **never** any other
    /// value. When this method returns `true`, [`PairwiseCutoff`] skips the
    /// initial energy computation and assumes it is zero.
    #[must_use]
    #[inline]
    fn is_only_infinite_or_zero() -> bool {
        false
    }
}

/// Largest distance between two sites where local pairwise interactions
/// potentially involving ghost sites may be non-zero.
///
/// [`PairwiseCutoff`] uses the provided maximum interaction range to
/// efficiently compute only the needed interactions. All types that implement
/// `SitePair*` traits must also implement [`MaximumInteractionRange`].
/// Use the value given by `maximum_interaction_range` to set the spatial
/// search radius for local interactions and the maximum interaction range
/// for periodic boundaries (the width of the ghost site layer).
///
/// [`BondCutoff`] uses `SitePair*` traits as well, but it bypasses ghosts
/// to allow bonds up to the boundary's maximum allowable interaction range.
/// Therefore, [`BondCutoff`] reports a 0 maximum interaction range. Use
/// [`BondCutoff::bond_interaction_range`] to get the range of the bond
/// interaction.
///
/// # Derive macro
///
/// Use the [`MaximumInteractionRange`](macro@MaximumInteractionRange) derive macro to
/// automatically implement the `MaximumInteractionRange` trait on a type.
///
/// When the type has a field named `maximum_interaction_range`, the derived implementation
/// returns it. When there is no such field, the derived implementation takes
/// the maximum of the `maximum_interaction_range` over all fields in the struct.
/// The former case is intended for use with custom site pair potentials and
/// the latter is intended for use with multi-term Hamiltonian types.
/// ```
/// use hoomd_interaction::{
///     External, MaximumInteractionRange, PairwiseCutoff, external::Linear,
/// };
/// use hoomd_vector::Cartesian;
///
/// #[derive(MaximumInteractionRange)]
/// struct SitePairInteraction {
///     // ...
///     maximum_interaction_range: f64,
/// }
///
/// #[derive(MaximumInteractionRange)]
/// struct Hamiltonian {
///     linear: External<Linear<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<SitePairInteraction>,
/// }
/// ```
pub trait MaximumInteractionRange {
    /// Largest distance between two sites where local pairwise interactions
    /// potentially involving ghost sites may be non-zero.
    fn maximum_interaction_range(&self) -> f64;
}

/// Compute the change in energy as a function of a single modified body.
///
/// Some trial moves apply to a single body at a time and use a Hamiltonian that
/// implements `DeltaEnergyOne` to efficiently compute the change in energy.
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
///
/// See the [Implementors](#implementors) section below for examples.
///
/// # Derive macro
///
/// Use the [`DeltaEnergyOne`](macro@DeltaEnergyOne) derive macro to
/// automatically implement the `DeltaEnergyOne` trait on a type. The derived
/// implementation sums the result of `delta_energy_one` over all fields in the
/// struct (in the order in which fields are named in the struct definition).
/// The sum short circuits and returns `f64::INFINITY` when any one field
/// returns infinity.
/// ```
/// use hoomd_interaction::{
///     DeltaEnergyOne, External, PairwiseCutoff, external::Linear,
///     pairwise::Isotropic, univariate::Boxcar,
/// };
/// use hoomd_microstate::{Body, Microstate, property::Point};
/// use hoomd_vector::Cartesian;
///
/// #[derive(DeltaEnergyOne)]
/// struct Hamiltonian {
///     linear: External<Linear<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<Isotropic<Boxcar>>,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([
///     Body::point(Cartesian::from([0.0, 0.0])),
///     Body::point(Cartesian::from([1.0, 0.0])),
/// ])?;
///
/// let epsilon = 2.0;
/// let (left, right) = (0.0, 1.5);
/// let boxcar = Boxcar {
///     epsilon,
///     left,
///     right,
/// };
/// let pairwise_cutoff = PairwiseCutoff(Isotropic {
///     interaction: boxcar,
///     r_cut: right,
/// });
///
/// let linear = External(Linear {
///     alpha: 10.0,
///     plane_origin: Cartesian::default(),
///     plane_normal: [0.0, 1.0].try_into()?,
/// });
///
/// let hamiltonian = Hamiltonian {
///     pairwise_cutoff,
///     linear,
/// };
///
/// let delta_energy = hamiltonian.delta_energy_one(
///     &microstate,
///     0,
///     &Body::point([-1.0, 0.0].into()),
/// );
/// assert_eq!(delta_energy, -2.0);
/// # Ok(())
/// # }
/// ```
pub trait DeltaEnergyOne<B, S, X, C> {
    /// Compute the change in energy.
    ///
    /// `initial_microstate` describes the initial configuration and `final_body`
    /// describes the new body configuration. In the final configuration, the
    /// body may have changed properties and/or sites. The index `body_index`
    /// identifies which body in `initial_microstate` is changing.
    ///
    /// When sites fail to wrap into the simulation boundary, return
    /// [`f64::INFINITY`]. `delta_energy_one` does not check that the *body*
    /// wraps. The caller is responsible for wrapping the body to avoid
    /// duplicate calls to wrap.
    ///
    /// Not all implementors are required to support changes to the number of
    /// sites.
    ///
    /// Returns:
    /// ```math
    /// \Delta E = E_\mathrm{final} - E_\mathrm{initial}
    /// ```
    #[must_use]
    fn delta_energy_one(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        body_index: usize,
        final_body: &Body<B, S>,
    ) -> f64;
}

/// Compute the change in energy when a single body is inserted.
///
/// Some trial moves insert a single body at a time and use a Hamiltonian that
/// implements `DeltaEnergyInsert` to efficiently compute the change in energy.
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
///
/// See the [Implementors](#implementors) section below for examples.
///
/// # Derive macro
///
/// Use the [`DeltaEnergyInsert`](macro@DeltaEnergyInsert) derive macro to
/// automatically implement the `DeltaEnergyInsert` trait on a type. The derived
/// implementation sums the result of `delta_energy_insert` over all fields in the
/// struct (in the order in which fields are named in the struct definition).
/// The sum short circuits and returns `f64::INFINITY` when any one field
/// returns infinity.
/// ```
/// use hoomd_interaction::{
///     DeltaEnergyInsert, External, PairwiseCutoff, external::Linear,
///     pairwise::Isotropic, univariate::Boxcar,
/// };
/// use hoomd_microstate::{Body, Microstate, property::Point};
/// use hoomd_vector::Cartesian;
///
/// #[derive(DeltaEnergyInsert)]
/// struct Hamiltonian {
///     linear: External<Linear<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<Isotropic<Boxcar>>,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// microstate.extend_bodies([Body::point(Cartesian::from([0.0, 4.0]))])?;
///
/// let epsilon = 2.0;
/// let (left, right) = (0.0, 1.5);
/// let boxcar = Boxcar {
///     epsilon,
///     left,
///     right,
/// };
/// let pairwise_cutoff = PairwiseCutoff(Isotropic {
///     interaction: boxcar,
///     r_cut: right,
/// });
///
/// let linear = External(Linear {
///     alpha: 1.0,
///     plane_origin: Cartesian::default(),
///     plane_normal: [0.0, 1.0].try_into()?,
/// });
///
/// let hamiltonian = Hamiltonian {
///     pairwise_cutoff,
///     linear,
/// };
///
/// let new_body = Body::point(Cartesian::from([1.0, 4.0]));
/// let delta_energy = hamiltonian.delta_energy_insert(&microstate, &new_body);
/// assert_eq!(delta_energy, 6.0);
/// # Ok(())
/// # }
/// ```
pub trait DeltaEnergyInsert<B, S, X, C> {
    /// Compute the change in energy.
    ///
    /// `initial_microstate` describes the initial configuration and `new_body`
    /// describes the new body configuration. The final configuration includes
    /// all bodies in the initial microstate and `new_body`.
    ///
    /// Returns:
    /// ```math
    /// \Delta E = E_\mathrm{final} - E_\mathrm{initial}
    /// ```
    #[must_use]
    fn delta_energy_insert(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        new_body: &Body<B, S>,
    ) -> f64;
}

/// Compute the change in energy when a single body is removed.
///
/// Some trial moves remove a single body at a time and use a Hamiltonian that
/// implements `DeltaEnergyRemove` to efficiently compute the change in energy.
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
///
/// See the [Implementors](#implementors) section below for examples.
///
/// # Derive macro
///
/// Use the [`DeltaEnergyRemove`](macro@DeltaEnergyRemove) derive macro to
/// automatically implement the `DeltaEnergyRemove` trait on a type. The derived
/// implementation sums the result of `delta_energy_remove` over all fields in the
/// struct (in the order in which fields are named in the struct definition).
/// The sum short circuits and returns `f64::INFINITY` when any one field
/// returns infinity.
/// ```
/// use hoomd_interaction::{
///     DeltaEnergyRemove, External, PairwiseCutoff, external::Linear,
///     pairwise::Isotropic, univariate::Boxcar,
/// };
/// use hoomd_vector::Cartesian;
///
/// #[derive(DeltaEnergyRemove)]
/// struct Hamiltonian {
///     linear: External<Linear<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<Isotropic<Boxcar>>,
/// }
/// ```
pub trait DeltaEnergyRemove<B, S, X, C> {
    /// Compute the change in energy.
    ///
    /// `initial_microstate` describes the initial configuration and `body_index` is
    /// the index of the body to remove. The final configuration includes all bodies
    /// in the initial microstate except the body previously at `body_index`.
    ///
    /// Returns:
    /// ```math
    /// \Delta E = E_\mathrm{final} - E_\mathrm{initial}
    /// ```
    #[must_use]
    fn delta_energy_remove(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> f64;
}

/// Sum all the forces and virials that act on a given body in a microstate.
///
/// See [`Rigid`] for an example.
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
pub trait NetBodyForceAndVirial<B, S, X, C> {
    /// The type of the result force.
    type Force: Outer;

    /// Compute the net force and virial on a body in the microstate.
    ///
    /// `microstate` describes the configuration and `body_index` is the index
    /// of the body to compute.
    ///
    /// Returns:
    /// ```math
    /// \left( \vec{F}_{body}, \mathbf{W}_{body} \right)
    /// ```
    #[must_use]
    fn net_body_force_and_virial(
        &self,
        microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> (Self::Force, <Self::Force as Outer>::Tensor);
}

/// Sum all the forces, virials, and torques that act on a given body in a microstate.
///
/// See [`Rigid`] for an example.
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
pub trait NetBodyForceVirialAndTorque<B, S, X, C> {
    /// The type of the result force.
    type Force: Wedge + Outer;

    /// Compute the net force, virial, and torque on a body in the microstate.
    ///
    /// `microstate` describes the configuration and `body_index` is the index
    /// of the body to compute.
    ///
    /// Returns:
    /// ```math
    /// \left( \vec{F}_{body}, \mathbf{W}_{body}, \vec{\tau}_{body} \right)
    /// ```
    #[must_use]
    fn net_body_force_virial_and_torque(
        &self,
        microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> (
        Self::Force,
        <Self::Force as Outer>::Tensor,
        <Self::Force as Wedge>::Bivector,
    );
}

/// Sum all the forces, virials, and torques that act on a given site in a microstate.
///
/// In molecular dynamics simulations, bodies move in response to the net force
/// and torque applied to all sites in the body. As an intermediate step in that
/// calculation, a type that describes a *force interaction model* must implement
/// [`NetSiteForceVirialAndTorque`] and compute the net force and torque on a given
/// *site* in the [`Microstate`].
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
///
/// See the [Implementors](#implementors) section below for examples.
///
/// # Derive macro
///
/// Use the [`NetSiteForceVirialAndTorque`](macro@NetSiteForceVirialAndTorque) derive macro to
/// automatically implement the `NetSiteForceVirialAndTorque` trait on a type. The derived
/// implementation sums the result of `net_site_force_and_torque` over all fields in
/// the struct (in the order in which fields are named in the struct definition).
/// ```
/// use hoomd_interaction::{
///     External, NetSiteForceVirialAndTorque, PairwiseCutoff,
///     external::ConstantForce, pairwise::Isotropic, univariate::LennardJones,
/// };
/// use hoomd_microstate::{Body, Microstate, property::Point};
/// use hoomd_vector::Cartesian;
///
/// #[derive(NetSiteForceVirialAndTorque)]
/// struct Hamiltonian {
///     linear: External<ConstantForce<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<Isotropic<LennardJones>>,
/// }
/// ```
pub trait NetSiteForceVirialAndTorque<B, S, X, C> {
    /// The type of the result force.
    type Force: Wedge + Outer;

    /// Compute the net force, virial, and torque on a given site.
    ///
    /// `microstate` describes the configuration and `site_index` is the index
    /// of the site to compute.
    ///
    /// Returns:
    /// ```math
    /// \left( \vec{F}_{site}, \mathbf{W}_{site}, \vec{\tau}_{site} \right)
    /// ```
    #[must_use]
    fn net_site_force_virial_and_torque(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site_index: usize,
    ) -> (
        Self::Force,
        <Self::Force as Outer>::Tensor,
        <Self::Force as Wedge>::Bivector,
    );
}

/// Sum all the forces and virials that act on a given site in a microstate.
///
/// In molecular dynamics simulations, bodies move in response to the net
/// force applied to all sites in the body. As an intermediate step in that
/// calculation, a type that describes a *force interaction model* must
/// implement [`NetSiteForceAndVirial`] and compute the net force and virial on
/// a given *site* in the [`Microstate`].
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
///
/// See the [Implementors](#implementors) section below for examples.
///
/// # Derive macro
///
/// Use the [`NetSiteForceAndVirial`](macro@NetSiteForceAndVirial) derive macro to automatically
/// implement the `NetSiteForceAndVirial` trait on a type. The derived implementation
/// sums the result of `net_site_force` over all fields in the struct (in the
/// order in which fields are named in the struct definition).
/// ```
/// use hoomd_interaction::{
///     External, NetSiteForceAndVirial, PairwiseCutoff,
///     external::ConstantForce, pairwise::Isotropic, univariate::LennardJones,
/// };
/// use hoomd_microstate::{Body, Microstate, property::Point};
/// use hoomd_vector::Cartesian;
///
/// #[derive(NetSiteForceAndVirial)]
/// struct Hamiltonian {
///     linear: External<ConstantForce<Cartesian<2>>>,
///     pairwise_cutoff: PairwiseCutoff<Isotropic<LennardJones>>,
/// }
/// ```
pub trait NetSiteForceAndVirial<B, S, X, C> {
    /// The type of the result force.
    type Force: Outer;

    /// Compute the net force and virial on a given site.
    ///
    /// `microstate` describes the configuration and `site_index` is the index
    /// of the site to compute.
    ///
    /// Returns:
    /// ```math
    /// \left( \vec{F}_{site}, \mathbf{W}_{site} \right)
    /// ```
    #[must_use]
    fn net_site_force_and_virial(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site_index: usize,
    ) -> (Self::Force, <Self::Force as Outer>::Tensor);
}

/// Compute the force and virial on a single site as a function of its properties.
///
/// The `SiteForceAndVirial` trait describes a type that can compute the force and virial on a
/// site *as a function only of that site's properties*.
///
/// The [`external`] module provides a number of commonly used implementations.
/// Combine them with [`External`] newtype for use with MD simulations.
///
/// The generic type names are:
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
pub trait SiteForceAndVirial<S> {
    /// The type of the result force.
    type Force: Outer;

    /// Evaluate the force and virial as a function of a single site's properties.
    fn site_force_and_virial(
        &self,
        site_properties: &S,
    ) -> (Self::Force, <Self::Force as Outer>::Tensor);
}

/// Compute the force, virial, and torque on a single site as a function of its properties.
///
/// The `SiteForceVirialAndTorque` trait describes a type that can compute the force, virial, and torque
/// on a site *as a function only of that site's properties*.
///
/// The [`external`] module provides a number of commonly used implementations.
/// Combine them with [`External`] newtype for use with MD simulations.
///
/// The generic type names are:
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
pub trait SiteForceVirialAndTorque<S> {
    /// The type of the result force.
    type Force: Wedge + Outer;

    /// Evaluate the force, virial, and torque as a function of a single site's properties.
    fn site_force_virial_and_torque(
        &self,
        site_properties: &S,
    ) -> (
        Self::Force,
        <Self::Force as Outer>::Tensor,
        <Self::Force as Wedge>::Bivector,
    );
}

/// Compute the pairwise force and virial on one site from another site.
///
/// The `SitePairForceAndVirial` trait describes a type that can compute the
/// force and virial on a site by another site *as a function of the two sites'
/// properties*. The force *must* only change sign when swapping the site order.
///
/// The [`pairwise`] module provides a number of commonly used implementations.
/// Combine them with [`PairwiseCutoff`] newtype for use with MD simulations.
///
/// The generic type names are:
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
pub trait SitePairForceAndVirial<S> {
    /// The type of the result force.
    type Force: Outer;

    /// Evaluate the force  and virial on site `i` caused by site `j`.
    fn site_pair_force_and_virial(
        &self,
        site_properties_i: &S,
        site_properties_j: &S,
    ) -> (Self::Force, <Self::Force as Outer>::Tensor);
}

/// Compute the pairwise force, virial, and torque on one site from another site.
///
/// The `SitePairForceVirialAndTorque` trait describes a type that can compute
/// the force, virial, and torque on a site by another site *as a function of
/// the two sites' properties*. The force *must* only change sign when swapping
/// the site order and the torque must also be commensurate with the swap.
///
/// The [`pairwise`] module provides a number of commonly used implementations.
/// Combine them with [`PairwiseCutoff`] newtype for use with MD simulations.
///
/// The generic type names are:
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
pub trait SitePairForceVirialAndTorque<S> {
    /// The type of the result force.
    type Force: Wedge + Outer;

    /// Evaluate the force, torque, and virial on site `i` caused by site `j`.
    fn site_pair_force_virial_and_torque(
        &self,
        site_properties_i: &S,
        site_properties_j: &S,
    ) -> (
        Self::Force,
        <Self::Force as Outer>::Tensor,
        <Self::Force as Wedge>::Bivector,
    );
}

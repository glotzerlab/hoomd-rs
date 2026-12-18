// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

#![doc(
    html_favicon_url = "https://raw.githubusercontent.com/glotzerlab/hoomd-rs/7352214172a490cc716492e9724ff42720a0018a/doc/theme/favicon.svg"
)]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/glotzerlab/hoomd-rs/7352214172a490cc716492e9724ff42720a0018a/doc/theme/favicon.svg"
)]

//! Apply molecular dynamics simulation methods to systems of bodies.
//!
//! `hoomd-md` provides building blocks that you can use to create molecular
//! dynamics simulations. Start with a [`Microstate`] containing bodies and
//! sites with the required properties. Build an interaction model using types
//! from [`hoomd_interaction`] that implement the required traits. Choose a
//! macrostate using one of the types from [`hoomd_simulation`]. Pass all these
//! to the integration [`method`] of your choice to evolve the microstate
//! forward in time.
//!
//! [`Microstate`]: hoomd_microstate::Microstate
//!
//! # Required body and site properties
//!
//! **Translational motion** requires a scalar [`Mass`] and vectors
//! [`Position`], [`Momentum`], and [`NetForce`] in the same [`InnerProduct`]
//! vector space. [`Langevin`] and [`Brownian`] also require [`Drag`] and
//! [`Cartesian`] vectors. The body properties type must implement [`Transform`]
//! on the site properties type. The full-step methods also require a
//! [`NetVirial`] tensor to store the virial computed during the force update.
//!
//! For systems in Cartesian space with only translational degrees of freedom,
//! most users will use [`DynamicPoint<Cartesian<N>>`] for their body
//! properties. Types representing custom body properties can also be used,
//! provided that they implement the required traits. A macro is provided for
//! this purpose: `derive_dynamic_point`.
//!
//! [`InnerProduct`]: hoomd_vector::InnerProduct
//! [`Mass`]: hoomd_microstate::property::Mass
//! [`Position`]: hoomd_microstate::property::Position
//! [`Momentum`]: hoomd_microstate::property::Momentum
//! [`NetForce`]: hoomd_microstate::property::NetForce
//! [`Drag`]: hoomd_microstate::property::Drag
//! [`NetVirial`]: hoomd_microstate::property::NetVirial
//! [`Cartesian`]: hoomd_vector::Cartesian
//! [`Transform`]: hoomd_microstate::Transform
//! [`DynamicPoint<Cartesian<N>>`]: hoomd_microstate::property::DynamicPoint
//!
//! **Rotational motion** is implemented for bodies with [`Position`],
//! [`Orientation`], [`MomentOfInertia`], [`AngularMomentum`], and
//! [`NetTorque`]. [`Langevin`] and [`Brownian`] also require [`RotationalDrag`].
//! These properties are subject to the following restrictions:
//!
//! - the [`Position`] type must be embedded in a vector space that implements [`Wedge`]
//! - the [`Orientation`] type must
//!   - implement the relevant integration trait—see
//!     [Extending the integration schemes]
//!   - implement [`RotationalMotionTypes`] to define associated types for
//!     [`MomentOfInertia`], [`AngularMomentum`], and [`RotationalDrag`]
//! - the [`MomentOfInertia`], [`AngularMomentum`], and [`RotationalDrag`] types
//!   must match the types defined through [`RotationalMotionTypes`]
//! - the [`NetTorque`] type must be a bivector embedded in the same vector
//!   space as [`Position`]
//!
//! [`Wedge`]: hoomd_vector::Wedge
//! [`Orientation`]: hoomd_microstate::property::Orientation
//! [Extending the integration schemes]: crate#extending-the-integration-schemes
//! [`MomentOfInertia`]: hoomd_microstate::property::MomentOfInertia
//! [`AngularMomentum`]: hoomd_microstate::property::AngularMomentum
//! [`NetTorque`]: hoomd_microstate::property::NetTorque
//! [`RotationalDrag`]: hoomd_microstate::property::RotationalDrag
//! [`RotationalMotionTypes`]: hoomd_microstate::property::RotationalMotionTypes
//!
//! For systems in Cartesian space with translational and rotational degrees of
//! freedom, most users will use [`DynamicOrientedPoint`] for their body
//! properties. Types representing custom body properties can also be used,
//! provided that they implement the required traits. A macro is provided for
//! this purpose: `derive_dynamic_oriented_point`.
//!
//! [`DynamicOrientedPoint`]: hoomd_microstate::property::DynamicOrientedPoint
//!
//! **Site properties** must implement [`Default`] and [`Position`] in the
//! same vector space as the body. Most simulation models need only
//! [`Point<Cartesian<N>>`] or [`OrientedPoint`]. Use a custom site properties
//! type when the interaction model requires additional properties.
//!
//! [`Point<Cartesian<N>>`]: hoomd_microstate::property::Point
//! [`OrientedPoint`]: hoomd_microstate::property::OrientedPoint
//!
//! # The interaction model
//!
//! The system for constructing an interaction model relies on Rust's
//! [newtype] idiom, in which types are wrapped around each other to flexibly
//! construct complex functionality from simpler atomic types. This pattern
//! allows [`hoomd_interaction`] to provide a single interaction system that is
//! compatible with both MD and MC simulation methods.
//!
//! [newtype]: https://doc.rust-lang.org/rust-by-example/generics/new_types.html
//!
//! MD integration methods operate on bodies, not individual sites, so the
//! interaction model must be a type that implements [`NetBodyForceAndVirial`]
//! (for purely translational motion) or [`NetBodyForceVirialAndTorque`] (for
//! translational and rotational motion). These traits sum the net forces,
//! virials, and torques for individual sites to determine the net quantities
//! for each body. These traits are implemented on [`Rigid`].
//!
//! [`NetBodyForceAndVirial`]: hoomd_interaction::NetBodyForceAndVirial
//! [`NetBodyForceVirialAndTorque`]: hoomd_interaction::NetBodyForceVirialAndTorque
//! [`Rigid`]: hoomd_interaction::Rigid
//!
//! ```
//! # use hoomd_interaction::{Rigid, Zero};
//! let model = Rigid(Zero);
//! ```
//!
//! To sum the net forces, virials, and torques on individual sites, [`Rigid`]
//! needs to be able to get those net quantities for each site; this means that
//! it must wrap a type that implements [`NetSiteForceAndVirial`]
//! or [`NetSiteForceVirialAndTorque`]. These traits sum the individual forces,
//! virials, and torques on each site to determine the net quantities. These
//! traits are implemented on [`BondCutoff`], [`External`], [`PairwiseCutoff`],
//! [`Zero`], and will be available on future types in [`hoomd_interaction`].
//!
//! [`NetSiteForceAndVirial`]: hoomd_interaction::NetSiteForceAndVirial
//! [`NetSiteForceVirialAndTorque`]: hoomd_interaction::NetSiteForceVirialAndTorque
//! [`BondCutoff`]: hoomd_interaction::BondCutoff
//! [`External`]: hoomd_interaction::External
//! [`PairwiseCutoff`]: hoomd_interaction::PairwiseCutoff
//! [`Zero`]: hoomd_interaction::Zero
//!
//! ```
//! # use hoomd_interaction::{External, PairwiseCutoff, Rigid,
//! #     external::ConstantForce, pairwise::Isotropic, univariate::LennardJones};
//! # use hoomd_vector::Cartesian;
//! # let external_interaction = ConstantForce {
//! #     force: Cartesian::from([0.0, 0.0, -1.0]),
//! #     r_0: Cartesian::<3>::default(),
//! # };
//! # let pairwise_interaction = Isotropic {
//! #     interaction: LennardJones::<12, 6>::default(),
//! #     r_cut: 2.5,
//! # };
//! let external_model = Rigid(External(external_interaction));
//! let pairwise_model = Rigid(PairwiseCutoff(pairwise_interaction));
//! ```
//!
//! [`External`] and [`PairwiseCutoff`] are also both newtypes. To sum the
//! individual forces, virials, and torques on each site, they need to be able
//! to get those individual quantities. [`External`] needs to be able to
//! obtain interaction quantities between a single standalone object (e.g.
//! an external field) and every site, while [`PairwiseCutoff`]
//! needs to obtain interaction quantities between every pair of sites within
//! some cutoff radius.
//!
//! * [`External`] must be wrapped around a type that implements
//!   [`SiteForceAndVirial`] or [`SiteForceVirialAndTorque`].
//! * [`PairwiseCutoff`] must be wrapped around a type that implements
//!   [`SitePairForceAndVirial`] or [`SitePairForceVirialAndTorque`].
//!
//! [`SiteForceAndVirial`]: hoomd_interaction::SiteForceAndVirial
//! [`SiteForceVirialAndTorque`]: hoomd_interaction::SiteForceVirialAndTorque
//! [`SitePairForceAndVirial`]: hoomd_interaction::SitePairForceAndVirial
//! [`SitePairForceVirialAndTorque`]: hoomd_interaction::SitePairForceVirialAndTorque
//!
//! The `SiteForce...` traits are implemented on types in the [`hoomd_interaction::external`]
//! module (e.g. [`ConstantForce`]), which terminate the chain of newtypes that
//! goes through [`External`].
//!
//! [`ConstantForce`]: hoomd_interaction::external::ConstantForce
//!
//! ```
//! # use hoomd_interaction::{External, Rigid, external::ConstantForce};
//! # use hoomd_vector::Cartesian;
//! let external_model = Rigid(External(ConstantForce {
//!     force: Cartesian::from([0.0, 0.0, -1.0]),
//!     r_0: Cartesian::<3>::default(),
//! }));
//! ```
//!
//! The `SitePairForce...` traits are implemented on another type,
//! [`Isotropic`], which calculates interaction quantities based solely on the
//! positions of two sites. [`Isotropic`] needs to be able to get the force
//! magnitude for a given distance, which means it must be wrapped around a type
//! that implements [`UnivariateForce`]. This trait is implemented on types in
//! the [`univariate`] submodule (e.g. [`LennardJones`]), which terminate the
//! chain of newtypes and types that goes through [`PairwiseCutoff`]. Notably,
//! [`UnivariateForce`] is only implemented on *differentiable* interactions,
//! excluding e.g. [`Boxcar`].
//!
//! [`Isotropic`]: hoomd_interaction::pairwise::Isotropic
//! [`UnivariateForce`]: hoomd_interaction::univariate::UnivariateForce
//! [`univariate`]: hoomd_interaction::univariate
//! [`LennardJones`]: hoomd_interaction::univariate::LennardJones
//! [`Boxcar`]: hoomd_interaction::univariate::Boxcar
//!
//! ```
//! # use hoomd_interaction::{PairwiseCutoff, Rigid,
//! #     pairwise::Isotropic, univariate::LennardJones};
//! let pairwise_model = Rigid(PairwiseCutoff(Isotropic {
//!     interaction: LennardJones::<12, 6> {
//!         epsilon: 1.0,
//!         sigma: 1.0,
//!     },
//!     r_cut: 2.5,
//! }));
//! ```
//!
//! For full details on [`BondCutoff`], [`Zero`], and other types that
//! interoperate with [`Rigid`], see [`hoomd_interaction`].
//!
//!
//! **A multi-interaction model** sums the contributions from several
//! interactions. Store each interaction in a field of a named struct or tuple
//! struct and derive the `NetSiteForce...` trait that the fields implement.
//!
//! ```
//! # use hoomd_interaction::{External, NetSiteForceAndVirial, PairwiseCutoff, Rigid,
//! #     external::ConstantForce, pairwise::Isotropic, univariate::WeeksChandlerAnderson};
//! # use hoomd_vector::Cartesian;
//! #[derive(NetSiteForceAndVirial)]
//! struct MultiInteraction(
//!     PairwiseCutoff<Isotropic<WeeksChandlerAnderson>>,
//!     External<ConstantForce<Cartesian<3>>>,
//! );
//!
//! let multi_model = Rigid(MultiInteraction(
//!     PairwiseCutoff(Isotropic {
//!         interaction: WeeksChandlerAnderson { epsilon: 1.0, sigma: 1.0 },
//!         r_cut: 2.0_f64.powf(1.0 / 6.0),
//!     }),
//!     External(ConstantForce {
//!         force: Cartesian::from([0.0, 0.0, -1.0]),
//!         r_0: Cartesian::<3>::default(),
//!     }),
//! ));
//! ```
//!
//! **A site-specific interaction model** selects an interaction based on
//! site properties. Define a site properties type that distinguishes the
//! different kinds of sites. Store the interactions in a struct and implement
//! their common `SiteForce...` or `SitePairForce...` trait on that struct.
//! Choose the interaction to evaluate based on the site or pair of sites.
//! For [`PairwiseCutoff`], also implement [`MaximumInteractionRange`] to return
//! the largest range of any of the interactions.
//!
//! [`MaximumInteractionRange`]: hoomd_interaction::MaximumInteractionRange
//!
//! ```
//! # use hoomd_interaction::{MaximumInteractionRange, PairwiseCutoff, Rigid,
//! #     SitePairForceAndVirial, pairwise::Isotropic,
//! #     univariate::{LennardJones, WeeksChandlerAnderson}};
//! # use hoomd_microstate::property::Position;
//! # use hoomd_linear_algebra::matrix::Matrix;
//! # use hoomd_vector::{Cartesian, Outer};
//! #[derive(Clone, Copy, Default, PartialEq)]
//! enum SiteType {
//! #     #[default]
//!     A,
//!     B,
//! }
//!
//! #[derive(Clone, Copy, Default, Position)]
//! struct SiteProperties {
//!     position: Cartesian<3>,
//!     site_type: SiteType,
//! }
//!
//! struct SiteSpecificPairwise {
//!     aa: Isotropic<WeeksChandlerAnderson>,
//!     bb: Isotropic<LennardJones::<12,6>>,
//! }
//!
//! impl MaximumInteractionRange for SiteSpecificPairwise {
//!     fn maximum_interaction_range(&self) -> f64 {
//!         self.aa
//!             .maximum_interaction_range()
//!             .max(self.bb.maximum_interaction_range())
//!     }
//! }
//!
//! impl SitePairForceAndVirial<SiteProperties> for SiteSpecificPairwise {
//!     type Force = Cartesian<3>;
//!
//!     fn site_pair_force_and_virial(
//!         &self,
//!         site_properties_i: &SiteProperties,
//!         site_properties_j: &SiteProperties,
//!     ) -> (Self::Force, <Self::Force as Outer>::Tensor) {
//!         let (force, virial) =
//!             match (site_properties_i.site_type, site_properties_j.site_type) {
//!                 (SiteType::A, SiteType::A) => {
//!                     self.aa.site_pair_force_and_virial(
//!                         site_properties_i,
//!                         site_properties_j
//!                     )
//!                 }
//!                 (SiteType::B, SiteType::B) => {
//!                     self.bb.site_pair_force_and_virial(
//!                         site_properties_i,
//!                         site_properties_j
//!                     )
//!                 }
//!                 _ => (Cartesian::default(), Matrix::<3, 3>::default())
//!             };
//!         (force, virial)
//!     }
//! }
//!
//! let site_specific_model = Rigid(PairwiseCutoff(SiteSpecificPairwise {
//!     aa: Isotropic {
//!         interaction: WeeksChandlerAnderson { epsilon: 1.0, sigma: 1.0 },
//!         r_cut: 5.0
//!     },
//!     bb: Isotropic {
//!         interaction: LennardJones::<12, 6>{ epsilon: 1.0, sigma: 1.0 },
//!         r_cut: 5.0
//!     },
//! }));
//! ```
//!
//! # The macrostate
//!
//! Just like in statistical mechanics, system-wide quantities are collectively
//! represented by a *macrostate*. Scientifically, many different microstates
//! correspond to the same macrostate. The same is true in *hoomd-rs*.
//!
//! The difference between the scientific macrostate and the *hoomd-rs*
//! macrostate is that the latter stores the *set points* for macroscopic
//! quantities, rather than their instantaneous values. In Rust terms, the
//! macrostate *owns* these set points, which are *borrowed* by various other
//! objects that operate on the microstate. For example, the [`Isothermal`]
//! macrostate type owns a temperature set point. The instantaneous kinetic
//! temperature fluctuates as the system samples the canonical ensemble.
//!
//! Use `()` for the microcanonical (NVE) ensemble and [`Isothermal`] for the
//! canonical (NVT) ensemble. You can also supply a custom macrostate that
//! implements the traits required by your integration method and thermostat.
//!
//! [`Isothermal`]: hoomd_simulation::macrostate::Isothermal
//!
//! # The thermostat
//!
//! To sample the canonical ensemble with [`ConstantVolume`], choose a
//! thermostat from the [`thermostat`] module. It rescales momenta using the
//! temperature [set point] from the macrostate. Use [`NoThermostat`] with
//! [`ConstantVolume`] to sample the microcanonical ensemble.
//!
//! [`Langevin`] and [`Brownian`] use the temperature set point directly and
//! require no separate thermostat.
//!
//! [set point]: crate#the-macrostate
//! [`NoThermostat`]: thermostat::NoThermostat
//!
//! # Prepare the microstate
//!
//! Use [`modify::ThermalizeMomentum`] and [`modify::ThermalizeAngularMomentum`] to set body
//! momenta to match a thermal distribution. Use [`modify::ZeroCenterMomentum`]
//! to remove center-of-mass motion and [`modify::ZeroCenterAngularMomentum`]
//! to remove collective rotation about the center of mass.
//!
//! These traits are implemented directly on [`Microstate`], so their methods
//! are called on the microstate object itself, e.g.
//! `microstate.zero_center_momentum()`.
//!
//! You should manually update the net force (and torque when applicable) before the
//! very first time step of any integration method and before switching from one
//! integration method to another. Otherwise, the first timestep of integration
//! may use incorrect forces (later steps will be correct).
//!
//! # Integration methods
//!
//! The traits [`TranslationalMotion`] and [`RotationalMotion`] describe types
//! that can integrate, respectively, the translational and/or rotational
//! degrees of freedom in the microstate. The implementations of these traits on
//! the integration method types are where those methods' integration schemes
//! are encoded. Translational and rotational integration are encoded
//! differently—see [Extending the integration schemes].
//!
//! [Extending the integration schemes]: crate#extending-the-integration-schemes
//!
//! Currently, `hoomd-md` provides the following integration methods:
//!
//! - [`ConstantVolume`] integrates the equations of motion for
//!   the model while keeping the volume of the simulation boundary fixed. This
//!   method can sample the microcanonical (NVE) or canonical (NVT) ensembles
//!   based on the choice of [thermostat].
//! - [`Langevin`] integrates the equations of motion for the
//!   model while adding additional terms for drag and random thermal forces and
//!   torques.
//! - [`Brownian`] integrates the equations of motion for the model in the
//!   overdamped limit of Langevin dynamics. Position and orientation are still
//!   coupled to force and torque, but momentum and angular momentum are not.
//!
//! [`ConstantVolume`]: crate::method::ConstantVolume
//! [thermostat]: crate#the-thermostat
//! [`Langevin`]: crate::method::Langevin
//! [`Brownian`]: crate::method::Brownian
//!
//! When using integration method types, most users will call
//! [`integrate_translation`] or [`integrate_translation_and_rotation`] to
//! evolve all bodies in the microstate forward one time step. See the trait
//! documentation for details on how to pin some bodies in place and apply
//! different integration methods to different bodies. After completing a full
//! step for all bodies, call [`Microstate::increment_step`] once.
//!
//! [`Microstate::increment_step`]: hoomd_microstate::Microstate::increment_step
//!
//! [`integrate_translation`]: TranslationalMotion::integrate_translation
//! [`integrate_translation_and_rotation`]: RotationalMotion::integrate_translation_and_rotation
//!
//! # Compute properties of the microstate
//!
//! Use [`compute::TranslationalKineticEnergy`] to compute the translational kinetic
//! energy and count the corresponding translational degrees of freedom
//! in the microstate. [`compute::RotationalKineticEnergy`] does the same for
//! rotational degrees of freedom.
//!
//! Use [`compute::IsotropicVirialPressure`] to compute the instantaneous pressure using
//! the most recent net virials stored in the microstate.
//! [`compute::IsotropicVirialPressureWithKineticEnergy`] does the same with a given
//! kinetic energy (e.g. in Monte Carlo simulations).
//!
//! As with the [modifiers], the compute traits are implemented directly on
//! [`Microstate`].
//!
//! [modifiers]: crate#prepare-the-microstate
//!
//! # Extending the integration schemes
//!
//! The integration schemes for translational and rotational motion are bound
//! to the types that represent position and orientation. Extending these
//! integration schemes to new forms of spatial representation, such as
//! curved space, is made possible by Rust's system of trait bounds.
//!
//! **For translational integration**, the given implementations are suitable
//! for any [`InnerProduct`] vector space (in the case of [`ConstantVolume`]),
//! or [`Cartesian`] vector space (in the case of [`Langevin`] and
//! [`Brownian`]).
//!
//! First check whether the existing [`TranslationalMotion`] implementation
//! applies to your types. If your spatial representation requires a different
//! integration scheme, define a local body properties type and implement
//! [`TranslationalMotion`] for your chosen integration method with that type
//! as the parameter `B`.
//!
//! If your space is a vector space with a mathematically defined outer product,
//! your body properties type definition can use a convenience macro to
//! automatically add the required property trait implementations. The steps
//! are as follows.
//!
//! 1. Create a struct representing your vector type.
//! 2. Implement all of the supertraits for [`Vector`] on your vector type, then
//!    implement [`Vector`] on it.
//! 3. Implement [`Outer`] on your vector type.
//!    * If your space also has a mathematically defined wedge product and you
//!      intend to integrate rotational degrees of freedom, you must
//!      additionally implement [`Wedge`] on your vector type.
//! 4. Create a struct representing your body properties, using a convenience
//!    macro to give it the required trait implementations.
//!    * If you only implemented [`Outer`], use `derive_dynamic_point`.
//!    * If you also implemented [`Wedge`], use
//!      `derive_dynamic_oriented_point` along with your orientation type. See
//!      the macro documentation for additional restrictions on the orientation
//!      type.
//! 5. Implement [`TranslationalMotion`] if needed, as described above.
//!
//! [`Vector`]: hoomd_vector::Vector
//! [`Outer`]: hoomd_vector::Outer
//! [`Wedge`]: hoomd_vector::Wedge
//!
//! If your space does not satisfy the criteria above, you cannot use a
//! convenience macro. The steps are then as follows.
//!
//! 1. Create all the structs needed for representing position, momentum,
//!    net force, and mass in your space.
//! 2. Create a struct representing your body properties, using the types
//!    defined in step 1.
//! 3. Implement the required traits on your custom body property type.
//! 4. Implement [`TranslationalMotion`] if needed, as described above.
//!
//! **For rotational integration**, the given implementations are suitable only
//! for 2D and 3D Cartesian space. To extend a specific method's rotational
//! integration scheme to a new spatial representation, you must follow the same
//! process as for translational integration, but with several additional steps.
//!
//! 1. Implement [`RotationalMotionTypes`] on your orientation type.
//!    For [`ConstantVolume`] and [`Langevin`], also implement
//!    [`BodyRotationalKineticEnergy`].
//! 2. You must implement additional required properties on your body properties
//!    type: [`Orientation`], [`AngularMomentum`], [`MomentOfInertia`],
//!    [`NetTorque`], and depending on the method, [`RotationalDrag`]. The types
//!    of these properties should reflect those chosen in step 1.
//! 3. You must implement the relevant rotational integration trait for your
//!    integration method on your orientation type.
//!    * For [`ConstantVolume`] and [`Langevin`], implement
//!      [`SymplecticIntegrateRotation`].
//!    * For [`Brownian`], implement [`BrownianIntegrateRotation`].
//! 4. If you are extending [`Langevin`], you must additionally implement
//!    [`DragAndRandomTorque`] on your orientation type.
//!
//! [`BodyRotationalKineticEnergy`]: crate::compute::BodyRotationalKineticEnergy
//! [`SymplecticIntegrateRotation`]: crate::method::SymplecticIntegrateRotation
//! [`BrownianIntegrateRotation`]: crate::method::BrownianIntegrateRotation
//! [`DragAndRandomTorque`]: crate::method::DragAndRandomTorque

use rand::Rng;

use hoomd_microstate::{Body, Microstate, Tagged};

pub mod method;
pub mod thermostat;

pub mod compute;

pub mod modify;

mod update_net_force;
pub use update_net_force::{UpdateNetForceAndVirial, UpdateNetForceVirialAndTorque};

/// Scale momenta to sample the canonical ensemble.
///
/// Momentum scaling algorithms are implemented for the various types in the
/// [`thermostat`] module.
///
/// Any thermostat can be used with any integration method that accepts one. For
/// example, construct [`ConstantVolume`] with a translational—and if
/// relevant, rotational—thermostat to sample trajectories from the canonical
/// (NVT) ensemble.
///
/// [`ConstantVolume`]: crate::method::ConstantVolume
pub trait Thermostat<M> {
    /// Integrate the thermostat one half step forward in time.
    ///
    /// Returns the momentum scaling factor to use during the first half step.
    fn integrate_half_step_one<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        macrostate: &M,
        delta_t: f64,
        kinetic_energy: f64,
        degrees_of_freedom: usize,
    ) -> f64;

    /// Integrate the thermostat one half step forward in time.
    ///
    /// Returns the momentum scaling factor to use during the second half step.
    fn integrate_half_step_two<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        macrostate: &M,
        delta_t: f64,
        kinetic_energy: f64,
        degrees_of_freedom: usize,
    ) -> f64;
}

/// Integrate translational degrees of freedom.
///
/// [`TranslationalMotion`] integrates the [`Position`] and [`Momentum`] degrees of
/// freedom for selected bodies.
///
/// Call [`Microstate::increment_step`](hoomd_microstate::Microstate::increment_step)
/// once after all integration methods have completed the full step.
///
/// To integrate the whole system forward one step, call [`integrate_translation`]:
/// ```
/// # use hoomd_microstate::{Body, Microstate, property::{DynamicPoint, Point}};
/// # use hoomd_vector::Cartesian;
/// # use hoomd_md::{TranslationalMotion, method::ConstantVolume, modify::ThermalizeMomentum};
/// # use hoomd_interaction::{Rigid, Zero};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let mut microstate = Microstate::builder()
/// #     .bodies([
/// #         Body::single_site(DynamicPoint {
/// #           position: Cartesian::from([1.0, 2.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #         Body::single_site(DynamicPoint {
/// #           position: Cartesian::from([-2.0, 3.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #     ])
/// #     .try_build()?;
/// # microstate.thermalize_momentum(1.5);
/// # let mut integration_method = ConstantVolume::builder(0.001).build();
/// # let interaction_model = Rigid(Zero);
/// # let macrostate = ();
/// integration_method.integrate_translation(&mut microstate, &interaction_model, &macrostate);
/// microstate.increment_step();
/// # Ok(())
/// # }
/// ```
///
/// To integrate only some bodies, call [`integrate_translation_with_filter`]:
/// ```
/// # use hoomd_microstate::{Body, Microstate, property::{DynamicPoint, Point}};
/// # use hoomd_vector::Cartesian;
/// # use hoomd_md::{TranslationalMotion, method::ConstantVolume, modify::ThermalizeMomentum};
/// # use hoomd_interaction::{Rigid, Zero};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let mut microstate = Microstate::builder()
/// #     .bodies([
/// #         Body::single_site(DynamicPoint {
/// #           position: Cartesian::from([1.0, 2.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #         Body::single_site(DynamicPoint {
/// #           position: Cartesian::from([-2.0, 3.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #     ])
/// #     .try_build()?;
/// # microstate.thermalize_momentum(1.5);
/// # let mut integration_method = ConstantVolume::builder(0.001).build();
/// # let interaction_model = Rigid(Zero);
/// # let macrostate = ();
/// integration_method.integrate_translation_with_filter(&mut microstate, &interaction_model, &macrostate, |b| b.tag < 1);
/// microstate.increment_step();
/// # Ok(())
/// # }
/// ```
///
/// To integrate some bodies with one integration method and other bodies with another,
/// call [`integrate_translation_half_step_one_with_filter`] for all methods, then call
/// [`update_net_force_and_virial`], and finish with [`integrate_translation_half_step_two_with_filter`].
/// The filters must select disjoint subsets of bodies. The filters must also select
/// the same bodies in half step one and half step two.
/// ```
/// # use hoomd_microstate::{Body, Microstate, property::{DynamicPoint, Point}};
/// # use hoomd_vector::Cartesian;
/// # use hoomd_md::{UpdateNetForceAndVirial, TranslationalMotion, method::ConstantVolume, modify::ThermalizeMomentum};
/// # use hoomd_interaction::{Rigid, Zero};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let mut microstate = Microstate::builder()
/// #     .bodies([
/// #         Body::single_site(DynamicPoint {
/// #           position: Cartesian::from([1.0, 2.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #         Body::single_site(DynamicPoint {
/// #           position: Cartesian::from([-2.0, 3.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #     ])
/// #     .try_build()?;
/// # microstate.thermalize_momentum(1.5);
/// # let mut integration_method_1 = ConstantVolume::builder(0.001).build();
/// # let mut integration_method_2 = ConstantVolume::builder(0.001).build();
/// # let interaction_model = Rigid(Zero);
/// # let macrostate = ();
/// integration_method_1.integrate_translation_half_step_one_with_filter(&mut microstate, &macrostate, |b| b.tag < 1);
/// integration_method_2.integrate_translation_half_step_one_with_filter(&mut microstate, &macrostate, |b| b.tag >= 1);
/// microstate.update_net_force_and_virial(&interaction_model);
/// integration_method_1.integrate_translation_half_step_two_with_filter(&mut microstate, &macrostate, |b| b.tag < 1);
/// integration_method_2.integrate_translation_half_step_two_with_filter(&mut microstate, &macrostate, |b| b.tag >= 1);
/// microstate.increment_step();
/// # Ok(())
/// # }
/// ```
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
/// * `M`: The [`macrostate`](hoomd_simulation::macrostate) type.
///
/// [`update_net_force_and_virial`]: UpdateNetForceAndVirial::update_net_force_and_virial
/// [`integrate_translation`]: Self::integrate_translation
/// [`integrate_translation_with_filter`]: Self::integrate_translation_with_filter
/// [`integrate_translation_half_step_one_with_filter`]: Self::integrate_translation_half_step_one_with_filter
/// [`integrate_translation_half_step_two_with_filter`]: Self::integrate_translation_half_step_two_with_filter
/// [`Position`]: hoomd_microstate::property::Position
/// [`Momentum`]: hoomd_microstate::property::Momentum
pub trait TranslationalMotion<B, S, X, C, M> {
    /// Integrate all body positions forward a full step and the momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) draws new momenta instead.
    #[inline]
    fn integrate_translation_half_step_one(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
    ) {
        self.integrate_translation_half_step_one_with_filter(microstate, macrostate, |_| true);
    }

    /// Integrate selected body positions forward a full step and the momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) draws new momenta instead.
    fn integrate_translation_half_step_one_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
        should_integrate_body: F,
    );

    /// Integrate all body momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) does nothing in this half step.
    #[inline]
    fn integrate_translation_half_step_two(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
    ) {
        self.integrate_translation_half_step_two_with_filter(microstate, macrostate, |_| true);
    }

    /// Integrate selected body momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) does nothing in this half step.
    fn integrate_translation_half_step_two_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
        should_integrate_body: F,
    );

    /// Integrate selected body translational degrees of freedom forward one step.
    #[inline]
    fn integrate_translation_with_filter<E, F>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        interaction_model: &E,
        macrostate: &M,
        should_integrate_body: F,
    ) where
        F: Fn(&Tagged<Body<B, S>>) -> bool,
        Microstate<B, S, X, C>: UpdateNetForceAndVirial<E>,
    {
        self.integrate_translation_half_step_one_with_filter(
            microstate,
            macrostate,
            &should_integrate_body,
        );
        microstate.update_net_force_and_virial(interaction_model);
        self.integrate_translation_half_step_two_with_filter(
            microstate,
            macrostate,
            &should_integrate_body,
        );
    }

    /// Integrate all body translational degrees of freedom forward one step.
    #[inline]
    fn integrate_translation<E>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        interaction_model: &E,
        macrostate: &M,
    ) where
        Microstate<B, S, X, C>: UpdateNetForceAndVirial<E>,
    {
        self.integrate_translation_half_step_one_with_filter(microstate, macrostate, |_| true);
        microstate.update_net_force_and_virial(interaction_model);
        self.integrate_translation_half_step_two_with_filter(microstate, macrostate, |_| true);
    }
}

/// Integrate rotational degrees of freedom.
///
/// [`RotationalMotion`] integrates the [`Orientation`] and [`AngularMomentum`] degrees of
/// freedom for selected bodies.
///
/// Call [`Microstate::increment_step`](hoomd_microstate::Microstate::increment_step)
/// once after all integration methods have completed the full step.
///
/// The generic type names are:
/// * `B`: The [`Body::properties`](hoomd_microstate::Body) type.
/// * `S`: The [`Site::properties`](hoomd_microstate::Site) type.
/// * `X`: The spatial data structure type.
/// * `C`: The [`boundary`](hoomd_microstate::boundary) condition type.
/// * `M`: The [`macrostate`](hoomd_simulation::macrostate) type.
///
/// To integrate the whole system forward one step, call [`integrate_translation_and_rotation`]:
/// ```
/// # use hoomd_microstate::{Body, Microstate, property::{DynamicOrientedPoint, Point}};
/// # use hoomd_vector::{Angle, Cartesian};
/// # use hoomd_md::{RotationalMotion, TranslationalMotion, method::ConstantVolume, modify::ThermalizeMomentum};
/// # use hoomd_interaction::{Rigid, Zero};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let mut microstate = Microstate::builder()
/// #     .bodies([
/// #         Body::single_site(DynamicOrientedPoint {
/// #           position: Cartesian::from([1.0, 2.0]),
/// #           orientation: Angle::default(),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #         Body::single_site(DynamicOrientedPoint {
/// #           position: Cartesian::from([-2.0, 3.0]),
/// #           orientation: Angle::default(),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #     ])
/// #     .try_build()?;
/// # microstate.thermalize_momentum(1.5);
/// # let mut integration_method = ConstantVolume::builder(0.001).build();
/// # let interaction_model = Rigid(Zero);
/// # let macrostate = ();
/// integration_method.integrate_translation_and_rotation(&mut microstate, &interaction_model, &macrostate);
/// microstate.increment_step();
/// # Ok(())
/// # }
/// ```
///
/// To integrate only some bodies, call [`integrate_translation_and_rotation_with_filter`]:
/// ```
/// # use hoomd_microstate::{Body, Microstate, property::{DynamicOrientedPoint, Point}};
/// # use hoomd_vector::{Angle, Cartesian};
/// # use hoomd_md::{RotationalMotion, TranslationalMotion, method::ConstantVolume, modify::ThermalizeMomentum};
/// # use hoomd_interaction::{Rigid, Zero};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let mut microstate = Microstate::builder()
/// #     .bodies([
/// #         Body::single_site(DynamicOrientedPoint {
/// #           position: Cartesian::from([1.0, 2.0]),
/// #           orientation: Angle::default(),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #         Body::single_site(DynamicOrientedPoint {
/// #           position: Cartesian::from([-2.0, 3.0]),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #     ])
/// #     .try_build()?;
/// # microstate.thermalize_momentum(1.5);
/// # let mut integration_method = ConstantVolume::builder(0.001).build();
/// # let interaction_model = Rigid(Zero);
/// # let macrostate = ();
/// integration_method.integrate_translation_and_rotation_with_filter(&mut microstate, &interaction_model, &macrostate, |b| b.tag < 1);
/// microstate.increment_step();
/// # Ok(())
/// # }
/// ```
///
/// To integrate some bodies with one integration method and other bodies with another,
/// follow these steps:
///
/// 1. Call [`integrate_translation_half_step_one_with_filter`] for all methods.
/// 2. Call [`integrate_rotation_half_step_one_with_filter`] for all methods.
/// 3. Call [`update_net_force_virial_and_torque`].
/// 4. Call [`integrate_translation_half_step_two_with_filter`] for all methods.
/// 5. Call [`integrate_rotation_half_step_two_with_filter`] for all methods.
///
/// [`update_net_force_virial_and_torque`]: crate::UpdateNetForceVirialAndTorque::update_net_force_virial_and_torque
///
/// The filters must select disjoint subsets of bodies. The filters must also select
/// the same bodies in half step one and half step two.
///
/// ```
/// # use hoomd_microstate::{Body, Microstate, property::{DynamicOrientedPoint, Point}};
/// # use hoomd_vector::{Angle, Cartesian};
/// # use hoomd_md::{UpdateNetForceVirialAndTorque, RotationalMotion, TranslationalMotion, method::ConstantVolume, modify::ThermalizeMomentum};
/// # use hoomd_interaction::{Rigid, Zero};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let mut microstate = Microstate::builder()
/// #     .bodies([
/// #         Body::single_site(DynamicOrientedPoint {
/// #           position: Cartesian::from([1.0, 2.0]),
/// #           orientation: Angle::default(),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #         Body::single_site(DynamicOrientedPoint {
/// #           position: Cartesian::from([-2.0, 3.0]),
/// #           orientation: Angle::default(),
/// #           ..Default::default()
/// #           },
/// #           Point::default(),
/// #           ),
/// #     ])
/// #     .try_build()?;
/// # microstate.thermalize_momentum(1.5);
/// # let mut integration_method_1 = ConstantVolume::builder(0.001).build();
/// # let mut integration_method_2 = ConstantVolume::builder(0.001).build();
/// # let interaction_model = Rigid(Zero);
/// # let macrostate = ();
/// integration_method_1.integrate_translation_half_step_one_with_filter(&mut microstate, &macrostate, |b| b.tag < 1);
/// integration_method_2.integrate_translation_half_step_one_with_filter(&mut microstate, &macrostate, |b| b.tag >= 1);
/// integration_method_1.integrate_rotation_half_step_one_with_filter(&mut microstate, &macrostate, |b| b.tag < 1);
/// integration_method_2.integrate_rotation_half_step_one_with_filter(&mut microstate, &macrostate, |b| b.tag >= 1);
/// microstate.update_net_force_virial_and_torque(&interaction_model);
/// integration_method_1.integrate_translation_half_step_two_with_filter(&mut microstate, &macrostate, |b| b.tag < 1);
/// integration_method_2.integrate_translation_half_step_two_with_filter(&mut microstate, &macrostate, |b| b.tag >= 1);
/// integration_method_1.integrate_rotation_half_step_two_with_filter(&mut microstate, &macrostate, |b| b.tag < 1);
/// integration_method_2.integrate_rotation_half_step_two_with_filter(&mut microstate, &macrostate, |b| b.tag >= 1);
/// microstate.increment_step();
/// # Ok(())
/// # }
/// ```
///
/// [`integrate_translation_and_rotation`]: Self::integrate_translation_and_rotation
/// [`integrate_translation_and_rotation_with_filter`]: Self::integrate_translation_and_rotation_with_filter
/// [`integrate_rotation_half_step_one_with_filter`]: Self::integrate_rotation_half_step_one_with_filter
/// [`integrate_rotation_half_step_two_with_filter`]: Self::integrate_rotation_half_step_two_with_filter
/// [`integrate_translation_half_step_one_with_filter`]: TranslationalMotion::integrate_translation_half_step_one_with_filter
/// [`integrate_translation_half_step_two_with_filter`]: TranslationalMotion::integrate_translation_half_step_two_with_filter
/// [`Orientation`]: hoomd_microstate::property::Orientation
/// [`AngularMomentum`]: hoomd_microstate::property::AngularMomentum
pub trait RotationalMotion<B, S, X, C, M> {
    /// Integrate all body orientations forward a full step and their angular momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) draws new angular momenta instead.
    #[inline]
    fn integrate_rotation_half_step_one(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
    ) {
        self.integrate_rotation_half_step_one_with_filter(microstate, macrostate, |_| true);
    }

    /// Integrate selected body orientations forward a full step and their angular momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) draws new angular momenta instead.
    fn integrate_rotation_half_step_one_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
        should_integrate_body: F,
    );

    /// Integrate all body angular momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) does nothing in this half step.
    #[inline]
    fn integrate_rotation_half_step_two(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
    ) {
        self.integrate_rotation_half_step_two_with_filter(microstate, macrostate, |_| true);
    }

    /// Integrate selected body angular momenta forward a half step.
    ///
    /// [`Brownian`](crate::method::Brownian) does nothing in this half step.
    fn integrate_rotation_half_step_two_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        macrostate: &M,
        should_integrate_body: F,
    );

    /// Integrate selected body translational and rotational degrees of freedom forward one step.
    #[inline]
    fn integrate_translation_and_rotation_with_filter<E, F>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        interaction_model: &E,
        macrostate: &M,
        should_integrate_body: F,
    ) where
        F: Fn(&Tagged<Body<B, S>>) -> bool,
        Microstate<B, S, X, C>: UpdateNetForceVirialAndTorque<E>,
        Self: TranslationalMotion<B, S, X, C, M>,
    {
        self.integrate_translation_half_step_one_with_filter(
            microstate,
            macrostate,
            &should_integrate_body,
        );
        self.integrate_rotation_half_step_one_with_filter(
            microstate,
            macrostate,
            &should_integrate_body,
        );
        microstate.update_net_force_virial_and_torque(interaction_model);
        self.integrate_translation_half_step_two_with_filter(
            microstate,
            macrostate,
            &should_integrate_body,
        );
        self.integrate_rotation_half_step_two_with_filter(
            microstate,
            macrostate,
            &should_integrate_body,
        );
    }

    /// Integrate all body translational and rotational degrees of freedom forward one step.
    #[inline]
    fn integrate_translation_and_rotation<E>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        interaction_model: &E,
        macrostate: &M,
    ) where
        Microstate<B, S, X, C>: UpdateNetForceVirialAndTorque<E>,
        Self: TranslationalMotion<B, S, X, C, M>,
    {
        self.integrate_translation_half_step_one_with_filter(microstate, macrostate, |_| true);
        self.integrate_rotation_half_step_one_with_filter(microstate, macrostate, |_| true);
        microstate.update_net_force_virial_and_torque(interaction_model);
        self.integrate_translation_half_step_two_with_filter(microstate, macrostate, |_| true);
        self.integrate_rotation_half_step_two_with_filter(microstate, macrostate, |_| true);
    }
}

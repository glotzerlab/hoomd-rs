// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Thermalize and zero individual and collective motion in a microstate.

use hoomd_microstate::{Body, Tagged};

mod thermalize_angular_momentum;
mod thermalize_momentum;
mod zero_center_angular_momentum;
mod zero_center_momentum;

pub use thermalize_angular_momentum::ThermalizeRotation;
pub use zero_center_angular_momentum::ZeroCenterRotation;

/// Draw random momenta from a thermal distribution.
///
/// Each translational degree of freedom is independently chosen from a Gaussian
/// distribution with zero mean and variance commensurate with the canonical
/// ensemble.
///
/// The procedure for drawing random momenta is bound to a [`Microstate`] type
/// that uses a specific type for position and momentum. (For details on
/// existing implementations, see the implementation section below.) To extend
/// this functionality to a new spatial representation, implement
/// `ThermalizeMomentum` on a [`Microstate`] that uses your position and
/// momentum type.
///
/// [`Microstate`]: hoomd_microstate::Microstate
///
/// The momenta drawn in this way do not collectively sum to zero. To zero the
/// effective momentum of the system's center of mass, use
/// [`ZeroCenterMomentum`].
///
/// # Example
///
/// ```
/// use hoomd_md::modify::ThermalizeMomentum;
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{DynamicPoint, Point},
/// };
/// use hoomd_vector::Cartesian;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::builder()
///     .bodies([
///         Body::single_site(
///             DynamicPoint {
///                 position: Cartesian::from([1.0, 2.0]),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///         Body::single_site(
///             DynamicPoint {
///                 position: Cartesian::from([-2.0, 3.0]),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///     ])
///     .try_build()?;
///
/// microstate.thermalize_momentum(1.5);
/// # Ok(())
/// # }
/// ```
pub trait ThermalizeMomentum<B, S> {
    /// Assign thermally distributed random momenta to all bodies in the microstate.
    #[inline]
    fn thermalize_momentum(&mut self, temperature: f64) {
        self.thermalize_momentum_with_filter(temperature, |_| true);
    }

    /// Assign thermally distributed random momenta to selected bodies in the microstate.
    fn thermalize_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        temperature: f64,
        should_thermalize_body: F,
    );
}

/// Remove collective translational motion from the system's center of mass.
///
/// [`ZeroCenterMomentum`] subtracts the center of mass velocity from every
/// body's velocity. In terms of momentum, each body $`i`$ loses its share of
/// the total momentum in proportion to its mass:
///
/// ```math
/// \vec{p}_{i,\mathrm{new}} = \vec{p}_{i,\mathrm{old}} - \frac{m_i}{M} \sum_j \vec{p}_{j,\mathrm{old}}
/// ```
///
/// where $`M = \sum_j m_j`$ is the total mass of the selected bodies. The
/// total momentum of the selected bodies becomes zero, and their angular
/// momentum about the center of mass is unchanged.
///
/// # Example
///
/// ```
/// use hoomd_md::modify::ZeroCenterMomentum;
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{DynamicPoint, Point},
/// };
/// use hoomd_vector::Cartesian;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::builder()
///     .bodies([
///         Body::single_site(
///             DynamicPoint {
///                 position: Cartesian::from([1.0, 2.0]),
///                 momentum: Cartesian::from([-2.0, 4.0]),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///         Body::single_site(
///             DynamicPoint {
///                 position: Cartesian::from([-2.0, 3.0]),
///                 momentum: Cartesian::from([3.0, -6.0]),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///     ])
///     .try_build()?;
///
/// microstate.zero_center_momentum();
/// # Ok(())
/// # }
/// ```
pub trait ZeroCenterMomentum<B, S> {
    /// Subtract the center of mass velocity from each body's velocity.
    #[inline]
    fn zero_center_momentum(&mut self) {
        self.zero_center_momentum_with_filter(|_| true);
    }

    /// Subtract the selected bodies' center of mass velocity from each selected body's velocity.
    fn zero_center_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        should_zero_body: F,
    );
}

/// Remove collective rotational motion about the system's center of mass.
///
/// This operation adjusts the selected bodies' linear momenta to remove
/// their orbital angular momentum about their common center of mass.
/// It ignores periodic boundary conditions and leaves each body's intrinsic
/// angular momentum unchanged.
///
/// The procedure for removing collective rotational motion is bound directly to
/// the type that represents position and momentum. (For details on existing
/// implementations, see the implementation section for [`ZeroCenterRotation`].)
/// To extend this functionality to a new spatial representation, implement
/// [`ZeroCenterRotation`] on your position and momentum type.
///
/// [`ZeroCenterRotation`]: crate::modify::ZeroCenterRotation
///
/// # Example
///
/// ```
/// use hoomd_md::modify::ZeroCenterAngularMomentum;
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{DynamicPoint, Point},
/// };
/// use hoomd_vector::Cartesian;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::builder()
///     .bodies([
///         Body::single_site(
///             DynamicPoint {
///                 position: Cartesian::from([1.0, 2.0]),
///                 momentum: Cartesian::from([-2.0, 4.0]),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///         Body::single_site(
///             DynamicPoint {
///                 position: Cartesian::from([-2.0, 3.0]),
///                 momentum: Cartesian::from([3.0, -6.0]),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///     ])
///     .try_build()?;
///
/// microstate.zero_center_angular_momentum();
/// # Ok(())
/// # }
/// ```
pub trait ZeroCenterAngularMomentum<B, S> {
    /// Remove orbital angular momentum about the system's center of mass.
    #[inline]
    fn zero_center_angular_momentum(&mut self) {
        self.zero_center_angular_momentum_with_filter(|_| true);
    }

    /// Remove the selected bodies' orbital angular momentum about their center of mass.
    fn zero_center_angular_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        should_zero_body: F,
    );
}

/// Draw random angular momenta from a thermal distribution.
///
/// The procedure for drawing angular momenta is bound directly to the type that
/// represents orientation. (For details on existing implementations, see the
/// implementation section for [`ThermalizeRotation`].) To extend this
/// functionality to a new spatial representation, implement
/// [`ThermalizeRotation`] on your orientation type.
///
/// [`ThermalizeRotation`]: crate::modify::ThermalizeRotation
///
/// # Example
///
/// ```
/// use hoomd_md::modify::ThermalizeAngularMomentum;
/// use hoomd_microstate::{
///     Body, Microstate,
///     property::{DynamicOrientedPoint, Point},
/// };
/// use hoomd_vector::{Angle, Cartesian};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::builder()
///     .bodies([
///         Body::single_site(
///             DynamicOrientedPoint {
///                 position: Cartesian::from([1.0, 2.0]),
///                 orientation: Angle::default(),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///         Body::single_site(
///             DynamicOrientedPoint {
///                 position: Cartesian::from([-2.0, 3.0]),
///                 orientation: Angle::default(),
///                 ..Default::default()
///             },
///             Point::default(),
///         ),
///     ])
///     .try_build()?;
///
/// microstate.thermalize_angular_momentum(1.5);
/// # Ok(())
/// # }
/// ```
pub trait ThermalizeAngularMomentum<B, S> {
    /// Assign thermally distributed random angular momenta to all bodies in the microstate.
    #[inline]
    fn thermalize_angular_momentum(&mut self, temperature: f64) {
        self.thermalize_angular_momentum_with_filter(temperature, |_| true);
    }

    /// Assign thermally distributed random angular momenta to selected bodies in the microstate.
    fn thermalize_angular_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        temperature: f64,
        should_thermalize_body: F,
    );
}

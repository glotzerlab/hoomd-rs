// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `ZeroCenterAngularMomentum`

use super::ZeroCenterAngularMomentum;
use hoomd_linear_algebra::{GeneralMatrix, MatMul, matrix::Matrix};
use hoomd_microstate::{
    Body, Microstate, SiteKey, Tagged, Transform,
    boundary::{GenerateGhosts, Wrap},
    property::{Mass, Momentum, Position},
};
use hoomd_spatial::PointUpdate;
use hoomd_vector::{Cartesian, InnerProduct, Outer, Wedge};

/// Negate the overall rotational motion of the system's center of mass.
///
/// This trait binds the center of mass rotational negation scheme to the type
/// that represents position and momentum. Implement this trait on a type that
/// represents body position to make a [`Microstate`] containing such bodies
/// compatible with [`ZeroCenterAngularMomentum`].
///
/// [`Microstate`]: hoomd_microstate::Microstate
pub trait ZeroCenterRotation {
    /// Type that represents the system's angular momentum about its center of mass.
    type AngularMomentum;

    /// Type that represents the system's full (non-diagonalized) moment of inertia.
    type FullMomentOfInertia;

    /// Calculate the contribution of a body to the system's moment of inertia.
    fn body_contribution_to_center_moment_of_inertia(
        body_position_relative_to_center: &Self,
        mass: &f64,
    ) -> Self::FullMomentOfInertia;

    /// Calculate the system's angular velocity.
    ///
    /// Principal moments of inertia less than or equal to `tolerance` are
    /// treated as zero, and the angular velocity about those axes is zero.
    fn system_center_angular_velocity(
        center_angular_momentum: &Self::AngularMomentum,
        center_moment_of_inertia: &Self::FullMomentOfInertia,
        tolerance: f64,
    ) -> Self::AngularMomentum;

    /// Calculate the correction term for a body's momentum.
    ///
    /// Cumulatively, once all bodies are corrected, the system's
    /// angular momentum will be zero.
    fn body_momentum_correction(
        body_position_relative_to_center: &Self,
        center_angular_velocity: &Self::AngularMomentum,
        mass: &f64,
    ) -> Self;
}

/// Rotational motion negation for systems in 2-dimensional cartesian space.
impl ZeroCenterRotation for Cartesian<2> {
    type AngularMomentum = f64;
    type FullMomentOfInertia = f64;

    /// Calculate the contribution of a body to the system's moment of inertia.
    ///
    /// The contribution of body $` i `$ is given by
    ///
    /// ```math
    /// \Delta I_{sys} = m_i \cdot \left| \vec{r}_i' \right|^2
    /// ```
    ///
    /// where $` \vec{r}_i' = \vec{r}_i - \vec{r}_{com} `$ is the position of
    /// the body relative to the system's center of mass.
    #[inline]
    fn body_contribution_to_center_moment_of_inertia(
        body_position_relative_to_center: &Self,
        mass: &f64,
    ) -> Self::FullMomentOfInertia {
        body_position_relative_to_center.norm_squared() * mass
    }

    /// Calculate the system's angular velocity about its center of mass.
    ///
    /// The system's angular velocity is given by
    ///
    /// ```math
    /// \omega_{sys} = L_{sys} / I_{sys}
    /// ```
    ///
    /// or 0 when $` I_{sys} `$ is less than or equal to `tolerance`.
    #[inline]
    fn system_center_angular_velocity(
        center_angular_momentum: &Self::AngularMomentum,
        center_moment_of_inertia: &Self::FullMomentOfInertia,
        tolerance: f64,
    ) -> Self::AngularMomentum {
        if *center_moment_of_inertia > tolerance {
            center_angular_momentum / center_moment_of_inertia
        } else {
            0.0
        }
    }

    /// Calculate the correction term for a body's momentum.
    ///
    /// Cumulatively, once all bodies are corrected, the system's
    /// angular momentum will be zero.
    ///
    /// The correction term is given by
    ///
    /// ```math
    /// \Delta \vec{p}_i = m_i \omega_{sys} \cdot \vec{r}_i' \begin{bmatrix} 0 & -1 \\ 1 & 0\end{bmatrix}
    /// ```
    ///
    /// where $` \vec{r}_i' = \vec{r}_i - \vec{r}_{com} `$ is the position of
    /// the body relative to the system's center of mass and the matrix rotates
    /// the vector clockwise by $` \pi/2 `$ radians.
    #[inline]
    fn body_momentum_correction(
        body_position_relative_to_center: &Self,
        center_angular_velocity: &Self::AngularMomentum,
        mass: &f64,
    ) -> Self {
        body_position_relative_to_center.perpendicular() * *center_angular_velocity * *mass * -1.0
    }
}

/// Rotational motion negation for systems in 3-dimensional cartesian space.
impl ZeroCenterRotation for Cartesian<3> {
    type AngularMomentum = Cartesian<3>;
    type FullMomentOfInertia = Matrix<3, 3>;

    /// Calculate the contribution of a body to the system's moment of inertia.
    ///
    /// The contribution of body $` i `$ is given by
    ///
    /// ```math
    /// \Delta \mathbf{I}_{sys} = m_i \cdot \left[
    /// \begin{bmatrix}
    /// \left|\vec{r}_i'\right|^2 &                         0 &                         0 \\
    ///                         0 & \left|\vec{r}_i'\right|^2 &                         0 \\
    ///                         0 &                         0 & \left|\vec{r}_i'\right|^2
    /// \end{bmatrix}
    /// - \left( \vec{r}_i' \otimes \vec{r}_i' \right)
    /// \right]
    /// ```
    ///
    /// where $` \vec{r}_i' = \vec{r}_i - \vec{r}_{com} `$ is the position of
    /// the body relative to the system's center of mass.
    #[inline]
    fn body_contribution_to_center_moment_of_inertia(
        body_position_relative_to_center: &Self,
        mass: &f64,
    ) -> Self::FullMomentOfInertia {
        let r = *body_position_relative_to_center;
        (Matrix::with_diagonal([r.norm_squared(); 3]) - r.outer(&r)) * *mass
    }

    /// Calculate the system's angular velocity about its center of mass.
    ///
    /// Given the [singular value decomposition] of the system's moment of
    /// inertia
    ///
    /// ```math
    /// \mathbf{I}_{sys} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^*
    /// ```
    ///
    /// the system's angular velocity is given by
    ///
    /// ```math
    /// \vec{\omega}_{sys} = \mathbf{L}_{sys}^T \mathbf{V}^{*T} \mathbf{\Sigma}^{-1} \mathbf{U}^T
    /// ```
    ///
    /// where $` \mathbf{L}_{sys}^T `$ is the row-matrix form of the system's
    /// angular momentum vector. Singular values less than or equal to
    /// `tolerance` are treated as zero: the corresponding entries of
    /// $` \mathbf{\Sigma}^{-1} `$ are set to 0, so the system does not rotate
    /// about those principal axes.
    ///
    /// [singular value decomposition]: https://en.wikipedia.org/wiki/Singular_value_decomposition
    #[inline]
    fn system_center_angular_velocity(
        center_angular_momentum: &Self::AngularMomentum,
        center_moment_of_inertia: &Self::FullMomentOfInertia,
        tolerance: f64,
    ) -> Self::AngularMomentum {
        let (u, s, vt) = center_moment_of_inertia.svd();

        let mut s_inv_dense = Matrix::<3, 3>::zeros();
        for i in 0..3 {
            if s[i] > tolerance {
                s_inv_dense.rows[i][i] = 1.0 / s[i];
            }
        }

        // omega = L * v * s^-1 * u^t (omega and L are row matrices)
        let omega = center_angular_momentum
            .to_row_matrix()
            .matmul(&vt.transpose())
            .matmul(&s_inv_dense)
            .matmul(&u.transpose());

        Cartesian::from(omega.rows[0])
    }

    /// Calculate the correction term for a body's momentum.
    ///
    /// Cumulatively, once all bodies are corrected, the system's
    /// angular momentum will be zero.
    ///
    /// The correction term is given by
    ///
    /// ```math
    /// \Delta \vec{p}_i = - m_i \cdot (\vec{\omega}_{sys} \wedge \vec{r}_i')
    /// ```
    ///
    /// where $` \vec{r}_i' = \vec{r}_i - \vec{r}_{com} `$ is the position of
    /// the body relative to the system's center of mass.
    #[inline]
    fn body_momentum_correction(
        body_position_relative_to_center: &Self,
        center_angular_velocity: &Self::AngularMomentum,
        mass: &f64,
    ) -> Self {
        center_angular_velocity.wedge(body_position_relative_to_center) * *mass * -1.0
    }
}

impl<V, B, S, X, C> ZeroCenterAngularMomentum<B, S> for Microstate<B, S, X, C>
where
    V: Default
        + Copy
        + InnerProduct
        + Wedge
        + ZeroCenterRotation<AngularMomentum = V::Bivector>
        + std::ops::AddAssign
        + std::ops::DivAssign<f64>
        + std::ops::Mul<f64, Output = V>
        + std::ops::Sub<Output = V>,
    B: Clone + Transform<S> + Position<Position = V> + Momentum<Momentum = V> + Mass,
    S: Default + Position<Position = V>,
    X: PointUpdate<V, SiteKey>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
    V::Bivector: std::ops::AddAssign,
    <V as ZeroCenterRotation>::FullMomentOfInertia: Default + std::ops::AddAssign,
    <V as ZeroCenterRotation>::AngularMomentum: Default,
{
    /// Remove collective rotational motion about the system's center of mass.
    ///
    /// The momentum of each body is adjusted to zero out the overall angular
    /// momentum of the system about its center of mass, following a procedure that
    /// is bound to the type representing position and momentum through the trait
    /// [`ZeroCenterRotation`].
    ///
    /// Limited floating point precision makes the bodies' positions relative to
    /// the center of mass inexact. Principal moments of inertia that are within
    /// round-off of zero, such as those of a single body or of bodies on a line,
    /// are treated as zero. The tolerance is
    ///
    /// ```math
    /// 4 N \epsilon \sum_i m_i \left| \vec{r}_i \right|^2
    /// ```
    ///
    /// where $` N `$ is the number of selected bodies and $` \epsilon `$ is the
    /// machine epsilon.
    #[inline]
    fn zero_center_angular_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        should_zero_body: F,
    ) {
        // Calculate the system's total mass and center of mass. The moment of
        // inertia about the origin sets the scale of round-off error in
        // positions relative to the center of mass.
        let mut center_of_mass = V::default();
        let mut total_mass = 0.0;
        let mut moment_of_inertia_scale = 0.0;
        let mut n_bodies = 0_u32;

        for body in self.bodies() {
            if !should_zero_body(body) {
                continue;
            }

            let position = body.item.properties.position();
            let mass = body.item.properties.mass();

            center_of_mass += *position * mass;
            total_mass += mass;
            moment_of_inertia_scale += position.norm_squared() * mass;
            n_bodies += 1;
        }
        if n_bodies == 0 {
            return;
        }
        center_of_mass /= total_mass;
        let tolerance = 4.0 * f64::from(n_bodies) * f64::EPSILON * moment_of_inertia_scale;

        // Calculate the system's overall moment of inertia and angular momentum
        let mut center_angular_momentum = <V as ZeroCenterRotation>::AngularMomentum::default();
        let mut center_moment_of_inertia =
            <V as ZeroCenterRotation>::FullMomentOfInertia::default();

        for body in self.bodies() {
            if !should_zero_body(body) {
                continue;
            }

            let body_position_relative_to_center =
                *body.item.properties.position() - center_of_mass;

            center_angular_momentum +=
                body_position_relative_to_center.wedge(body.item.properties.momentum());

            center_moment_of_inertia +=
                <V as ZeroCenterRotation>::body_contribution_to_center_moment_of_inertia(
                    &body_position_relative_to_center,
                    &body.item.properties.mass(),
                );
        }

        // Calculate the system's overall angular velocity
        let center_angular_velocity = <V as ZeroCenterRotation>::system_center_angular_velocity(
            &center_angular_momentum,
            &center_moment_of_inertia,
            tolerance,
        );

        // Using the system's overall angular velocity, modify each body's momentum
        // to effectively zero out the system's angular momentum
        for body_index in 0..self.bodies().len() {
            let body = &self.bodies()[body_index];
            if !should_zero_body(body) {
                continue;
            }

            let mut body_properties = body.item.properties.clone();

            let position = body_properties.position();
            let mass = body_properties.mass();

            let body_position_relative_to_center = *position - center_of_mass;

            *body_properties.momentum_mut() += <V as ZeroCenterRotation>::body_momentum_correction(
                &body_position_relative_to_center,
                &center_angular_velocity,
                &mass,
            );

            // Update the microstate
            self.update_body_properties(body_index, body_properties)
                .expect("Bodies and sites should remain in simulation boundary.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approxim::{assert_abs_diff_eq, assert_relative_eq};
    use hoomd_microstate::property::{DynamicPoint, Point};
    use rstest::*;

    type Body2d = Body<DynamicPoint<Cartesian<2>>, Point<Cartesian<2>>>;

    fn body_2d(position: [f64; 2], mass: f64, momentum: [f64; 2]) -> Body2d {
        Body::single_site(
            DynamicPoint {
                position: position.into(),
                mass,
                momentum: momentum.into(),
                ..Default::default()
            },
            Point::default(),
        )
    }

    /// Total angular momentum about the bodies' center of mass.
    fn angular_momentum(bodies: &[Tagged<Body2d>]) -> f64 {
        let mut weighted_position = Cartesian::default();
        let mut total_mass = 0.0;
        for body in bodies {
            let properties = &body.item.properties;
            weighted_position += properties.position * properties.mass;
            total_mass += properties.mass;
        }
        let center = weighted_position / total_mass;

        bodies
            .iter()
            .map(|body| {
                let properties = &body.item.properties;
                (properties.position - center).wedge(&properties.momentum)
            })
            .sum()
    }

    fn total_momentum(bodies: &[Tagged<Body2d>]) -> Cartesian<2> {
        bodies.iter().fold(Cartesian::default(), |sum, body| {
            sum + body.item.properties.momentum
        })
    }

    #[rstest]
    fn two_bodies_stop_rotation(
        #[values(1.0, 2.0)] mass_a: f64,
        #[values([0.0, 1.0], [1.0, -1.0])] momentum_a: [f64; 2],
        #[values(1.0, 0.5)] mass_b: f64,
        #[values([0.0, -1.0], [0.5, 1.5])] momentum_b: [f64; 2],
    ) -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .bodies([
                body_2d([1.0, 0.0], mass_a, momentum_a),
                body_2d([-1.0, 0.0], mass_b, momentum_b),
            ])
            .try_build()?;

        microstate.zero_center_angular_momentum();

        assert_abs_diff_eq!(angular_momentum(microstate.bodies()), 0.0, epsilon = 1e-14);
        Ok(())
    }

    #[test]
    fn many_bodies_stop_rotation_and_conserve_momentum() -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .bodies([
                body_2d([1.0, 2.0], 1.0, [0.3, -1.2]),
                body_2d([-2.0, 0.5], 2.5, [1.1, 0.4]),
                body_2d([0.5, -1.5], 0.7, [-0.8, 2.0]),
                body_2d([3.0, 1.0], 1.3, [0.0, -0.6]),
            ])
            .try_build()?;
        let initial_momentum = total_momentum(microstate.bodies());
        assert!(angular_momentum(microstate.bodies()).abs() > 1.0);

        microstate.zero_center_angular_momentum();

        assert_abs_diff_eq!(angular_momentum(microstate.bodies()), 0.0, epsilon = 1e-13);
        // A rigid-rotation correction about the center of mass does not change
        // the total linear momentum.
        assert_abs_diff_eq!(
            total_momentum(microstate.bodies()),
            initial_momentum,
            epsilon = 1e-13
        );
        Ok(())
    }

    #[test]
    fn no_rotation_is_unchanged() -> anyhow::Result<()> {
        // Purely translating bodies have no angular momentum about the center of mass.
        let mut microstate = Microstate::builder()
            .bodies([
                body_2d([1.0, 0.0], 1.0, [0.5, 0.25]),
                body_2d([-1.0, 0.0], 1.0, [0.5, 0.25]),
            ])
            .try_build()?;

        microstate.zero_center_angular_momentum();

        for body in microstate.bodies() {
            assert_relative_eq!(body.item.properties.momentum, [0.5, 0.25].into());
        }
        Ok(())
    }

    #[test]
    fn zero_moment_of_inertia_is_unchanged() -> anyhow::Result<()> {
        // A single body sits at the center of mass, so the system moment of
        // inertia is zero.
        let mut microstate = Microstate::builder()
            .bodies([body_2d([1.0, -2.0], 1.0, [0.5, 1.0])])
            .try_build()?;

        microstate.zero_center_angular_momentum();

        let momentum = microstate.bodies()[0].item.properties.momentum;
        assert_relative_eq!(momentum, [0.5, 1.0].into());
        Ok(())
    }

    /// Round-off makes a single body's offset from the center of mass tiny
    /// but not exactly zero. That must not be treated as rotation.
    #[test]
    fn single_body_with_round_off_is_unchanged_2d() -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .bodies([body_2d([0.1, 0.3], 0.7, [0.5, 1.0])])
            .try_build()?;

        microstate.zero_center_angular_momentum();

        let momentum = microstate.bodies()[0].item.properties.momentum;
        assert_relative_eq!(momentum, [0.5, 1.0].into());
        Ok(())
    }

    #[test]
    fn filter_selects_bodies() -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .bodies([
                body_2d([1.0, 0.0], 1.0, [0.0, 1.0]),
                body_2d([-1.0, 0.0], 1.0, [0.0, -1.0]),
                body_2d([0.0, 3.0], 1.0, [2.0, 0.0]),
            ])
            .try_build()?;

        microstate.zero_center_angular_momentum_with_filter(|b| b.tag < 2);

        assert_abs_diff_eq!(
            angular_momentum(&microstate.bodies()[..2]),
            0.0,
            epsilon = 1e-14
        );
        assert_relative_eq!(
            microstate.bodies()[2].item.properties.momentum,
            [2.0, 0.0].into()
        );
        Ok(())
    }

    fn create_point_body_3d(
        position: Cartesian<3>,
        mass: f64,
        momentum: Cartesian<3>,
    ) -> Body<DynamicPoint<Cartesian<3>>, Point<Cartesian<3>>> {
        Body {
            properties: DynamicPoint {
                position,
                momentum,
                mass,
                ..Default::default()
            },
            sites: vec![Point::new(Cartesian::from([0.0, 0.0, 0.0]))],
        }
    }

    #[rstest]
    fn two_particles_stop_rotation(
        #[values([1.0, 0.0, 0.0])] position_a: [f64; 3],
        #[values(1.0, 2.0)] mass_a: f64,
        #[values([1.0, -1.0, 0.0], [-1.0, 1.0, 1.0])] momentum_a: [f64; 3],
        #[values([-1.0, 0.0, 0.0])] position_b: [f64; 3],
        #[values(1.0, 0.5)] mass_b: f64,
        #[values([-1.0, 0.0, 1.0], [0.5, 1.5, 3.0])] momentum_b: [f64; 3],
    ) -> anyhow::Result<()> {
        let position_a = Cartesian::from(position_a);
        let momentum_a = Cartesian::from(momentum_a);
        let position_b = Cartesian::from(position_b);
        let momentum_b = Cartesian::from(momentum_b);
        let position_center = (position_a * mass_a + position_b * mass_b) / (mass_a + mass_b);

        let mut microstate = Microstate::builder().try_build()?;
        microstate.add_body(create_point_body_3d(position_a, mass_a, momentum_a))?;
        microstate.add_body(create_point_body_3d(position_b, mass_b, momentum_b))?;

        microstate.zero_center_angular_momentum();

        let modified_momentum_a = microstate.bodies()[0].item.properties.momentum;
        let modified_momentum_b = microstate.bodies()[1].item.properties.momentum;

        let modified_angular_momentum_a =
            (position_a - position_center).wedge(&modified_momentum_a);
        let modified_angular_momentum_b =
            (position_b - position_center).wedge(&modified_momentum_b);

        assert_abs_diff_eq!(
            modified_angular_momentum_a + modified_angular_momentum_b,
            Cartesian::default(),
            epsilon = 1e-15
        );
        Ok(())
    }

    /// Round-off makes a single body's offset from the center of mass tiny
    /// but not exactly zero. That must not be treated as rotation.
    #[test]
    fn single_body_with_round_off_is_unchanged_3d() -> anyhow::Result<()> {
        let momentum = Cartesian::from([0.5, 1.0, -0.3]);
        let mut microstate = Microstate::builder().try_build()?;
        microstate.add_body(create_point_body_3d([0.1, 0.3, 0.7].into(), 0.7, momentum))?;

        microstate.zero_center_angular_momentum();

        assert_relative_eq!(microstate.bodies()[0].item.properties.momentum, momentum);
        Ok(())
    }

    /// Bodies on a line have no moment of inertia about that line. Zeroing the
    /// angular momentum must remove the rotation perpendicular to the line,
    /// conserve the total momentum, and leave motion along the line unchanged.
    #[test]
    fn collinear_bodies_3d() -> anyhow::Result<()> {
        let axis = Cartesian::from([0.3, -0.7, 0.2]);
        let offset = Cartesian::from([0.1, 0.3, 0.7]);
        let bodies = [
            (offset + axis * 0.3, 0.7, Cartesian::from([0.5, 1.0, -0.3])),
            (offset - axis * 1.1, 1.3, Cartesian::from([-0.2, 0.4, 0.9])),
            (offset + axis * 2.3, 0.4, Cartesian::from([0.1, -0.6, 0.2])),
        ];

        let mut microstate = Microstate::builder().try_build()?;
        for (position, mass, momentum) in bodies {
            microstate.add_body(create_point_body_3d(position, mass, momentum))?;
        }

        microstate.zero_center_angular_momentum();

        let total_mass: f64 = bodies.iter().map(|(_, mass, _)| mass).sum();
        let center = bodies
            .iter()
            .fold(Cartesian::default(), |sum, (position, mass, _)| {
                sum + *position * *mass
            })
            / total_mass;
        let mut angular_momentum = Cartesian::<3>::default();
        let mut total_momentum = Cartesian::<3>::default();
        let mut initial_momentum = Cartesian::<3>::default();
        for (body, (position, _, momentum)) in microstate.bodies().iter().zip(bodies) {
            let new_momentum = body.item.properties.momentum;
            angular_momentum += (position - center).wedge(&new_momentum);
            total_momentum += new_momentum;
            initial_momentum += momentum;
            assert_relative_eq!(
                new_momentum.dot(&axis),
                momentum.dot(&axis),
                epsilon = 1e-14
            );
        }
        assert_abs_diff_eq!(angular_momentum, Cartesian::default(), epsilon = 1e-14);
        assert_abs_diff_eq!(total_momentum, initial_momentum, epsilon = 1e-14);
        Ok(())
    }

    /// The round-off tolerance must not suppress real rotation of a small
    /// group of bodies far from the origin.
    #[test]
    fn rotation_far_from_origin_is_removed_3d() -> anyhow::Result<()> {
        let offset = Cartesian::from([1000.0, -800.0, 600.0]);
        let bodies = [
            (
                offset + [0.5, 0.0, 0.0].into(),
                1.0,
                Cartesian::from([0.0, 1.0, 0.2]),
            ),
            (
                offset + [-0.5, 0.2, 0.0].into(),
                2.0,
                Cartesian::from([0.3, -0.5, 0.0]),
            ),
            (
                offset + [0.0, -0.4, 0.6].into(),
                1.5,
                Cartesian::from([-0.2, 0.1, 0.4]),
            ),
        ];

        let mut microstate = Microstate::builder().try_build()?;
        for (position, mass, momentum) in bodies {
            microstate.add_body(create_point_body_3d(position, mass, momentum))?;
        }

        microstate.zero_center_angular_momentum();

        let total_mass: f64 = bodies.iter().map(|(_, mass, _)| mass).sum();
        let center = bodies
            .iter()
            .fold(Cartesian::default(), |sum, (position, mass, _)| {
                sum + *position * *mass
            })
            / total_mass;
        let angular_momentum =
            microstate
                .bodies()
                .iter()
                .fold(Cartesian::<3>::default(), |sum, body| {
                    let properties = &body.item.properties;
                    sum + (properties.position - center).wedge(&properties.momentum)
                });
        assert_abs_diff_eq!(angular_momentum, Cartesian::default(), epsilon = 1e-10);
        Ok(())
    }
}

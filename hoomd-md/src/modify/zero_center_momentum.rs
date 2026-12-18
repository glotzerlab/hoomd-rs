// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `ZeroCenterMomentum`

use super::ZeroCenterMomentum;
use hoomd_microstate::{
    Body, Microstate, SiteKey, Tagged, Transform,
    boundary::{GenerateGhosts, Wrap},
    property::{Mass, Momentum, Position},
};
use hoomd_spatial::PointUpdate;
use hoomd_vector::Cartesian;

impl<const N: usize, B, S, X, C> ZeroCenterMomentum<B, S> for Microstate<B, S, X, C>
where
    B: Position<Position = Cartesian<N>>
        + Momentum<Momentum = Cartesian<N>>
        + Mass
        + Transform<S>
        + Clone,
    S: Position<Position = Cartesian<N>> + Default,
    X: PointUpdate<Cartesian<N>, SiteKey>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
{
    /// Remove collective translational motion from the system's center of mass embedded in cartesian space.
    ///
    /// The center of mass velocity of the selected bodies is subtracted from
    /// the velocity of each selected body $`i`$:
    ///
    /// ```math
    /// \vec{p}_{i,\mathrm{new}} = \vec{p}_{i,\mathrm{old}} - \frac{m_i}{M} \sum_j \vec{p}_{j,\mathrm{old}}
    /// ```
    ///
    /// where $`M = \sum_j m_j`$ is the total mass of the selected bodies.
    #[inline]
    fn zero_center_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        should_zero_body: F,
    ) {
        let (total_momentum, total_mass) = self
            .bodies()
            .iter()
            .filter(|&body| should_zero_body(body))
            .fold((Cartesian::default(), 0.0), |(momentum, mass), body| {
                (
                    momentum + *body.item.properties.momentum(),
                    mass + body.item.properties.mass(),
                )
            });
        if total_mass == 0.0 {
            return;
        }
        let center_of_mass_velocity = total_momentum / total_mass;

        for body_index in 0..self.bodies().len() {
            let body = &self.bodies()[body_index];
            if !should_zero_body(body) {
                continue;
            }

            let mut body_properties = body.item.properties.clone();

            let mass = body_properties.mass();
            *body_properties.momentum_mut() -= center_of_mass_velocity * mass;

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
    use hoomd_vector::Cross;
    use rstest::*;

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
    fn zero_center_momentum(
        #[values(1.0, 2.0)] mass_a: f64,
        #[values([1.0, -1.0, 0.0], [-1.0, 1.0, 1.0])] momentum_a: [f64; 3],
        #[values(1.0, 0.5)] mass_b: f64,
        #[values([-1.0, 0.0, 1.0], [0.5, 1.5, 3.0])] momentum_b: [f64; 3],
    ) -> anyhow::Result<()> {
        let momentum_1 = Cartesian::from(momentum_a);
        let momentum_2 = Cartesian::from(momentum_b);
        let total_momentum = momentum_1 + momentum_2;
        let total_mass = mass_a + mass_b;

        let mut microstate = Microstate::builder().try_build()?;
        microstate.add_body(create_point_body_3d(
            Cartesian::default(),
            mass_a,
            momentum_1,
        ))?;
        microstate.add_body(create_point_body_3d(
            Cartesian::default(),
            mass_b,
            momentum_2,
        ))?;

        microstate.zero_center_momentum();

        let modified_momentum_1 = microstate.bodies()[0].item.properties.momentum;
        let modified_momentum_2 = microstate.bodies()[1].item.properties.momentum;

        let expected_momentum_1 = momentum_1 - total_momentum * (mass_a / total_mass);
        let expected_momentum_2 = momentum_2 - total_momentum * (mass_b / total_mass);

        assert_abs_diff_eq!(
            modified_momentum_1 + modified_momentum_2,
            Cartesian::default(),
            epsilon = 1e-15
        );
        assert_relative_eq!(modified_momentum_1, expected_momentum_1);
        assert_relative_eq!(modified_momentum_2, expected_momentum_2);
        Ok(())
    }

    /// Zeroing the momentum must not change the angular momentum about the
    /// center of mass, even when the bodies have different masses.
    #[test]
    fn preserves_center_angular_momentum() -> anyhow::Result<()> {
        let bodies = [
            ([1.0, 0.0, 0.0], 1.0, [0.0, 1.0, 0.5]),
            ([-1.0, 2.0, 0.0], 3.0, [1.0, 0.0, -0.5]),
            ([0.5, -1.0, 2.0], 0.5, [-0.5, 2.0, 1.0]),
        ];

        let mut microstate = Microstate::builder().try_build()?;
        for (position, mass, momentum) in bodies {
            microstate.add_body(create_point_body_3d(position.into(), mass, momentum.into()))?;
        }

        let center_angular_momentum = |microstate: &Microstate<_, _, _, _>| {
            let properties: Vec<&DynamicPoint<Cartesian<3>>> = microstate
                .bodies()
                .iter()
                .map(|body| &body.item.properties)
                .collect();
            let total_mass: f64 = properties.iter().map(|p| p.mass).sum();
            let center = properties
                .iter()
                .fold(Cartesian::default(), |sum, p| sum + p.position * p.mass)
                / total_mass;
            properties.iter().fold(Cartesian::<3>::default(), |sum, p| {
                sum + (p.position - center).cross(&p.momentum)
            })
        };
        let angular_momentum_before = center_angular_momentum(&microstate);

        microstate.zero_center_momentum();

        let total_momentum = microstate
            .bodies()
            .iter()
            .fold(Cartesian::<3>::default(), |sum, body| {
                sum + body.item.properties.momentum
            });
        assert_abs_diff_eq!(total_momentum, Cartesian::default(), epsilon = 1e-14);
        assert_relative_eq!(
            center_angular_momentum(&microstate),
            angular_momentum_before,
            epsilon = 1e-14
        );
        Ok(())
    }
}

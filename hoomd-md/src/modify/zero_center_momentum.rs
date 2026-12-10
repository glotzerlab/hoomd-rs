// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `ZeroCenterMomentum`

use super::ZeroCenterMomentum;
use hoomd_microstate::{
    Body, Microstate, SiteKey, Tagged, Transform,
    boundary::{GenerateGhosts, Wrap},
    property::{Momentum, Position},
};
use hoomd_spatial::PointUpdate;
use hoomd_vector::Cartesian;

impl<const N: usize, B, S, X, C> ZeroCenterMomentum<B, S> for Microstate<B, S, X, C>
where
    B: Position<Position = Cartesian<N>> + Momentum<Momentum = Cartesian<N>> + Transform<S> + Clone,
    S: Position<Position = Cartesian<N>> + Default,
    X: PointUpdate<Cartesian<N>, SiteKey>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
{
    /// Remove collective translational motion from the system's center of mass embedded in cartesian space.
    ///
    /// The average momentum across all bodies is subtracted from the momentum for
    /// each body $`i`$.
    ///
    /// ```math
    /// \vec{p}_{i,\mathrm{new}} = \vec{p}_{i,\mathrm{old}} - \langle \vec{p}_\mathrm{old} \rangle
    /// ```
    #[inline]
    fn zero_center_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        should_zero_body: F,
    ) {
        let (total_momentum, count) = self
            .bodies()
            .iter()
            .filter(|&body| should_zero_body(body))
            .fold((Cartesian::default(), 0), |(total, count), body| {
                (total + *body.item.properties.momentum(), count + 1)
            });
        let average_momentum = total_momentum / f64::from(count);

        for body_index in 0..self.bodies().len() {
            let body = &self.bodies()[body_index];
            if !should_zero_body(body) {
                continue;
            }

            let mut body_properties = body.item.properties.clone();

            *body_properties.momentum_mut() -= average_momentum;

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
        let center_momentum = momentum_1 + momentum_2;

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

        let expected_momentum_1 = momentum_1 - center_momentum / 2.0;
        let expected_momentum_2 = momentum_2 - center_momentum / 2.0;

        assert_abs_diff_eq!(
            modified_momentum_1 + modified_momentum_2,
            Cartesian::default(),
            epsilon = 1e-15
        );
        assert_relative_eq!(modified_momentum_1, expected_momentum_1);
        assert_relative_eq!(modified_momentum_2, expected_momentum_2);
        Ok(())
    }
}

// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `ThermalizeMomentum`

use std::array;

use super::ThermalizeMomentum;
use hoomd_microstate::{
    Body, Microstate, SiteKey, Tagged, Transform,
    boundary::{GenerateGhosts, Wrap},
    property::{Mass, Momentum, Position},
};
use hoomd_spatial::PointUpdate;
use hoomd_vector::Cartesian;
use rand_distr::{Distribution, Normal};

impl<const N: usize, B, S, X, C> ThermalizeMomentum<B, S> for Microstate<B, S, X, C>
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
    /// Draw random momenta from a thermal distribution embedded in cartesian space.
    ///
    /// Drawn from the [Maxwell–Boltzmann distribution], each component of the
    /// momentum $` p_i `$ is normally distributed with mean 0 and variance
    /// $` \sigma^2 = m k T`$. The probability distribution is then given by
    ///
    /// ```math
    ///    f(p_i) = \frac{1}{\sqrt{2 \pi m k T}} \exp{\left( -\frac{p_i^2}{2 m k T} \right)}
    /// ```
    ///
    /// [Maxwell–Boltzmann distribution]: https://en.wikipedia.org/wiki/Maxwell%E2%80%93Boltzmann_distribution
    ///
    /// The momenta drawn in this way do not collectively sum to zero. To zero the
    /// effective momentum of the system's center of mass, use
    /// [`ZeroCenterMomentum`].
    ///
    /// [`ZeroCenterMomentum`]: crate::modify::ZeroCenterMomentum
    #[inline]
    fn thermalize_momentum_with_filter<F: Fn(&Tagged<Body<B, S>>) -> bool>(
        &mut self,
        temperature: f64,
        should_thermalize_body: F,
    ) {
        let mut rng = self.counter().make_rng();

        for body_index in 0..self.bodies().len() {
            let body = &self.bodies()[body_index];
            if !should_thermalize_body(body) {
                continue;
            }

            let mut body_properties = body.item.properties.clone();
            let mass = body_properties.mass();
            let sigma = (temperature * mass).sqrt();
            let normal = Normal::new(0.0, sigma).expect("Normal distribution should be valid");

            if mass > 0.0 {
                let random_momentum: Cartesian<N> =
                    array::from_fn(|_| normal.sample(&mut rng)).into();
                *body_properties.momentum_mut() = random_momentum;

                self.update_body_properties(body_index, body_properties)
                    .expect("Bodies and sites should remain in simulation boundary.");
            }
        }

        self.increment_substep();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approxim::assert_abs_diff_eq;
    use hoomd_microstate::property::{DynamicPoint, Point};
    use rstest::*;

    // When draw n samples from gaussian of N(mu, sigma)
    // the error in the sample mean is ~ sigma * sqrt(1/n)
    // the error in the sample variance is ~ sigma^2 * sqrt(2/(n-1))
    // here I use 4 * sigma * sqrt(1/n) and 4 * sigma^2 * sqrt(2/(n-1)) as the testing tolerance
    // which should cover 99.99% cases.
    // sqrt(2/9999) ~ 0.01414284
    const N_BODIES: usize = 10000;
    const EPSILON_MEAN_SCALE: f64 = 4.0 * 0.01;
    const EPSILON_VARIANCE_SCALE: f64 = 4.0 * 0.014_142_840;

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
    fn test_distribution(
        #[values(0.5, 1.0, 2.0)] mass: f64,
        #[values(0.5, 1.5)] temperature: f64,
        #[values(42, 123, 999)] seed: u32,
    ) -> anyhow::Result<()> {
        let mut microstate = Microstate::builder().seed(seed).try_build()?;
        let expected_variance = temperature * mass;

        for _ in 0..N_BODIES {
            microstate.add_body(create_point_body_3d(
                Cartesian::default(),
                mass,
                Cartesian::default(),
            ))?;
        }

        microstate.thermalize_momentum(temperature);

        let momenta: Vec<[f64; 3]> = microstate
            .bodies()
            .iter()
            .map(|b| b.item.properties.momentum().coordinates)
            .collect();

        for dim in 0..3 {
            let components: Vec<f64> = momenta.iter().map(|m| m[dim]).collect();
            let mean = components.iter().sum::<f64>() / N_BODIES as f64;
            let variance =
                components.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (N_BODIES - 1) as f64;

            assert_abs_diff_eq!(
                mean,
                0.0,
                epsilon = expected_variance.sqrt() * EPSILON_MEAN_SCALE
            );
            assert_abs_diff_eq!(
                variance,
                expected_variance,
                epsilon = expected_variance * EPSILON_VARIANCE_SCALE
            );
        }

        Ok(())
    }
}

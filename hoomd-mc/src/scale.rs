use hoomd_utility::valid::PositiveReal;

use crate::Adjust;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scale<B> {
    /// The log of the maximum factor by which the d-dimensional volume of the object may be scaled
    ln_max_scale_factor: PositiveReal,
}

impl<B> Scale<B> {
    #[must_use]
    #[inline]
    pub fn with_ln_max_scale_factor(maximum_distance: PositiveReal) -> Self {
        Self {
            ln_max_scale_factor,
        }
    }

    // Get the maximum distance.
    #[must_use]
    #[inline]
    pub fn ln_max_scale_factor(&self) -> &PositiveReal {
        &self.ln_max_scale_factor
    }

    /// Get the maximum distance.
    #[inline]
    pub fn ln_max_scale_factor_mut(&mut self) -> &mut PositiveReal {
        &mut self.ln_max_scale_factor
    }
}

impl<P> Adjust for Scale<B> {
    /// Change the maximum trial move size by the given scale factor.
    #[inline]
    fn adjust(&mut self, factor: PositiveReal) {
        //TODO: Check we want additive adjustments...
        self.ln_max_scale_factor += factor;
    }
}

impl<P> fmt::Display for Scale<B> {
    /// Format a [`Scale`] as `{ln_max_scale_factor}`.
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.ln_max_scale_factor.fmt(f)
    }
}

impl<const N: usize, B> BoundaryTrial<B> for Scale<B>
where
    B: Scale, //TODO: Figure out trait bounds to enforce boundary's shape is scalable
{
    #[inline]
    fn propose<R: Rng>(&self, rng: &mut R, boundary: B) -> B {
        let mut trial_boundary = boundary;

        let delta = self.ln_max_scale_factor.get();
        let uniform = Uniform::new(-delta, delta).expect("delta should be positive");

        let u = uniform.sample(rng);
        trial_boundary.scale_volume(u.exp());

        trial_boundary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hoomd_geometry::{Volume, shape::Cuboid};
    use hoomd_microstate::boundary::Periodic;
    use rand::{SeedableRng, rngs::StdRng};
    use rstest::*;
    use std::f64::consts::E;

    const N: usize = 2048;
    /// Number of trial moves to test.

    #[rstest]
    fn scale(#[values(0.1, 1.0)] ln_u: f64) {
        let periodic = Periodic::new(Cuboid::with_equal_edges(16.0.try_into()?));
        let proposed_periodic = Periodic::new(Cuboid::with_equal_edges(16.0.try_into()?));

        let mut largest_scale = f64::INFINITY;
        let mut smallest_scale = 0.0_f64;

        let scale = Scale::<Cuboid>::ln_max_scale_factor_mut(ln_u);
        for _ in 0..N {
            proposed_periodic = scale.propose(periodic);
            scale_factor = proposed_periodic.volume / periodic.volume;
            smallest_scale = smallest_scale.min(scale_factor);
            largest_scale = largest_scale.max(scale_factor);
        }

        assert!(smallest_scale > 1 / E);
        assert!(largest_scale < E);
    }
}

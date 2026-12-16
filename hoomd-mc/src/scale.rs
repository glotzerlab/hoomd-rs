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
        trial_boundary.shape().scale_volume(u.exp());

        trial_boundary
    }
}

// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement Rotate

use serde::{Deserialize, Serialize};
use std::{fmt, marker::PhantomData};

use hoomd_utility::valid::PositiveReal;

mod angle;
mod doubleversor;
mod versor;

/// Change the orientation of a body by a small amount.
///
/// [`Rotate`] proposes local trial moves that rotate the orientation of a body
/// by a small amount. The [`maximum_rotation`] parameter sets the largest possible
/// rotation.
///
/// When proposing trial moves for [`Angle`], [`maximum_rotation`] is measured
/// in radians and the rotation is uniformly chosen between `-maximum_rotation`
/// and `maximum_rotation`.
///
/// When proposing trial moves for [`Versor`], [`maximum_rotation`] is measured
/// in radians and is the standard deviation of a Gaussian distribution of
/// rotation angles centered on 0.
///
/// When proposing trial moves for [`DoubleVersor`], [`maximum_rotation`] is measured
/// in radians and is the standard deviation of a Gaussian distribution of rotation
/// angles, centered on the identity, and sampled independently for each of the two
/// isoclinic components.
///
/// [`Angle`]: hoomd_vector::Angle
/// [`Versor`]: hoomd_vector::Versor
/// [`DoubleVersor`]: hoomd_vector::DoubleVersor
/// [`maximum_rotation`]: Self::maximum_rotation
///
/// The generic type names are:
/// * `O`: The type of the orientation to rotate.
///
/// # Example
///
/// ```
/// use hoomd_mc::Rotate;
/// use hoomd_vector::Angle;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let a = 0.1;
/// let rotate = Rotate::<Angle>::with_maximum_rotation(a.try_into()?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rotate<O> {
    /// Limit the maximum rotation applied during a single trial move.
    maximum_rotation: PositiveReal,
    /// Mark the type of the orientation to be rotated.
    marker: PhantomData<O>,
}

impl<P> Rotate<P> {
    /// Construct a [`Rotate`] move with the given maximum rotation.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_mc::Rotate;
    /// use hoomd_vector::Angle;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let a = 0.1;
    /// let rotate = Rotate::<Angle>::with_maximum_rotation(a.try_into()?);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub const fn with_maximum_rotation(maximum_rotation: PositiveReal) -> Self {
        Self {
            maximum_rotation,
            marker: PhantomData,
        }
    }

    /// Get the maximum rotation.
    #[must_use]
    #[inline]
    pub const fn maximum_rotation(&self) -> &PositiveReal {
        &self.maximum_rotation
    }

    /// Get the maximum rotation.
    #[inline]
    pub const fn maximum_rotation_mut(&mut self) -> &mut PositiveReal {
        &mut self.maximum_rotation
    }

    /// Reduce `maximum_rotation` to `limit` if it currently exceeds it.
    ///
    /// Note that for some implementations, such as `Rotate<Versor>`
    /// and `Rotate<DoubleVersor>`, `maximum_rotation` is the width
    /// of a Gaussian and does not impose a hard cap on the resulting
    /// rotation angles.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_mc::Rotate;
    /// use hoomd_utility::positive_real;
    /// use hoomd_vector::Angle;
    ///
    /// let mut rotate =
    ///     Rotate::<Angle>::with_maximum_rotation(positive_real!(0.2));
    /// rotate.limit_to(positive_real!(0.1));
    /// assert_eq!(rotate.maximum_rotation().get(), 0.1);
    /// ```
    #[inline]
    pub fn limit_to(&mut self, limit: PositiveReal) {
        self.maximum_rotation = self.maximum_rotation.min(limit);
    }
}

impl<P> fmt::Display for Rotate<P> {
    /// Format a [`Rotate`] as `{maximum_rotation}`.
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.maximum_rotation.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::Rotate;
    use hoomd_utility::positive_real;
    use hoomd_vector::Angle;

    #[test]
    fn limit_to() {
        for (limit, expected) in [(0.1, 0.1), (0.2, 0.2), (0.3, 0.2)] {
            let mut rotate = Rotate::<Angle>::with_maximum_rotation(positive_real!(0.2));
            rotate.limit_to(limit.try_into().unwrap());
            assert_eq!(rotate.maximum_rotation().get(), expected);
        }
    }
}

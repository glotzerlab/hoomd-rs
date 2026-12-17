// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement Translate

use serde::{Deserialize, Serialize};
use std::{fmt, marker::PhantomData};

use hoomd_utility::valid::PositiveReal;

use crate::Adjust;

mod cartesian;
mod hyperboloid;
mod sphere;

/// Move the position of a body by a small distance.
///
/// `Translate` proposes local trial moves that translate the position of a body
/// in space by up to a maximum distance, given by a [`PositiveReal`].
///
/// [`PositiveReal`]: hoomd_utility::valid::PositiveReal
///
/// The generic type names are:
/// * `P`: The type of the point to translate.
///
/// # Example
///
/// ```
/// use hoomd_mc::Translate;
/// use hoomd_vector::Cartesian;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let d = 0.1;
/// let translate =
///     Translate::<Cartesian<2>>::with_maximum_distance(d.try_into()?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Translate<P> {
    /// The maximum distance a body can be translated in one trial move.
    maximum_distance: PositiveReal,
    /// Mark the type of the point to be translated.
    marker: PhantomData<P>,
}

impl<P> Translate<P> {
    /// Construct a [`Translate`] move with the given maximum distance.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_mc::Translate;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let d = 0.1;
    /// let translate =
    ///     Translate::<Cartesian<2>>::with_maximum_distance(d.try_into()?);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    #[inline]
    pub const fn with_maximum_distance(maximum_distance: PositiveReal) -> Self {
        Self {
            maximum_distance,
            marker: PhantomData,
        }
    }

    /// Get the maximum distance.
    #[must_use]
    #[inline]
    pub const fn maximum_distance(&self) -> &PositiveReal {
        &self.maximum_distance
    }

    /// Get the maximum distance.
    #[inline]
    pub const fn maximum_distance_mut(&mut self) -> &mut PositiveReal {
        &mut self.maximum_distance
    }

    /// Reduce the maximum distance to `limit` if it currently exceeds it.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_mc::Translate;
    /// use hoomd_utility::positive_real;
    /// use hoomd_vector::Cartesian;
    ///
    /// let mut translate =
    ///     Translate::<Cartesian<2>>::with_maximum_distance(positive_real!(0.2));
    /// translate.limit_to(positive_real!(0.1));
    /// assert_eq!(translate.maximum_distance().get(), 0.1);
    /// ```
    #[inline]
    pub fn limit_to(&mut self, limit: PositiveReal) {
        self.maximum_distance = self.maximum_distance.min(limit);
    }
}

impl<P> Adjust for Translate<P> {
    /// Change the maximum trial move size by the given scale factor.
    #[inline]
    fn adjust(&mut self, factor: PositiveReal) {
        self.maximum_distance *= factor;
    }
}

impl<P> fmt::Display for Translate<P> {
    /// Format a [`Translate`] as `{maximum_distance}`.
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.maximum_distance.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::Translate;
    use hoomd_utility::positive_real;
    use hoomd_vector::Cartesian;

    #[test]
    fn limit_to() {
        for (limit, expected) in [(0.1, 0.1), (0.2, 0.2), (0.3, 0.2)] {
            let mut translate =
                Translate::<Cartesian<2>>::with_maximum_distance(positive_real!(0.2));
            translate.limit_to(limit.try_into().unwrap());
            assert_eq!(translate.maximum_distance().get(), expected);
        }
    }
}

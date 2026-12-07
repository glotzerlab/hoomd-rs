// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `KNearestSitesInBall`.

use hoomd_geometry::IsPointInside;
use hoomd_microstate::{Microstate, Site, SiteKey, boundary::GenerateGhosts, property::Position};
use hoomd_spatial::PointsNearBall;
use hoomd_vector::Metric;

use crate::{Error, SitesInBall};

/// Find up to the *k* nearest sites inside a ball of radius *r*.
///
/// Results are ordered by increasing distance to the center, with equal-distance
/// ties broken by increasing site tag. When there are fewer than *k* sites in the
/// ball, [`KNearestSitesInBall`] finds all of them.
///
/// When the given [`Microstate`] has periodic boundary conditions, *r* must be
/// less than or equal to the boundary's maximum interaction range. Violating
/// this condition will lead to a panic in `Microstate::iter_sites_near`.
///
/// Construct [`KNearestSitesInBall`] with [`near_site`] to find the neighbors
/// of a site (*excluding* the site itself). Construct [`KNearestSitesInBall`]
/// with [`near_point`] to find *all* sites (no exclusions) within a distance of
/// the given point.
///
/// After construction, call one or more `iter_` methods to iterate over the
/// matching sites. When the [`Microstate`] has periodic boundary conditions,
/// matches may be ghost sites with positions outside the boundary: no
/// wrapping is necessary as [`Microstate`] has already accounted for it. See
/// [`SitesInBall`] for examples.
///
/// Use [`iter_sites_filtered`](Self::iter_sites_filtered) to filter candidates
/// **before** selecting the nearest *k*.
///
/// # Example
/// ```
/// use hoomd_microstate::{Body, Microstate, property::Position};
/// use hoomd_order::KNearestSitesInBall;
/// use hoomd_vector::Cartesian;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut microstate = Microstate::new();
/// for x in [0.0, 1.0, 2.0, 3.0] {
///     microstate.add_body(Body::point(Cartesian::from([x, 0.0])))?;
/// }
/// let query = KNearestSitesInBall::near_site(&microstate, 0, 4.0, 2);
/// assert_eq!(query.iter_site_tags().collect::<Vec<_>>(), [1, 2]);
/// let positions = query
///     .iter_sites_filtered(|site| site.site_tag != 1)
///     .map(|site| *site.properties.position())
///     .collect::<Vec<_>>();
/// assert_eq!(positions, [[2.0, 0.0].into(), [3.0, 0.0].into()]);
/// # Ok(())
/// # }
/// ```
///
/// [`near_site`]: Self::near_site
/// [`near_point`]: Self::near_point
/// [`iter_sites_filtered`]: Self::iter_sites_filtered
pub struct KNearestSitesInBall<'a, P, B, S, X, C> {
    /// Candidate sites inside the ball.
    sites_in_ball: SitesInBall<'a, P, B, S, X, C>,
    /// Maximum number of results.
    k: usize,
}

impl<P, B, S, X, C> KNearestSitesInBall<'_, P, B, S, X, C> {
    /// The point at the center of the ball.
    ///
    /// # Example
    /// ```
    /// use hoomd_microstate::{Body, Microstate};
    /// use hoomd_order::KNearestSitesInBall;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::point(Cartesian::from([1.0, 2.0])))?;
    ///
    /// let near_site_0 = KNearestSitesInBall::near_site(&microstate, 0, 1.5, 6);
    /// assert_eq!(near_site_0.point(), &[1.0, 2.0].into());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn point(&self) -> &P {
        self.sites_in_ball.point()
    }

    /// The radius of the ball.
    ///
    /// # Example
    /// ```
    /// use hoomd_microstate::{Body, Microstate};
    /// use hoomd_order::KNearestSitesInBall;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::point(Cartesian::from([1.0, 2.0])))?;
    ///
    /// let near_site_0 = KNearestSitesInBall::near_site(&microstate, 0, 1.5, 6);
    /// assert_eq!(near_site_0.r(), 1.5);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn r(&self) -> f64 {
        self.sites_in_ball.r()
    }

    /// The maximum number of results.
    ///
    /// # Example
    /// ```
    /// use hoomd_microstate::{Body, Microstate};
    /// use hoomd_order::KNearestSitesInBall;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::point(Cartesian::from([1.0, 2.0])))?;
    ///
    /// let near_site_0 = KNearestSitesInBall::near_site(&microstate, 0, 1.5, 6);
    /// assert_eq!(near_site_0.k(), 6);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn k(&self) -> usize {
        self.k
    }
}

impl<'a, P, B, S, X, C> KNearestSitesInBall<'a, P, B, S, X, C>
where
    P: Copy,
    S: Position<Position = P>,
{
    /// Match up to *k* sites in the given microstate with positions that are
    /// within a distance *r* of the given site. The given site is *excluded*
    /// from the iterator despite the fact that it a distance of zero from
    /// itself.
    ///
    /// # Example
    /// ```
    /// use hoomd_microstate::{Body, Microstate};
    /// use hoomd_order::KNearestSitesInBall;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::point(Cartesian::from([0.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([1.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([2.0, 0.0])))?;
    ///
    /// let near_site_1 = KNearestSitesInBall::near_site(&microstate, 1, 1.5, 6);
    /// assert_eq!(near_site_1.iter_sites().count(), 2);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn near_site(
        microstate: &'a Microstate<B, S, X, C>,
        site_index: usize,
        r: f64,
        k: usize,
    ) -> Self {
        Self {
            sites_in_ball: SitesInBall::near_site(microstate, site_index, r),
            k,
        }
    }
}

impl<'a, P, B, S, X, C> KNearestSitesInBall<'a, P, B, S, X, C>
where
    C: IsPointInside<P>,
{
    /// Match up to *k* sites in the given microstate with positions that are
    /// within a distance *r* of the given point in space, including sites at a
    /// distance of zero. The point must be inside the microstate's boundary.
    ///
    /// # Errors
    ///
    /// [`Error::PointOutsideBoundary`] when `point` is outside the microstate's boundary.
    ///
    /// # Example
    /// ```
    /// use hoomd_microstate::{Body, Microstate};
    /// use hoomd_order::KNearestSitesInBall;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::point(Cartesian::from([0.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([1.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([2.0, 0.0])))?;
    ///
    /// let near_position_1_0 = KNearestSitesInBall::near_point(
    ///     &microstate,
    ///     [1.0, 0.0].into(),
    ///     1.5,
    ///     6,
    /// )?;
    /// assert_eq!(near_position_1_0.iter_sites().count(), 3);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn near_point(
        microstate: &'a Microstate<B, S, X, C>,
        point: P,
        r: f64,
        k: usize,
    ) -> Result<Self, Error<P>> {
        Ok(Self {
            sites_in_ball: SitesInBall::near_point(microstate, point, r)?,
            k,
        })
    }
}

impl<P, B, S, X, C> KNearestSitesInBall<'_, P, B, S, X, C>
where
    P: Metric,
    S: Position<Position = P>,
    X: PointsNearBall<P, SiteKey>,
    C: GenerateGhosts<S>,
{
    /// Iterate over the first *k* matching sites, sorted by distance.
    ///
    /// Use [`iter_sites_filtered`] when you want to filter the candidate
    /// neighbors.
    ///
    /// [`iter_sites_filtered`]: Self::iter_sites_filtered
    #[inline]
    pub fn iter_sites(&self) -> impl Iterator<Item = &Site<S>> {
        self.iter_sites_filtered(|_| true)
    }

    /// Filter candidates before selecting up to *k* nearest sites.
    ///
    /// Use `iter_sites_filtered` when you want to select the *k* nearest sites
    /// that meet some criteria, such as having type A.
    ///
    /// # Examples
    /// ```
    /// use hoomd_microstate::{
    ///     Body, Microstate, Transform,
    ///     property::{Point, Position},
    /// };
    /// use approxim::assert_relative_eq;
    /// use num_complex::Complex;
    ///
    /// use hoomd_order::{KAtic, KNearestSitesInBall};
    /// use hoomd_vector::Cartesian;
    ///
    /// type PositionVector = Cartesian<2>;
    /// type BodyProperties = Point<PositionVector>;
    ///
    /// #[derive(Clone, Copy, Default, PartialEq)]
    /// enum SiteType {
    ///     A,
    ///     #[default]
    ///     B,
    /// }
    ///
    /// #[derive(Clone, Copy, Default, Position)]
    /// struct SiteProperties {
    ///     /// The site's position.
    ///     position: PositionVector,
    ///     /// The site's type.
    ///     site_type: SiteType,
    /// }
    ///
    /// impl Transform<SiteProperties> for BodyProperties {
    ///     fn transform(
    ///         &self,
    ///         site_properties: &SiteProperties,
    ///     ) -> SiteProperties {
    ///         SiteProperties {
    ///             position: self.position + site_properties.position,
    ///             ..*site_properties
    ///         }
    ///     }
    /// }
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([0.0, 0.0])),
    ///     SiteProperties::default(),
    /// ))?;
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([1.0, 0.0])),
    ///     SiteProperties::default(),
    /// ))?;
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([0.0, 1.0])),
    ///     SiteProperties::default(),
    /// ))?;
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([-1.0, 0.0])),
    ///     SiteProperties::default(),
    /// ))?;
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([0.0, -1.0])),
    ///     SiteProperties::default(),
    /// ))?;
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([1.0, 1.0])),
    ///     SiteProperties {
    ///         site_type: SiteType::A,
    ///         ..Default::default()
    ///     },
    /// ))?;
    /// microstate.add_body(Body::single_site(
    ///     Point::new(Cartesian::from([-1.0, -1.0])),
    ///     SiteProperties {
    ///         site_type: SiteType::A,
    ///         ..Default::default()
    ///     },
    /// ))?;
    ///
    /// let near_site_0 = KNearestSitesInBall::near_site(&microstate, 0, 1.5, 2);
    ///
    /// assert_eq!(
    ///     near_site_0
    ///         .iter_sites_filtered(|s| s.properties.site_type == SiteType::A)
    ///         .map(|s| s.site_tag)
    ///         .collect::<Vec<_>>(),
    ///     [5, 6],
    /// );
    ///
    /// let k_atic = KAtic { k: 4.0 };
    /// let psi_0_a = k_atic.psi_k(
    ///     near_site_0.point(),
    ///     near_site_0
    ///         .iter_sites_filtered(|s| s.properties.site_type == SiteType::A)
    ///         .map(|s| *s.properties.position()),
    /// );
    /// assert_relative_eq!(psi_0_a, Complex::new(-1.0, 0.0), epsilon = 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn iter_sites_filtered<F>(&self, mut predicate: F) -> impl Iterator<Item = &Site<S>>
    where
        F: FnMut(&Site<S>) -> bool,
    {
        let candidates = self.sites_in_ball.iter_sites();
        let mut nearest: Vec<_> = if self.k == 0 {
            Vec::new()
        } else {
            candidates
                .filter(|site| predicate(site))
                .map(|site| {
                    (
                        self.point().distance_squared(site.properties.position()),
                        site,
                    )
                })
                .collect()
        };
        nearest.sort_by(|(distance_a, site_a), (distance_b, site_b)| {
            distance_a
                .total_cmp(distance_b)
                .then_with(|| site_a.site_tag.cmp(&site_b.site_tag))
        });
        nearest.truncate(self.k);
        nearest.into_iter().map(|(_, site)| site)
    }

    /// Iterate over all matching site positions.
    ///
    /// # Example
    /// ```
    /// use approxim::assert_relative_eq;
    /// use num_complex::Complex;
    ///
    /// use hoomd_microstate::{Body, Microstate};
    /// use hoomd_order::{KAtic, KNearestSitesInBall};
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::new();
    /// microstate.add_body(Body::point(Cartesian::from([0.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([1.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([0.0, 1.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([-1.0, 0.0])))?;
    /// microstate.add_body(Body::point(Cartesian::from([0.0, -1.0])))?;
    ///
    /// let near_site_0 = KNearestSitesInBall::near_site(&microstate, 0, 1.5, 4);
    ///
    /// let k_atic = KAtic { k: 4.0 };
    /// let psi_0 = k_atic.psi_k(
    ///     near_site_0.point(),
    ///     near_site_0.iter_site_positions().copied(),
    /// );
    /// assert_relative_eq!(psi_0, Complex::new(1.0, 0.0), epsilon = 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn iter_site_positions(&self) -> impl Iterator<Item = &P> {
        self.iter_sites().map(|site| site.properties.position())
    }

    /// Iterate over matching site tags, nearest first.
    #[inline]
    pub fn iter_site_tags(&self) -> impl Iterator<Item = usize> {
        self.iter_sites().map(|site| site.site_tag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hoomd_geometry::shape::Rectangle;
    use hoomd_microstate::{Body, boundary::Periodic};
    use hoomd_vector::Cartesian;

    #[test]
    fn nearest_and_projections() -> anyhow::Result<()> {
        let mut microstate = Microstate::new();
        for x in [0.0, 3.0, -1.0, 1.0, 2.0, 4.0] {
            microstate.add_body(Body::point(Cartesian::from([x, 0.0])))?;
        }
        let query = KNearestSitesInBall::near_site(&microstate, 0, 4.0, 3);
        assert_eq!(query.point(), &Cartesian::from([0.0, 0.0]));
        assert_eq!(query.r(), 4.0);
        assert_eq!(query.k(), 3);
        let sites = query.iter_sites().collect::<Vec<_>>();
        assert_eq!(query.iter_site_tags().collect::<Vec<_>>(), [2, 3, 4]);
        assert_eq!(
            query.iter_site_positions().collect::<Vec<_>>(),
            sites
                .iter()
                .map(|site| site.properties.position())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            query.iter_site_tags().collect::<Vec<_>>(),
            sites.iter().map(|site| site.site_tag).collect::<Vec<_>>()
        );
        let all = KNearestSitesInBall::near_site(&microstate, 0, 4.0, usize::MAX);
        assert_eq!(all.iter_site_tags().collect::<Vec<_>>(), [2, 3, 4, 1]);
        Ok(())
    }

    #[test]
    fn filtering_precedes_selection() -> anyhow::Result<()> {
        let mut microstate = Microstate::new();
        for x in [0.0, 1.0, 2.0, 3.0, 4.0] {
            microstate.add_body(Body::point(Cartesian::from([x, 0.0])))?;
        }
        let query = KNearestSitesInBall::near_site(&microstate, 0, 5.0, 2);
        let visited = std::cell::RefCell::new(Vec::new());
        let filtered = query.iter_sites_filtered(|site| {
            visited.borrow_mut().push(site.site_tag);
            site.site_tag >= 3
        });
        // Selection and predicate evaluation occur at the method call.
        visited.borrow_mut().sort_unstable();
        assert_eq!(*visited.borrow(), [1, 2, 3, 4]);
        assert_eq!(
            filtered.map(|site| site.site_tag).collect::<Vec<_>>(),
            [3, 4]
        );
        assert_eq!(
            query.iter_sites_filtered(|site| site.site_tag == 4).count(),
            1
        );
        assert_eq!(query.iter_sites_filtered(|_| false).count(), 0);
        assert_eq!(
            query.iter_sites().filter(|site| site.site_tag >= 3).count(),
            0
        );
        Ok(())
    }

    #[test]
    fn zero_and_empty() -> anyhow::Result<()> {
        let mut microstate = Microstate::new();
        let empty =
            KNearestSitesInBall::near_point(&microstate, Cartesian::<2>::default(), 1.0, 2)?;
        assert_eq!(empty.iter_sites().count(), 0);
        microstate.add_body(Body::point(Cartesian::from([0.0, 0.0])))?;
        microstate.add_body(Body::point(Cartesian::from([0.5, 0.0])))?;
        let zero = KNearestSitesInBall::near_site(&microstate, 0, 1.0, 0);
        let mut calls = 0;
        assert_eq!(
            zero.iter_sites_filtered(|_| {
                calls += 1;
                true
            })
            .count(),
            0
        );
        assert_eq!(calls, 0);
        let isolated = KNearestSitesInBall::near_site(&microstate, 0, 0.25, 2);
        assert_eq!(isolated.iter_sites().count(), 0);
        Ok(())
    }

    #[test]
    fn near_point_and_periodic_boundary() -> anyhow::Result<()> {
        let boundary = Periodic::new(2.0, Rectangle::with_equal_edges(10.0.try_into()?))?;
        let mut microstate = Microstate::builder().boundary(boundary).try_build()?;
        for x in [4.5, -4.5, 3.0, 2.5] {
            microstate.add_body(Body::point(Cartesian::from([x, 0.0])))?;
        }
        let query = KNearestSitesInBall::near_site(&microstate, 0, 2.0, 3);
        assert_eq!(query.iter_site_tags().collect::<Vec<_>>(), [1, 2]);
        let positions = query.iter_site_positions().copied().collect::<Vec<_>>();
        approxim::assert_relative_eq!(positions[0][0], 5.5);
        approxim::assert_relative_eq!(positions[1][0], 3.0);
        let point = KNearestSitesInBall::near_point(&microstate, [4.5, 0.0].into(), 2.0, 2)?;
        assert_eq!(point.iter_site_tags().collect::<Vec<_>>(), [0, 1]);
        assert!(matches!(
            KNearestSitesInBall::near_point(&microstate, Cartesian::from([6.0, 0.0]), 2.0, 2),
            Err(Error::PointOutsideBoundary(_))
        ));
        Ok(())
    }

    #[test]
    #[should_panic(
        expected = "query r must be less than or equal to the boundary's maximum interaction range"
    )]
    fn radius_exceeds_interaction_range() {
        let boundary =
            Periodic::new(1.0, Rectangle::with_equal_edges(10.0.try_into().unwrap())).unwrap();
        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([Body::point(Cartesian::from([0.0, 0.0]))])
            .try_build()
            .unwrap();
        let query = KNearestSitesInBall::near_site(&microstate, 0, 2.0, 1);
        query.iter_sites().count();
    }
}

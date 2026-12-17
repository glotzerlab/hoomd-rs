// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `BondCutoff`.

use std::ops::AddAssign;

use hoomd_microstate::{
    Body, Microstate, Site, Transform,
    boundary::{GenerateMinimumImageCandidates, MaximumAllowableInteractionRange, Wrap},
    property::Position,
};
use hoomd_vector::{Metric, Outer, Wedge};
use serde::{Deserialize, Serialize};

use crate::{
    DeltaEnergyOne, DeltaEnergyRemove, MaximumInteractionRange, NetSiteForceAndVirial,
    NetSiteForceVirialAndTorque, SitePairEnergy, SitePairForceAndVirial,
    SitePairForceVirialAndTorque, TotalEnergy,
};

/// Short-ranged pairwise interactions between specific pairs of sites.
///
/// A [`BondCutoff`] with an evaluator that implements [`SitePairEnergy`] represents:
/// ```math
/// U_\mathrm{total} = \sum_{(i,j) \in \mathrm{bonds}} U\left(s_i, s_j \right) \left[ \left|\vec{r}_j - \vec{r}_i\right| \lt r_\mathrm{cut} \right]\left[b_i \ne b_j\right]
/// ```
/// where $`U(s_i, s_j)`$ is the potential computed by [`SitePairEnergy`],
/// $`s_i`$ is the full set of site properties for site i, $`\vec{r}_i`$ is
/// the position of site i, $`b_i`$ is the body tag that holds site *i*, and
/// $`\left[ \  \right]`$ denotes the Iverson bracket.
///
/// In other words, [`BondCutoff`] sums the energy for a given set of site pairs
/// that are separated by a distance less than the maximum interaction range `r_cut`
/// and belong to different bodies. The cutoff radius `r_cut` is the smaller of
/// the evaluator's [`MaximumInteractionRange`] and the boundary's maximum
/// allowable interaction range.
///
/// A [`BondCutoff`] with an evaluator that implements
/// [`SitePairForceAndVirial`] and/or [`SitePairForceVirialAndTorque`] represents:
/// ```math
/// \vec{F}_i = \sum_{(i,j) \in \mathrm{bonds}} \vec{F}\left(s_i, s_j \right) \left[ \left|\vec{r}_j - \vec{r}_i\right| \lt r_\mathrm{cut} \right]\left[b_i \ne b_j\right]
/// ```
/// ```math
/// \vec{\tau}_i = \sum_{(i,j) \in \mathrm{bonds}} \vec{\tau}\left(s_i, s_j \right) \left[ \left|\vec{r}_j - \vec{r}_i\right| \lt r_\mathrm{cut} \right]\left[b_i \ne b_j\right]
/// ```
/// where $`\vec{F}(s_i, s_j)`$ is the force computed by [`SitePairForceAndVirial`]
/// (or [`SitePairForceVirialAndTorque`]) and $`\vec{\tau}(s_i, s_j)`$ is the torque computed by
/// [`SitePairForceVirialAndTorque`].
///
/// A type that implements *both* [`SitePairEnergy`] and [`SitePairForceAndVirial`]
/// (or [`SitePairForceVirialAndTorque`]) *must* compute forces and torques that are
/// derivatives of the energy.
///
/// Use [`BondCutoff`] with [`Anisotropic`], [`Isotropic`], [`HardShape`], or
/// your own custom type that implements [`SitePairEnergy`], [`SitePairForceAndVirial`] and/or
/// [`SitePairForceVirialAndTorque`].
///
/// [`BondCutoff`] does not implement `DeltaEnergyInsert`. Bonds are
/// between pairs of site tags and a body that is not yet inserted
/// does not yet have tags assigned to its sites.
///
/// # Choosing `r_cut`
///
/// Typically, one does not think about applying a cutoff to bond potentials.
/// However, *hoomd-rs* requires a maximum interaction range to size the
/// checkerboard spaces in parallel Monte Carlo.
///
/// [`BondCutoff`] does not reference the spatial data structure or site ghosts
/// directly. It evaluates each bond between the minimum images of the two
/// sites, out to the boundary's maximum allowable interaction range.
/// [`BondCutoff`] clamps the evaluator's `r_cut` to the *current* boundary's
/// maximum allowable interaction range. Therefore, you can set `r_cut` to
/// [`f64::INFINITY`] with serial Monte Carlo (`Sweep`) and molecular dynamics
/// simulations. Each bond will then interact out to the largest distance
/// possible in the current boundary, even as constant pressure simulations,
/// `QuickCompress`, or any other method changes the box size. This prevents
/// bonds from breaking except in the most pathological cases, such as highly
/// stressed bonds in a high aspect ratio box. A bond that is stretched past
/// the boundary's maximum allowable interaction range contributes no energy
/// or force (it breaks).
///
/// Parallel Monte Carlo (`ParallelSweep`) simulations *require* that all
/// interactions go to zero past a finite cutoff. Larger cutoffs lead to reduced
/// parallelism, so you want to set the bond `r_cut` as small as possible.
/// To prevent bonds from breaking, add an infinite potential shoulder
/// to the potential.
///
/// ```
/// use hoomd_interaction::{
///     MaximumInteractionRange, SitePairEnergy,
///     pairwise::Isotropic,
///     univariate::{Boxcar, Harmonic},
/// };
/// use hoomd_vector::Cartesian;
///
/// #[derive(MaximumInteractionRange, SitePairEnergy)]
/// struct HarmonicWithShoulder {
///     harmonic: Isotropic<Harmonic>,
///     shoulder: Isotropic<Boxcar>,
/// }
///
/// const SHOULDER_START: f64 = 3.0;
/// const SHOULDER_WIDTH: f64 = 0.5;
///
/// let bond_evaluator = HarmonicWithShoulder {
///     harmonic: Isotropic {
///         r_cut: SHOULDER_START,
///         interaction: Harmonic { k: 300.0, r_0: 1.0 },
///     },
///     shoulder: Isotropic {
///         r_cut: SHOULDER_START + SHOULDER_WIDTH,
///         interaction: Boxcar {
///             epsilon: f64::INFINITY,
///             left: SHOULDER_START,
///             right: SHOULDER_START + SHOULDER_WIDTH,
///         },
///     },
/// };
/// ```
///
/// Then, limit the largest possible displacement of a bonded site to
/// `SHOULDER_WIDTH` to prevent it from breaking the bond in one trial move.
/// Tune translation moves with `limit_to` set to `SHOULDER_WIDTH` (or slightly
/// smaller). In 2D, (using `Angle` orientations) you can limit rotation moves
/// to a maximum angle. Choose the angle based on the largest distance from a
/// body center to a bonded site. In 3D (using `Versor` orientations), there
/// unfortunately isn't a fully robust solution. `Versor` trial moves are
/// sampled from a normal distribution and may be arbitrarily large even when
/// the rotation move sizes are limited. Consider serial execution for such
/// simulations as large radii bodies will limit the attainable parallelism
/// anyways. You may have success with very small (e.g. 0.02) rotation move
/// sizes, but do check in post processing to confirm that no bonds broke
/// during the simulation.
///
/// In any case, make sure you include the [`bond_interaction_range`]
/// when setting the body interaction range for `ParallelSweep`:
/// The most conservative body interaction range is twice the
/// maximum distance from any body's origin to one of its sites plus
/// the larger of the Hamiltonian's maximum interaction range and the
/// [`bond_interaction_range`].
///
/// # The bond topology
///
/// [`BondCutoff`] stores the bonds internally by site tag. Add new bonds with
/// [`add_bond`]. Remove individual bonds with [`remove_bond`] and all bonds
/// attached to a site with [`remove_all_site_bonds`].
///
/// You are responsible for keeping the microstate in sync. [`BondCutoff`]
/// has no way to know when sites are removed from a microstate. It will panic
/// when asked to compute energies/forces that involve tags that are missing.
/// Be aware that removing one body and adding another will reuse existing
/// site tags which could lead to unexpected bonds.
///
/// [`Anisotropic`]: crate::pairwise::Anisotropic
/// [`Isotropic`]: crate::pairwise::Isotropic
/// [`HardShape`]: crate::pairwise::HardShape
/// [`add_bond`]: Self::add_bond
/// [`bond_interaction_range`]: Self::bond_interaction_range
/// [`remove_bond`]: Self::remove_bond
/// [`remove_all_site_bonds`]: Self::remove_all_site_bonds
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BondCutoff<E> {
    /// Evaluate the interaction between two bonded sites.
    evaluator: E,

    /// Sorted bonded site tags indexed by site tag.
    ///
    /// Stores both a,b and b,a.
    bonded_site_tags: Vec<Vec<usize>>,
}

impl<E> BondCutoff<E> {
    /// Construct a new cutoff bond interaction.
    ///
    /// [`BondCutoff`] will apply the given `evaluator` to all bonded sites.
    /// There are no bonded sites after construction. See [`add_bond`].
    ///
    /// [`add_bond`]: Self::add_bond
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::{
    ///     BondCutoff, pairwise::Isotropic, univariate::Harmonic,
    /// };
    ///
    /// let spring = Isotropic {
    ///     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    ///     r_cut: 4.0,
    /// };
    /// let mut bonds = BondCutoff::new(spring);
    /// assert!(bonds.add_bond(0, 1));
    /// ```
    #[inline]
    #[must_use]
    pub const fn new(evaluator: E) -> Self {
        Self {
            evaluator,
            bonded_site_tags: Vec::new(),
        }
    }

    /// Access the evaluator.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let bonds = BondCutoff::new(spring);
    /// assert_eq!(bonds.evaluator().interaction.k, 300.0);
    /// ```
    #[inline]
    pub const fn evaluator(&self) -> &E {
        &self.evaluator
    }

    /// Access the evaluator.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// bonds.evaluator_mut().interaction.k = 600.0;
    /// assert_eq!(bonds.evaluator().interaction.k, 600.0);
    /// ```
    #[inline]
    pub const fn evaluator_mut(&mut self) -> &mut E {
        &mut self.evaluator
    }

    /// The largest distance between two bonded sites where the bond interaction may be non-zero.
    ///
    /// [`BondCutoff`] reports a 0 [`MaximumInteractionRange`] because
    /// it does not perform spatial lookups or use ghost sites. Use
    /// `bond_interaction_range` to get the evaluator's maximum interaction
    /// range, e.g. when choosing the body interaction range for
    /// `ParallelSweep`. In periodic boundaries, the effective range is at most
    /// the boundary's maximum allowable interaction range.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::MaximumInteractionRange;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let bonds = BondCutoff::new(spring);
    /// assert_eq!(bonds.bond_interaction_range(), 4.0);
    /// assert_eq!(bonds.maximum_interaction_range(), 0.0);
    /// ```
    #[inline]
    pub fn bond_interaction_range(&self) -> f64
    where
        E: MaximumInteractionRange,
    {
        self.evaluator.maximum_interaction_range()
    }

    /// Add a new bond.
    ///
    /// Add a bond between sites with tags `a` and `b`. Returns `false` when there is
    /// already a bond between `a` and `b` or when `a == b`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// assert!(bonds.add_bond(0, 1));
    /// assert!(!bonds.add_bond(1, 0));
    /// assert!(!bonds.add_bond(2, 2));
    /// ```
    #[inline]
    pub fn add_bond(&mut self, a: usize, b: usize) -> bool {
        if a == b {
            return false;
        }

        let max_tag = a.max(b);
        if max_tag >= self.bonded_site_tags.len() {
            self.bonded_site_tags.resize_with(max_tag + 1, Vec::new);
        }

        let Err(index_a) = self.bonded_site_tags[a].binary_search(&b) else {
            return false;
        };
        let index_b =
            self.bonded_site_tags[b].partition_point(|&bonded_site_tag| bonded_site_tag < a);
        self.bonded_site_tags[a].insert(index_a, b);
        self.bonded_site_tags[b].insert(index_b, a);
        true
    }

    /// Remove a bond.
    ///
    /// Remove the bond between sites with tags `a` and `b`. Returns `false` when
    /// there is no such bond.
    ///
    /// See also: [`remove_all_site_bonds`].
    ///
    /// [`remove_all_site_bonds`]: Self::remove_all_site_bonds
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// bonds.add_bond(0, 1);
    /// assert!(bonds.remove_bond(1, 0));
    /// assert!(!bonds.remove_bond(0, 1));
    /// ```
    #[inline]
    #[expect(clippy::missing_panics_doc, reason = "the panic will never occur")]
    pub fn remove_bond(&mut self, a: usize, b: usize) -> bool {
        if !self.remove_bonded_site_tag(a, b) {
            return false;
        }
        assert!(
            self.remove_bonded_site_tag(b, a),
            "bond entries should be reciprocal"
        );
        true
    }

    /// Remove all bonds that connect to a given site.
    ///
    /// Remove all bonds with `a` as a member `(a,b)`. Return the number of
    /// bonds removed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// bonds.add_bond(0, 1);
    /// assert_eq!(bonds.remove_all_site_bonds(0), 1);
    /// assert_eq!(bonds.remove_all_site_bonds(1), 0);
    /// ```
    #[inline]
    #[expect(clippy::missing_panics_doc, reason = "the panic will never occur")]
    pub fn remove_all_site_bonds(&mut self, a: usize) -> usize {
        let Some(bonded_site_tags) = self.bonded_site_tags.get_mut(a) else {
            return 0;
        };
        let bonded_site_tags = std::mem::take(bonded_site_tags);
        for &bonded_site_tag in &bonded_site_tags {
            assert!(
                self.remove_bonded_site_tag(bonded_site_tag, a),
                "bond entries should be reciprocal"
            );
        }
        bonded_site_tags.len()
    }

    /// Iterate over each bond once, in lexicographic order with the smaller site tag first.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// bonds.add_bond(1, 0);
    /// assert!(bonds.iter_bonds().eq([(0, 1)]));
    /// ```
    #[inline]
    pub fn iter_bonds(&self) -> impl Iterator<Item = (usize, usize)> {
        self.unique_bonded_site_tags()
            .flat_map(|(a, tags)| tags.iter().map(move |&b| (a, b)))
    }

    /// Group bonds by their smaller endpoint.
    fn unique_bonded_site_tags(&self) -> impl Iterator<Item = (usize, &[usize])> {
        self.bonded_site_tags
            .iter()
            .enumerate()
            .filter_map(|(a, tags)| {
                let tags = &tags[tags.partition_point(|&b| b <= a)..];
                (!tags.is_empty()).then_some((a, tags))
            })
    }

    /// Evaluate the bond energy between any two sites.
    ///
    /// `bond_energy` evaluates the bond energy between two site tags:
    /// ```math
    /// U\left(s_a, s_b \right) \left[ \left|\vec{r}_b - \vec{r}_a\right| \lt r_\mathrm{cut} \right]\left[b_a \ne b_b\right]
    /// ```
    /// even when the bond `(a, b)` has not been added.
    ///
    /// # Panics
    ///
    /// Panics when `a` or `b` are not valid site tags in `microstate`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// assert_eq!(bonds.bond_energy(&state, 0, 1), 37.5);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    pub fn bond_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        a: usize,
        b: usize,
    ) -> f64
    where
        E: SitePairEnergy<S> + MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    {
        self.inter_body_bond_energy_one(
            microstate.boundary(),
            microstate
                .site_with_tag(a)
                .expect("site tag should be present in the microstate"),
            microstate
                .site_with_tag(b)
                .expect("site tag should be present in the microstate"),
            E::site_pair_energy,
        )
    }

    /// Iterate over the bonded sites on other bodies.
    #[inline(always)]
    fn bonded_sites_on_other_bodies<'a, B, S, X, C>(
        &'a self,
        microstate: &'a Microstate<B, S, X, C>,
        site: &Site<S>,
    ) -> impl Iterator<Item = &'a Site<S>> {
        let body_tag = site.body_tag;
        self.bonded_site_tags
            .get(site.site_tag)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|&tag| {
                microstate
                    .site_with_tag(tag)
                    .expect("site tag should be present in the microstate")
            })
            .filter(move |bonded_site| bonded_site.body_tag != body_tag)
    }

    /// Helper to evaluate inter-body bond energies.
    #[inline(always)]
    fn inter_body_bond_energy_one<P, S, C>(
        &self,
        boundary: &C,
        site_a: &Site<S>,
        site_b: &Site<S>,
        energy: impl Fn(&E, &S, &S) -> f64,
    ) -> f64
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    {
        if site_a.body_tag == site_b.body_tag {
            return 0.0;
        }
        self.evaluate_pair(boundary, &site_a.properties, &site_b.properties, energy)
            .unwrap_or(0.0)
    }

    /// Sum the energy of all bonds connected to a site.
    #[inline(always)]
    fn site_bond_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site: &Site<S>,
        energy: impl Fn(&E, &S, &S) -> f64,
    ) -> f64
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    {
        let mut total = 0.0;
        for bonded_site in self.bonded_sites_on_other_bodies(microstate, site) {
            let Some(contribution) = self.evaluate_pair(
                microstate.boundary(),
                &site.properties,
                &bonded_site.properties,
                &energy,
            ) else {
                continue;
            };
            if contribution == f64::INFINITY {
                return contribution;
            }
            total += contribution;
        }
        total
    }

    /// Compute the bond energy sum over all sites in an initial body.
    #[inline(always)]
    fn initial_body_bond_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> f64
    where
        E: SitePairEnergy<S> + MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    {
        if E::is_only_infinite_or_zero() {
            return 0.0;
        }

        let mut total = 0.0;
        for site in microstate.iter_body_sites(body_index) {
            let contribution = self.site_bond_energy(microstate, site, E::site_pair_energy_initial);
            if contribution == f64::INFINITY {
                return contribution;
            }
            total += contribution;
        }
        total
    }

    /// Compute the total bond energy in a microstate.
    #[inline(always)]
    fn microstate_bond_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        energy: impl Fn(&E, &S, &S) -> f64,
    ) -> f64
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    {
        let mut total = 0.0;
        for (a, unique_bonded_tags) in self.unique_bonded_site_tags() {
            let first = microstate
                .site_with_tag(a)
                .expect("site tag should be present in the microstate");
            for &b in unique_bonded_tags {
                let contribution = self.inter_body_bond_energy_one(
                    microstate.boundary(),
                    first,
                    microstate
                        .site_with_tag(b)
                        .expect("site tag should be present in the microstate"),
                    &energy,
                );
                if contribution == f64::INFINITY {
                    return contribution;
                }
                total += contribution;
            }
        }
        total
    }

    /// Helper that evaluates the energy or force on a pair.
    ///
    /// Handles periodic boundary conditions by choosing the minimum image.
    /// Returns `None` when the separation is at or beyond the cutoff. The
    /// cutoff is the evaluator's maximum interaction range clamped to the
    /// boundary's maximum allowable interaction range.
    /// `first` must be a site inside the microstate's boundary.
    fn evaluate_pair<P, S, C, T>(
        &self,
        boundary: &C,
        first: &S,
        second: &S,
        evaluate: impl FnOnce(&E, &S, &S) -> T,
    ) -> Option<T>
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    {
        // The minimum image candidates are only valid within the boundary's
        // maximum allowable interaction range.
        let cutoff = self
            .evaluator
            .maximum_interaction_range()
            .min(boundary.maximum_allowable_interaction_range());

        let mut closest_distance_squared = first.position().distance_squared(second.position());
        let cutoff_squared = cutoff.powi(2);
        if closest_distance_squared < cutoff_squared {
            return Some(evaluate(&self.evaluator, first, second));
        }

        let candidates = boundary.generate_minimum_image_candidates(second);
        let mut closest_site = second;
        for candidate in &candidates {
            let distance = first.position().distance_squared(candidate.position());
            if distance < closest_distance_squared {
                closest_distance_squared = distance;
                closest_site = candidate;
            }
        }
        (closest_distance_squared < cutoff_squared)
            .then(|| evaluate(&self.evaluator, first, closest_site))
    }

    /// Helper that removes one bonded site tag from a sorted list.
    ///
    /// Return `false` when the bonded site tag is not present.
    fn remove_bonded_site_tag(&mut self, site_tag: usize, bonded_site_tag: usize) -> bool {
        let Some(bonded_site_tags) = self.bonded_site_tags.get_mut(site_tag) else {
            return false;
        };
        let Ok(index) = bonded_site_tags.binary_search(&bonded_site_tag) else {
            return false;
        };
        bonded_site_tags.remove(index);
        true
    }
}

impl<E: MaximumInteractionRange> MaximumInteractionRange for BondCutoff<E> {
    /// The maximum interaction range for `BondCutoff` is always 0 because it
    /// does not use ghost sites directly.
    ///
    /// `BondCutoff` clamps the maximum interaction range of the underlying
    /// evaluator (see [`bond_interaction_range`]) to the boundary's maximum
    /// allowable interaction range.
    ///
    /// [`bond_interaction_range`]: Self::bond_interaction_range
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::MaximumInteractionRange;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let bonds = BondCutoff::new(spring);
    /// assert_eq!(bonds.maximum_interaction_range(), 0.0);
    /// ```
    #[inline]
    fn maximum_interaction_range(&self) -> f64 {
        0.0
    }
}

impl<P, B, S, X, C, E> TotalEnergy<Microstate<B, S, X, C>> for BondCutoff<E>
where
    E: SitePairEnergy<S> + MaximumInteractionRange,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
{
    /// Compute the total energy of the microstate contributed by bonded pairs of sites.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::TotalEnergy;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// bonds.add_bond(0, 1);
    /// assert_eq!(bonds.total_energy(&state), 37.5);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    fn total_energy(&self, microstate: &Microstate<B, S, X, C>) -> f64 {
        self.microstate_bond_energy(microstate, E::site_pair_energy)
    }

    /// Compute the difference in energy between two microstates.
    ///
    /// Returns $` E_\mathrm{final} - E_\mathrm{initial} `$.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::TotalEnergy;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// bonds.add_bond(0, 1);
    /// let mut stretched = state.clone();
    /// stretched.update_body_properties(1, hoomd_microstate::property::Point::new([1.75, 0.0].into()))?;
    /// assert_eq!(bonds.delta_energy_total(&state, &stretched), 46.875);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    fn delta_energy_total(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        final_microstate: &Microstate<B, S, X, C>,
    ) -> f64 {
        let final_energy = self.total_energy(final_microstate);
        if final_energy == f64::INFINITY || E::is_only_infinite_or_zero() {
            return final_energy;
        }
        final_energy - self.microstate_bond_energy(initial_microstate, E::site_pair_energy_initial)
    }
}

impl<P, B, S, X, C, E> DeltaEnergyOne<B, S, X, C> for BondCutoff<E>
where
    E: SitePairEnergy<S> + MaximumInteractionRange,
    B: Transform<S>,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange + Wrap<B> + Wrap<S>,
{
    /// Evaluate the change in energy contributed by `BondCutoff` when one body is updated.
    ///
    /// `delta_energy_one` matches the sites in the initial and trial bodies by index
    /// to determine the site tags in the trial.
    ///
    /// # Panics
    ///
    /// Panics when the number of sites changes in the trial move.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::DeltaEnergyOne;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// bonds.add_bond(0, 1);
    /// let trial = Body::point(Cartesian::from([1.75, 0.0]));
    /// assert_eq!(bonds.delta_energy_one(&state, 1, &trial), 46.875);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    fn delta_energy_one(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        body_index: usize,
        final_body: &Body<B, S>,
    ) -> f64 {
        assert_eq!(
            initial_microstate.bodies()[body_index].item.sites.len(),
            final_body.sites.len(),
            "the number of sites in the body must remain constant"
        );

        let boundary = initial_microstate.boundary();
        let mut final_energy = 0.0;

        // The incoming final_body does not have tags attached. Match the
        // initial and final body sites in index order to match the tags.
        for (initial_site, local_trial_site) in initial_microstate
            .iter_body_sites(body_index)
            .zip(&final_body.sites)
        {
            let Ok(site_i_properties) =
                boundary.wrap(final_body.properties.transform(local_trial_site))
            else {
                return f64::INFINITY;
            };
            let trial_site_i = Site {
                site_tag: initial_site.site_tag,
                body_tag: initial_site.body_tag,
                properties: site_i_properties,
            };
            let contribution =
                self.site_bond_energy(initial_microstate, &trial_site_i, E::site_pair_energy);
            if contribution == f64::INFINITY {
                return contribution;
            }
            final_energy += contribution;
        }
        final_energy - self.initial_body_bond_energy(initial_microstate, body_index)
    }
}

impl<P, B, S, X, C, E> DeltaEnergyRemove<B, S, X, C> for BondCutoff<E>
where
    E: SitePairEnergy<S> + MaximumInteractionRange,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
{
    /// Evaluate the change in energy contributed by `BondCutoff` when one body is removed.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::DeltaEnergyRemove;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// bonds.add_bond(0, 1);
    /// assert_eq!(bonds.delta_energy_remove(&state, 1), -37.5);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    fn delta_energy_remove(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> f64 {
        -self.initial_body_bond_energy(initial_microstate, body_index)
    }
}

impl<P, B, S, X, C, E, V> NetSiteForceAndVirial<B, S, X, C> for BondCutoff<E>
where
    E: MaximumInteractionRange + SitePairForceAndVirial<S, Force = V>,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    V: Outer + Default + AddAssign,
    V::Tensor: Default + AddAssign,
{
    type Force = V;

    /// Compute the net force and virial on a given site.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::NetSiteForceAndVirial;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// bonds.add_bond(0, 1);
    /// let (force, virial) = bonds.net_site_force_and_virial(&state, 0);
    /// assert_eq!(force, Cartesian::from([150.0, 0.0]));
    /// assert_eq!(virial[(0, 0)], -112.5);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    fn net_site_force_and_virial(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site_index: usize,
    ) -> (V, V::Tensor) {
        let site = &microstate.sites()[site_index];
        let mut force = V::default();
        let mut virial = V::Tensor::default();
        for bonded_site in self.bonded_sites_on_other_bodies(microstate, site) {
            let Some((bond_force, bond_virial)) = self.evaluate_pair(
                microstate.boundary(),
                &site.properties,
                &bonded_site.properties,
                E::site_pair_force_and_virial,
            ) else {
                continue;
            };
            force += bond_force;
            virial += bond_virial;
        }
        (force, virial)
    }
}

impl<P, B, S, X, C, E, V> NetSiteForceVirialAndTorque<B, S, X, C> for BondCutoff<E>
where
    E: MaximumInteractionRange + SitePairForceVirialAndTorque<S, Force = V>,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S> + MaximumAllowableInteractionRange,
    V: Outer + Wedge + Default + AddAssign,
    V::Tensor: Default + AddAssign,
    V::Bivector: Default + AddAssign,
{
    type Force = V;

    /// Compute the net force, virial, and torque on a given site.
    ///
    /// # Examples
    ///
    /// ```
    /// use hoomd_interaction::NetSiteForceVirialAndTorque;
    /// # use hoomd_interaction::{BondCutoff, pairwise::Isotropic, univariate::Harmonic};
    /// # let spring = Isotropic {
    /// #     interaction: Harmonic { k: 300.0, r_0: 1.0 },
    /// #     r_cut: 4.0,
    /// # };
    /// # let mut bonds = BondCutoff::new(spring);
    /// use hoomd_microstate::{Body, Microstate, boundary::Open};
    /// use hoomd_vector::Cartesian;
    ///
    /// let state = Microstate::builder()
    ///     .boundary(Open)
    ///     .bodies([
    ///         Body::point(Cartesian::from([0.0, 0.0])),
    ///         Body::point(Cartesian::from([1.5, 0.0])),
    ///     ])
    ///     .try_build()?;
    /// bonds.add_bond(0, 1);
    /// let (force, virial, torque) = bonds.net_site_force_virial_and_torque(&state, 0);
    /// assert_eq!(force, Cartesian::from([150.0, 0.0]));
    /// assert_eq!(virial[(0, 0)], -112.5);
    /// assert_eq!(torque, 0.0);
    /// # Ok::<(), hoomd_microstate::Error>(())
    /// ```
    #[inline]
    fn net_site_force_virial_and_torque(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site_index: usize,
    ) -> (V, V::Tensor, V::Bivector) {
        let site = &microstate.sites()[site_index];
        let mut force = V::default();
        let mut virial = V::Tensor::default();
        let mut torque = V::Bivector::default();
        for bonded_site in self.bonded_sites_on_other_bodies(microstate, site) {
            let Some((bond_force, bond_virial, bond_torque)) = self.evaluate_pair(
                microstate.boundary(),
                &site.properties,
                &bonded_site.properties,
                E::site_pair_force_virial_and_torque,
            ) else {
                continue;
            };
            force += bond_force;
            virial += bond_virial;
            torque += bond_torque;
        }
        (force, virial, torque)
    }
}

#[cfg(test)]
mod tests {
    use approxim::assert_relative_eq;
    use hoomd_geometry::{
        Scale,
        shape::{Rectangle, Rhomboid},
    };
    use hoomd_linear_algebra::matrix::Matrix;
    use hoomd_microstate::{
        boundary::{Closed, GenerateGhosts, Periodic},
        property::Point,
    };
    use hoomd_vector::{Cartesian, InnerProduct};

    use super::*;
    use crate::pairwise::Isotropic;

    type Point2 = Point<Cartesian<2>>;

    struct TestEvaluator;

    impl MaximumInteractionRange for TestEvaluator {
        fn maximum_interaction_range(&self) -> f64 {
            2.0
        }
    }

    impl SitePairEnergy<Point2> for TestEvaluator {
        fn site_pair_energy(&self, site_properties_i: &Point2, site_properties_j: &Point2) -> f64 {
            self.displacement(site_properties_i, site_properties_j)
                .norm_squared()
        }
    }

    impl TestEvaluator {
        fn displacement(&self, first: &Point2, second: &Point2) -> Cartesian<2> {
            let displacement = second.position - first.position;
            assert!(displacement.norm_squared() < self.maximum_interaction_range().powi(2));
            displacement
        }
    }

    impl SitePairForceAndVirial<Point2> for TestEvaluator {
        type Force = Cartesian<2>;

        fn site_pair_force_and_virial(
            &self,
            site_properties_i: &Point2,
            site_properties_j: &Point2,
        ) -> (Self::Force, <Self::Force as Outer>::Tensor) {
            let force = self.displacement(site_properties_i, site_properties_j);
            (force, force.outer(&force))
        }
    }

    impl SitePairForceVirialAndTorque<Point2> for TestEvaluator {
        type Force = Cartesian<2>;

        fn site_pair_force_virial_and_torque(
            &self,
            site_properties_i: &Point2,
            site_properties_j: &Point2,
        ) -> (Self::Force, <Self::Force as Outer>::Tensor, f64) {
            let (force, virial) =
                self.site_pair_force_and_virial(site_properties_i, site_properties_j);
            (force, virial, site_properties_i.position.wedge(&force))
        }
    }

    #[test]
    fn rectangular_periodic_bond() -> anyhow::Result<()> {
        let boundary = Periodic::new(0.0, Rectangle::with_equal_edges(10.0.try_into()?))?;
        check_periodic_bond(&boundary, [-4.5, 1.0].into(), [10.0, 0.0].into(), 0)
    }

    #[test]
    fn tilted_periodic_bond() -> anyhow::Result<()> {
        let boundary = Periodic::new(
            0.0,
            Rhomboid {
                extents: [8.0.try_into()?, 8.0.try_into()?],
                xy: 0.5,
            },
        )?;
        check_periodic_bond(&boundary, [-1.5, -3.5].into(), [4.0, 8.0].into(), 1)
    }

    fn check_periodic_bond<C>(
        boundary: &C,
        first_position: Cartesian<2>,
        image_shift: Cartesian<2>,
        axis: usize,
    ) -> anyhow::Result<()>
    where
        C: Clone
            + Wrap<Point2>
            + GenerateGhosts<Point2>
            + GenerateMinimumImageCandidates<Point2>
            + MaximumAllowableInteractionRange,
    {
        let mut bonds = BondCutoff::new(TestEvaluator);
        assert!(bonds.add_bond(0, 1));
        let evaluator = bonds.evaluator();

        for separation in [1.0, 2.0, 3.0] {
            let mut second_image = first_position;
            second_image[axis] -= separation;
            let second_position = second_image + image_shift;
            let microstate = Microstate::builder()
                .boundary(boundary.clone())
                .bodies([
                    Body::point(first_position),
                    Body::point(second_position),
                    Body::point(Cartesian::default()),
                ])
                .try_build()?;
            assert_eq!(microstate.ghosts(), []);
            if separation >= bonds.evaluator.maximum_interaction_range() {
                assert_eq!(bonds.bond_energy(&microstate, 0, 1), 0.0);
                assert_eq!(bonds.total_energy(&microstate), 0.0);
                for site_index in [0, 1] {
                    assert_eq!(
                        bonds.net_site_force_and_virial(&microstate, site_index),
                        (Cartesian::default(), Matrix::default())
                    );
                    assert_eq!(
                        bonds.net_site_force_virial_and_torque(&microstate, site_index),
                        (Cartesian::default(), Matrix::default(), 0.0)
                    );
                }
                continue;
            }
            assert_eq!(
                bonds.total_energy(&microstate),
                evaluator.site_pair_energy(&Point::new(first_position), &Point::new(second_image))
            );

            let first_image = first_position + image_shift;
            for (site_index, position, bonded_image) in [
                (0, first_position, second_image),
                (1, second_position, first_image),
            ] {
                let point = Point::new(position);
                let image = Point::new(bonded_image);
                assert_eq!(
                    bonds.net_site_force_and_virial(&microstate, site_index),
                    evaluator.site_pair_force_and_virial(&point, &image)
                );
                assert_eq!(
                    bonds.net_site_force_virial_and_torque(&microstate, site_index),
                    evaluator.site_pair_force_virial_and_torque(&point, &image)
                );
            }
            assert_eq!(
                bonds.net_site_force_and_virial(&microstate, 2),
                (Cartesian::default(), Matrix::default())
            );
            assert_eq!(
                bonds.net_site_force_virial_and_torque(&microstate, 2),
                (Cartesian::default(), Matrix::default(), 0.0)
            );
        }
        Ok(())
    }

    #[test]
    fn site_outside() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Closed(Rectangle::with_equal_edges(10.0.try_into()?)))
            .bodies([
                Body::point(Cartesian::from([0.0, 0.0])),
                Body::point(Cartesian::from([1.0, 0.0])),
            ])
            .try_build()?;
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut: 2.0,
        });
        assert!(bonds.add_bond(0, 1));
        let mut trial = microstate.bodies()[0].item.clone();
        trial.sites[0].position = [6.0, 0.0].into();
        assert_eq!(
            bonds.delta_energy_one(&microstate, 0, &trial),
            f64::INFINITY
        );
        Ok(())
    }

    #[test]
    #[should_panic(expected = "the number of sites in the body must remain constant")]
    fn delta_energy_one_requires_matching_site_counts() {
        let mut trial = Body::point(Cartesian::from([0.0, 0.0]));
        let microstate = Microstate::builder()
            .bodies([trial.clone()])
            .try_build()
            .expect("the initial body should be valid");
        trial.sites.clear();
        let bonds = BondCutoff::new(TestEvaluator);
        let _ = bonds.delta_energy_one(&microstate, 0, &trial);
    }

    #[test]
    fn delta_energy_one_vs_total_energy() -> anyhow::Result<()> {
        let neighbor = Body::point(Cartesian::from([4.0, 0.0]));
        let initial_body = Body {
            properties: Point::new(Cartesian::from([0.0, 0.0])),
            sites: vec![
                Point::new(Cartesian::from([0.0, 0.0])),
                Point::new(Cartesian::from([1.0, 0.0])),
            ],
        };
        let mut trial = initial_body.clone();
        trial.properties.position = [1.0, 0.0].into();
        trial.sites[1].position = [2.0, 0.0].into();
        let mut initial = Microstate::builder()
            .bodies([initial_body, neighbor.clone()])
            .try_build()?;
        let moved = Microstate::builder()
            .bodies([trial.clone(), neighbor])
            .try_build()?;
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut: 10.0,
        });
        assert_eq!(bonds.bond_energy(&initial, 0, 1), 0.0);
        assert!(bonds.add_bond(0, 1));
        assert!(bonds.add_bond(0, 2));
        assert!(bonds.add_bond(1, 2));
        let initial_energy = bonds.total_energy(&initial);
        let moved_energy = bonds.total_energy(&moved);
        assert_eq!(initial_energy, 7.0);
        assert_eq!(moved_energy, 4.0);
        assert_eq!(
            bonds.delta_energy_one(&initial, 0, &trial),
            moved_energy - initial_energy
        );
        assert_eq!(
            bonds.delta_energy_total(&initial, &moved),
            moved_energy - initial_energy
        );
        let remove_delta = bonds.delta_energy_remove(&initial, 0);
        assert!(bonds.iter_bonds().eq([(0, 1), (0, 2), (1, 2)]));
        assert_eq!(bonds.remove_all_site_bonds(0), 2);
        assert!(bonds.iter_bonds().eq([(1, 2)]));
        assert_eq!(bonds.remove_all_site_bonds(1), 1);
        initial.remove_body(0);
        assert_eq!(remove_delta, bonds.total_energy(&initial) - initial_energy);
        Ok(())
    }

    #[test]
    fn delta_energy_one_periodic() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Periodic::new(
                0.0,
                Rectangle::with_equal_edges(10.0.try_into()?),
            )?)
            .bodies([
                Body::point(Cartesian::from([4.5, 0.0])),
                Body::point(Cartesian::from([-4.5, 0.0])),
            ])
            .try_build()?;
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut: 2.0,
        });
        assert!(bonds.add_bond(0, 1));
        assert_relative_eq!(bonds.total_energy(&microstate), 1.0);

        // Stay inside the boundary while keeping the bond across the periodic
        // edge, cross the periodic edge (the trial must be wrapped), and stretch
        // the bond past the cutoff.
        for (trial_x, expected_delta) in [(4.0, 0.5), (5.3, -0.8), (3.0, -1.0)] {
            let trial = Body::point(Cartesian::from([trial_x, 0.0]));
            let delta = bonds.delta_energy_one(&microstate, 0, &trial);
            assert_relative_eq!(delta, expected_delta, epsilon = 1e-12);

            let mut moved = microstate.clone();
            moved.update_body_properties(0, trial.properties)?;
            assert_relative_eq!(
                delta,
                bonds.total_energy(&moved) - bonds.total_energy(&microstate),
                epsilon = 1e-12
            );
        }
        Ok(())
    }

    #[test]
    fn net_force_sums_multiple_bonds() -> anyhow::Result<()> {
        let two_site_body = Body {
            properties: Point::new(Cartesian::from([0.0, 0.0])),
            sites: vec![
                Point::new(Cartesian::from([0.0, 0.0])),
                Point::new(Cartesian::from([0.5, 0.5])),
            ],
        };
        let microstate = Microstate::builder()
            .bodies([
                two_site_body,
                Body::point(Cartesian::from([1.0, 0.0])),
                Body::point(Cartesian::from([0.0, -1.5])),
                Body::point(Cartesian::from([3.0, 0.0])),
            ])
            .try_build()?;
        let mut bonds = BondCutoff::new(TestEvaluator);
        // (0, 1) is within one body, (0, 4) is beyond the cutoff. Neither
        // contributes. `TestEvaluator` panics if it is evaluated past the cutoff.
        for b in 1..=4 {
            assert!(bonds.add_bond(0, b));
        }
        let evaluator = bonds.evaluator();
        let site = |tag| {
            microstate
                .site_with_tag(tag)
                .expect("tag should be present")
                .properties
        };

        let site_index = microstate.site_indices()[0].expect("tag 0 should be present");
        let (force_2, virial_2, torque_2) =
            evaluator.site_pair_force_virial_and_torque(&site(0), &site(2));
        let (force_3, virial_3, torque_3) =
            evaluator.site_pair_force_virial_and_torque(&site(0), &site(3));
        let expected_force = Cartesian::default() + force_2 + force_3;
        let mut expected_virial = Matrix::default();
        expected_virial += virial_2;
        expected_virial += virial_3;
        let expected_torque = 0.0 + torque_2 + torque_3;

        assert_eq!(force_2, Cartesian::from([1.0, 0.0]));
        assert_eq!(force_3, Cartesian::from([0.0, -1.5]));
        assert_eq!(
            bonds.net_site_force_and_virial(&microstate, site_index),
            (expected_force, expected_virial)
        );
        assert_eq!(
            bonds.net_site_force_virial_and_torque(&microstate, site_index),
            (expected_force, expected_virial, expected_torque)
        );

        let intra_body_index = microstate.site_indices()[1].expect("tag 1 should be present");
        assert_eq!(
            bonds.net_site_force_and_virial(&microstate, intra_body_index),
            (Cartesian::default(), Matrix::default())
        );

        assert_eq!(bonds.total_energy(&microstate), 3.25);
        Ok(())
    }

    #[test]
    fn bonds_follow_tags() -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .bodies([0.0, 2.0, 5.0].map(|x| Body::point(Cartesian::from([x, 0.0]))))
            .try_build()?;
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut: 10.0,
        });
        assert!(bonds.add_bond(0, 2));
        assert!(bonds.add_bond(1, 2));
        assert_eq!(bonds.total_energy(&microstate), 8.0);
        assert_eq!(bonds.remove_all_site_bonds(0), 1);
        microstate.remove_body(0);
        assert_eq!(microstate.site_indices()[2], Some(0));
        assert_eq!(bonds.bond_energy(&microstate, 1, 2), 3.0);
        assert_eq!(bonds.total_energy(&microstate), 3.0);

        assert_eq!(
            microstate.add_body(Body::point(Cartesian::from([1.0, 0.0])))?,
            0
        );
        assert_eq!(microstate.sites().last().unwrap().site_tag, 0);
        assert_eq!(bonds.total_energy(&microstate), 3.0);
        assert!(bonds.add_bond(0, 2));
        assert_eq!(bonds.total_energy(&microstate), 7.0);
        Ok(())
    }

    #[test]
    fn bond_energy_periodic() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Periodic::new(
                0.0,
                Rectangle::with_equal_edges(10.0.try_into()?),
            )?)
            .bodies([
                Body::point(Cartesian::from([-4.5, 0.0])),
                Body::point(Cartesian::from([4.5, 0.0])),
                Body::point(Cartesian::from([-2.5, 0.0])),
                Body::point(Cartesian::from([0.0, 0.0])),
            ])
            .try_build()?;
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut: 2.0,
        });
        assert_eq!(microstate.ghosts(), []);
        assert_eq!(bonds.bond_energy(&microstate, 0, 1), 1.0);
        assert!(bonds.add_bond(0, 1));
        assert_eq!(bonds.bond_energy(&microstate, 1, 0), 1.0);
        assert_eq!(bonds.bond_energy(&microstate, 0, 2), 0.0);
        assert_eq!(bonds.bond_energy(&microstate, 0, 3), 0.0);
        assert_eq!(bonds.bond_energy(&microstate, 0, 0), 0.0);
        Ok(())
    }

    #[test]
    fn periodic_bond_at_range_limit() {
        assert_eq!(periodic_bond_energy_with_cutoff(5.0).unwrap(), 4.0);
    }

    #[test]
    fn periodic_bond_above_range_limit() {
        assert_eq!(periodic_bond_energy_with_cutoff(7.0).unwrap(), 4.0);
        assert_eq!(
            periodic_bond_energy_with_cutoff(f64::INFINITY).unwrap(),
            4.0
        );
    }

    #[test]
    fn infinite_cutoff_follows_boundary() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Periodic::new(
                0.0,
                Rectangle::with_equal_edges(10.0.try_into()?),
            )?)
            .bodies([
                Body::point(Cartesian::from([0.0, 0.0])),
                Body::point(Cartesian::from([4.0, 0.0])),
            ])
            .try_build()?;
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut: f64::INFINITY,
        });
        assert!(bonds.add_bond(0, 1));
        assert_eq!(bonds.total_energy(&microstate), 4.0);

        // Shrinking the box to 9 x 9 leaves the bond within the new 4.5 limit.
        let compressed = microstate
            .clone_with_boundary(microstate.boundary().scale_length(0.9.try_into()?), |_| {
                true
            })?;
        assert_relative_eq!(bonds.total_energy(&compressed), 3.6, epsilon = 1e-12);
        assert_relative_eq!(
            bonds.delta_energy_total(&microstate, &compressed),
            -0.4,
            epsilon = 1e-12
        );

        // In a 6 x 6 box, the limit is 3. The minimum image separation is
        // 2.4 (the sites are 3.6 apart, so the periodic image is closer).
        let compressed = microstate
            .clone_with_boundary(microstate.boundary().scale_length(0.6.try_into()?), |_| {
                true
            })?;
        assert_relative_eq!(bonds.total_energy(&compressed), 2.4, epsilon = 1e-12);

        // A bond stretched past the limit breaks instead of panicking. The
        // minimum image separation along the diagonal (4 * sqrt(2)) exceeds
        // the limit of 5.
        let diagonal = Microstate::builder()
            .boundary(microstate.boundary().clone())
            .bodies([
                Body::point(Cartesian::from([0.0, 0.0])),
                Body::point(Cartesian::from([4.0, 4.0])),
            ])
            .try_build()?;
        assert_eq!(bonds.total_energy(&diagonal), 0.0);
        Ok(())
    }

    fn periodic_bond_energy_with_cutoff(r_cut: f64) -> anyhow::Result<f64> {
        let microstate = Microstate::builder()
            .boundary(Periodic::new(
                2.0,
                Rectangle::with_equal_edges(10.0.try_into()?),
            )?)
            .bodies([
                Body::point(Cartesian::from([-3.0, 0.0])),
                Body::point(Cartesian::from([3.0, 0.0])),
            ])
            .try_build()?;
        let bonds = BondCutoff::new(Isotropic {
            interaction: |distance: f64| distance,
            r_cut,
        });
        Ok(bonds.bond_energy(&microstate, 0, 1))
    }

    #[test]
    fn add_remove() {
        let mut bonds = BondCutoff::new(());
        assert!(!bonds.add_bond(9, 9));
        assert!(!bonds.remove_bond(9, 2));
        assert!(bonds.add_bond(4, 2));
        assert!(bonds.add_bond(4, 0));
        assert!(!bonds.add_bond(2, 4));
        assert_eq!(bonds.bonded_site_tags[4], [0, 2]);
        assert!(bonds.remove_bond(2, 4));
        assert!(!bonds.remove_bond(4, 2));
        assert_eq!(bonds.bonded_site_tags[2], [] as [usize; 0]);
        assert_eq!(bonds.bonded_site_tags[4], [0]);
    }

    #[test]
    fn remove_all() {
        let mut bonds = BondCutoff::new(());
        assert!(bonds.add_bond(0, 1));
        assert!(bonds.add_bond(0, 2));
        assert!(bonds.add_bond(1, 2));
        assert!(bonds.iter_bonds().eq([(0, 1), (0, 2), (1, 2)]));
        assert_eq!(bonds.remove_all_site_bonds(0), 2);
        assert!(bonds.iter_bonds().eq([(1, 2)]));
        assert_eq!(bonds.bonded_site_tags[0], [] as [usize; 0]);
        assert_eq!(bonds.bonded_site_tags[1], [2]);
        assert_eq!(bonds.bonded_site_tags[2], [1]);
        assert_eq!(bonds.remove_all_site_bonds(0), 0);
        assert_eq!(bonds.remove_all_site_bonds(9), 0);
        assert_eq!(bonds.bonded_site_tags.len(), 3);
        assert!(bonds.add_bond(0, 1));
        assert_eq!(bonds.bonded_site_tags[1], [0, 2]);
    }

    #[test]
    fn maximum_interaction_range() {
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: (),
            r_cut: 2.5,
        });
        assert_eq!(bonds.evaluator().r_cut, 2.5);
        assert_eq!(bonds.bond_interaction_range(), 2.5);
        assert_eq!(bonds.maximum_interaction_range(), 0.0);
        bonds.evaluator_mut().r_cut = 3.0;
        assert_eq!(bonds.bond_interaction_range(), 3.0);
        assert_eq!(bonds.maximum_interaction_range(), 0.0);
    }
}

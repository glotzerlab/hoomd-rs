// Copyright (c) 2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

use std::ops::AddAssign;

use hoomd_microstate::{
    Body, Microstate, Site, Transform,
    boundary::{GenerateMinimumImageCandidates, Wrap},
    property::Position,
};
use hoomd_vector::{Metric, Outer, Wedge};

use crate::{
    DeltaEnergyOne, DeltaEnergyRemove, MaximumInteractionRange, NetSiteForceAndVirial,
    NetSiteForceVirialAndTorque, SitePairEnergy, SitePairForceAndVirial, SitePairForceVirialAndTorque,
    TotalEnergy,
};

/// Explicit bonds between pairs of site tags.
#[derive(Clone, Debug)]
pub struct BondCutoff<E> {
    /// The site-pair evaluator.
    evaluator: E,
    /// Sorted bonded site tags indexed by site tag. Each bond appears at both endpoints.
    bonded_site_tags: Vec<Vec<usize>>,
}

impl<E> BondCutoff<E> {
    /// Construct an interaction with an empty bond topology.
    pub const fn new(evaluator: E) -> Self {
        Self {
            evaluator,
            bonded_site_tags: Vec::new(),
        }
    }

    /// Borrow the site-pair evaluator.
    pub const fn evaluator(&self) -> &E {
        &self.evaluator
    }

    /// Mutably borrow the site-pair evaluator.
    pub const fn evaluator_mut(&mut self) -> &mut E {
        &mut self.evaluator
    }

    /// Add an undirected bond, returning whether the topology changed.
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

    /// Remove an undirected bond, returning whether the topology changed.
    pub fn remove_bond(&mut self, a: usize, b: usize) -> bool {
        let Some(bonded_site_tags) = self.bonded_site_tags.get_mut(a) else {
            return false;
        };
        let Ok(index) = bonded_site_tags.binary_search(&b) else {
            return false;
        };
        bonded_site_tags.remove(index);
        self.remove_bonded_site_tag(b, a);
        true
    }

    /// Remove all bonds incident to a site and return the number removed.
    pub fn remove_site_bonds(&mut self, site_tag: usize) -> usize {
        let Some(bonded_site_tags) = self.bonded_site_tags.get_mut(site_tag) else {
            return 0;
        };
        let bonded_site_tags = std::mem::take(bonded_site_tags);
        for &bonded_site_tag in &bonded_site_tags {
            self.remove_bonded_site_tag(bonded_site_tag, site_tag);
        }
        bonded_site_tags.len()
    }

    /// Compute the energy between two live site tags, including proposed bonds.
    ///
    /// # Panics
    ///
    /// Panics if either site tag has no live site.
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
        C: GenerateMinimumImageCandidates<S>,
    {
        self.evaluate_bond_energy(
            microstate.boundary(),
            site_by_tag(microstate, a),
            site_by_tag(microstate, b),
            E::site_pair_energy,
        )
    }

    /// Evaluate an inter-body bond in ascending site tag order.
    fn evaluate_bond_energy<P, S, C>(
        &self,
        boundary: &C,
        a: &Site<S>,
        b: &Site<S>,
        energy: impl Fn(&E, &S, &S) -> f64,
    ) -> f64
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S>,
    {
        let (first, second) = if a.site_tag < b.site_tag { (a, b) } else { (b, a) };
        if first.body_tag == second.body_tag {
            return 0.0;
        }
        self.evaluate_pair(boundary, &first.properties, &second.properties, energy)
    }

    /// Access the tags bonded to the given site.
    fn bonded_site_tags(&self, site_tag: usize) -> &[usize] {
        self.bonded_site_tags.get(site_tag).map_or(&[], Vec::as_slice)
    }

    /// Iterate over the bonded sites on other bodies.
    fn bonded_sites_on_other_bodies<'a, B, S, X, C>(
        &'a self,
        microstate: &'a Microstate<B, S, X, C>,
        site: &Site<S>,
    ) -> impl Iterator<Item = &'a Site<S>> {
        let body_tag = site.body_tag;
        self.bonded_site_tags(site.site_tag)
            .iter()
            .map(|&tag| site_by_tag(microstate, tag))
            .filter(move |bonded_site| bonded_site.body_tag != body_tag)
    }

    /// Sum the energy of all bonds incident to one site.
    fn incident_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site: &Site<S>,
        energy: impl Fn(&E, &S, &S) -> f64,
    ) -> f64
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S>,
    {
        let mut total = 0.0;
        for &tag in self.bonded_site_tags(site.site_tag) {
            let bonded_site = site_by_tag(microstate, tag);
            let contribution =
                self.evaluate_bond_energy(microstate.boundary(), site, bonded_site, &energy);
            if contribution == f64::INFINITY {
                return contribution;
            }
            total += contribution;
        }
        total
    }

    /// Sum the initial inter-body bond energy incident to one body.
    fn initial_body_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> f64
    where
        E: SitePairEnergy<S> + MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S>,
    {
        if E::is_only_infinite_or_zero() {
            return 0.0;
        }

        let mut total = 0.0;
        for site in microstate.iter_body_sites(body_index) {
            let contribution = self.incident_energy(microstate, site, E::site_pair_energy_initial);
            if contribution == f64::INFINITY {
                return contribution;
            }
            total += contribution;
        }
        total
    }

    /// Sum the energy of each registered bond once.
    fn sum_bond_energy<P, B, S, X, C>(
        &self,
        microstate: &Microstate<B, S, X, C>,
        energy: impl Fn(&E, &S, &S) -> f64,
    ) -> f64
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S>,
    {
        let mut total = 0.0;
        for (a, tags) in self.bonded_site_tags.iter().enumerate() {
            for &b in &tags[tags.partition_point(|&tag| tag <= a)..] {
                let contribution = self.evaluate_bond_energy(
                    microstate.boundary(),
                    site_by_tag(microstate, a),
                    site_by_tag(microstate, b),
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

    /// Evaluate a pair using the closest available image of the second site.
    fn evaluate_pair<P, S, C, T>(
        &self,
        boundary: &C,
        first: &S,
        second: &S,
        evaluate: impl FnOnce(&E, &S, &S) -> T,
    ) -> T
    where
        E: MaximumInteractionRange,
        S: Position<Position = P>,
        P: Metric,
        C: GenerateMinimumImageCandidates<S>,
    {
        let mut best_distance = first.position().distance_squared(second.position());
        if best_distance < self.maximum_interaction_range().powi(2) {
            return evaluate(&self.evaluator, first, second);
        }

        let candidates = boundary.generate_minimum_image_candidates(second);
        let mut closest = second;
        for candidate in &candidates {
            let distance = first.position().distance_squared(candidate.position());
            if distance < best_distance {
                best_distance = distance;
                closest = candidate;
            }
        }
        evaluate(&self.evaluator, first, closest)
    }

    /// Remove one bonded site tag from a site's list.
    fn remove_bonded_site_tag(&mut self, site_tag: usize, bonded_site_tag: usize) {
        let bonded_site_tags = &mut self.bonded_site_tags[site_tag];
        let index = bonded_site_tags
            .binary_search(&bonded_site_tag)
            .expect("bond entries should be reciprocal");
        bonded_site_tags.remove(index);
    }
}

/// Resolve a live site by tag.
fn site_by_tag<B, S, X, C>(microstate: &Microstate<B, S, X, C>, tag: usize) -> &Site<S> {
    let index = microstate
        .site_indices()
        .get(tag)
        .and_then(|&index| index)
        .unwrap_or_else(|| panic!("no live site for tag {tag}"));
    &microstate.sites()[index]
}

impl<E: MaximumInteractionRange> MaximumInteractionRange for BondCutoff<E> {
    fn maximum_interaction_range(&self) -> f64 {
        self.evaluator.maximum_interaction_range()
    }
}

impl<P, B, S, X, C, E> TotalEnergy<Microstate<B, S, X, C>> for BondCutoff<E>
where
    E: SitePairEnergy<S> + MaximumInteractionRange,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S>,
{
    fn total_energy(&self, microstate: &Microstate<B, S, X, C>) -> f64 {
        self.sum_bond_energy(microstate, E::site_pair_energy)
    }

    fn delta_energy_total(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        final_microstate: &Microstate<B, S, X, C>,
    ) -> f64 {
        let final_energy = self.total_energy(final_microstate);
        if final_energy == f64::INFINITY || E::is_only_infinite_or_zero() {
            return final_energy;
        }
        final_energy - self.sum_bond_energy(initial_microstate, E::site_pair_energy_initial)
    }
}

impl<P, B, S, X, C, E> DeltaEnergyOne<B, S, X, C> for BondCutoff<E>
where
    E: SitePairEnergy<S> + MaximumInteractionRange,
    B: Clone + Transform<S>,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S> + Wrap<B> + Wrap<S>,
{
    fn delta_energy_one(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        body_index: usize,
        final_body: &Body<B, S>,
    ) -> f64 {
        assert_eq!(
            initial_microstate.bodies()[body_index].item.sites.len(),
            final_body.sites.len(),
            "bonded body trials must preserve the number of site slots"
        );

        let boundary = initial_microstate.boundary();
        let Ok(body_properties) = boundary.wrap(final_body.properties.clone()) else {
            return f64::INFINITY;
        };
        let mut final_energy = 0.0;
        for (current, local) in initial_microstate.iter_body_sites(body_index).zip(&final_body.sites) {
            let Ok(properties) = boundary.wrap(body_properties.transform(local)) else {
                return f64::INFINITY;
            };
            let trial = Site {
                site_tag: current.site_tag,
                body_tag: current.body_tag,
                properties,
            };
            let contribution = self.incident_energy(initial_microstate, &trial, E::site_pair_energy);
            if contribution == f64::INFINITY {
                return contribution;
            }
            final_energy += contribution;
        }
        final_energy - self.initial_body_energy(initial_microstate, body_index)
    }
}

impl<P, B, S, X, C, E> DeltaEnergyRemove<B, S, X, C> for BondCutoff<E>
where
    E: SitePairEnergy<S> + MaximumInteractionRange,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S>,
{
    fn delta_energy_remove(
        &self,
        initial_microstate: &Microstate<B, S, X, C>,
        body_index: usize,
    ) -> f64 {
        -self.initial_body_energy(initial_microstate, body_index)
    }
}

impl<P, B, S, X, C, E, V> NetSiteForceAndVirial<B, S, X, C> for BondCutoff<E>
where
    E: MaximumInteractionRange + SitePairForceAndVirial<S, Force = V>,
    S: Position<Position = P>,
    P: Metric,
    C: GenerateMinimumImageCandidates<S>,
    V: Outer + Default + AddAssign,
    V::Tensor: Default + AddAssign,
{
    type Force = V;

    fn net_site_force_and_virial(
        &self,
        microstate: &Microstate<B, S, X, C>,
        site_index: usize,
    ) -> (V, V::Tensor) {
        let site = &microstate.sites()[site_index];
        let mut force = V::default();
        let mut virial = V::Tensor::default();
        for bonded_site in self.bonded_sites_on_other_bodies(microstate, site) {
            let (bond_force, bond_virial) = self.evaluate_pair(
                microstate.boundary(),
                &site.properties,
                &bonded_site.properties,
                E::site_pair_force_and_virial,
            );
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
    C: GenerateMinimumImageCandidates<S>,
    V: Outer + Wedge + Default + AddAssign,
    V::Tensor: Default + AddAssign,
    V::Bivector: Default + AddAssign,
{
    type Force = V;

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
            let (bond_force, bond_virial, bond_torque) = self.evaluate_pair(
                microstate.boundary(),
                &site.properties,
                &bonded_site.properties,
                E::site_pair_force_virial_and_torque,
            );
            force += bond_force;
            virial += bond_virial;
            torque += bond_torque;
        }
        (force, virial, torque)
    }
}

#[cfg(test)]
mod tests {
    use hoomd_geometry::shape::Rectangle;
    use hoomd_microstate::{
        boundary::{Closed, Periodic},
        property::Point,
    };
    use hoomd_vector::Cartesian;

    use super::*;
    use crate::pairwise::Isotropic;

    #[test]
    fn net_site_forces_use_periodic_image_from_both_endpoints() -> anyhow::Result<()> {
        struct Evaluator;

        impl MaximumInteractionRange for Evaluator {
            fn maximum_interaction_range(&self) -> f64 {
                2.0
            }
        }

        impl SitePairForceAndVirial<Point<Cartesian<2>>> for Evaluator {
            type Force = Cartesian<2>;

            fn site_pair_force_and_virial(
                &self,
                first: &Point<Cartesian<2>>,
                second: &Point<Cartesian<2>>,
            ) -> (Self::Force, <Self::Force as Outer>::Tensor) {
                let displacement = second.position - first.position;
                (displacement, displacement.outer(&displacement))
            }
        }

        impl SitePairForceVirialAndTorque<Point<Cartesian<2>>> for Evaluator {
            type Force = Cartesian<2>;

            fn site_pair_force_virial_and_torque(
                &self,
                first: &Point<Cartesian<2>>,
                second: &Point<Cartesian<2>>,
            ) -> (Self::Force, <Self::Force as Outer>::Tensor, f64) {
                let (force, virial) = self.site_pair_force_and_virial(first, second);
                (force, virial, first.position.wedge(&force))
            }
        }

        let microstate = Microstate::builder()
            .boundary(Periodic::new(0.0, Rectangle::with_equal_edges(10.0.try_into()?))?)
            .bodies([
                Body::point(Cartesian::from([-4.5, 1.0])),
                Body::point(Cartesian::from([4.5, 1.0])),
                Body::point(Cartesian::from([0.0, 0.0])),
            ])
            .try_build()?;
        let mut bonds = BondCutoff::new(Evaluator);
        assert!(bonds.add_bond(0, 1));

        for (site_index, direction) in [(0, -1.0), (1, 1.0), (2, 0.0)] {
            let force = Cartesian::from([direction, 0.0]);
            let virial = force.outer(&force);
            assert_eq!(
                bonds.net_site_force_and_virial(&microstate, site_index),
                (force, virial)
            );
            assert_eq!(
                bonds.net_site_force_virial_and_torque(&microstate, site_index),
                (force, virial, -direction)
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_trial_site_outside_closed_boundary() -> anyhow::Result<()> {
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
        assert_eq!(bonds.delta_energy_one(&microstate, 0, &trial), f64::INFINITY);
        Ok(())
    }

    #[test]
    fn body_deltas_match_total_energy_differences() -> anyhow::Result<()> {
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
        assert_eq!(bonds.remove_site_bonds(0), 2);
        assert_eq!(bonds.remove_site_bonds(1), 1);
        initial.remove_body(0);
        assert_eq!(remove_delta, bonds.total_energy(&initial) - initial_energy);
        Ok(())
    }

    #[test]
    fn evaluates_proposed_bond_across_periodic_boundary() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Periodic::new(0.0, Rectangle::with_equal_edges(10.0.try_into()?))?)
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
        assert!(microstate.ghosts().is_empty());
        assert_eq!(bonds.bond_energy(&microstate, 0, 1), 1.0);
        assert!(bonds.add_bond(0, 1));
        assert_eq!(bonds.bond_energy(&microstate, 1, 0), 1.0);
        assert_eq!(bonds.bond_energy(&microstate, 0, 2), 0.0);
        assert_eq!(bonds.bond_energy(&microstate, 0, 3), 0.0);
        assert_eq!(bonds.bond_energy(&microstate, 0, 0), 0.0);
        Ok(())
    }

    #[test]
    fn edits_undirected_bonds() {
        let mut bonds = BondCutoff::new(());
        assert!(!bonds.add_bond(9, 9));
        assert!(!bonds.remove_bond(9, 2));
        assert!(bonds.add_bond(4, 2));
        assert!(bonds.add_bond(4, 0));
        assert!(!bonds.add_bond(2, 4));
        assert_eq!(bonds.bonded_site_tags[4], [0, 2]);
        assert!(bonds.remove_bond(2, 4));
        assert!(!bonds.remove_bond(4, 2));
        assert!(bonds.bonded_site_tags[2].is_empty());
        assert_eq!(bonds.bonded_site_tags[4], [0]);
    }

    #[test]
    fn removes_all_bonds_for_one_site() {
        let mut bonds = BondCutoff::new(());
        assert!(bonds.add_bond(0, 1));
        assert!(bonds.add_bond(0, 2));
        assert!(bonds.add_bond(1, 2));
        assert_eq!(bonds.remove_site_bonds(0), 2);
        assert!(bonds.bonded_site_tags[0].is_empty());
        assert_eq!(bonds.bonded_site_tags[1], [2]);
        assert_eq!(bonds.bonded_site_tags[2], [1]);
        assert_eq!(bonds.remove_site_bonds(0), 0);
        assert_eq!(bonds.remove_site_bonds(9), 0);
        assert_eq!(bonds.bonded_site_tags.len(), 3);
        assert!(bonds.add_bond(0, 1));
        assert_eq!(bonds.bonded_site_tags[1], [0, 2]);
    }

    #[test]
    fn forwards_interaction_range() {
        let mut bonds = BondCutoff::new(Isotropic {
            interaction: (),
            r_cut: 2.5,
        });
        assert_eq!(bonds.evaluator().r_cut, 2.5);
        assert_eq!(bonds.maximum_interaction_range(), 2.5);
        bonds.evaluator_mut().r_cut = 3.0;
        assert_eq!(bonds.maximum_interaction_range(), 3.0);
    }
}

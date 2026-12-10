// Copyright (c) 2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

use crate::MaximumInteractionRange;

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

    /// Remove one bonded site tag from a site's list.
    fn remove_bonded_site_tag(&mut self, site_tag: usize, bonded_site_tag: usize) {
        let bonded_site_tags = &mut self.bonded_site_tags[site_tag];
        let index = bonded_site_tags
            .binary_search(&bonded_site_tag)
            .expect("bond entries should be reciprocal");
        bonded_site_tags.remove(index);
    }
}

impl<E: MaximumInteractionRange> MaximumInteractionRange for BondCutoff<E> {
    fn maximum_interaction_range(&self) -> f64 {
        self.evaluator.maximum_interaction_range()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pairwise::Isotropic;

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

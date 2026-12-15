// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Prepare initial configurations.

use anyhow::anyhow;
use hoomd_geometry::{Volume, shape::Hypercuboid};
use hoomd_interaction::{
    DeltaEnergyInsert, DeltaEnergyOne, PairwiseCutoff, TotalEnergy,
    pairwise::Isotropic,
    univariate::{Expanded, OverlapPenalty},
};
use hoomd_mc::{
    BodyDistribution, Count, QuickCompress, QuickInsert, Sweep, Translate, Trial, TuneOptions,
    UniformIn,
};
use hoomd_microstate::{
    Body, Microstate, SiteKey, Transform,
    boundary::{GenerateGhosts, Periodic, Wrap},
    property::Position,
};
use hoomd_spatial::{PointUpdate, VecCell};
use hoomd_vector::Cartesian;
use log::info;

use crate::{
    INITIAL_MAXIMUM_DISTANCE, INITIALIZE_STATUS_UPDATE_STEPS, INITIALIZE_TUNE_EVERY_STEPS,
    MAX_INITIALIZATION_STEPS, Model, StatePoint,
};

/// The microstate type that [`random_fluid`] prepares.
pub type FluidMicrostate<const N: usize, B, S> =
    Microstate<B, S, VecCell<SiteKey, N>, Periodic<Hypercuboid<N>>>;

/// A model with a microstate prepared by [`random_fluid`].
pub type FluidModel<const N: usize, B, S, H> =
    Model<B, S, VecCell<SiteKey, N>, Periodic<Hypercuboid<N>>, H>;

/// The density at which [`random_fluid`] inserts bodies.
#[expect(
    clippy::exhaustive_enums,
    reason = "the validation crate is not published, so adding variants is not a breaking change"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertionDensity {
    /// Insert bodies at a lower density and then compress to the target density.
    Dilute,
    /// Insert bodies directly at the target density.
    Target,
}

/// Interaction that `random_fluid` uses to remove overlaps.
type OverlapPenaltyHamiltonian = PairwiseCutoff<Isotropic<Expanded<OverlapPenalty>>>;

/// Ratio of the dilute insertion volume to the target volume.
const DILUTE_VOLUME_RATIO: f64 = 1.1;

/// Randomly place `state_point.num_bodies` bodies in a periodic hypercube at `state_point.density`.
///
/// Bodies consist of `template_sites` and are placed without overlaps between sites
/// closer than 1 unit apart. Momenta and other body properties are left at their
/// defaults.
///
/// # Errors
///
/// Returns an error when the boundary cannot be constructed or when preparation does
/// not complete within [`MAX_INITIALIZATION_STEPS`].
#[inline]
pub fn random_fluid<const N: usize, B, S>(
    state_point: &StatePoint,
    maximum_interaction_range: f64,
    template_sites: Vec<S>,
    insertion_density: InsertionDensity,
) -> anyhow::Result<FluidMicrostate<N, B, S>>
where
    B: Copy + Default + Transform<S> + Position<Position = Cartesian<N>>,
    S: Copy + Default + Position<Position = Cartesian<N>>,
    UniformIn<S, Periodic<Hypercuboid<N>>>: BodyDistribution<Body<B, S>>,
    VecCell<SiteKey, N>: Clone + PointUpdate<Cartesian<N>, SiteKey>,
    Periodic<Hypercuboid<N>>: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
    Translate<Cartesian<N>>: hoomd_mc::LocalTrial<B>,
    OverlapPenaltyHamiltonian: DeltaEnergyOne<B, S, VecCell<SiteKey, N>, Periodic<Hypercuboid<N>>>
        + DeltaEnergyInsert<B, S, VecCell<SiteKey, N>, Periodic<Hypercuboid<N>>>
        + TotalEnergy<FluidMicrostate<N, B, S>>,
{
    let macrostate = state_point.macrostate();
    let target_volume = state_point.num_bodies as f64 / state_point.density;
    let initial_volume = match insertion_density {
        InsertionDensity::Dilute => target_volume * DILUTE_VOLUME_RATIO,
        InsertionDensity::Target => target_volume,
    };

    let edge_length = initial_volume.powf(1.0 / N as f64);
    let boundary = Periodic::new(
        maximum_interaction_range,
        Hypercuboid::with_equal_edges(edge_length.try_into()?),
    )?;
    let vec_cell = VecCell::builder()
        .nominal_search_radius(maximum_interaction_range.try_into()?)
        .build();
    let mut microstate = Microstate::builder()
        .seed(state_point.seed()?)
        .boundary(boundary)
        .spatial_data(vec_cell)
        .try_build()?;

    let mut translate_sweep = Sweep(Translate::with_maximum_distance(INITIAL_MAXIMUM_DISTANCE));
    let distribution = UniformIn {
        boundary: microstate.boundary().clone(),
        template_sites,
    };
    let mut quick_insert = QuickInsert::new(distribution, state_point.num_bodies);
    let mut quick_compress = match insertion_density {
        InsertionDensity::Dilute => {
            Some(QuickCompress::with_target_volume(target_volume.try_into()?))
        }
        InsertionDensity::Target => None,
    };
    let mut count = Count::default();
    let tune_options = TuneOptions::default();
    let overlap_penalty = PairwiseCutoff(Isotropic {
        interaction: Expanded {
            delta: 1.0,
            f: OverlapPenalty::default(),
        },
        r_cut: 1.0,
    });

    while !quick_insert.is_complete()
        || quick_compress
            .as_ref()
            .is_some_and(|quick_compress| !quick_compress.is_complete())
    {
        count += translate_sweep.apply(&mut microstate, &overlap_penalty, &macrostate);

        if !quick_insert.is_complete() {
            quick_insert.apply(&mut microstate, &overlap_penalty);
        } else if let Some(quick_compress) = &mut quick_compress {
            quick_compress.apply(&mut microstate, &overlap_penalty, |_| true);
        }

        if microstate
            .step()
            .is_multiple_of(INITIALIZE_TUNE_EVERY_STEPS)
            && count.total() > tune_options.samples as u64
        {
            hoomd_mc::tune_by_scaling(
                &mut translate_sweep.0,
                tune_options.target_acceptance,
                &count,
            );
            // TODO: uncomment after the bond branch is merged.
            // translate_sweep.0.limit_to(MAXIMUM_TRANSLATION_MOVE_SIZE);
            count = Count::default();
        }

        if microstate
            .step()
            .is_multiple_of(INITIALIZE_STATUS_UPDATE_STEPS)
        {
            if quick_insert.is_complete() {
                let current_volume = microstate.boundary().volume();
                info!(
                    "Step {}: Compressed {:0.2}%",
                    microstate.step(),
                    (1.0 - (target_volume - current_volume) / (target_volume - initial_volume))
                        * 100.0
                );
            } else {
                info!(
                    "Step {}: Inserted {} of {} bodies",
                    microstate.step(),
                    microstate.bodies().len(),
                    state_point.num_bodies,
                );
            }
        }

        if microstate.step() >= MAX_INITIALIZATION_STEPS {
            return Err(anyhow!(
                "initialization failed to converge in {MAX_INITIALIZATION_STEPS} steps"
            ));
        }

        microstate.increment_step();
    }

    info!("Initialization complete at step {}", microstate.step());

    Ok(microstate)
}

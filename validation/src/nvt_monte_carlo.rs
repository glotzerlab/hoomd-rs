// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement MC NVT simulations in serial or parallel

use hoomd_interaction::DeltaEnergyOne;
use hoomd_mc::{
    Adjust, Checkerboard, Count, Cover, LocalTrial, ParallelSweep, Rotate, Sweep, Translate, Trial,
    TuneOptions,
};
use hoomd_microstate::{
    Microstate, SiteKey, Transform,
    boundary::{GenerateGhosts, Wrap},
    property::{Orientation, Position},
};
use hoomd_simulation::{Simulation, macrostate::IsothermalIsobaric};
use hoomd_spatial::{IndexFromPosition, PointUpdate};
use hoomd_utility::valid::PositiveReal;
use serde::{Deserialize, Serialize};

use crate::{
    EQUILIBRATE_TUNE_EVERY_STEPS, INITIAL_MAXIMUM_DISTANCE, INITIAL_MAXIMUM_ROTATION,
    MAXIMUM_TRANSLATION_MOVE_SIZE, ValidationSimulation, model::Model,
};

/// One fifth of the planned run, matching `EQUILIBRATED_AFTER_FRACTION` in the analysis.
const EQUILIBRATION_DIVISOR: u64 = 5;

/// Apply local trial moves with either `Sweep` or `ParallelSweep`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "Sweep<L>: Serialize, ParallelSweep<L, K, B, S>: Serialize",
    deserialize = "Sweep<L>: Deserialize<'de>, ParallelSweep<L, K, B, S>: Deserialize<'de>"
))]
enum McSweep<L, K, B, S> {
    /// Apply trial moves in serial.
    Serial(Sweep<L>),
    /// Apply trial moves in parallel.
    Parallel(ParallelSweep<L, K, B, S>),
}

impl<L, K: Default, B, S> McSweep<L, K, B, S> {
    /// Construct a parallel sweep when `body_interaction_range` is set, otherwise serial.
    fn new(local_trial: L, body_interaction_range: Option<PositiveReal>) -> Self {
        match body_interaction_range {
            Some(range) => Self::Parallel(ParallelSweep::new(range, local_trial)),
            None => Self::Serial(Sweep(local_trial)),
        }
    }
}

impl<L, K, B, S> McSweep<L, K, B, S> {
    /// The body interaction range of a parallel sweep, `None` when serial.
    const fn body_interaction_range(&self) -> Option<PositiveReal> {
        match self {
            Self::Serial(_) => None,
            Self::Parallel(sweep) => Some(*sweep.body_interaction_range()),
        }
    }

    /// Get the local trial (mutable).
    const fn local_trial_mut(&mut self) -> &mut L {
        match self {
            Self::Serial(sweep) => &mut sweep.0,
            Self::Parallel(sweep) => sweep.local_trial_mut(),
        }
    }

    /// Apply the trial moves to the microstate.
    fn apply<X, C, H>(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        hamiltonian: &H,
        macrostate: &IsothermalIsobaric,
    ) -> Count
    where
        Sweep<L>: Trial<Microstate<B, S, X, C>, H, IsothermalIsobaric, Count = Count>,
        ParallelSweep<L, K, B, S>:
            Trial<Microstate<B, S, X, C>, H, IsothermalIsobaric, Count = Count>,
    {
        match self {
            Self::Serial(sweep) => sweep.apply(microstate, hamiltonian, macrostate),
            Self::Parallel(sweep) => sweep.apply(microstate, hamiltonian, macrostate),
        }
    }
}

/// Monte Carlo simulations in the NVT ensemble (in serial or parallel)
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "Model<B, S, X, C, H>: Serialize, \
                 McSweep<Translate<V>, K, B, S>: Serialize, \
                 McSweep<Rotate<R>, K, B, S>: Serialize",
    deserialize = "Model<B, S, X, C, H>: Deserialize<'de>, \
                   McSweep<Translate<V>, K, B, S>: Deserialize<'de>, \
                   McSweep<Rotate<R>, K, B, S>: Deserialize<'de>"
))]
pub struct NvtMonteCarlo<B, S, X, C, H, V, R, K> {
    /// The simulation model
    model: Model<B, S, X, C, H>,
    /// Applies translation moves
    translate_sweep: McSweep<Translate<V>, K, B, S>,
    /// Count the translation moves for tuning
    translate_tune_count: Count,
    /// Applies rotation moves when enabled
    rotate_sweep: Option<McSweep<Rotate<R>, K, B, S>>,
    /// Count the rotation moves for tuning
    rotate_tune_count: Count,
    /// First step at which tuning is disabled. Recomputed from the job on restart.
    #[serde(skip)]
    tune_until_step: u64,
}

impl<B, S, X, C, H, V, R, K> NvtMonteCarlo<B, S, X, C, H, V, R, K>
where
    B: Orientation<Rotation = R> + Position<Position = V>,
    C: Cover<V, Checkerboard = K>,
    K: Default,
{
    /// Construct a translation-only NVT Monte Carlo simulation.
    ///
    /// Apply trial moves in parallel when `body_interaction_range` is set. It must be the
    /// largest distance between the positions of any two interacting bodies.
    /// Set the planned run length with [`ValidationSimulation::set_total_steps`] to enable
    /// tuning during equilibration.
    #[inline]
    pub fn new(model: Model<B, S, X, C, H>, body_interaction_range: Option<PositiveReal>) -> Self {
        Self {
            model,
            translate_sweep: McSweep::new(
                Translate::with_maximum_distance(INITIAL_MAXIMUM_DISTANCE),
                body_interaction_range,
            ),
            translate_tune_count: Count::default(),
            rotate_sweep: None,
            rotate_tune_count: Count::default(),
            tune_until_step: 0,
        }
    }

    /// Enable rotation trial moves in addition to translation.
    ///
    /// Rotation moves execute in parallel when translation moves do.
    #[inline]
    #[must_use]
    pub fn with_rotation(mut self) -> Self {
        let body_interaction_range = self.translate_sweep.body_interaction_range();
        self.rotate_sweep.get_or_insert_with(|| {
            McSweep::new(
                Rotate::with_maximum_rotation(INITIAL_MAXIMUM_ROTATION),
                body_interaction_range,
            )
        });
        self
    }
}

/// Adjust a move size after collecting enough acceptance samples for that move.
fn tune_move_size(trial: &mut impl Adjust, count: &mut Count, options: &TuneOptions) {
    if count.total() > options.samples as u64 {
        hoomd_mc::tune_by_scaling(trial, options.target_acceptance, count);
        *count = Count::default();
    }
}

impl<B, S, X, C, H, V, R, K> ValidationSimulation<B, S, X, C, H>
    for NvtMonteCarlo<B, S, X, C, H, V, R, K>
{
    #[inline]
    fn set_total_steps(&mut self, total_steps: u64) {
        self.tune_until_step = total_steps / EQUILIBRATION_DIVISOR;
    }

    #[inline]
    fn model(&self) -> &Model<B, S, X, C, H> {
        &self.model
    }

    #[inline]
    fn model_mut(&mut self) -> &mut Model<B, S, X, C, H> {
        &mut self.model
    }
}

impl<B, S, X, C, H, V, R, K> Simulation for NvtMonteCarlo<B, S, X, C, H, V, R, K>
where
    V: Copy,
    B: Copy + Default + Transform<S> + Position<Position = V> + Send + Sync,
    S: Copy + Default + Position<Position = V> + Send + Sync,
    X: IndexFromPosition<V> + PointUpdate<V, SiteKey> + Sync,
    Translate<V>: LocalTrial<B> + Sync,
    Rotate<R>: LocalTrial<B> + Adjust + Sync,
    H: DeltaEnergyOne<B, S, X, C> + Sync,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S> + Cover<V, Checkerboard = K> + Sync,
    K: Checkerboard<V> + Sync,
{
    #[inline]
    fn advance(&mut self) -> anyhow::Result<()> {
        let step = self.model.microstate.step();
        if step.is_multiple_of(300) {
            self.model.microstate.sort_sites();
        }

        self.translate_tune_count += self.translate_sweep.apply(
            &mut self.model.microstate,
            &self.model.hamiltonian,
            &self.model.macrostate,
        );
        if let Some(sweep) = &mut self.rotate_sweep {
            self.rotate_tune_count += sweep.apply(
                &mut self.model.microstate,
                &self.model.hamiltonian,
                &self.model.macrostate,
            );
        }

        if step < self.tune_until_step && step.is_multiple_of(EQUILIBRATE_TUNE_EVERY_STEPS) {
            let options = TuneOptions::default();
            tune_move_size(
                self.translate_sweep.local_trial_mut(),
                &mut self.translate_tune_count,
                &options,
            );
            self.translate_sweep
                .local_trial_mut()
                .limit_to(MAXIMUM_TRANSLATION_MOVE_SIZE);

            if let Some(sweep) = &mut self.rotate_sweep {
                tune_move_size(
                    sweep.local_trial_mut(),
                    &mut self.rotate_tune_count,
                    &options,
                );
            }
        }

        self.model.microstate.increment_step();
        Ok(())
    }

    #[inline]
    fn step(&self) -> u64 {
        self.model.microstate.step()
    }
}

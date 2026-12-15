//! Implement MC NVT simulations in serial

use hoomd_interaction::DeltaEnergyOne;
use hoomd_mc::{Adjust, Count, LocalTrial, Rotate, Sweep, Translate, Trial, TuneOptions};
use hoomd_microstate::{
    SiteKey, Transform,
    boundary::{GenerateGhosts, Wrap},
    property::{Orientation, Position},
};
use hoomd_simulation::Simulation;
use hoomd_spatial::{IndexFromPosition, PointUpdate};
use serde::{Deserialize, Serialize};

use crate::{
    EQUILIBRATE_TUNE_EVERY_STEPS, INITIAL_MAXIMUM_DISTANCE, INITIAL_MAXIMUM_ROTATION,
    ValidationSimulation, model::Model,
};

/// Monte Carlo simulations in the NVT ensemble (in serial)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvtMonteCarloSerial<B, S, X, C, H, V, R> {
    /// The simulation model
    pub model: Model<B, S, X, C, H>,
    /// Applies translation moves
    pub translate_sweep: Sweep<Translate<V>>,
    /// Count the translation moves for tuning
    pub translate_tune_count: Count,
    /// Applies rotation moves when enabled
    rotate_sweep: Option<Sweep<Rotate<R>>>,
    /// Count the rotation moves for tuning
    rotate_tune_count: Count,
}

impl<B: Orientation<Rotation = R>, S, X, C, H, V, R> NvtMonteCarloSerial<B, S, X, C, H, V, R> {
    /// Construct a translation-only serial NVT Monte Carlo simulation.
    #[inline]
    pub fn new(model: Model<B, S, X, C, H>) -> Self {
        Self {
            model,
            translate_sweep: Sweep(Translate::with_maximum_distance(INITIAL_MAXIMUM_DISTANCE)),
            translate_tune_count: Count::default(),
            rotate_sweep: None,
            rotate_tune_count: Count::default(),
        }
    }

    /// Enable rotation trial moves in addition to translation.
    #[inline]
    pub fn with_rotation(mut self) -> Self {
        self.rotate_sweep
            .get_or_insert_with(|| Sweep(Rotate::with_maximum_rotation(INITIAL_MAXIMUM_ROTATION)));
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

impl<B, S, X, C, H, V, R> ValidationSimulation<B, S, X, C, H>
    for NvtMonteCarloSerial<B, S, X, C, H, V, R>
{
    #[inline]
    fn model(&self) -> &Model<B, S, X, C, H> {
        &self.model
    }
}

impl<B, S, X, C, H, V, R> Simulation for NvtMonteCarloSerial<B, S, X, C, H, V, R>
where
    V: Copy,
    B: Copy + Default + Transform<S> + Position<Position = V>,
    S: Copy + Default + Position<Position = V>,
    X: IndexFromPosition<V> + PointUpdate<V, SiteKey>,
    Translate<V>: LocalTrial<B>,
    Rotate<R>: LocalTrial<B> + Adjust,
    H: DeltaEnergyOne<B, S, X, C>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
{
    #[inline]
    fn advance(&mut self) -> anyhow::Result<()> {
        if self.model.microstate.step().is_multiple_of(300) {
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

        if self
            .model
            .microstate
            .step()
            .is_multiple_of(EQUILIBRATE_TUNE_EVERY_STEPS)
        {
            let options = TuneOptions::default();
            tune_move_size(
                &mut self.translate_sweep.0,
                &mut self.translate_tune_count,
                &options,
            );
            if let Some(sweep) = &mut self.rotate_sweep {
                tune_move_size(&mut sweep.0, &mut self.rotate_tune_count, &options);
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

//! Implement MC NVT simulations in serial

use hoomd_interaction::DeltaEnergyOne;
use hoomd_mc::{Count, LocalTrial, Sweep, Translate, Trial, TuneOptions};
use hoomd_microstate::{SiteKey, Transform, boundary::{GenerateGhosts, Wrap}, property::Position};
use hoomd_simulation::Simulation;
use hoomd_spatial::{IndexFromPosition, PointUpdate};
use serde::{Deserialize, Serialize};

use crate::{EQUILIBRATE_TUNE_EVERY_STEPS, INITIAL_MAXIMUM_DISTANCE, ValidationSimulation, model::Model};

/// Monte Carlo simulations in the NVT ensemble (in serial)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvtMonteCarloSerial<B, S, X, C, H, V> {
    /// The simulation model
    pub model: Model<B, S, X, C, H>,
    /// Applies translation moves
    pub translate_sweep: Sweep<Translate<V>>,
    /// Count the translation moves for logging
    pub translate_log_count: Count,
    /// Count the translation moves for tuning
    pub translate_tune_count: Count,
}


impl<B, S, X, C, H, V> NvtMonteCarloSerial<B, S, X, C, H, V> {
    /// Construct a serial NVT Monte Carlo simulation
    #[inline]
    pub fn new(model: Model<B, S, X, C, H>) -> Self {
        Self {
            model,
            translate_sweep: Sweep(Translate::with_maximum_distance(INITIAL_MAXIMUM_DISTANCE)),
            translate_log_count: Count::default(),
            translate_tune_count: Count::default(),
        }
    }

    /// Adjust the MC move sizes to achieve the target acceptance ratio.
    fn tune_move_sizes(&mut self) {
        let tune_options = TuneOptions::default();

        if self.translate_tune_count.total() > tune_options.samples as u64 {
            hoomd_mc::tune_by_scaling(
                &mut self.translate_sweep.0,
                tune_options.target_acceptance,
                &self.translate_tune_count,
            );
            self.translate_tune_count = Count::default();
        }
    }
}

impl<B, S, X, C, H, V> ValidationSimulation<B, S, X, C, H> for NvtMonteCarloSerial<B, S, X, C, H, V> {
    #[inline]
    fn model(&self) -> &Model<B, S, X, C, H> {
        &self.model
    }
}

impl<B, S, X, C, H, V> Simulation for NvtMonteCarloSerial<B, S, X, C, H, V> where
    V: Copy,
    B: Copy + Default + Transform<S> + Position<Position = V>,
    S: Copy + Default + Position<Position = V>,
    X: IndexFromPosition<V> + PointUpdate<V, SiteKey>,
    Translate<V>: LocalTrial<B>,
    H: DeltaEnergyOne<B, S, X, C>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
{
    #[inline]
    fn advance(&mut self) -> anyhow::Result<()> {
        if self.model.microstate.step().is_multiple_of(300) {
            self.model.microstate.sort_sites();
        }

        let count =
            self.translate_sweep
                .apply(&mut self.model.microstate, &self.model.hamiltonian, &self.model.macrostate);
        self.translate_log_count += count;
        self.translate_tune_count += count;

        if self
            .model
            .microstate
            .step()
            .is_multiple_of(EQUILIBRATE_TUNE_EVERY_STEPS)
        {
            self.tune_move_sizes();
        }
        
        
        self.model.microstate.increment_step();
        Ok(())
    }

    #[inline]
    fn step(&self) -> u64 {
        self.model.microstate.step()
    }
}

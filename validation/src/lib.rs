// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Validation testing framework

use hoomd_utility::{positive_real, valid::PositiveReal};

/// Tune MC trial move sizes with this period during initialization.
const INITIALIZE_TUNE_EVERY_STEPS: u64 = 100;
/// Tune MC trial move sizes with this period during equilibration.
const EQUILIBRATE_TUNE_EVERY_STEPS: u64 = 2_000;
/// Status update period during initialization.
const INITIALIZE_STATUS_UPDATE_STEPS: u64 = 200;
/// Maximum number of steps to attempt initialization.
const MAX_INITIALIZATION_STEPS: u64 = 20_000;

/// Initial translation move size
const INITIAL_MAXIMUM_DISTANCE: PositiveReal = positive_real!(0.1);
/// Initial rotation move size
const INITIAL_MAXIMUM_ROTATION: PositiveReal = positive_real!(0.1);
/// Maximum translation move size
pub const MAXIMUM_TRANSLATION_MOVE_SIZE: PositiveReal = positive_real!(0.3);

mod model;
pub use model::Model;

mod state_point;
pub use state_point::StatePoint;

mod constant_volume_molecular_dynamics;
pub use constant_volume_molecular_dynamics::{
    ConstantVolumeMolecularDynamics, ConstantVolumeMolecularDynamicsBuilder, ThermostatEnergy,
};

mod nvt_monte_carlo;
pub use nvt_monte_carlo::NvtMonteCarlo;

mod simulate;
pub use simulate::simulate_one;

mod protocol;
pub use protocol::Protocol;

mod cli;
pub use cli::{Job, Parameters, ValidationModel, main};

mod prepare;
pub use prepare::{FluidMicrostate, FluidModel, InsertionDensity, random_fluid};

mod run;
pub use run::{Motion, mc_virial_pressure, run_md, run_nvt_mc};

/// Methods needed for validation simulation models
pub trait ValidationSimulation<B, S, X, C, H> {
    /// Configure the planned number of steps, including preparation, before starting or resuming.
    #[inline]
    fn set_total_steps(&mut self, _total_steps: u64) {}

    /// Get the simulation model
    fn model(&self) -> &Model<B, S, X, C, H>;

    /// Get the simulation model (mutable)
    fn model_mut(&mut self) -> &mut Model<B, S, X, C, H>;

    /// Total translational kinetic energy and its degrees of freedom.
    ///
    /// `None` when translational kinetic energy is not present in the simulation model.
    #[inline]
    fn translational_kinetic_energy(&self) -> Option<(f64, usize)> {
        None
    }

    /// Total rotational kinetic energy and its degrees of freedom.
    ///
    /// `None` when rotational kinetic energy is not present in the simulation model.
    #[inline]
    fn rotational_kinetic_energy(&self) -> Option<(f64, usize)> {
        None
    }

    /// Energy of the translational thermostat used by the simulation.
    ///
    /// `None` when the simulation protocol doesn't have a translational thermostat energy.
    #[inline]
    fn translational_thermostat_energy(&self) -> Option<f64> {
        None
    }

    /// Energy of the rotational thermostat used by the simulation.
    ///
    /// `None` when the simulation protocol doesn't have a rotational thermostat energy.
    #[inline]
    fn rotational_thermostat_energy(&self) -> Option<f64> {
        None
    }
}

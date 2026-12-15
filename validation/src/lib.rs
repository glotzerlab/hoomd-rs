//! Validation testing framework

use hoomd_utility::{positive_real, valid::PositiveReal};

/// Tune MC trial move sizes with this period during initialization.
pub const INITIALIZE_TUNE_EVERY_STEPS: u64 = 100;
/// Tune MC trial move sizes with this period during equilibration.
const EQUILIBRATE_TUNE_EVERY_STEPS: u64 = 2_000;
/// Status update period during initialization.
pub const INITIALIZE_STATUS_UPDATE_STEPS: u64 = 200;
/// Status update period during equilibration.
pub const EQUILIBRATE_STATUS_UPDATE_STEPS: u64 = 1_000;
/// Maximum number of steps to attempt initialization.
pub const MAX_INITIALIZATION_STEPS: u64 = 20_000;
/// Step size (for MD)
pub const DELTA_T: f64 = 0.001;

/// Initial translation move size
pub const INITIAL_MAXIMUM_DISTANCE: PositiveReal = positive_real!(0.1);
/// Maximum translation move size
pub const MAXIMUM_TRANSLATION_MOVE_SIZE: PositiveReal = positive_real!(0.3);

mod model;
pub use model::Model;

mod state_point;
pub use state_point::StatePoint;

mod nvt_molecular_dynamics;
pub use nvt_molecular_dynamics::{NvtMolecularDynamics, ThermostatEnergy};

mod nvt_monte_carlo_serial;
pub use nvt_monte_carlo_serial::NvtMonteCarloSerial;

mod simulate;
pub use simulate::simulate_one;

/// Methods needed for validation simulation models
pub trait ValidationSimulation<B, S, X, C, H> {
    /// Construct a new simulation given a model
    fn new_simulation(model: Model<B, S, X, C, H>) -> Self;
    /// Get the simulation model
    fn model(&self) -> &Model<B, S, X, C, H>;

    /// Total translational kinetic energy and its degrees of freedom.
    ///
    /// `None` when translational kinetic energy is not present in the simulation model.
    #[inline]
    fn translational_kinetic_energy(&self) -> Option<(f64, usize)> {
        None
    }

    /// Total rotational kinetic energy and its degrees of freedom.
    ///
    /// `None` when translational kinetic energy is not present in the simulation model.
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

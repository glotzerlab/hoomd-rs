//! Validation testing framework

use hoomd_utility::{positive_real, valid::PositiveReal};

mod model;
mod state_point;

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

/// Initial translation move size
pub const INITIAL_MAXIMUM_DISTANCE: PositiveReal = positive_real!(0.1);
/// Maximum translation move size
pub const MAXIMUM_TRANSLATION_MOVE_SIZE: PositiveReal = positive_real!(0.3);


pub use model::Model;
pub use state_point::StatePoint;

mod nvt_monte_carlo_serial;
pub use nvt_monte_carlo_serial::NvtMonteCarloSerial;

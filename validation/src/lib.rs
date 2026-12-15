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

/// Initial translation move size
pub const INITIAL_MAXIMUM_DISTANCE: PositiveReal = positive_real!(0.1);
/// Initial rotation move size
const INITIAL_MAXIMUM_ROTATION: PositiveReal = positive_real!(0.1);
/// Maximum translation move size
pub const MAXIMUM_TRANSLATION_MOVE_SIZE: PositiveReal = positive_real!(0.3);

mod model;
pub use model::Model;

mod state_point;
pub use state_point::StatePoint;

mod constant_volume_molecular_dynamics;
pub use constant_volume_molecular_dynamics::{ConstantVolumeMolecularDynamics, ThermostatEnergy};

mod nvt_monte_carlo;
pub use nvt_monte_carlo::NvtMonteCarlo;

mod simulate;
pub use simulate::simulate_one;

/// Name of the `populate-workspace` subcommand.
const POPULATE_WORKSPACE: &str = "populate-workspace";

/// The model and protocol that an action subcommand executes.
pub struct Action<'a> {
    /// The simulation model (the binary name).
    pub model: &'a str,
    /// The simulation protocol (the subcommand name).
    pub protocol: &'a str,
}

/// List the protocols that a model's command line interface implements.
///
/// Every subcommand other than `populate-workspace` (and `help`) is a protocol.
#[inline]
pub fn protocols(command: &clap::Command) -> Vec<String> {
    command
        .get_subcommands()
        .map(|subcommand| subcommand.get_name().to_string())
        .filter(|name| name != POPULATE_WORKSPACE && name != "help")
        .collect()
}

/// Command line options for the `populate-workspace` subcommand.
#[derive(clap::Args)]
pub struct PopulateOptions {
    /// Number of replicates
    #[arg(long, default_value_t = 8)]
    pub replicates: u32,

    /// Do not add serial state points.
    #[arg(long, conflicts_with = "no_parallel")]
    pub no_serial: bool,

    /// Do not add parallel state points.
    #[arg(long)]
    pub no_parallel: bool,
}

impl PopulateOptions {
    /// Iterate over the enabled values of the `parallel` state point parameter.
    #[inline]
    pub fn parallel_modes(&self) -> impl Iterator<Item = bool> {
        [(false, !self.no_serial), (true, !self.no_parallel)]
            .into_iter()
            .filter_map(|(parallel, enabled)| enabled.then_some(parallel))
    }
}

/// Methods needed for validation simulation models
pub trait ValidationSimulation<B, S, X, C, H> {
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

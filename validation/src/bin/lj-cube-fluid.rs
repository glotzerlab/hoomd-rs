//! Validate Lennard-Jones rigid cube fluid simulations

use anyhow::anyhow;
use hoomd_md::{
    IsotropicVirialPressure, ThermalizeAngularMomentum, ThermalizeMomentum, Thermostat,
    UpdateNetForceAndVirial, ZeroCenterAngularMomentum, ZeroCenterMomentum,
    isotropic_virial_pressure_with_kinetic_energy,
    thermostat::{Bussi, MartynaTuckermanTobiasKlein, NoThermostat, NoséHooverChain},
};
use hoomd_simulation::macrostate::IsothermalIsobaric;
use hoomd_utility::{positive_real, valid::PositiveReal};
use serde::{Serialize, de::DeserializeOwned};
use std::path::{Path, PathBuf};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use clap_verbosity_flag::{InfoLevel, Verbosity, log::LevelFilter};
use log::info;

use hoomd_geometry::shape::Cuboid;
use hoomd_interaction::{
    MaximumInteractionRange, PairwiseCutoff, Rigid,
    pairwise::Isotropic,
    univariate::{Expanded, LennardJones, OverlapPenalty, Xplor},
};
use hoomd_mc::{Count, QuickInsert, Sweep, Translate, Trial, TuneOptions, UniformIn};
use hoomd_microstate::{Microstate, SiteKey, boundary::Periodic, property::{DynamicOrientedPoint, Point}};
use hoomd_spatial::VecCell;
use hoomd_vector::{Cartesian, Versor};
use hoomd_workspace::Entry;
use validation::{
    Action, ConstantVolumeMolecularDynamics, INITIAL_MAXIMUM_DISTANCE, INITIALIZE_STATUS_UPDATE_STEPS,
    INITIALIZE_TUNE_EVERY_STEPS, MAX_INITIALIZATION_STEPS, Model, NvtMonteCarlo, PopulateOptions,
    StatePoint,
    ThermostatEnergy, ValidationSimulation, protocols, simulate_one,
};

/// Lennard-Jones sites are points in 3D.
type SiteProperties = Point<Cartesian<3>>;
/// Lennard-Jones cubes are rigid bodies with sites at the cube vertices.
type BodyProperties = DynamicOrientedPoint<Cartesian<3>, Versor>;
///  Use the cell list data structure.
type SpatialData = VecCell<SiteKey, 3>;
/// Model Lennard-Jones in a 3D periodic box.
type Boundary = Periodic<Cuboid>;
/// The Lennard-Jones interaction type
type Hamiltonian = PairwiseCutoff<Isotropic<Xplor<LennardJones>>>;
/// Name the Lennard-Jones model type.
type LennardJonesModel = Model<BodyProperties, SiteProperties, SpatialData, Boundary, Hamiltonian>;

/// The Lennard-Jones interaction.
const HAMILTONIAN: Hamiltonian = PairwiseCutoff(Isotropic { r_cut: 2.5, interaction: Xplor { r_cut: 2.5, r_smooth: 2.0, f: LennardJones { epsilon: 0.25, sigma: 1.0} } });
/// The total number of steps to execute (including preparation)
const TOTAL_STEPS: u64 = 600_000;
/// Time constant for the MTTK and NHC thermostats.
const THERMOSTAT_TAU: PositiveReal = positive_real!(0.5);
/// Step size (for MD)
const DELTA_T: f64 = 0.001;

/// Command line options
#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Cli {
    /// Subcommand.
    #[command(subcommand)]
    command: Commands,

    /// Verbosity flag.
    #[command(flatten)]
    verbose: Verbosity<InfoLevel>,
}

/// Subcommands.
#[derive(Subcommand)]
enum Commands {
    /// Add the validation state points to the workspace.
    PopulateWorkspace(PopulateOptions),
    /// Perform NVT MC simulations.
    NvtMc{
        /// Run the simulation in this directory.
        directory: PathBuf,
    },
    /// Perform NVT MD simulations with the Bussi thermostat.
    NvtMdBussi{
        /// Run the simulation in this directory.
        directory: PathBuf,
    },
    /// Perform NVT MD simulations with the MTTK thermostat.
    NvtMdMttk {
        /// Run the simulation in this directory.
        directory: PathBuf,
    },
    /// Perform NVT MD simulations with the NHC thermostat.
    NvtMdNhc {
        /// Run the simulation in this directory.
        directory: PathBuf,
    },
    /// Perform NVE MD simulations.
    NveMd {
        /// Run the simulation in this directory.
        directory: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    let command = Cli::command();
    let matches = command.clone().get_matches();
    let options = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    let action = Action {
        model: env!("CARGO_BIN_NAME"),
        protocol: matches.subcommand_name().unwrap_or_default(),
    };

    let log_level = match options.verbose.log_level_filter() {
        LevelFilter::Off => "off",
        LevelFilter::Error => "error",
        LevelFilter::Warn => "warn",

        LevelFilter::Info => "info",
        LevelFilter::Debug => "debug",
        LevelFilter::Trace => "trace",
    };

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(log_level))
        .format_timestamp(None)
        .init();

    match &options.command {
        Commands::PopulateWorkspace(populate_options) => {
            populate_workspace(populate_options, &protocols(&command))?;
        }
        Commands::NvtMc{ directory } => nvt_mc(directory, &action)?,
        Commands::NvtMdBussi { directory } => md(directory, &action, Bussi::default)?,
        Commands::NvtMdMttk { directory } => {
            md(directory, &action, || MartynaTuckermanTobiasKlein::zero(THERMOSTAT_TAU))?;
        }
        Commands::NvtMdNhc { directory } => {
            md(directory, &action, || NoséHooverChain::<3>::zero(THERMOSTAT_TAU))?;
        }
        Commands::NveMd { directory } => md(directory, &action, || NoThermostat)?,
    }

    Ok(())
}

/// Write the state points that this model validates.
fn populate_workspace(options: &PopulateOptions, protocols: &[String]) -> anyhow::Result<()> {
    info!("Populating the workspace...");

    for protocol in protocols {
        for parallel in options.parallel_modes() {
            for replicate in 0..options.replicates {
                let state_point = StatePoint {
                    model: env!("CARGO_BIN_NAME").to_string(),
                    protocol: protocol.clone(),
                    density: 0.04,
                    pressure: 0.106_760_246_368_239_18,
                    temperature: 1.5,
                    num_bodies: 8_usize.pow(3),
                    replicate,
                    parallel,
                };
                let mode = if parallel { "parallel" } else { "serial" };
                info!("Adding {protocol}-{mode}[{replicate}]: {}", state_point.identifier()?);
                hoomd_workspace::add(&state_point)?;
            }
        }
    }
    Ok(())
}

/// Prepare the initial configuration.
fn prepare(state_point: &StatePoint) -> anyhow::Result<LennardJonesModel> {
    let cube_vertices = [
        Cartesian::from((-0.5, -0.5, -0.5)),
        Cartesian::from((-0.5, -0.5, 0.5)),
        Cartesian::from((-0.5, 0.5, -0.5)),
        Cartesian::from((-0.5, 0.5, 0.5)),
        Cartesian::from((0.5, -0.5, -0.5)),
        Cartesian::from((0.5, -0.5, 0.5)),
        Cartesian::from((0.5, 0.5, -0.5)),
        Cartesian::from((0.5, 0.5, 0.5)),
    ];

    let macrostate = state_point.macrostate();
    let seed = state_point.seed()?;
    
    let initial_box_volume = state_point.num_bodies as f64 / state_point.density;
    let initial_box_edge_length = initial_box_volume.cbrt();
    let cuboid = Cuboid::with_equal_edges(initial_box_edge_length.try_into()?);
    let periodic_cuboid = Periodic::new(HAMILTONIAN.maximum_interaction_range(), cuboid)?;

    let vec_cell = VecCell::builder()
        .nominal_search_radius(HAMILTONIAN.maximum_interaction_range().try_into()?)
        .build();
    let mut microstate = Microstate::builder()
        .seed(seed)
        .boundary(periodic_cuboid)
        .spatial_data(vec_cell)
        .try_build()?;

    let translate = Translate::with_maximum_distance(INITIAL_MAXIMUM_DISTANCE);
    let mut translate_sweep = Sweep(translate);
    let distribution = UniformIn {
        boundary: microstate.boundary().clone(),
        template_sites: cube_vertices.iter().map(|&v| Point::new(v)).collect(),
    };
    let mut quick_insert = QuickInsert::new(distribution, state_point.num_bodies);
    let mut count = Count::default();
    let tune_options = TuneOptions::default();

    let overlap_penalty = Isotropic {
        interaction: Expanded {
            delta: 1.0,
            f: OverlapPenalty::default(),
        },
        r_cut: 1.0,
    };

    let overlap_penalty_hamiltonian = PairwiseCutoff(overlap_penalty);

    while !quick_insert.is_complete() {
        count += translate_sweep.apply(&mut microstate, &overlap_penalty_hamiltonian, &macrostate);
        quick_insert.apply(&mut microstate, &overlap_penalty_hamiltonian);

        if microstate
            .step()
            .is_multiple_of(INITIALIZE_TUNE_EVERY_STEPS) && count.total() > tune_options.samples as u64 {
            hoomd_mc::tune_by_scaling(
                &mut translate_sweep.0,
                tune_options.target_acceptance,
                &count,
            );
            // TODO: uncomment after the bond branch is merged.
            // translate_sweep.0.limit_to(MAXIMUM_TRANSLATION_MOVE_SIZE);
            count = Count::default();
        }

        if microstate.step().is_multiple_of(INITIALIZE_STATUS_UPDATE_STEPS) {
            info!("Step {}: Inserted {} of {} bodies",
            microstate.step(),
            microstate.bodies().len(),
            state_point.num_bodies,
            );
        }

        if microstate.step() >= MAX_INITIALIZATION_STEPS {
            return Err(anyhow!("initialization failed to converge in {MAX_INITIALIZATION_STEPS} steps"));
        }

        microstate.increment_step();
    }    

    info!("Initialization complete at step {}",
        microstate.step());

    microstate.thermalize_momentum(state_point.temperature);
    microstate.zero_center_momentum();
    microstate.thermalize_angular_momentum(state_point.temperature);
    microstate.zero_center_angular_momentum();

    Ok(Model {
        microstate,
        hamiltonian: HAMILTONIAN,
        macrostate: macrostate.clone(),
    })
}

/// Run NVT Monte Carlo simulations in the directory.
fn nvt_mc(directory: &Path, action: &Action) -> anyhow::Result<()> {
    simulate_one(
        directory,
        action,
        prepare,
        |model, state_point| {
            // Sites are at the cube vertices, up to sqrt(3)/2 from the body position.
            let body_interaction_range =
                (HAMILTONIAN.maximum_interaction_range() + 3.0_f64.sqrt()).try_into()?;
            Ok(NvtMonteCarlo::new(model, state_point.parallel.then_some(body_interaction_range))
                .with_rotation())
        },
        |simulation| Some(mc_pressure(simulation.model_mut())),
        TOTAL_STEPS,
    )
}

/// Compute the virial pressure in MC simulations.
fn mc_pressure(model: &mut LennardJonesModel) -> f64 {
    let microstate = &mut model.microstate;
    let kinetic_energy = 1.5 * microstate.bodies().len() as f64 * model.macrostate.temperature;
    microstate.update_net_force_and_virial(&Rigid(model.hamiltonian.clone()));
    isotropic_virial_pressure_with_kinetic_energy(microstate, kinetic_energy)
}

/// Run constant-volume molecular dynamics in the directory.
fn md<T>(directory: &Path, action: &Action, new_thermostat: impl FnOnce() -> T) -> anyhow::Result<()>
where
    T: Clone + DeserializeOwned + Serialize + Thermostat<IsothermalIsobaric> + ThermostatEnergy,
{
    simulate_one(
        directory,
        action,
        prepare,
        |model, _| {
            ConstantVolumeMolecularDynamics::builder(model, DELTA_T)
                .thermostat(new_thermostat())
                .integrate_rotation()
                .try_build()
        },
        |simulation| Some(simulation.model().microstate.isotropic_virial_pressure()),
        TOTAL_STEPS,
    )
}

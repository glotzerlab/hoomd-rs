//! Validate hard disk simulations

use anyhow::anyhow;
use std::path::{Path, PathBuf};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use clap_verbosity_flag::{InfoLevel, Verbosity, log::LevelFilter};
use log::info;

use hoomd_geometry::{Volume, shape::Rectangle};
use hoomd_interaction::{MaximumInteractionRange, PairwiseCutoff, pairwise::{HardSphere, Isotropic}, univariate::{Expanded, OverlapPenalty}};
use hoomd_mc::{Count, QuickCompress, QuickInsert, Sweep, Translate, Trial, TuneOptions, UniformIn};
use hoomd_microstate::{
    Microstate, SiteKey,
    boundary::Periodic,
    property::{OrientedPoint, Point},
};
use hoomd_spatial::VecCell;
use hoomd_vector::{Angle, Cartesian};
use hoomd_workspace::Entry;
use validation::{Action, INITIAL_MAXIMUM_DISTANCE, INITIALIZE_STATUS_UPDATE_STEPS, INITIALIZE_TUNE_EVERY_STEPS, MAX_INITIALIZATION_STEPS, Model, NvtMonteCarlo, PopulateOptions, StatePoint, protocols, simulate_one};

/// Hard disk sites are points in 2D.
type SiteProperties = Point<Cartesian<2>>;
/// Hard disk bodies are points in 2D.
type BodyProperties = OrientedPoint<Cartesian<2>, Angle>;
///  Use the cell list data structure.
type SpatialData = VecCell<SiteKey, 2>;
/// Model hard disks in a 2D periodic box.
type Boundary = Periodic<Rectangle>;
/// The hard disk interaction type
type Hamiltonian = PairwiseCutoff<HardSphere>;

/// The hard disk interaction.
const HAMILTONIAN: Hamiltonian = PairwiseCutoff(HardSphere { diameter: 1.0 });
/// The total number of steps to execute (including preparation)
const TOTAL_STEPS: u64 = 600_000;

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
    }

    Ok(())
}

/// Write the state points that this model validates.
fn populate_workspace(options: &PopulateOptions, protocols: &[String]) -> anyhow::Result<()> {
    info!("Populating the workspace...");

    // The reference state point is from:
    // http://dx.doi.org/10.1016/j.jcp.2013.07.023

    for protocol in protocols {
        for parallel in options.parallel_modes() {
            for replicate in 0..options.replicates {
                let state_point = StatePoint {
                    model: env!("CARGO_BIN_NAME").to_string(),
                    protocol: protocol.clone(),
                    density: 0.888_721_202_225_143_5, // packing fraction 0.698
                    pressure: 9.17079,
                    temperature: 1.0,
                    num_bodies: 128_usize.pow(2),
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
fn prepare(state_point: &StatePoint)
    -> anyhow::Result<Model<BodyProperties, SiteProperties, SpatialData, Boundary, Hamiltonian>> {
    let macrostate = state_point.macrostate();
    let seed = state_point.seed()?;
    
    let target_box_volume = state_point.num_bodies as f64 / state_point.density;
    let initial_box_volume = target_box_volume * 1.1;
    let initial_box_edge_length = initial_box_volume.sqrt();
    let cuboid = Rectangle::with_equal_edges(initial_box_edge_length.try_into()?);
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
        template_sites: vec![SiteProperties::default()],
    };
    let mut quick_insert = QuickInsert::new(distribution, state_point.num_bodies);
    let mut quick_compress = QuickCompress::with_target_volume(target_box_volume.try_into()?);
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

    while !quick_compress.is_complete() {
        count += translate_sweep.apply(&mut microstate, &overlap_penalty_hamiltonian, &macrostate);

        if quick_insert.is_complete() {
            quick_compress.apply(
                &mut microstate,
                &overlap_penalty_hamiltonian,
                |_| true,
            );
        } else {
            quick_insert.apply(&mut microstate, &overlap_penalty_hamiltonian);
        }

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

        let current_volume = microstate.boundary().volume();
        if microstate.step().is_multiple_of(INITIALIZE_STATUS_UPDATE_STEPS) {
            if quick_insert.is_complete() {
            info!("Step {}: Compressed {:0.2}%",
                microstate.step(),
                (1.0 - (target_box_volume - current_volume) / (target_box_volume - initial_box_volume)) * 100.0);
            } else {
                info!("Step {}: Inserted {} of {} bodies",
                microstate.step(),
                microstate.bodies().len(),
                state_point.num_bodies,
                );
            }
        }

        if microstate.step() >= MAX_INITIALIZATION_STEPS {
            return Err(anyhow!("initialization failed to converge in {MAX_INITIALIZATION_STEPS} steps"));
        }

        microstate.increment_step();
    }    

    info!("Initialization complete at step {}",
        microstate.step());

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
            let body_interaction_range = HAMILTONIAN.maximum_interaction_range().try_into()?;
            Ok(NvtMonteCarlo::new(model, state_point.parallel.then_some(body_interaction_range)))
        },
        |_| None,
        TOTAL_STEPS,
    )
}

// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Command line interface shared by all validation models.

use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow};
use clap::{Parser, Subcommand};
use clap_verbosity_flag::{InfoLevel, Verbosity};
use hoomd_workspace::Entry;
use log::info;

use crate::{Protocol, StatePoint};

/// State point parameters that a model validates.
pub struct Parameters {
    /// Set point for constant density simulations.
    pub density: f64,
    /// Set point for constant pressure simulations.
    pub pressure: f64,
    /// Set point for constant temperature simulations.
    pub temperature: f64,
    /// Number of bodies to add to the simulation.
    pub num_bodies: usize,
}

/// A directory in the workspace to simulate.
pub struct Job<'a> {
    /// The directory (relative to `workspace/`) to simulate in.
    pub directory: &'a Path,
    /// The total number of steps to execute (including preparation).
    pub total_steps: u64,
}

/// Define a validation model.
///
/// Implement `ValidationModel` in each model's binary and call [`main`] from the
/// binary's `main` function.
pub trait ValidationModel {
    /// The model's name (use `env!("CARGO_BIN_NAME")`).
    const NAME: &'static str;
    /// The protocols that this model implements.
    const PROTOCOLS: &'static [Protocol];
    /// The state point parameters to validate.
    const PARAMETERS: Parameters;
    /// The total number of steps to execute (including preparation).
    const TOTAL_STEPS: u64;

    /// Execute `protocol` for the given job.
    ///
    /// [`main`] only calls `simulate` with protocols in [`PROTOCOLS`](Self::PROTOCOLS).
    ///
    /// # Errors
    ///
    /// Returns an error when the simulation fails.
    fn simulate(protocol: Protocol, job: &Job) -> anyhow::Result<()>;
}

/// Command line options.
#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Cli {
    /// Subcommand.
    #[command(subcommand)]
    command: Command,

    /// Verbosity flag.
    #[command(flatten)]
    verbose: Verbosity<InfoLevel>,
}

/// Subcommands.
#[derive(Subcommand)]
enum Command {
    /// Add the validation state points to the workspace.
    PopulateWorkspace(PopulateOptions),
    /// Execute a simulation protocol in a workspace directory.
    Simulate {
        /// The protocol to execute.
        protocol: Protocol,
        /// Run the simulation in this directory.
        directory: PathBuf,
    },
}

/// Command line options for the `populate-workspace` subcommand.
#[derive(clap::Args)]
struct PopulateOptions {
    /// Number of replicates
    #[arg(long, default_value_t = 8)]
    replicates: u32,

    /// Do not add serial state points.
    #[arg(long, conflicts_with = "no_parallel")]
    no_serial: bool,

    /// Do not add parallel state points.
    #[arg(long)]
    no_parallel: bool,
}

impl PopulateOptions {
    /// Iterate over the enabled values of the `parallel` state point parameter.
    fn parallel_modes(&self) -> impl Iterator<Item = bool> {
        [(false, !self.no_serial), (true, !self.no_parallel)]
            .into_iter()
            .filter_map(|(parallel, enabled)| enabled.then_some(parallel))
    }
}

/// Parse the command line and execute the requested subcommand for model `M`.
///
/// # Errors
///
/// Returns an error when the subcommand fails.
#[inline]
pub fn main<M: ValidationModel>() -> anyhow::Result<()> {
    let cli = Cli::parse();

    env_logger::Builder::new()
        .filter_level(cli.verbose.log_level_filter())
        .parse_default_env()
        .format_timestamp(None)
        .init();

    match cli.command {
        Command::PopulateWorkspace(options) => populate_workspace::<M>(&options),
        Command::Simulate {
            protocol,
            directory,
        } => simulate::<M>(protocol, &directory),
    }
}

/// Write the state points that model `M` validates.
fn populate_workspace<M: ValidationModel>(options: &PopulateOptions) -> anyhow::Result<()> {
    info!("Populating the workspace...");

    let parameters = M::PARAMETERS;
    for &protocol in M::PROTOCOLS {
        for parallel in options.parallel_modes() {
            for replicate in 0..options.replicates {
                let state_point = StatePoint {
                    model: M::NAME.to_string(),
                    protocol,
                    density: parameters.density,
                    pressure: parameters.pressure,
                    temperature: parameters.temperature,
                    num_bodies: parameters.num_bodies,
                    replicate,
                    parallel,
                };
                let mode = if parallel { "parallel" } else { "serial" };
                info!(
                    "Adding {}/{protocol}-{mode}[{replicate}]: {}",
                    M::NAME,
                    state_point.identifier()?
                );
                hoomd_workspace::add(&state_point)?;
            }
        }
    }
    Ok(())
}

/// Check that `directory` is a state point for model `M` and `protocol`, then simulate it.
fn simulate<M: ValidationModel>(protocol: Protocol, directory: &Path) -> anyhow::Result<()> {
    if !M::PROTOCOLS.contains(&protocol) {
        return Err(anyhow!(
            "{} does not implement {protocol}, choose one of: {}",
            M::NAME,
            M::PROTOCOLS
                .iter()
                .map(|protocol| protocol.name())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    let state_point: StatePoint = hoomd_workspace::state_point(directory)
        .with_context(|| format!("could not read state point in `{}`", directory.display()))?
        .ok_or_else(|| anyhow!("state point not found in `{}`", directory.display()))?;
    if state_point.model != M::NAME || state_point.protocol != protocol {
        return Err(anyhow!(
            "`{}` is a {}/{} state point, not {}/{protocol}",
            directory.display(),
            state_point.model,
            state_point.protocol,
            M::NAME,
        ));
    }

    M::simulate(
        protocol,
        &Job {
            directory,
            total_steps: M::TOTAL_STEPS,
        },
    )
}

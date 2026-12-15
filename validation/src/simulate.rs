//! Implement the validation simulation protocol

use std::{env, fs::{self, File}, io::{self, Write}, path::{Path, PathBuf}, time::Instant};

use anyhow::{anyhow, Context};
use hoomd_geometry::Volume;
use hoomd_gsd::hoomd::HoomdGsdFile;
use hoomd_interaction::TotalEnergy;
use hoomd_microstate::{AppendMicrostate, Microstate};
use hoomd_simulation::Simulation;
use hoomd_utility::data::ParquetLogger;
use log::{debug, info};
use parquet_derive::ParquetRecordWriter;
use serde::{Serialize, de::DeserializeOwned};

use crate::{Action, Model, ValidationSimulation, StatePoint};

/// File name for save/restart
const SIMULATION_FILE: &str = "simulation.postcard";
/// Steps between writes to the log file
const LOG_WRITE_STEPS: u64 = 1_000;
/// Steps between info! status updates
const STATUS_WRITE_STEPS: u64 = 1_000;
/// Steps between GSD frames
const GSD_WRITE_STEPS: u64 = 50_000;

/// Extra wall time to allow for shutdown
const WALL_TIME_BUFFER: f64 = 300.0;

/// Load the simulation saved in `directory`, or construct a new one from its state point.
///
/// The returned flag is `true` when the simulation was newly constructed.
///
/// # Errors
///
/// Returns an error when the state point's model and protocol do not match `action`.
fn get_simulation<M: DeserializeOwned>(
    directory: &Path,
    action: &Action,
    new_simulation: impl FnOnce(&StatePoint) -> anyhow::Result<M>,
) -> anyhow::Result<(M, bool)> {
    let state_point: StatePoint = hoomd_workspace::state_point(directory)
        .context("could not read state point")?
        .ok_or(anyhow!("state point not found"))?;
    if state_point.model != action.model || state_point.protocol != action.protocol {
        return Err(anyhow!(
            "`{}` is a {}/{} state point, not {}/{}",
            directory.display(),
            state_point.model,
            state_point.protocol,
            action.model,
            action.protocol,
        ));
    }

    let model_file: PathBuf = [Path::new("workspace"), directory, Path::new(SIMULATION_FILE)]
        .iter()
        .collect();
    match fs::read(&model_file) {
        Ok(bytes) => {
            debug!("Continuing simulation from `{}`.", model_file.display());

            let model = postcard::from_bytes(&bytes)
                .with_context(|| format!("could not read `{}`", model_file.display()))?;
            Ok((model, false))
        }
        Err(error) => match error.kind() {
            io::ErrorKind::NotFound => {
                debug!("Constructing a new simulation model.");
                Ok((new_simulation(&state_point)?, true))
            }
            _ => Err(error).with_context(|| format!("Could not read `{SIMULATION_FILE}`")),
        },
    }
}

/// Atomically write the simulation checkpoint.
///
/// # Errors
///
/// Returns an error when serialization or file I/O fails.
fn save_simulation<M: Serialize>(simulation: &M, job_directory: &Path) -> anyhow::Result<()> {
    let out_bytes: Vec<u8> = postcard::to_stdvec(simulation)?;
    let temporary_path = job_directory.join(format!("{SIMULATION_FILE}.in-progress"));
    let final_path = job_directory.join(SIMULATION_FILE);

    let mut file = File::create(&temporary_path)
        .with_context(|| format!("failed to create `{}`", temporary_path.display()))?;
    file.write_all(&out_bytes)
        .with_context(|| format!("failed to write `{}`", temporary_path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to sync `{}`", temporary_path.display()))?;
    drop(file);

    fs::rename(&temporary_path, &final_path).with_context(|| {
        format!(
            "failed to rename `{}` to `{}`",
            temporary_path.display(),
            final_path.display()
        )
    })?;

    Ok(())
}

/// Store one row in the log file
#[derive(ParquetRecordWriter)]
struct LogRecord {
    /// The current simulation step
    step: u64,
    /// Simulation execution time in seconds
    wall_time: f64,
    /// Total potential energy in the model's hamiltonian
    potential_energy: f64,
    /// Current system density in bodies per unit volume
    density: f64,
    /// Instantaneous pressure, when available
    pressure: Option<f64>,
    /// Total translational kinetic energy, when applicable
    translational_kinetic_energy: Option<f64>,
    /// Translational degrees of freedom, when applicable
    translational_degrees_of_freedom: Option<usize>,
    /// Total rotational kinetic energy, when applicable
    rotational_kinetic_energy: Option<f64>,
    /// Rotational degrees of freedom, when applicable
    rotational_degrees_of_freedom: Option<usize>,
    /// Energy of the translational thermostats used by the simulation, when available
    translational_thermostat_energy: Option<f64>,
    /// Energy of the rotational thermostats used by the simulation, when available
    rotational_thermostat_energy: Option<f64>,
}

/// Execute one validation simulation
///
/// - `directory`: The workspace directory to execute
/// - `action`: The model and protocol to execute. The directory's state point must match.
/// - `new_model`: Method that constructs a new model when there is no restart file in the
///   directory.
/// - `new_simulation`: Method that constructs the protocol from a newly prepared model
///   and its state point.
/// - `measure_pressure`: Callback that measures pressure from the completed step at log time.
/// - `total_steps`: The total number of steps to execute.
///
/// # Errors
///
/// Returns an error when the state point does not match `action`, or when model
/// preparation, protocol construction, file I/O, or `Simulation::advance` fails.
#[inline]
pub fn simulate_one<M, B, S, X, C, H, NM, NS, MP>(
    directory: &Path,
    action: &Action,
    new_model: NM,
    new_simulation: NS,
    mut measure_pressure: MP,
    total_steps: u64,
) -> anyhow::Result<()>
where
    NM: FnOnce(&StatePoint) -> anyhow::Result<Model<B, S, X, C, H>>,
    NS: FnOnce(Model<B, S, X, C, H>, &StatePoint) -> anyhow::Result<M>,
    MP: FnMut(&mut M) -> Option<f64>,
    M: DeserializeOwned + Serialize + ValidationSimulation<B, S, X, C, H> + Simulation,
    C: Volume,
    H: TotalEnergy<Microstate<B, S, X, C>>,
    HoomdGsdFile: AppendMicrostate<B, S, X, C>,
{
    let start = Instant::now();
    let (mut simulation, is_new) = get_simulation(directory, action, |state_point| {
        new_simulation(new_model(state_point)?, state_point)
    })
    .with_context(|| format!("error initializing model in `{}`", directory.display()))?;

    let job_directory: PathBuf = [Path::new("workspace"), directory].iter().collect();

    let trajectory_path = job_directory.join("trajectory.in-progress.gsd");
    let mut gsd_file = if is_new {
        HoomdGsdFile::create(&trajectory_path)
            .context("error creating trajectory.in-progress.gsd")?
    } else {
        HoomdGsdFile::open(&trajectory_path).context("error opening trajectory.in-progress.gsd")?
    };
    let mut parquet_logger =
        ParquetLogger::<LogRecord>::create_unique(job_directory.join("log.parquet"))
            .context("error creating `log.parquet`")?;
    let maybe_wall_time_limit = match env::var("ACTION_WALLTIME_IN_MINUTES") {
        Ok(value) => {
            let parsed_value = value
                .parse::<f64>()
                .context("error parsing ACTION_WALLTIME_IN_MINUTES")?;
            debug!("Limiting wall time to {parsed_value} minutes.");
            Some(parsed_value * 60.0)
        }
        Err(_) => None,
    };

    while simulation.step() < total_steps {
        if simulation.step().is_multiple_of(STATUS_WRITE_STEPS) {
            info!(
                "Step {} / {total_steps} ({:.0}%)",
                simulation.step(),
                simulation.step() as f64 / total_steps as f64 * 100.0
            );
        }
        simulation.advance()?;

        if simulation.step().is_multiple_of(GSD_WRITE_STEPS) {
            gsd_file
                .append_microstate(&simulation.model().microstate)
                .context("error writing frame to trajectory.in-progress.gsd")?
                .end()?;
        }

        let wall_time = start.elapsed().as_secs_f64();
        if simulation.step().is_multiple_of(LOG_WRITE_STEPS) {
            let pressure = measure_pressure(&mut simulation);
            let model = simulation.model();
            let potential_energy = model.hamiltonian.total_energy(&model.microstate);

            let num_bodies = model.microstate.bodies().len();
            let volume = model.microstate.boundary().volume();
            let density = num_bodies as f64 / volume;
            let (translational_kinetic_energy, translational_degrees_of_freedom) = simulation.translational_kinetic_energy().unzip();
            let (rotational_kinetic_energy, rotational_degrees_of_freedom) = simulation.rotational_kinetic_energy().unzip();

            let log_record = LogRecord {
                step: simulation.step(),
                wall_time,
                potential_energy,
                density,
                pressure,
                translational_kinetic_energy,
                translational_degrees_of_freedom,
                rotational_kinetic_energy,
                rotational_degrees_of_freedom,
                translational_thermostat_energy: simulation.translational_thermostat_energy(),
                rotational_thermostat_energy: simulation.rotational_thermostat_energy(),
            };

            parquet_logger
                .log(log_record)
                .context("error writing to log.parquet")?;
        }

        if let Some(wall_time_limit) = maybe_wall_time_limit
            && wall_time + WALL_TIME_BUFFER > wall_time_limit
        {
            info!("Stopping simulation, wall time limit reached.");
            break;
        }
    }

    save_simulation(&simulation, &job_directory)?;

    drop(gsd_file);

    if simulation.step() == total_steps {
        info!("Simulation complete.");
        fs::rename(
            job_directory.join("trajectory.in-progress.gsd"),
            job_directory.join("trajectory.gsd"),
        )
        .context("failed to rename `trajectory.in-progress.gsd` to `trajectory.gsd`")?;
    }

    Ok(())
}

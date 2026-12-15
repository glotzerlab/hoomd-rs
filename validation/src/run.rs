// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Run the standard validation protocols.

use hoomd_geometry::Volume;
use hoomd_gsd::hoomd::HoomdGsdFile;
use hoomd_interaction::{Rigid, TotalEnergy};
use hoomd_linear_algebra::matrix::Matrix;
use hoomd_mc::Cover;
use hoomd_md::{
    IsotropicVirialPressure, RotationalKineticEnergy, UpdateNetForceAndVirial,
    UpdateNetForceVirialAndTorque, isotropic_virial_pressure_with_kinetic_energy,
};
use hoomd_microstate::{
    AppendMicrostate, Microstate,
    property::{NetVirial, Orientation, Position},
};
use hoomd_simulation::Simulation;
use serde::{Serialize, de::DeserializeOwned};

use crate::{
    ConstantVolumeMolecularDynamics, Job, Model, NvtMonteCarlo, StatePoint, ValidationSimulation,
    simulate_one,
};

/// The degrees of freedom that a simulation evolves.
#[expect(
    clippy::exhaustive_enums,
    reason = "the validation crate is not published, so adding variants is not a breaking change"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    /// Evolve only the body positions (and momenta).
    Translation,
    /// Evolve the body positions and orientations (and their momenta).
    TranslationAndRotation,
}

/// Run NVT Monte Carlo on the given job.
///
/// - `prepare`: Construct the model when starting a new simulation.
/// - `body_interaction_range`: The largest distance between the positions of any two
///   interacting bodies. Used only when the state point requests parallel execution.
/// - `motion`: Whether to apply rotation trial moves in addition to translation.
/// - `measure_pressure`: Measure the pressure at log time (use [`mc_virial_pressure`]
///   when applicable).
///
/// # Errors
///
/// Returns an error when the simulation fails.
#[inline]
pub fn run_nvt_mc<B, S, X, C, H, V, R, K, P, MP>(
    job: &Job,
    prepare: P,
    body_interaction_range: f64,
    motion: Motion,
    mut measure_pressure: MP,
) -> anyhow::Result<()>
where
    P: FnOnce(&StatePoint) -> anyhow::Result<Model<B, S, X, C, H>>,
    MP: FnMut(&mut Model<B, S, X, C, H>) -> Option<f64>,
    B: Orientation<Rotation = R> + Position<Position = V>,
    C: Cover<V, Checkerboard = K> + Volume,
    K: Default,
    H: TotalEnergy<Microstate<B, S, X, C>>,
    HoomdGsdFile: AppendMicrostate<B, S, X, C>,
    NvtMonteCarlo<B, S, X, C, H, V, R, K>:
        Serialize + DeserializeOwned + Simulation + ValidationSimulation<B, S, X, C, H>,
{
    simulate_one(
        job,
        prepare,
        |model, state_point| {
            let parallel_range = state_point
                .parallel
                .then(|| body_interaction_range.try_into())
                .transpose()?;
            let simulation = NvtMonteCarlo::new(model, parallel_range);
            Ok(match motion {
                Motion::Translation => simulation,
                Motion::TranslationAndRotation => simulation.with_rotation(),
            })
        },
        |simulation| measure_pressure(simulation.model_mut()),
    )
}

/// Run constant-volume molecular dynamics on the given job.
///
/// - `prepare`: Construct the model when starting a new simulation.
/// - `delta_t`: The step size.
/// - `thermostat`: The thermostat to apply to each enabled degree of freedom
///   (use `NoThermostat` for NVE).
/// - `motion`: Whether to integrate rotational degrees of freedom in addition to translation.
///
/// Log the instantaneous virial pressure.
///
/// # Errors
///
/// Returns an error when the simulation fails.
#[inline]
pub fn run_md<T, B, S, X, C, H, P>(
    job: &Job,
    prepare: P,
    delta_t: f64,
    thermostat: T,
    motion: Motion,
) -> anyhow::Result<()>
where
    P: FnOnce(&StatePoint) -> anyhow::Result<Model<B, S, X, C, H>>,
    T: Clone,
    H: Clone + TotalEnergy<Microstate<B, S, X, C>>,
    C: Volume,
    HoomdGsdFile: AppendMicrostate<B, S, X, C>,
    Microstate<B, S, X, C>: IsotropicVirialPressure
        + RotationalKineticEnergy<B, S>
        + UpdateNetForceAndVirial<Rigid<H>>
        + UpdateNetForceVirialAndTorque<Rigid<H>>,
    ConstantVolumeMolecularDynamics<T, B, S, X, C, H>:
        Serialize + DeserializeOwned + Simulation + ValidationSimulation<B, S, X, C, H>,
{
    simulate_one(
        job,
        prepare,
        |model, _| {
            let builder =
                ConstantVolumeMolecularDynamics::builder(model, delta_t).thermostat(thermostat);
            match motion {
                Motion::Translation => builder.try_build(),
                Motion::TranslationAndRotation => builder.integrate_rotation().try_build(),
            }
        },
        |simulation| Some(simulation.model().microstate.isotropic_virial_pressure()),
    )
}

/// Compute the virial pressure in a Monte Carlo simulation.
///
/// Use the ideal gas translational kinetic energy at the macrostate temperature.
#[inline]
pub fn mc_virial_pressure<const N: usize, B, S, X, C, H>(
    model: &mut Model<B, S, X, C, H>,
) -> Option<f64>
where
    B: NetVirial<NetVirial = Matrix<N, N>>,
    C: Volume,
    H: Clone,
    Microstate<B, S, X, C>: UpdateNetForceAndVirial<Rigid<H>>,
{
    let microstate = &mut model.microstate;
    let kinetic_energy =
        N as f64 / 2.0 * microstate.bodies().len() as f64 * model.macrostate.temperature;
    microstate.update_net_force_and_virial(&Rigid(model.hamiltonian.clone()));
    Some(isotropic_virial_pressure_with_kinetic_energy(
        microstate,
        kinetic_energy,
    ))
}

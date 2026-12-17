// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Validate hard disk simulations

use hoomd_interaction::{MaximumInteractionRange, PairwiseCutoff, pairwise::HardSphere};
use hoomd_microstate::property::{OrientedPoint, Point};
use hoomd_vector::{Angle, Cartesian};
use validation::{
    FluidModel, InsertionDensity, Job, Model, Motion, Parameters, Protocol, StatePoint,
    ValidationModel, random_fluid, run_nvt_mc,
};

/// Hard disk sites are points in 2D.
type SiteProperties = Point<Cartesian<2>>;
/// Hard disk bodies are oriented points in 2D.
type BodyProperties = OrientedPoint<Cartesian<2>, Angle>;
/// The hard disk interaction type
type Hamiltonian = PairwiseCutoff<HardSphere>;
/// The hard disk model type.
type HardDiskModel = FluidModel<2, BodyProperties, SiteProperties, Hamiltonian>;

/// The hard disk interaction.
const HAMILTONIAN: Hamiltonian = PairwiseCutoff(HardSphere { diameter: 1.0 });

/// Validate hard disks.
struct HardDisk;

impl ValidationModel for HardDisk {
    const NAME: &'static str = env!("CARGO_BIN_NAME");
    const PROTOCOLS: &'static [Protocol] = &[Protocol::NvtMc];
    // The reference state point is from: http://dx.doi.org/10.1016/j.jcp.2013.07.023
    const PARAMETERS: Parameters = Parameters {
        density: 0.888_721_202_225_143_5, // packing fraction 0.698
        pressure: 9.17079,
        temperature: 1.0,
        num_bodies: 128_usize.pow(2),
    };
    const TOTAL_STEPS: u64 = 600_000;

    fn simulate(protocol: Protocol, job: &Job) -> anyhow::Result<()> {
        let range = HAMILTONIAN.maximum_interaction_range();
        match protocol {
            // TODO: Measure pressure with SDF.
            Protocol::NvtMc => run_nvt_mc(job, prepare, range, Motion::Translation, |_| None),
            _ => unreachable!("{protocol} is not in PROTOCOLS"),
        }
    }
}

/// Prepare the initial configuration.
fn prepare(state_point: &StatePoint) -> anyhow::Result<HardDiskModel> {
    let microstate = random_fluid(
        state_point,
        HAMILTONIAN.maximum_interaction_range(),
        vec![SiteProperties::default()],
        InsertionDensity::Dilute,
    )?;

    Ok(Model {
        microstate,
        hamiltonian: HAMILTONIAN,
        macrostate: state_point.macrostate(),
    })
}

fn main() -> anyhow::Result<()> {
    validation::main::<HardDisk>()
}

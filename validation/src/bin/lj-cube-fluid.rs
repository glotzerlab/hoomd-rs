// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Validate Lennard-Jones rigid cube fluid simulations

use hoomd_interaction::{
    MaximumInteractionRange, PairwiseCutoff,
    pairwise::Isotropic,
    univariate::{LennardJones, Xplor},
};
use hoomd_md::{
    method::{ConstantVolume, Langevin},
    modify::{
        ThermalizeAngularMomentum, ThermalizeMomentum, ZeroCenterAngularMomentum,
        ZeroCenterMomentum,
    },
    thermostat::{Bussi, NoséHooverChain},
};
use hoomd_microstate::property::{DynamicOrientedPoint, Point};
use hoomd_utility::{positive_real, valid::PositiveReal};
use hoomd_vector::{Cartesian, Versor};
use validation::{
    FluidModel, InsertionDensity, Job, Model, Motion, Parameters, Protocol, StatePoint,
    ValidationModel, mc_virial_pressure, random_fluid, run_md, run_nvt_mc,
};

/// Lennard-Jones sites are points in 3D.
type SiteProperties = Point<Cartesian<3>>;
/// Lennard-Jones cubes are rigid bodies with sites at the cube vertices.
type BodyProperties = DynamicOrientedPoint<Cartesian<3>, Versor>;
/// The Lennard-Jones interaction type
type Hamiltonian = PairwiseCutoff<Isotropic<Xplor<LennardJones>>>;
/// The Lennard-Jones cube model type.
type LennardJonesCubeModel = FluidModel<3, BodyProperties, SiteProperties, Hamiltonian>;

/// The Lennard-Jones interaction.
const HAMILTONIAN: Hamiltonian = PairwiseCutoff(Isotropic {
    r_cut: 2.5,
    interaction: Xplor {
        r_cut: 2.5,
        r_smooth: 2.0,
        f: LennardJones {
            epsilon: 0.25,
            sigma: 1.0,
        },
    },
});
/// The largest distance between a site and its body's position.
const BODY_RADIUS: f64 = 0.866_025_403_784_438_6; // sqrt(3) / 2
/// Time constant for the Nosé-Hoover chain thermostat.
const THERMOSTAT_TAU: PositiveReal = positive_real!(0.5);
/// Step size (for MD)
const DELTA_T: f64 = 0.001;

/// Validate the Lennard-Jones cube fluid.
struct LennardJonesCubeFluid;

impl ValidationModel for LennardJonesCubeFluid {
    const NAME: &'static str = env!("CARGO_BIN_NAME");
    const PROTOCOLS: &'static [Protocol] = &[
        Protocol::NvtMc,
        Protocol::NvtMdBussi,
        Protocol::NvtMdNhc,
        Protocol::NvtMdLangevin,
        Protocol::NveMd,
    ];
    const PARAMETERS: Parameters = Parameters {
        density: 0.04,
        pressure: 0.106_760_246_368_239_18,
        temperature: 1.5,
        num_bodies: 8_usize.pow(3),
    };
    const TOTAL_STEPS: u64 = 600_000;

    fn simulate(protocol: Protocol, job: &Job) -> anyhow::Result<()> {
        let range = HAMILTONIAN.maximum_interaction_range() + 2.0 * BODY_RADIUS;
        let motion = Motion::TranslationAndRotation;
        let constant_volume = ConstantVolume::builder(DELTA_T);
        match protocol {
            Protocol::NvtMc => run_nvt_mc(job, prepare, range, motion, mc_virial_pressure),
            Protocol::NvtMdBussi => {
                let integrator = constant_volume.thermostat(Bussi::default()).build();
                run_md(job, prepare, integrator, motion)
            }
            Protocol::NvtMdNhc => {
                let integrator = constant_volume
                    .thermostat(NoséHooverChain::<3>::zero(THERMOSTAT_TAU))
                    .build();
                run_md(job, prepare, integrator, motion)
            }
            Protocol::NvtMdLangevin => run_md(job, prepare, Langevin { delta_t: DELTA_T }, motion),
            Protocol::NveMd => run_md(job, prepare, constant_volume.build(), motion),
            Protocol::NptMc => unreachable!("{protocol} is not in PROTOCOLS"),
        }
    }
}

/// Prepare the initial configuration.
fn prepare(state_point: &StatePoint) -> anyhow::Result<LennardJonesCubeModel> {
    let cube_vertices = [
        (-0.5, -0.5, -0.5),
        (-0.5, -0.5, 0.5),
        (-0.5, 0.5, -0.5),
        (-0.5, 0.5, 0.5),
        (0.5, -0.5, -0.5),
        (0.5, -0.5, 0.5),
        (0.5, 0.5, -0.5),
        (0.5, 0.5, 0.5),
    ];

    let mut microstate = random_fluid(
        state_point,
        HAMILTONIAN.maximum_interaction_range(),
        cube_vertices
            .into_iter()
            .map(|vertex| Point::new(Cartesian::from(vertex)))
            .collect(),
        InsertionDensity::Target,
    )?;

    microstate.thermalize_momentum(state_point.temperature);
    microstate.zero_center_momentum();
    microstate.thermalize_angular_momentum(state_point.temperature);
    microstate.zero_center_angular_momentum();

    Ok(Model {
        microstate,
        hamiltonian: HAMILTONIAN,
        macrostate: state_point.macrostate(),
    })
}

fn main() -> anyhow::Result<()> {
    validation::main::<LennardJonesCubeFluid>()
}

use std::f64::consts::PI;

// ANCHOR: all
// ANCHOR: use
use anyhow::{Context, anyhow};
use parquet_derive::ParquetRecordWriter;

use hoomd_geometry::{
    Volume,
    shape::{Circle, Rectangle},
};
use hoomd_interaction::{
    DeltaEnergyInsert, MaximumInteractionRange, PairwiseCutoff, SitePairEnergy,
    pairwise::{
        AngularMask, Anisotropic, HardSphere, Isotropic, angular_mask::Patch,
    },
    univariate::{Boxcar, Expanded, OverlapPenalty},
};
use hoomd_mc::{
    Count, QuickCompress, QuickInsert, Rotate, Sweep, Translate, TuneOptions,
    UniformIn,
};
use hoomd_microstate::{
    Body, Microstate, SiteKey, boundary::Periodic, property::OrientedPoint,
};
use hoomd_simulation::{Simulation, macrostate::Isothermal};
use hoomd_spatial::VecCell;
use hoomd_utility::positive_real;
use hoomd_vector::{Angle, Cartesian};
// ANCHOR_END: use

// ANCHOR: type_aliases
type PositionVector = Cartesian<2>;
type Orientation = Angle;
type BodyProperties = OrientedPoint<PositionVector, Orientation>;
type SiteProperties = OrientedPoint<PositionVector, Orientation>;
// ANCHOR_END: type_aliases

const INITIALIZE_TUNE_EVERY_STEPS: u64 = 100;
const EQUILIBRATE_TUNE_EVERY_STEPS: u64 = 2_000;

// ANCHOR: place_seed
impl SeededSelfAssembly {
    /// Place a crystal seed in the microstate.
    fn place_seed(
        microstate: &mut Microstate<
            BodyProperties,
            SiteProperties,
            VecCell<SiteKey, 2>,
            Periodic<Rectangle>,
        >,
        hamiltonian: &PairwiseCutoff<SitePairInteraction>,
    ) -> anyhow::Result<()> {
        let r = 1.03;
        let hexagon: Vec<_> = (0..6)
            .map(|i| {
                let theta = 2.0 * PI * (i as f64) / 6.0;
                OrientedPoint {
                    position: Cartesian::from([
                        r * theta.cos(),
                        r * theta.sin(),
                    ]),
                    orientation: Angle::from(theta),
                }
            })
            .collect();

        for oriented_point in &hexagon {
            microstate.add_body(Body {
                properties: *oriented_point,
                sites: vec![SiteProperties::default()],
            })?;
        }
        // ANCHOR_END: place_seed

        // ANCHOR: place_second_ring
        for i in 0..6 {
            let theta = 2.0 * PI * (i as f64) / 6.0;
            for oriented_point in &hexagon {
                let new_oriented_point = OrientedPoint {
                    position: oriented_point.position
                        + Cartesian::from([
                            2.0 * r * theta.cos(),
                            2.0 * r * theta.sin(),
                        ]),
                    ..*oriented_point
                };
                let new_body = Body {
                    properties: new_oriented_point,
                    sites: vec![SiteProperties::default()],
                };

                let delta_e =
                    hamiltonian.delta_energy_insert(microstate, &new_body);
                if delta_e.is_finite() {
                    microstate.add_body(new_body)?;
                }
            }
        }

        Ok(())
    }
    // ANCHOR_END: place_second_ring

    // ANCHOR: simulation_new
    /// Construct a new seeded self-assembly simulation.
    fn new() -> anyhow::Result<SeededSelfAssembly> {
        let initial_packing_fraction = 0.3;
        let target_packing_fraction = 0.3;
        let n_disks = 512;
        const MAXIMUM_DISTANCE: f64 = 0.07;
        const MAXIMUM_ROTATION: f64 = 0.04;
        const SIGMA: f64 = 1.0;
        let patch_interaction_range = 1.12;
        let patch_half_angle = 37.0_f64.to_radians();
        let patch_energy = -5.8;
        let macrostate = Isothermal { temperature: 1.0 };

        let hard_disk = HardSphere { diameter: SIGMA };

        let boxcar = Boxcar {
            epsilon: patch_energy,
            left: 0.0,
            right: patch_interaction_range,
        };
        let masks = [
            Patch {
                director: [0.0, 1.0].try_into()?,
                cos_delta: patch_half_angle.cos(),
            },
            Patch {
                director: [0.0, -1.0].try_into()?,
                cos_delta: patch_half_angle.cos(),
            },
        ];
        let angular_mask = Anisotropic {
            interaction: AngularMask::new(boxcar, masks),
            r_cut: patch_interaction_range,
        };

        let hamiltonian = PairwiseCutoff(SitePairInteraction {
            hard_disk,
            angular_mask,
        });

        let overlap_penalty = Isotropic {
            interaction: Expanded {
                delta: SIGMA,
                f: OverlapPenalty::default(),
            },
            r_cut: SIGMA,
        };

        let overlap_penalty_hamiltonian = PairwiseCutoff(overlap_penalty);

        let circle = Circle {
            radius: positive_real!(SIGMA / 2.0),
        };
        let initial_box_volume =
            n_disks as f64 * circle.volume() / initial_packing_fraction;
        let initial_box_edge_length = initial_box_volume.sqrt();
        let square =
            Rectangle::with_equal_edges(initial_box_edge_length.try_into()?);
        let periodic_square =
            Periodic::new(hamiltonian.maximum_interaction_range(), square)?;

        let vec_cell = VecCell::builder()
            .nominal_search_radius(
                hamiltonian.maximum_interaction_range().try_into()?,
            )
            .build();
        // ANCHOR_END: simulation_new
        // ANCHOR: microstate
        let mut microstate = Microstate::builder()
            .boundary(periodic_square)
            .spatial_data(vec_cell)
            .seed(10)
            .try_build()?;

        Self::place_seed(&mut microstate, &hamiltonian)?;
        // ANCHOR_END: microstate

        // ANCHOR: quick_insert
        let distribution = UniformIn {
            boundary: microstate.boundary().clone(),
            template_sites: vec![SiteProperties::default()],
        };
        let quick_insert =
            QuickInsert::new(distribution, n_disks - microstate.bodies().len());
        // ANCHOR_END: quick_insert

        // ANCHOR: simulation_new_remainder
        let translate =
            Translate::with_maximum_distance(positive_real!(MAXIMUM_DISTANCE));
        let translate_sweep = Sweep(translate);

        let rotate =
            Rotate::with_maximum_rotation(positive_real!(MAXIMUM_ROTATION));
        let rotate_sweep = Sweep(rotate);

        let target_box_volume =
            n_disks as f64 * circle.volume() / target_packing_fraction;
        let quick_compress =
            QuickCompress::with_target_volume(target_box_volume.try_into()?);

        Ok(SeededSelfAssembly {
            seed_size: microstate.bodies().len(),
            microstate,
            overlap_penalty_hamiltonian,
            hamiltonian,
            translate_sweep,
            rotate_sweep,
            translate_tune_count: Count::default(),
            rotate_tune_count: Count::default(),
            quick_insert,
            quick_compress,
            macrostate,
            phase: Phase::Initialize,
        })
    }
}
// ANCHOR_END: simulation_new_remainder

// ANCHOR: initialize
impl SeededSelfAssembly {
    fn initialize(&mut self) -> anyhow::Result<()> {
        if self.quick_insert.is_complete() {
            self.quick_compress.apply(
                &mut self.microstate,
                &self.overlap_penalty_hamiltonian,
                |body| body.tag >= self.seed_size,
            );
        } else {
            self.quick_insert
                .apply(&mut self.microstate, &self.overlap_penalty_hamiltonian);
        }

        if self.quick_compress.is_complete() {
            self.phase = Phase::Equilibrate;
            println!(
                "Initialization complete at step {}.",
                self.microstate.step()
            );

            return Ok(());
        }

        self.translate_tune_count += self.translate_sweep.apply_with_filter(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            &Isothermal { temperature: 1.0 },
            |body| body.tag >= self.seed_size,
        );

        self.rotate_tune_count += self.rotate_sweep.apply_with_filter(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            &Isothermal { temperature: 1.0 },
            |body| body.tag >= self.seed_size,
        );

        if self
            .microstate
            .step()
            .is_multiple_of(INITIALIZE_TUNE_EVERY_STEPS)
        {
            self.tune_move_sizes();
        }

        if self.step() >= 20_000 {
            let n = self.microstate.bodies().len();
            let target_n = self.quick_insert.target();
            let volume = self.microstate.boundary().volume();
            let target_volume = self.quick_compress.target_volume();
            return Err(anyhow!(
                "inserted {n}/{target_n} bodies and compressed to {volume} / {target_volume}"
            ));
        }

        Ok(())
    }
    // ANCHOR_END: initialize

    // ANCHOR: equilibrate
    fn equilibrate(&mut self) {
        self.translate_tune_count += self.translate_sweep.apply_with_filter(
            &mut self.microstate,
            &self.hamiltonian,
            &self.macrostate,
            |body| body.tag >= self.seed_size,
        );

        self.rotate_tune_count += self.rotate_sweep.apply_with_filter(
            &mut self.microstate,
            &self.hamiltonian,
            &self.macrostate,
            |body| body.tag >= self.seed_size,
        );

        if self
            .microstate
            .step()
            .is_multiple_of(EQUILIBRATE_TUNE_EVERY_STEPS)
        {
            self.tune_move_sizes();
        }
    }
    // ANCHOR_END: equilibrate

    /// Adjust the trial move sizes to achieve the target acceptance ratio.
    fn tune_move_sizes(&mut self) {
        let tune_options = TuneOptions::default();

        if self.translate_tune_count.total() > tune_options.samples as u64 {
            hoomd_mc::tune_by_scaling(
                &mut self.translate_sweep.0,
                tune_options.target_acceptance,
                &self.translate_tune_count,
            );
            self.translate_sweep.0.limit_to(positive_real!(0.2));
            self.translate_tune_count = Count::default();
        }

        if self.rotate_tune_count.total() > tune_options.samples as u64 {
            hoomd_mc::tune_by_scaling(
                &mut self.rotate_sweep.0,
                tune_options.target_acceptance,
                &self.rotate_tune_count,
            );
            self.rotate_tune_count = Count::default();
        }
    }
}

#[cfg_attr(feature = "bevy", derive(Resource))]
struct SeededSelfAssembly {
    /// Positions of all the bodies in the simulation.
    microstate: Microstate<
        BodyProperties,
        SiteProperties,
        VecCell<SiteKey, 2>,
        Periodic<Rectangle>,
    >,
    /// How sites interact with other sites and fields.
    hamiltonian: PairwiseCutoff<SitePairInteraction>,
    /// Trial moves to apply.
    translate_sweep: Sweep<Translate<PositionVector>>,
    /// Trial moves to apply.
    rotate_sweep: Sweep<Rotate<Orientation>>,
    /// Translate move counts since the last tuning.
    translate_tune_count: Count,
    /// Rotate move counts since the last tuning.
    rotate_tune_count: Count,
    /// Temperature set point.
    macrostate: Isothermal,
    /// Quick insert algorithm.
    quick_insert: QuickInsert<UniformIn<SiteProperties, Periodic<Rectangle>>>,
    /// Quick compress algorithm
    quick_compress: QuickCompress<Periodic<Rectangle>>,
    /// How sites interact during compression.
    overlap_penalty_hamiltonian:
        PairwiseCutoff<Isotropic<Expanded<OverlapPenalty>>>,
    /// The current phase of the simulation.
    phase: Phase,
    /// Number of bodies in the seed.
    seed_size: usize,
}

enum Phase {
    Initialize,
    Equilibrate,
}

impl Simulation for SeededSelfAssembly {
    /// Advance the simulation forward one step.
    fn advance(&mut self) -> anyhow::Result<()> {
        match self.phase {
            Phase::Initialize => {
                self.initialize().context("failed to initialize")?
            }
            Phase::Equilibrate => self.equilibrate(),
        }

        self.microstate.increment_step();

        Ok(())
    }

    /// Get the current simulation step.
    fn step(&self) -> u64 {
        self.microstate.step()
    }
}

#[derive(MaximumInteractionRange, SitePairEnergy)]
struct SitePairInteraction {
    hard_disk: HardSphere,
    angular_mask: Anisotropic<AngularMask<Boxcar, PositionVector>>,
}

/// A single entry in the log.
#[derive(ParquetRecordWriter)]
pub struct LogRecord {
    /// The simulation step.
    step: u64,

    /// Total system potential energy.
    potential_energy: f64,

    /// Temperature.
    temperature: f64,
}

// Remove the cfg(not(...)) line when using this code outside the hoomd-rs/examples directory.
#[cfg(not(feature = "bevy"))]
fn main() -> anyhow::Result<()> {
    use hoomd_gsd::hoomd::HoomdGsdFile;
    use hoomd_interaction::TotalEnergy;
    use hoomd_microstate::AppendMicrostate;
    use hoomd_utility::data::ParquetLogger;
    // ANCHOR_END: main
    // ANCHOR: log_open
    let mut parquet_logger =
        ParquetLogger::<LogRecord>::create("seeded-self-assembly.parquet")?;
    // ANCHOR_END: log_open

    // ANCHOR: run_simulation
    let mut simulation = SeededSelfAssembly::new()?;
    let mut hoomd_gsd_file = HoomdGsdFile::create("seeded-self-assembly.gsd")?;

    for _ in 0..1_000_000 {
        simulation.advance()?;

        if simulation.step().is_multiple_of(10_000) {
            hoomd_gsd_file
                .append_microstate(&simulation.microstate)?
                .end()?;
        }
        // ANCHOR_END: run_simulation

        // ANCHOR: write_log
        if simulation.step().is_multiple_of(1_000) {
            parquet_logger.log(LogRecord {
                step: simulation.microstate.step(),
                potential_energy: simulation
                    .hamiltonian
                    .total_energy(&simulation.microstate),
                temperature: simulation.macrostate.temperature,
            })?;
        }
    }
    // ANCHOR_END: write_log

    // ANCHOR: exit
    Ok(())
}
// ANCHOR_END: all

#[cfg(feature = "bevy")]
mod seeded_self_assembly_interactive;
#[cfg(feature = "bevy")]
use bevy::prelude::Resource;
#[cfg(feature = "bevy")]
use seeded_self_assembly_interactive::main;

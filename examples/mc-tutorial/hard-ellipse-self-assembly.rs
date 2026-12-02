// ANCHOR: all
// ANCHOR: use
use anyhow::{Context, anyhow};

use hoomd_geometry::{
    Volume,
    shape::{Ellipse, Rectangle},
};
use hoomd_interaction::{
    MaximumInteractionRange, PairwiseCutoff,
    pairwise::{Anisotropic, ApproximateShapeOverlap, HardShape},
    univariate::OverlapPenalty,
};
use hoomd_mc::{
    Count, QuickCompress, QuickInsert, Rotate, Sweep, Translate, Trial,
    TuneOptions, UniformIn,
};
use hoomd_microstate::{
    Microstate, SiteKey, boundary::Periodic, property::OrientedPoint,
};
use hoomd_simulation::{Simulation, macrostate::Isothermal};
use hoomd_spatial::VecCell;
use hoomd_utility::positive_real;
use hoomd_vector::{self, Angle, Cartesian};
// ANCHOR_END: use

// ANCHOR: type_aliases
type PositionVector = Cartesian<2>;
type Orientation = Angle;
type BodyProperties = OrientedPoint<PositionVector, Orientation>;
type SiteProperties = OrientedPoint<PositionVector, Orientation>;
// ANCHOR_END: type_aliases

// ANCHOR: tune_constants
const INITIALIZE_TUNE_EVERY_STEPS: u64 = 100;
const EQUILIBRATE_TUNE_EVERY_STEPS: u64 = 2_000;
// ANCHOR_END: tune_constants

#[cfg_attr(feature = "bevy", derive(Resource))]
// ANCHOR: simulation_struct
struct HardEllipseSelfAssembly {
    /// Positions and orientations of all the bodies in the simulation.
    microstate: Microstate<
        BodyProperties,
        SiteProperties,
        VecCell<SiteKey, 2>,
        Periodic<Rectangle>,
    >,
    /// How sites interact with other sites and fields.
    hamiltonian: PairwiseCutoff<HardShape<Ellipse>>,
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
    /// Quick compress algorithm.
    quick_compress: QuickCompress<Periodic<Rectangle>>,
    /// Quick insert algorithm.
    quick_insert: QuickInsert<UniformIn<SiteProperties, Periodic<Rectangle>>>,
    /// How sites interact when inserted and compressed.
    overlap_penalty_hamiltonian: PairwiseCutoff<
        Anisotropic<ApproximateShapeOverlap<OverlapPenalty, Ellipse>>,
    >,
    /// The current phase of the simulation.
    phase: Phase,
}
// ANCHOR_END: simulation_struct

// ANCHOR: phase
enum Phase {
    Initialize,
    Equilibrate,
}
// ANCHOR_END: phase

// ANCHOR: simulation_new
impl HardEllipseSelfAssembly {
    /// Construct a new hard ellipse self-assembly simulation.
    fn new() -> anyhow::Result<HardEllipseSelfAssembly> {
        // ANCHOR_END: simulation_new
        // ANCHOR: parameters
        let initial_packing_fraction = 0.4;
        let target_packing_fraction = 0.7;
        let n_bodies = 512;
        const MAXIMUM_DISTANCE: f64 = 0.07;
        const MAXIMUM_ROTATION: f64 = 0.3;
        const SIGMA: f64 = 1.0;
        const ASPECT: f64 = 5.0;
        let macrostate = Isothermal { temperature: 1.0 };
        const {
            assert!(ASPECT >= 1.0);
        }
        // ANCHOR_END: parameters

        // ANCHOR: hamiltonian
        let ellipse = Ellipse::with_semi_axes([
            positive_real!(SIGMA / 2.0),
            positive_real!(SIGMA / ASPECT / 2.0),
        ]);
        let hamiltonian = PairwiseCutoff(HardShape(ellipse.clone()));
        // ANCHOR_END: hamiltonian

        // ANCHOR: periodic
        let initial_box_volume =
            n_bodies as f64 * ellipse.volume() / initial_packing_fraction;
        let initial_box_edge_length = initial_box_volume.sqrt();
        let square =
            Rectangle::with_equal_edges(initial_box_edge_length.try_into()?);
        let periodic_square =
            Periodic::new(hamiltonian.maximum_interaction_range(), square)?;
        // ANCHOR_END: periodic

        // ANCHOR: microstate
        let vec_cell = VecCell::builder()
            .nominal_search_radius(
                hamiltonian.maximum_interaction_range().try_into()?,
            )
            .build();
        let microstate = Microstate::builder()
            .boundary(periodic_square)
            .spatial_data(vec_cell)
            .try_build()?;
        // ANCHOR_END: microstate

        // ANCHOR: trial_moves
        let translate =
            Translate::with_maximum_distance(positive_real!(MAXIMUM_DISTANCE));
        let translate_sweep = Sweep(translate);

        let rotate =
            Rotate::with_maximum_rotation(positive_real!(MAXIMUM_ROTATION));
        let rotate_sweep = Sweep(rotate);
        // ANCHOR_END: trial_moves

        // ANCHOR: quick_insert
        let distribution = UniformIn {
            boundary: microstate.boundary().clone(),
            template_sites: vec![SiteProperties::default()],
        };
        let quick_insert = QuickInsert::new(distribution, n_bodies);
        // ANCHOR_END: quick_insert

        // ANCHOR: quick_compress
        let target_box_volume =
            n_bodies as f64 * ellipse.volume() / target_packing_fraction;
        let quick_compress =
            QuickCompress::with_target_volume(target_box_volume.try_into()?);
        // ANCHOR_END: quick_compress

        // ANCHOR: overlap_penalty_hamiltonian
        let approximate_shape_overlap = Anisotropic {
            interaction: ApproximateShapeOverlap::new(
                ellipse,
                OverlapPenalty::default(),
                positive_real!(0.01),
            ),
            r_cut: SIGMA,
        };

        let overlap_penalty_hamiltonian =
            PairwiseCutoff(approximate_shape_overlap);
        // ANCHOR_END: overlap_penalty_hamiltonian

        // ANCHOR: struct_initialize
        Ok(HardEllipseSelfAssembly {
            microstate,
            overlap_penalty_hamiltonian,
            hamiltonian,
            translate_sweep,
            rotate_sweep,
            translate_tune_count: Count::default(),
            rotate_tune_count: Count::default(),
            quick_compress,
            quick_insert,
            macrostate,
            phase: Phase::Initialize,
        })
    }
}
// ANCHOR_END: struct_initialize

// ANCHOR: impl_simulation
impl Simulation for HardEllipseSelfAssembly {
    // ANCHOR_END: impl_simulation
    // ANCHOR: advance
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
    // ANCHOR_END: advance

    // ANCHOR: step
    /// Get the current simulation step.
    fn step(&self) -> u64 {
        self.microstate.step()
    }
}
// ANCHOR_END: step

// ANCHOR: inherent_simulation
impl HardEllipseSelfAssembly {
    // ANCHOR_END: inherent_simulation
    // ANCHOR: initialize
    fn initialize(&mut self) -> anyhow::Result<()> {
        // ANCHOR_END: initialize
        // ANCHOR: apply_quick_insert_compress
        if self.quick_insert.is_complete() {
            self.quick_compress.apply(
                &mut self.microstate,
                &self.overlap_penalty_hamiltonian,
                |_| true,
            );
        } else {
            self.quick_insert
                .apply(&mut self.microstate, &self.overlap_penalty_hamiltonian);
        }
        // ANCHOR_END: apply_quick_insert_compress

        // ANCHOR: state_transition
        if self.quick_compress.is_complete() {
            self.phase = Phase::Equilibrate;
            println!(
                "Initialization complete at step {}.",
                self.microstate.step()
            );

            return Ok(());
        }
        // ANCHOR_END: state_transition

        // ANCHOR: initialize_trial_moves
        self.translate_tune_count += self.translate_sweep.apply(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            &Isothermal { temperature: 1.0 },
        );

        self.rotate_tune_count += self.rotate_sweep.apply(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            &Isothermal { temperature: 1.0 },
        );

        if self
            .microstate
            .step()
            .is_multiple_of(INITIALIZE_TUNE_EVERY_STEPS)
        {
            self.tune_move_sizes();
        }
        // ANCHOR_END: initialize_trial_moves

        // ANCHOR: failed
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
    // ANCHOR_END: failed

    // ANCHOR: equilibrate
    fn equilibrate(&mut self) {
        self.translate_tune_count += self.translate_sweep.apply(
            &mut self.microstate,
            &self.hamiltonian,
            &self.macrostate,
        );

        self.rotate_tune_count += self.rotate_sweep.apply(
            &mut self.microstate,
            &self.hamiltonian,
            &self.macrostate,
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

    // ANCHOR: tune_move_sizes
    /// Adjust the trial move sizes to achieve the target acceptance ratio.
    fn tune_move_sizes(&mut self) {
        let tune_options = TuneOptions::default();

        if self.translate_tune_count.total() > tune_options.samples as u64 {
            hoomd_mc::tune_by_scaling(
                &mut self.translate_sweep.0,
                tune_options.target_acceptance,
                &self.translate_tune_count,
            );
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
// ANCHOR_END: tune_move_sizes

// Remove the cfg(not(...)) line when using this code outside the hoomd-rs/examples directory.
#[cfg(not(feature = "bevy"))]
// ANCHOR: main
fn main() -> anyhow::Result<()> {
    use hoomd_gsd::hoomd::HoomdGsdFile;
    use hoomd_microstate::AppendMicrostate;

    let mut simulation = HardEllipseSelfAssembly::new()?;
    let mut hoomd_gsd_file =
        HoomdGsdFile::create("hard-ellipse-self-assembly.gsd")?;

    for _ in 0..100_000 {
        simulation.advance()?;

        if simulation.step().is_multiple_of(10_000) {
            hoomd_gsd_file
                .append_microstate(&simulation.microstate)?
                .end()?;
        }
    }

    Ok(())
}
// ANCHOR_END: main
// ANCHOR_END: all

#[cfg(feature = "bevy")]
mod hard_ellipse_self_assembly_interactive;
#[cfg(feature = "bevy")]
use bevy::prelude::Resource;
#[cfg(feature = "bevy")]
use hard_ellipse_self_assembly_interactive::main;

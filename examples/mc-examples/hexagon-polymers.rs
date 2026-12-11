// ANCHOR: all
use hoomd_geometry::{
    Volume,
    shape::{ConvexPolygon, ConvexSurfaceMesh2d, Rectangle},
};
use hoomd_interaction::{
    BondCutoff, DeltaEnergyOne, MaximumInteractionRange, PairwiseCutoff,
    TotalEnergy,
    pairwise::{Anisotropic, ApproximateShapeOverlap, HardShape, Isotropic},
    univariate::{Boxcar, OverlapPenalty},
};
use hoomd_mc::{
    Count, QuickCompress, Rotate, Sweep, Translate, Trial, TuneOptions,
    tune_by_scaling,
};
use hoomd_microstate::{
    Body, Microstate, Replicate, SiteKey, boundary::Periodic,
    property::OrientedPoint,
};
use hoomd_simulation::{Simulation, macrostate::Isothermal};
use hoomd_spatial::VecCell;
use hoomd_utility::{positive_real, valid::PositiveReal};
use hoomd_vector::{Angle, Cartesian};

const CHAIN_LENGTH: usize = 8;
const CELLS_PER_SIDE: usize = 11;
const TARGET_PACKING_FRACTION: f64 = 0.45;
const MAX_BOND_LENGTH: f64 = 1.2;
const BOND_CUTOFF: f64 = 1.5;

const INITIALIZE_TUNE_EVERY_STEPS: u64 = 100;
const EQUILIBRATE_TUNE_EVERY_STEPS: u64 = 2_000;
const INITIAL_MAXIMUM_DISTANCE: PositiveReal = positive_real!(0.07);
const INITIAL_MAXIMUM_ROTATION: PositiveReal = positive_real!(0.05);

/// The maximum translation move size prevents cutoff bonds from breaking
const MAX_TRANSLATION_MOVE_SIZE: PositiveReal =
    positive_real!((BOND_CUTOFF - MAX_BOND_LENGTH) * 0.99);

type PositionVector = Cartesian<2>;
type Orientation = Angle;
type BodyProperties = OrientedPoint<PositionVector, Orientation>;
type SiteProperties = OrientedPoint<PositionVector, Orientation>;
type Boundary = Periodic<Rectangle>;

#[derive(DeltaEnergyOne, MaximumInteractionRange, TotalEnergy)]
struct Hamiltonian<E> {
    pairwise: PairwiseCutoff<E>,
    bond: BondCutoff<Isotropic<Boxcar>>,
}

#[cfg_attr(feature = "bevy", derive(Resource))]
struct HexagonPolymers {
    /// Positions and orientations of all the bodies in the simulation.
    microstate: Microstate<
        BodyProperties,
        SiteProperties,
        VecCell<SiteKey, 2>,
        Boundary,
    >,
    /// How sites interact with other sites.
    hamiltonian: Hamiltonian<HardShape<ConvexSurfaceMesh2d>>,
    /// Soft overlap penalty interaction for use during compression
    overlap_penalty_hamiltonian: Hamiltonian<
        Anisotropic<
            ApproximateShapeOverlap<OverlapPenalty, ConvexSurfaceMesh2d>,
        >,
    >,
    /// Translation trial moves to apply.
    translate: Sweep<Translate<PositionVector>>,
    /// Rotation trial moves to apply.
    rotate: Sweep<Rotate<Orientation>>,
    /// Quick compress algorithm
    quick_compress: QuickCompress<Boundary>,
    /// Translate move counts since the last tuning.
    translate_tune_count: Count,
    /// Rotate move counts since the last tuning.
    rotate_tune_count: Count,
    /// The current phase of the simulation.
    phase: Phase,
}

enum Phase {
    Initialize,
    Equilibrate,
}

impl HexagonPolymers {
    fn new() -> anyhow::Result<Self> {
        let mesh = ConvexSurfaceMesh2d::try_from(ConvexPolygon::regular(6))?;
        let hexagon_area = mesh.volume();
        let mut hamiltonian = Hamiltonian {
            pairwise: PairwiseCutoff(HardShape(mesh.clone())),
            bond: BondCutoff::new(Isotropic {
                interaction: Boxcar {
                    epsilon: f64::INFINITY,
                    left: MAX_BOND_LENGTH,
                    right: BOND_CUTOFF,
                },
                r_cut: BOND_CUTOFF,
            }),
        };

        let spacing = MAX_BOND_LENGTH * 0.98;
        let ring = [
            [-spacing, -spacing],
            [0.0, -spacing],
            [spacing, -spacing],
            [spacing, 0.0],
            [spacing, spacing],
            [0.0, spacing],
            [-spacing, spacing],
            [-spacing, 0.0],
        ];
        let unit_cell = Periodic::new(
            0.0,
            Rectangle {
                edge_lengths: [positive_real!(4.0); 2],
            },
        )?;
        let interaction_range = hamiltonian.maximum_interaction_range();
        let microstate = Microstate::builder()
            .boundary(unit_cell)
            .spatial_data(
                VecCell::builder()
                    .nominal_search_radius(interaction_range.try_into()?)
                    .build(),
            )
            .bodies(ring.map(|position| {
                Body::single_site(
                    BodyProperties {
                        position: Cartesian::from(position),
                        orientation: Orientation {
                            theta: std::f64::consts::PI / 6.0,
                        },
                    },
                    BodyProperties::default(),
                )
            }))
            .try_build()?
            .replicate_with_maximum_interaction_range(
                [CELLS_PER_SIDE; 2],
                interaction_range,
            )?;

        let n_hexagons = microstate.sites().len();
        for first_tag in (0..n_hexagons).step_by(CHAIN_LENGTH) {
            for i in 0..CHAIN_LENGTH - 1 {
                hamiltonian.bond.add_bond(first_tag + i, first_tag + i + 1);
            }
        }

        let target_area =
            n_hexagons as f64 * hexagon_area / TARGET_PACKING_FRACTION;
        let quick_compress =
            QuickCompress::with_target_volume(target_area.try_into()?);
        let overlap_penalty_hamiltonian = Hamiltonian {
            pairwise: PairwiseCutoff(Anisotropic {
                interaction: ApproximateShapeOverlap::new(
                    mesh,
                    OverlapPenalty::default(),
                    positive_real!(0.01),
                ),
                r_cut: 1.0,
            }),
            bond: hamiltonian.bond.clone(),
        };

        Ok(Self {
            microstate,
            hamiltonian,
            overlap_penalty_hamiltonian,
            translate: Sweep(Translate::with_maximum_distance(
                INITIAL_MAXIMUM_DISTANCE,
            )),
            rotate: Sweep(Rotate::with_maximum_rotation(
                INITIAL_MAXIMUM_ROTATION,
            )),
            quick_compress,
            translate_tune_count: Count::default(),
            rotate_tune_count: Count::default(),
            phase: Phase::Initialize,
        })
    }
}

impl Simulation for HexagonPolymers {
    fn advance(&mut self) -> anyhow::Result<()> {
        match self.phase {
            Phase::Initialize => self.initialize()?,
            Phase::Equilibrate => self.equilibrate(),
        }

        self.microstate.increment_step();
        Ok(())
    }

    fn step(&self) -> u64 {
        self.microstate.step()
    }
}

impl HexagonPolymers {
    fn initialize(&mut self) -> anyhow::Result<()> {
        self.quick_compress.apply(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            |_| true,
        );
        if self.quick_compress.is_complete() {
            self.phase = Phase::Equilibrate;
            self.translate_tune_count = Count::default();
            self.rotate_tune_count = Count::default();
            return Ok(());
        }

        let macrostate = Isothermal { temperature: 1.0 };
        self.translate_tune_count += self.translate.apply(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            &macrostate,
        );
        self.rotate_tune_count += self.rotate.apply(
            &mut self.microstate,
            &self.overlap_penalty_hamiltonian,
            &macrostate,
        );
        if self.step().is_multiple_of(INITIALIZE_TUNE_EVERY_STEPS) {
            self.tune_move_sizes();
        }

        anyhow::ensure!(
            self.step() < 20_000,
            "initialization reached box area {} with a target of {}",
            self.microstate.boundary().volume(),
            self.quick_compress.target_volume().get(),
        );
        Ok(())
    }

    fn equilibrate(&mut self) {
        let macrostate = Isothermal { temperature: 1.0 };
        self.translate_tune_count += self.translate.apply(
            &mut self.microstate,
            &self.hamiltonian,
            &macrostate,
        );
        self.rotate_tune_count += self.rotate.apply(
            &mut self.microstate,
            &self.hamiltonian,
            &macrostate,
        );
        if self.step().is_multiple_of(EQUILIBRATE_TUNE_EVERY_STEPS) {
            self.tune_move_sizes();
        }
    }

    fn tune_move_sizes(&mut self) {
        let options = TuneOptions::default();
        if self.translate_tune_count.total() > options.samples as u64 {
            tune_by_scaling(
                &mut self.translate.0,
                options.target_acceptance,
                &self.translate_tune_count,
            );
            self.translate.0.limit_to(MAX_TRANSLATION_MOVE_SIZE);
            self.translate_tune_count = Count::default();
        }
        if self.rotate_tune_count.total() > options.samples as u64 {
            tune_by_scaling(
                &mut self.rotate.0,
                options.target_acceptance,
                &self.rotate_tune_count,
            );
            self.rotate_tune_count = Count::default();
        }
    }
}

// Remove the cfg(not(...)) line when using this code outside the hoomd-rs/examples directory.
#[cfg(not(feature = "bevy"))]
fn main() -> anyhow::Result<()> {
    use hoomd_gsd::hoomd::HoomdGsdFile;
    use hoomd_microstate::AppendMicrostate;

    let mut simulation = HexagonPolymers::new()?;
    let mut output = HoomdGsdFile::create("hexagon-polymers.gsd")?;

    for _ in 0..100_000 {
        simulation.advance()?;
        if simulation.step().is_multiple_of(1_000) {
            output.append_microstate(&simulation.microstate)?.end()?;
        }
    }

    Ok(())
}

// ANCHOR_END: all

#[cfg(feature = "bevy")]
mod hexagon_polymers_interactive;
#[cfg(feature = "bevy")]
use bevy::prelude::Resource;
#[cfg(feature = "bevy")]
use hexagon_polymers_interactive::main;

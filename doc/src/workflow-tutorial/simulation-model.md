# The Simulation Model

## Initialize from a State Point

The file `src/model.rs` implements the simulation model similarly to all the
previous tutorials (see [Applying Interactions] for a full explanation). One
slight difference is in the initialization. Instead of hard-coding simulation
parameters, the simulation in the workflow template initializes using parameters
from the state point:
```rust,ignore
pub fn new(state_point: StatePoint) -> anyhow::Result<Self> {
    let macrostate = Isothermal {
        temperature: state_point.temperature,
    };

    let hamiltonian = PairwiseCutoff(Isotropic {
        interaction: LennardJones {
            epsilon: state_point.epsilon,
            sigma: state_point.sigma,
        },
        r_cut: 2.5 * state_point.sigma,
    });

    let initial_box_volume = state_point.n as f64 / INITIAL_NUMBER_DENSITY;
    let initial_box_edge_length = initial_box_volume.cbrt();
    let cuboid = Cuboid::with_equal_edges(initial_box_edge_length.try_into()?);
    let periodic_cuboid = Periodic::new(hamiltonian.maximum_interaction_range(), cuboid)?;

    let vec_cell = VecCell::builder()
        .nominal_search_radius(hamiltonian.maximum_interaction_range().try_into()?)
        .build();
    let microstate = Microstate::builder()
        .seed(state_point.replicate.unwrap_or(0))
        .boundary(periodic_cuboid)
        .spatial_data(vec_cell)
        .try_build()?;

    // ...
```

> [!TIP]
> Use a `replicate` state point field as the random number seed (as shown here)
> to execute many different realizations of the same state point parameters.

## Constant Parameters

In the [row]/[signac] workflow model, it is important that every simulation can
be constructed only as a function of the state point. At the same time, there
are usually some parameters that are a fixed part of the simulation protocol.
Define those as constants:
```rust,ignore
const INITIAL_NUMBER_DENSITY: f64 = 0.2;
const INITIAL_MAXIMUM_DISTANCE: f64 = 0.1;
const MAX_INITIALIZATION_STEPS: u64 = 40_000;
const EQUILIBRATE_TUNE_EVERY_STEPS: u64 = 2_000;
const INITIALIZE_TUNE_EVERY_STEPS: u64 = 100;
```

## Serialization

As with the state point, notice that all types in `model.rs` also
include `#[derive(Serialize, Deserialize)]`. On the next page, the
`simulate_one` method will make use of these traits.

> [!TIP]
> To implement your own simulation model, replace the struct fields and
> method implementations.

## Tuning

As in the [Hard Ellipse Self-Assembly] tutorial, `src/model.rs` continually tunes
the trial move sizes while the simulation progresses. In long-running simulations,
the acceptance rate can change drastically when the model takes an extended time
to relax or undergoes a phase change. The acceptance rate has a large impact on
the simulation performance, so it is important to keep the move sizes tuned.
`src/model.rs` also accumulates a separate `translate_log_count` so that it can
report the acceptance ratio over each logging period (duplicate the contents of
`tune_move_sizes` accordingly for rotate moves when applicable):
```rust,ignore
/// Advance the simulation model with the normal Hamiltonian.
fn equilibrate(&mut self) {
    let count =
        self.translate_sweep
            .apply(&mut self.microstate, &self.hamiltonian, &self.macrostate);
    self.translate_log_count += count;
    self.translate_tune_count += count;

    if self
        .microstate
        .step()
        .is_multiple_of(EQUILIBRATE_TUNE_EVERY_STEPS)
    {
        self.tune_move_sizes();
    }
}

/// Adjust the MC move sizes to achieve the target acceptance ratio.
fn tune_move_sizes(&mut self) {
    let tune_options = TuneOptions::default();

    if self.translate_tune_count.total() > tune_options.samples as u64 {
        hoomd_mc::tune_by_scaling(
            &mut self.translate_sweep.0,
            tune_options.target_acceptance,
            &self.translate_tune_count,
        );
        self.translate_tune_count = Count::default()
    }
}
```

`initialize` also calls `tune_move_sizes`, every `INITIALIZE_TUNE_EVERY_STEPS`
steps, to keep the move sizes tuned while the box compresses.

> [!NOTE]
> If you are interested in dynamical quantities, you should remove the continuous
> tuning and run the simulation with a fixed move size. You should also use the same
> move size for all replicates.

[row]: https://row.readthedocs.io
[signac]: https://signac.readthedocs.io
[Applying Interactions]: ../mc-tutorial/applying-interactions.html#the-simulation-model
[Hard Ellipse Self-Assembly]: ../mc-tutorial/hard-ellipse-self-assembly.md#tune-trial-move-sizes

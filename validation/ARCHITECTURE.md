# HPC Validation

The `validation` directory implements a physical validation suite for hoomd-rs.
It executes a *row* workflow that submits many replicate simulations to HPC
job schedulers. All jobs save their state and can continue running if the walltime
limit is reached.

## Strategy

The overall strategy follows HOOMD-blue's `hoomd-validation` repository. Use several
interaction and system models to demonstrate the correctness of hoomd-rs as a whole.
For each system, run all combinations of NVT, NPT, and NVE, with MC and MD that make
sense. Look at the pressure in NVT and density in NPT and cross-check the two against
each other. All simulation models and implementation code paths should be consistent.

MD simulations additionally check energy conservation in NVE and kinetic energy
distributions in constant temperature ensembles. For constant temperature methods
that support it, NVT also checks energy conservation.

## Models

- Hard disk
- Hard sphere
- WCA fluid
- Lennard-Jones fluid
- Lennard-Jones rigid bodies

## State points

Each state point includes:
- model
- protocol
- density
- pressure
- num_bodies
- replicate
- parallel

## Protocols

Depending on the MC model, pressure will be measured either by SDF or the virial
pressure. MD NVT can be used with multiple thermostats.

- nvt-mc
- npt-mc
- nvt-md-bussi
- nvt-md-nhc
- nvt-md-mttk
- nvt-md-langevin
- nve-md

Every protocol runs in both serial and parallel, selected by the `parallel` state
point parameter.

## Output

The primary output of these actions is log files for analysis: `log.*.parquet`.
A generic named log output is sufficient because the state point encodes the simulation
protocol.

## Analysis

The analysis method for each model is essentially identical and can be handled
by a single script/notebook. It should search for unique groupings of state points
by model, density, pressure, and num bodies. Within those, it can determine
which protocols were run and generate only the relevant plots from those.

## Code reuse

Each model is a binary in `src/bin/` that contains only the parts specific to that
model:

- Type aliases for the body, site, and Hamiltonian types.
- Constants: the Hamiltonian, step size, thermostat parameters, etc.
- A unit struct that implements `ValidationModel`. It names the model, lists the
  protocols it supports, gives the state point parameters and the total steps to run,
  and maps each protocol to a one-line call in `simulate`.
- A `prepare` function that builds the initial `Model`. Most models call
  `random_fluid` and then initialize momenta as needed.
- `fn main() { validation::main::<Model>() }`.

The library implements everything else:

- `main`: command line parsing, logging, `populate-workspace`, and checking that a
  directory's state point matches the model and protocol before simulating.
- `random_fluid`: randomly insert (and optionally compress) bodies to the target density.
- `run_nvt_mc` and `run_md`: build the `Simulation` for a protocol (`NvtMonteCarlo` or
  `ConstantVolumeMolecularDynamics`) in serial or parallel, with or without rotation.
- `simulate_one`: checkpoint/restart, the GSD trajectory, the parquet log, and the
  wall time limit.
- `ValidationSimulation`: collect the log quantities generically from each
  `Simulation` type.

To add a model, copy the closest binary, change the types, constants, parameters, and
`prepare`, then add the binary name to `populate-workspace.sh`.

## The workflow

Each model is implemented in its own action binary. It provides a
`populate-workspace` subcommand that initializes its state points (in both serial
and parallel unless `--no-serial` or `--no-parallel` is given) and a
`simulate <protocol> <directory>` subcommand. `workflow.toml` drives all of these via
a single `simulate` action using JSON pointers. The action is defined twice: once for
state points with `parallel == false` (1 thread) and once for `parallel == true`
(4 threads).

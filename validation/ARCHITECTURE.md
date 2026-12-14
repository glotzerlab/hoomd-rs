# HPC Validation

The `validation` directory implements a physical validation suite for hoomd-rs.
It executes a *row* workflow that submits many replicate simulations to HPC
job schedulers. All jobs save their state and can continue running if the walltime
limit is reached.

## Strategy

The overall strategy follows HOOMD-blues `hoomd-validation` repository. Use several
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

## Protocols

Depending on the MC model, pressure will be measured either by SDF or the virial
pressure. MD NVT can be used with multiple thermostats.

- nvt_mc_serial
- nvt_mc_parallel
- npt_mc_serial
- npt_mc_parallel
- nvt_md_bussi
- nvt_md_nhc
- nvt_md_mttk
- nvt_md_langevin
- nve_md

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

Ideally the implementation should also reuse as much code as possible so that adding
new models is easy. This will be a challenge because the simulation struct will have
different types i.e. for different MD thermostats and the MC steps are different for
bodies that rotate or not.

The initialization method necessarily needs to be unique for each model. The simulation
driver method can call it when needed via a callback.

The shape of a model file should include constant parameters, the model definition,
the initialize method, and then a series of short (1-2 line) handlers for each of
the supported actions. The methods that they call should handle the boilerplate
setup needed checkpoint/restart, write the log file, drive the steps, and tune.

One way to make this tractable is to implement the `Simulation` structs on the lib
side. The model file passes in only the hamiltonian, macrostate, and microstate. The
implementer forms an appropriate struct (e.g. with Sweep, ParallelSweep, ConstantVolume,
etc.) and runs accordingly. To further reduce code duplication, the simulation structs
can be broken up into a shared `Model` and separate `Simulation` structs for each
type of simulation.

Somehow, we need to collect the log quantities  in a generic way so that the
simulation driver can write them to the log.

## Initialization

Each model will be implemented in its own action binary. It will provide a
`populate_workspace` subcommand that initializes its state points and one action
subcommand for each valid simulation protocol for this model. `workflow.toml` can drive
all of these via a single action using JSON pointers. At least, all serial simulations
can be driven by a single action. TODO: Consider how to implement a parallel action...
may need parallel in the state point (does it go in protocol, or somewhere else?).

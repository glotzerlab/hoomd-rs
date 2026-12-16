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

`analysis/` includes Python code to analyze the validation simulation results
and generate a [Quarto](https://quarto.org) dashboard with the results. To view it,
run:

```bash
pixi run report
```

and open `analysis/validation-report.html`.

The pipeline is implemented in the `validation_analysis` package:

- `load`: Find the jobs in `workspace/`, read and their `log.parquet.*` segments and
  add compute derived quantities.
- `statistics`: Discard the equilibration period in every job, average each quantity
  quantity over the rest, then compute the mean and standard error across replicates.
- `checks`: Compare the means to calibrated references, the temperature set point, or
  the pooled mean of the other variants in the group within 3 standard errors. Check
  energy conservation against fixed per-model thresholds.
- `references`: Read independent pressure and density calibrations from
  `analysis/references.toml`.
- `thresholds`: The constants above. Models not listed in `BY_MODEL` use the `DEFAULT`
  energy conservation limits.
- `plots`: Altair charts faceted by the state point group.

State points are grouped by model, density, pressure, temperature, and number of bodies.
A *variant* is one protocol executed in serial or parallel within a group. The dashboard
layout is fixed: each card holds one chart faceted over all groups and variants that the
workspace contains, and each check emits rows only when the protocols it needs are
present. New models and state points appear in the report with no changes to
`dashboard.qmd`.

Record one `[[reference]]` entry per state point group and measured quantity. For
pressure, use the mean and standard error across independent NVT replicates at the
nominal density; for density, use independent NPT replicates at the nominal pressure.
Record the calibration source, including the run or revision identifier and replicate
count. The report checks agreement within 3 combined standard errors of the measured
and calibrated means. Without a calibration it displays the nominal value and issues
a warning. Editing the calibration does not change the simulation inputs or job IDs.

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

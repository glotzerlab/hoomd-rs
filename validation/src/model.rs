// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Define a simulation model.

use hoomd_microstate::Microstate;
use hoomd_simulation::macrostate::IsothermalIsobaric;
use serde::{Deserialize, Serialize};

/// A simulation model
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model<B, S, X, C, H> {
    /// Positions and orientations of all bodies.
    pub microstate: Microstate<B, S, X, C>,
    /// The interaction model.
    pub hamiltonian: H,
    /// Temperature/pressure set points.
    pub macrostate: IsothermalIsobaric,
}

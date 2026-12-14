//! Define a simulation model.

use hoomd_microstate::Microstate;
use hoomd_simulation::macrostate::IsothermalIsobaric;

/// A simulation model
pub struct Model<B, S, X, C, H> {
    /// Positions and orientations of all bodies.
    pub microstate: Microstate<B, S, X, C>,
    /// The interaction model.
    pub hamiltonian: H,
    /// Temperature/pressure set points.
    pub macrostate: IsothermalIsobaric,
}

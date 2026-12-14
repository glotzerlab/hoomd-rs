use serde::{Deserialize, Serialize};

/// Model parameters that describe a single simulation.
#[derive(Serialize, Deserialize)]
pub struct StatePoint {
    /// The simulation model
    pub model: String,
    /// The simulation protocol
    pub protocol: String,
    /// Set point for constant density simulations
    pub density: f64,
    /// Set point for constant pressure simulations
    pub pressure: f64,
    /// Set point for constant temperature simulations
    pub temperature: f64,
    /// Number of bodies to add to the simulation
    pub num_bodies: usize,
    /// Replicate index.
    pub replicate: u32,
}

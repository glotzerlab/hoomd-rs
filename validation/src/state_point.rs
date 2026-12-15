// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Define the validation workflow's state point

use hoomd_simulation::macrostate::IsothermalIsobaric;
use hoomd_workspace::Entry;
use serde::{Deserialize, Serialize};

use crate::Protocol;

/// Model parameters that describe a single simulation.
#[derive(Serialize, Deserialize)]
pub struct StatePoint {
    /// The simulation model
    pub model: String,
    /// The simulation protocol
    pub protocol: Protocol,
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
    /// Execute the simulation with parallel algorithms when `true`.
    pub parallel: bool,
}

impl StatePoint {
    /// Helper to unpack the macrostate
    #[inline]
    pub const fn macrostate(&self) -> IsothermalIsobaric {
        IsothermalIsobaric {
            temperature: self.temperature,
            pressure: self.pressure,
        }
    }

    /// Derive the simulation seed from the first eight hexadecimal digits of the identifier.
    ///
    /// # Errors
    ///
    /// Returns an error if generating the identifier or parsing its prefix fails.
    #[inline]
    pub fn seed(&self) -> anyhow::Result<u32> {
        let identifier = self.identifier()?;
        Ok(u32::from_str_radix(&identifier[..8], 16)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed() {
        let state_point = StatePoint {
            model: "hard-disk".into(),
            protocol: Protocol::NvtMc,
            density: 0.8,
            pressure: 1.0,
            temperature: 1.0,
            num_bodies: 128,
            replicate: 1,
            parallel: false,
        };
        let identifier = state_point.identifier().unwrap();
        let seed = state_point.seed().unwrap();

        assert_eq!(format!("{seed:08x}"), &identifier[..8]);
    }
}

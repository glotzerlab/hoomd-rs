// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Define the simulation protocols that validation models may implement.

use serde::{Deserialize, Serialize};

/// A simulation protocol.
///
/// Each protocol serializes to (and is named on the command line by) the kebab-case
/// form of its variant name, e.g. `nvt-md-bussi`.
#[expect(
    clippy::exhaustive_enums,
    reason = "the validation crate is not published, so adding variants is not a breaking change"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Protocol {
    /// Monte Carlo in the NVT ensemble.
    NvtMc,
    /// Monte Carlo in the NPT ensemble.
    NptMc,
    /// Molecular dynamics in the NVT ensemble with the Bussi thermostat.
    NvtMdBussi,
    /// Molecular dynamics in the NVT ensemble with the Nosé-Hoover chain thermostat.
    NvtMdNhc,
    /// Molecular dynamics in the NVT ensemble with the MTTK thermostat.
    NvtMdMttk,
    /// Molecular dynamics in the NVT ensemble with the Langevin thermostat.
    NvtMdLangevin,
    /// Molecular dynamics in the NVE ensemble.
    NveMd,
}

impl Protocol {
    /// The protocol's name in state points and on the command line.
    #[inline]
    pub fn name(self) -> String {
        clap::ValueEnum::to_possible_value(&self)
            .map(|value| value.get_name().to_string())
            .unwrap_or_default()
    }
}

impl std::fmt::Display for Protocol {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;

    #[test]
    fn serde_name_matches_command_line_name() -> anyhow::Result<()> {
        for protocol in Protocol::value_variants() {
            let serialized = serde_json::to_string(protocol)?;
            assert_eq!(serialized, format!("\"{protocol}\""));
        }
        assert_eq!(Protocol::NvtMdBussi.name(), "nvt-md-bussi");
        Ok(())
    }
}

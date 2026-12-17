// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement constant-volume molecular dynamics simulations.

use hoomd_interaction::Rigid;
use hoomd_md::{
    RotationalMotion, TranslationalMotion, UpdateNetForceAndVirial, UpdateNetForceVirialAndTorque,
    compute::{RotationalKineticEnergy, TranslationalKineticEnergy},
    method::{ConstantVolume, Langevin},
    thermostat::{Bussi, NoThermostat, NoséHooverChain},
};
use hoomd_microstate::{
    Microstate,
    property::{Orientation, Position},
};
use hoomd_simulation::{Simulation, macrostate::IsothermalIsobaric};
use hoomd_spatial::IndexFromPosition;
use serde::{Deserialize, Serialize};

use crate::{Motion, ValidationSimulation, model::Model};

/// Thermostat energies recorded by a molecular dynamics integrator.
pub trait ThermostatEnergy {
    /// Return the translational and rotational thermostat energies when defined.
    #[inline]
    fn thermostat_energies(&self) -> Option<(f64, f64)> {
        None
    }
}

impl ThermostatEnergy for Langevin {}
impl ThermostatEnergy for ConstantVolume<NoThermostat> {}

impl ThermostatEnergy for ConstantVolume<Bussi> {
    #[inline]
    fn thermostat_energies(&self) -> Option<(f64, f64)> {
        Some((
            self.translational_thermostat().energy(),
            self.rotational_thermostat().energy(),
        ))
    }
}

impl<const N: usize> ThermostatEnergy for ConstantVolume<NoséHooverChain<N>> {
    #[inline]
    fn thermostat_energies(&self) -> Option<(f64, f64)> {
        Some((
            self.translational_thermostat().energy(),
            self.rotational_thermostat().energy(),
        ))
    }
}

/// Constant-volume molecular dynamics for NVT and NVE.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstantVolumeMolecularDynamics<I, B, S, X, C, H> {
    /// The simulation model
    model: Model<B, S, X, C, H>,
    /// Integrates the enabled degrees of freedom
    integrator: I,
    /// Rigid interaction model
    rigid: Rigid<H>,
    /// Whether to integrate rotational degrees of freedom
    rotate: bool,
}

impl<I, B, S, X, C, H> ConstantVolumeMolecularDynamics<I, B, S, X, C, H> {
    /// Compute the initial forces, virials and, when rotating, torques.
    ///
    /// # Errors
    ///
    /// Returns an error if rotation is enabled but the model has no rotational degrees of freedom.
    #[inline]
    pub fn try_new(
        mut model: Model<B, S, X, C, H>,
        integrator: I,
        motion: Motion,
    ) -> anyhow::Result<Self>
    where
        H: Clone,
        Microstate<B, S, X, C>: RotationalKineticEnergy<B, S>
            + UpdateNetForceAndVirial<Rigid<H>>
            + UpdateNetForceVirialAndTorque<Rigid<H>>,
    {
        let rotate = motion == Motion::TranslationAndRotation;
        let rigid = Rigid(model.hamiltonian.clone());

        if rotate {
            anyhow::ensure!(
                model.microstate.rotational_kinetic_energy().1 > 0,
                "rotational integration requires at least one rotational degree of freedom"
            );
            model.microstate.update_net_force_virial_and_torque(&rigid);
        } else {
            model.microstate.update_net_force_and_virial(&rigid);
        }

        Ok(Self {
            model,
            integrator,
            rigid,
            rotate,
        })
    }
}

impl<I, B, S, X, C, H> ValidationSimulation<B, S, X, C, H>
    for ConstantVolumeMolecularDynamics<I, B, S, X, C, H>
where
    I: ThermostatEnergy,
    Microstate<B, S, X, C>: TranslationalKineticEnergy<B, S> + RotationalKineticEnergy<B, S>,
{
    #[inline]
    fn model(&self) -> &Model<B, S, X, C, H> {
        &self.model
    }

    #[inline]
    fn model_mut(&mut self) -> &mut Model<B, S, X, C, H> {
        &mut self.model
    }

    #[inline]
    fn translational_kinetic_energy(&self) -> Option<(f64, usize)> {
        let microstate = &self.model.microstate;
        let (energy, degrees_of_freedom) = microstate.translational_kinetic_energy();
        Some((
            energy,
            degrees_of_freedom - microstate.conserved_degrees_of_freedom(),
        ))
    }

    #[inline]
    fn rotational_kinetic_energy(&self) -> Option<(f64, usize)> {
        self.rotate
            .then(|| self.model.microstate.rotational_kinetic_energy())
    }

    #[inline]
    fn translational_thermostat_energy(&self) -> Option<f64> {
        self.integrator
            .thermostat_energies()
            .map(|(energy, _)| energy)
    }

    #[inline]
    fn rotational_thermostat_energy(&self) -> Option<f64> {
        if self.rotate {
            self.integrator
                .thermostat_energies()
                .map(|(_, energy)| energy)
        } else {
            None
        }
    }
}

impl<I, B, S, X, C, H, V> Simulation for ConstantVolumeMolecularDynamics<I, B, S, X, C, H>
where
    S: Copy + Position<Position = V>,
    X: IndexFromPosition<V>,
    B: Orientation,
    I: TranslationalMotion<B, S, X, C, IsothermalIsobaric>
        + RotationalMotion<B::Rotation, B, S, X, C, IsothermalIsobaric>,
    Microstate<B, S, X, C>:
        UpdateNetForceAndVirial<Rigid<H>> + UpdateNetForceVirialAndTorque<Rigid<H>>,
{
    #[inline]
    fn advance(&mut self) -> anyhow::Result<()> {
        if self.model.microstate.step().is_multiple_of(300) {
            self.model.microstate.sort_sites();
        }

        if self.rotate {
            self.integrator.integrate_translation_and_rotation(
                &mut self.model.microstate,
                &self.model.macrostate,
                &self.rigid,
            );
        } else {
            self.integrator.integrate_translation(
                &mut self.model.microstate,
                &self.model.macrostate,
                &self.rigid,
            );
        }

        self.model.microstate.increment_step();
        Ok(())
    }

    #[inline]
    fn step(&self) -> u64 {
        self.model.microstate.step()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hoomd_interaction::Zero;
    use hoomd_microstate::{
        Body,
        property::{DynamicOrientedPoint, Point},
    };
    use hoomd_spatial::VecCell;
    use hoomd_vector::{Cartesian, Versor};

    #[test]
    fn langevin_observables() -> anyhow::Result<()> {
        for motion in [Motion::Translation, Motion::TranslationAndRotation] {
            let microstate = Microstate::builder()
                .spatial_data(
                    VecCell::builder()
                        .nominal_search_radius(1.0.try_into()?)
                        .build(),
                )
                .bodies([Body::single_site(
                    DynamicOrientedPoint::<Cartesian<3>, Versor>::default(),
                    Point::<Cartesian<3>>::default(),
                )])
                .try_build()?;
            let model = Model {
                microstate,
                hamiltonian: Zero,
                macrostate: IsothermalIsobaric {
                    temperature: 1.5,
                    pressure: 1.0,
                },
            };
            let mut simulation = ConstantVolumeMolecularDynamics::try_new(
                model,
                Langevin { delta_t: 0.001 },
                motion,
            )?;
            simulation.advance()?;

            assert!(matches!(simulation.translational_kinetic_energy(), Some((e, 3)) if e > 0.0));
            match motion {
                Motion::Translation => assert_eq!(simulation.rotational_kinetic_energy(), None),
                Motion::TranslationAndRotation => {
                    assert!(
                        matches!(simulation.rotational_kinetic_energy(), Some((e, 3)) if e > 0.0)
                    );
                }
            }
            assert_eq!(simulation.translational_thermostat_energy(), None);
            assert_eq!(simulation.rotational_thermostat_energy(), None);
        }
        Ok(())
    }
}

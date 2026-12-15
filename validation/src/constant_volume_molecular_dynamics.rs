// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement constant-volume molecular dynamics simulations.

use hoomd_interaction::Rigid;
use hoomd_md::{
    RotationalKineticEnergy, RotationalMotion, TranslationalKineticEnergy, TranslationalMotion,
    UpdateNetForceAndVirial, UpdateNetForceVirialAndTorque,
    method::ConstantVolume,
    thermostat::{Bussi, MartynaTuckermanTobiasKlein, NoThermostat, NoséHooverChain},
};
use hoomd_microstate::{Microstate, property::Position};
use hoomd_simulation::{Simulation, macrostate::IsothermalIsobaric};
use hoomd_spatial::IndexFromPosition;
use serde::{Deserialize, Serialize};

use crate::{ValidationSimulation, model::Model};

/// Helper trait to allow logging the thermostat energy.
pub trait ThermostatEnergy {
    /// Return the thermostat energy when it is defined.
    fn thermostat_energy(&self) -> Option<f64>;
}

impl ThermostatEnergy for Bussi {
    #[inline]
    fn thermostat_energy(&self) -> Option<f64> {
        Some(self.energy())
    }
}

impl ThermostatEnergy for MartynaTuckermanTobiasKlein {
    #[inline]
    fn thermostat_energy(&self) -> Option<f64> {
        Some(self.energy())
    }
}

impl<const N: usize> ThermostatEnergy for NoséHooverChain<N> {
    #[inline]
    fn thermostat_energy(&self) -> Option<f64> {
        Some(self.energy())
    }
}

impl ThermostatEnergy for NoThermostat {
    #[inline]
    fn thermostat_energy(&self) -> Option<f64> {
        None
    }
}

/// Constant-volume molecular dynamics for NVT and NVE.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstantVolumeMolecularDynamics<T, B, S, X, C, H> {
    /// The simulation model
    model: Model<B, S, X, C, H>,
    /// Integrates the enabled degrees of freedom
    integrator: ConstantVolume<T>,
    /// Rigid interaction model
    rigid: Rigid<H>,
    /// Whether to integrate rotational degrees of freedom
    rotate: bool,
}

impl<B, S, X, C, H> ConstantVolumeMolecularDynamics<NoThermostat, B, S, X, C, H> {
    /// Start building a constant-volume simulation.
    ///
    /// The builder defaults to translation-only integration without a thermostat.
    #[inline]
    pub const fn builder(
        model: Model<B, S, X, C, H>,
        delta_t: f64,
    ) -> ConstantVolumeMolecularDynamicsBuilder<NoThermostat, B, S, X, C, H> {
        ConstantVolumeMolecularDynamicsBuilder {
            model,
            delta_t,
            thermostat: NoThermostat,
            rotate: false,
        }
    }
}

/// Builder that constructs [`ConstantVolumeMolecularDynamics`].
///
/// Call [`ConstantVolumeMolecularDynamics::builder`] to start building.
pub struct ConstantVolumeMolecularDynamicsBuilder<T, B, S, X, C, H> {
    /// The simulation model
    model: Model<B, S, X, C, H>,
    /// The time step size
    delta_t: f64,
    /// Thermostat to copy for translation and rotation
    thermostat: T,
    /// Whether to integrate rotational degrees of freedom
    rotate: bool,
}

impl<T, B, S, X, C, H> ConstantVolumeMolecularDynamicsBuilder<T, B, S, X, C, H> {
    /// Set independent copies of the thermostat for translation and rotation.
    #[inline]
    pub fn thermostat<U>(
        self,
        thermostat: U,
    ) -> ConstantVolumeMolecularDynamicsBuilder<U, B, S, X, C, H> {
        ConstantVolumeMolecularDynamicsBuilder {
            model: self.model,
            delta_t: self.delta_t,
            thermostat,
            rotate: self.rotate,
        }
    }

    /// Integrate rotational degrees of freedom in addition to translation.
    #[inline]
    #[must_use]
    pub const fn integrate_rotation(mut self) -> Self {
        self.rotate = true;
        self
    }

    /// Complete building and compute the initial forces, virials (and torques when rotating).
    ///
    /// # Errors
    ///
    /// Returns an error if rotation is enabled but the model has no rotational degrees of freedom.
    #[inline]
    pub fn try_build(self) -> anyhow::Result<ConstantVolumeMolecularDynamics<T, B, S, X, C, H>>
    where
        T: Clone,
        H: Clone,
        Microstate<B, S, X, C>: RotationalKineticEnergy<B, S>
            + UpdateNetForceAndVirial<Rigid<H>>
            + UpdateNetForceVirialAndTorque<Rigid<H>>,
    {
        let mut model = self.model;
        let rigid = Rigid(model.hamiltonian.clone());

        if self.rotate {
            anyhow::ensure!(
                model.microstate.rotational_kinetic_energy().1 > 0,
                "rotational integration requires at least one rotational degree of freedom"
            );
            model.microstate.update_net_force_virial_and_torque(&rigid);
        } else {
            model.microstate.update_net_force_and_virial(&rigid);
        }

        Ok(ConstantVolumeMolecularDynamics {
            model,
            integrator: ConstantVolume::builder(self.delta_t)
                .thermostat(self.thermostat)
                .build(),
            rigid,
            rotate: self.rotate,
        })
    }
}

impl<T, B, S, X, C, H> ValidationSimulation<B, S, X, C, H>
    for ConstantVolumeMolecularDynamics<T, B, S, X, C, H>
where
    T: ThermostatEnergy,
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
            .translational_thermostat()
            .thermostat_energy()
    }

    #[inline]
    fn rotational_thermostat_energy(&self) -> Option<f64> {
        if self.rotate {
            self.integrator.rotational_thermostat().thermostat_energy()
        } else {
            None
        }
    }
}

impl<T, B, S, X, C, H, V> Simulation for ConstantVolumeMolecularDynamics<T, B, S, X, C, H>
where
    S: Copy + Position<Position = V>,
    X: IndexFromPosition<V>,
    ConstantVolume<T>: TranslationalMotion<B, S, X, C, IsothermalIsobaric>
        + RotationalMotion<B, S, X, C, IsothermalIsobaric>,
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

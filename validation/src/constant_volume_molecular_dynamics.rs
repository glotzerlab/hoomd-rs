//! Implement constant-volume molecular dynamics simulations.

use hoomd_interaction::{DeltaEnergyOne, Rigid};
use hoomd_mc::{LocalTrial, Translate};
use hoomd_md::{
    Thermostat, TranslationalKineticEnergy, TranslationalMotion, UpdateNetForceAndVirial,
    method::ConstantVolume,
    thermostat::{Bussi, MartynaTuckermanTobiasKlein, NoThermostat, NoséHooverChain},
};
use hoomd_microstate::{Microstate, SiteKey, Transform, boundary::{GenerateGhosts, Wrap}, property::{Mass, Momentum, NetForce, NetVirial, Position}};
use hoomd_simulation::{Simulation, macrostate::IsothermalIsobaric};
use hoomd_spatial::{IndexFromPosition, PointUpdate};
use hoomd_vector::{InnerProduct, Outer};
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
    pub model: Model<B, S, X, C, H>,
    /// Applies translation moves
    pub integrator: ConstantVolume<T>,
    /// Rigid interaction model
    pub rigid: Rigid<H>,
}

impl<T, B, S, X, C, H> ConstantVolumeMolecularDynamics<T, B, S, X, C, H>
where
    T: Clone,
    H: Clone,
{
    /// Construct a constant-volume simulation using the given thermostat and delta t.
    #[inline]
    pub fn with_thermostat_and_delta_t(model: Model<B, S, X, C, H>, thermostat: T, delta_t: f64) -> Self {
        let integrator = ConstantVolume::builder(delta_t)
            .thermostat(thermostat)
            .build();
    
        let rigid = Rigid(model.hamiltonian.clone());
        Self {
            model,
            integrator,
            rigid,
        }
    }
}

impl<T, B, S, X, C, H> ValidationSimulation<B, S, X, C, H>
    for ConstantVolumeMolecularDynamics<T, B, S, X, C, H>
where
    T: ThermostatEnergy,
    Microstate<B, S, X, C>: TranslationalKineticEnergy<B, S>,
{
    #[inline]
    fn model(&self) -> &Model<B, S, X, C, H> {
        &self.model
    }

    #[inline]
    fn translational_kinetic_energy(&self) -> Option<(f64, usize)> {
        Some(self.model.microstate.translational_kinetic_energy())
    }

    #[inline]
    fn translational_thermostat_energy(&self) -> Option<f64> {
        self.integrator.translational_thermostat().thermostat_energy()
    }

    #[inline]
    fn rotational_thermostat_energy(&self) -> Option<f64> {
        self.integrator.rotational_thermostat().thermostat_energy()
    }
}

impl<T, B, S, X, C, H, V> Simulation for ConstantVolumeMolecularDynamics<T, B, S, X, C, H>
where
    T: Thermostat<IsothermalIsobaric>,
    V: Copy + Default + InnerProduct + Outer + Send,
    V::Tensor: Copy + Send,
    B: Copy + Default + Transform<S> + Position<Position = V> + Momentum<Momentum = V> + NetForce<NetForce = V> + Mass + NetVirial<NetVirial = V::Tensor> + Sync,
    S: Copy + Default + Position<Position = V> + Sync,
    X: IndexFromPosition<V> + PointUpdate<V, SiteKey> + Sync,
    Translate<V>: LocalTrial<B>,
    H: DeltaEnergyOne<B, S, X, C>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S> + Sync,
    Microstate<B, S, X, C>: UpdateNetForceAndVirial<Rigid<H>>
{
    #[inline]
    fn advance(&mut self) -> anyhow::Result<()> {
        if self.model.microstate.step().is_multiple_of(300) {
            self.model.microstate.sort_sites();
        }

        self.integrator.integrate_translation(
            &mut self.model.microstate,
            &self.model.macrostate,
            &self.rigid,
        );
        
        self.model.microstate.increment_step();
        Ok(())
    }

    #[inline]
    fn step(&self) -> u64 {
        self.model.microstate.step()
    }
}

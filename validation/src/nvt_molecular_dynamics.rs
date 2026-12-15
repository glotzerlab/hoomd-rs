//! Implement MC NVT simulations in serial

use hoomd_interaction::{DeltaEnergyOne, Rigid};
use hoomd_mc::{LocalTrial, Translate};
use hoomd_md::{
    Thermostat, TranslationalKineticEnergy, TranslationalMotion, UpdateNetForceAndVirial,
    method::ConstantVolume,
};
use hoomd_microstate::{Microstate, SiteKey, Transform, boundary::{GenerateGhosts, Wrap}, property::{Mass, Momentum, NetForce, NetVirial, Position}};
use hoomd_simulation::{Simulation, macrostate::IsothermalIsobaric};
use hoomd_spatial::{IndexFromPosition, PointUpdate};
use hoomd_vector::{InnerProduct, Outer};
use serde::{Deserialize, Serialize};

use crate::{DELTA_T, ValidationSimulation, model::Model};

/// Monte Carlo simulations in the NVT ensemble (in serial)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvtMolecularDynamics<T, B, S, X, C, H> {
    /// The simulation model
    pub model: Model<B, S, X, C, H>,
    /// Applies translation moves
    pub integrator: ConstantVolume<T>,
    /// Rigid interaction model
    pub rigid: Rigid<H>,
}

impl<T, B, S, X, C, H> ValidationSimulation<B, S, X, C, H> for NvtMolecularDynamics<T, B, S, X, C, H>
where
    T: Clone + Default,
    H: Clone,
    Microstate<B, S, X, C>: TranslationalKineticEnergy<B, S>,
{
    #[inline]
    fn new_simulation(model: Model<B, S, X, C, H>) -> Self {
        let thermostat = T::default();
        let integrator = ConstantVolume::builder(DELTA_T)
            .thermostat(thermostat)
            .build();
    
        let rigid = Rigid(model.hamiltonian.clone());
        NvtMolecularDynamics {
            model,
            integrator,
            rigid,
        }
    }

    #[inline]
    fn model(&self) -> &Model<B, S, X, C, H> {
        &self.model
    }

    #[inline]
    fn translational_kinetic_energy(&self) -> Option<(f64, usize)> {
        Some(self.model.microstate.translational_kinetic_energy())
    }
}

impl<T, B, S, X, C, H, V> Simulation for NvtMolecularDynamics<T, B, S, X, C, H> where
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

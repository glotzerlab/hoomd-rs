// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `IsotropicVirialPressure`.

use super::{IsotropicVirialPressure, TranslationalKineticEnergy};
use hoomd_geometry::Volume;
use hoomd_linear_algebra::matrix::Matrix;
use hoomd_microstate::{
    Microstate,
    property::{Mass, Momentum, NetVirial},
};
use hoomd_vector::Cartesian;

/// Compute isotropic virial pressure with the supplied total translational kinetic energy.
///
/// Use the net virial as supplied by the microstate, but ignore any momenta.
/// This method is useful to compute the virial pressure in MC simulations. 
#[inline]
pub fn isotropic_virial_pressure_with_kinetic_energy<const N: usize, B, S, X, C>(
    microstate: &Microstate<B, S, X, C>,
    kinetic_energy: f64,
) -> f64
where
    B: NetVirial<NetVirial = Matrix<N, N>>,
    C: Volume,
{
    let virial_trace: f64 = microstate
        .bodies()
        .iter()
        .map(|body| body.item.properties.net_virial().trace())
        .sum();

    (2.0 * kinetic_energy + virial_trace) / (N as f64 * microstate.boundary().volume())
}

impl<const N: usize, B, S, X, C> IsotropicVirialPressure for Microstate<B, S, X, C>
where
    B: Mass + Momentum<Momentum = Cartesian<N>> + NetVirial<NetVirial = Matrix<N, N>>,
    C: Volume,
{
    #[inline]
    fn isotropic_virial_pressure(&self) -> f64 {
        let (kinetic_energy, _) = self.translational_kinetic_energy();
        isotropic_virial_pressure_with_kinetic_energy(self, kinetic_energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UpdateNetForceAndVirial;
    use approxim::assert_relative_eq;
    use hoomd_geometry::shape::{Cuboid, Rectangle};
    use hoomd_interaction::{PairwiseCutoff, Rigid, pairwise::Isotropic, univariate::LennardJones};
    use hoomd_microstate::{
        Body,
        boundary::{Closed, Periodic},
        property::{DynamicPoint, Point},
    };

    #[test]
    fn pressure_2d() -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .boundary(Periodic::new(
                2.5,
                Rectangle::with_equal_edges(10.0.try_into()?),
            )?)
            .bodies([
                Body::single_site(
                    DynamicPoint {
                        momentum: Cartesian::from([2.0, 0.0]),
                        ..Default::default()
                    },
                    Point::default(),
                ),
                Body::single_site(
                    DynamicPoint {
                        position: Cartesian::from([2.0, 0.0]),
                        ..Default::default()
                    },
                    Point::default(),
                ),
            ])
            .try_build()?;
        let rigid = Rigid(PairwiseCutoff(Isotropic {
            interaction: LennardJones::<12, 6>::default(),
            r_cut: 2.5,
        }));

        microstate.update_net_force_and_virial(&rigid);

        // At separation 2, the pair contributes 2 * (-93 / 512) to the virial trace.
        assert_relative_eq!(
            microstate.isotropic_virial_pressure(),
            (4.0 - 93.0 / 256.0) / (2.0 * 100.0)
        );
        Ok(())
    }

    #[test]
    fn pressure_3d() -> anyhow::Result<()> {
        let mut microstate = Microstate::builder()
            .boundary(Closed(Cuboid::with_equal_edges(4.0.try_into()?)))
            .bodies([Body::single_site(
                DynamicPoint {
                    momentum: Cartesian::from([0.0, 0.0, 2.0]),
                    ..Default::default()
                },
                Point::default(),
            )])
            .try_build()?;

        assert_relative_eq!(microstate.isotropic_virial_pressure(), 4.0 / (3.0 * 64.0));

        microstate.set_body_net_virial(
            0,
            Matrix {
                rows: [[1.0, 5.0, 0.0], [5.0, -2.0, 0.0], [0.0, 0.0, 3.0]],
            },
        );

        assert_relative_eq!(microstate.isotropic_virial_pressure(), 6.0 / (3.0 * 64.0));
        assert_relative_eq!(
            isotropic_virial_pressure_with_kinetic_energy(&microstate, 3.0),
            8.0 / (3.0 * 64.0)
        );
        Ok(())
    }
}

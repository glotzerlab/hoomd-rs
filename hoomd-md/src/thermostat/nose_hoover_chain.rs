// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `NoséHooverChain`

use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};
use serde_with::serde_as;

use crate::Thermostat;
use hoomd_simulation::macrostate::Temperature;
use hoomd_utility::valid::PositiveReal;

/// Momentum rescaling via a chain of extended ensembles.
///
/// `NoséHooverChain` extends the Nosé-Hoover thermostat ([Nosé 1984],
/// [Hoover 1985]) following [Martyna et al. 1992] and [Tuckerman et al. 2006].
/// This algorithm creates a chain of extended ensembles in the manner of
/// [`MartynaTuckermanTobiasKlein`]. The first extended ensemble operates on the
/// microstate, the second ensemble operates on the first, and so
/// on. Each ensemble provides a new degree of freedom $`i`$ in which motion is
/// quantified through a position $`\eta_i`$ and a velocity $`\xi_i`$. The
/// collective dynamics of these ensembles are tuned to constrain the system's
/// evolution such that its physical degrees of freedom sample a constant
/// temperature ensemble.
///
/// The dynamics of the new degrees of freedom are tuned through the time
/// constant `tau` ($` \tau `$), which controls how quickly the kinetic energy
/// is driven toward equilibrium. Values that are too low can cause abrupt
/// fluctuations in the kinetic temperature, while values that are too high can
/// lead to excessive equilibration time. The recommended value for most systems
/// is $` 100 \Delta t `$.
///
/// See [`MartynaTuckermanTobiasKlein`] for a description of the integration
/// scheme for a single degree of freedom, and [Martyna et al. 1992] for details
/// on the procedure for a chain of ensembles.
///
/// The chain length `N` must be at least 1.
///
/// # Example
///
/// ```
/// use hoomd_md::thermostat::NoséHooverChain;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let thermostat = NoséHooverChain::<3>::zero(0.5.try_into()?);
/// # Ok(())
/// # }
/// ```
///
/// [`MartynaTuckermanTobiasKlein`]: crate::thermostat::MartynaTuckermanTobiasKlein
/// [Nosé 1984]: https://doi.org/10.1063/1.447334
/// [Hoover 1985]: https://doi.org/10.1103/PhysRevA.31.1695
/// [Martyna et al. 1992]: https://doi.org/10.1063/1.463940
/// [Tuckerman et al. 2006]: https://doi.org/10.1088/0305-4470/39/19/S18
#[serde_as]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoséHooverChain<const N: usize> {
    /// Thermostat time constant.
    tau: PositiveReal,

    /// Chain of thermostat velocities.
    #[serde_as(as = "[_; N]")]
    xi: [f64; N],

    /// Chain of thermostat positions.
    #[serde_as(as = "[_; N]")]
    eta: [f64; N],

    /// Chain of thermostat forces.
    #[serde_as(as = "[_; N]")]
    g: [f64; N],

    /// Energy the thermostat contributes to the Hamiltonian.
    energy: f64,
}

impl<const N: usize> NoséHooverChain<N> {
    /// Construct a new thermostat with a given time constant and a zeroed initial condition.
    ///
    /// The resulting thermostat has all `eta` and `xi` values set to 0. This
    /// initial condition is likely to be very far from equilibrium, which will
    /// result in wild kinetic energy oscillations for the first hundred to
    /// thousand time steps. Use [`thermalized`] to draw the initial velocities
    /// from a thermal distribution.
    ///
    /// [`thermalized`]: Self::thermalized
    ///
    /// This method is generic over the integer `N`, which determines the number
    /// of ensembles in the chain. Use the [turbofish operator] (`::<>`) to
    /// specify a value.
    ///
    /// [turbofish operator]: https://doc.rust-lang.org/reference/glossary.html#turbofish
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::thermostat::NoséHooverChain;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let thermostat = NoséHooverChain::<3>::zero(0.5.try_into()?);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn zero(tau: PositiveReal) -> Self {
        Self {
            tau,
            xi: [0.0; N],
            eta: [0.0; N],
            g: [0.0; N],
            energy: 0.0,
        }
    }

    /// Construct a new thermostat with a given time constant and an initial condition drawn from the thermal distribution.
    ///
    /// All positions `eta` start at zero. The velocities `xi` are independent
    /// normal samples with mean zero. The standard deviation is
    /// $`1 / (\tau \sqrt{f})`$ for the first thermostat, where $`f`$ is
    /// `degrees_of_freedom`, and $`1 / \tau`$ for the rest. The macrostate's
    /// temperature determines the initial energy for these velocities.
    ///
    /// This method is generic over the integer `N`, which determines the number
    /// of ensembles in the chain. Use the [turbofish operator] (`::<>`) to
    /// specify a value.
    ///
    /// [turbofish operator]: https://doc.rust-lang.org/reference/glossary.html#turbofish
    ///
    /// # Panics
    ///
    /// Panics when `N` or `degrees_of_freedom` is zero.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::{
    ///     compute::TranslationalKineticEnergy, thermostat::NoséHooverChain,
    /// };
    /// use hoomd_microstate::{
    ///     Body, Microstate,
    ///     property::{DynamicPoint, Point},
    /// };
    /// use hoomd_simulation::macrostate::Isothermal;
    /// use hoomd_vector::Cartesian;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut microstate = Microstate::builder()
    ///     .bodies([
    ///         Body::single_site(
    ///             DynamicPoint {
    ///                 position: Cartesian::from([1.0, 2.0]),
    ///                 ..Default::default()
    ///             },
    ///             Point::default(),
    ///         ),
    ///         Body::single_site(
    ///             DynamicPoint {
    ///                 position: Cartesian::from([-2.0, 3.0]),
    ///                 ..Default::default()
    ///             },
    ///             Point::default(),
    ///         ),
    ///     ])
    ///     .try_build()?;
    ///
    /// let macrostate = Isothermal { temperature: 1.5 };
    /// let mut rng = microstate.counter().make_rng();
    /// let translational_thermostat = NoséHooverChain::<3>::thermalized(
    ///     &mut rng,
    ///     0.5.try_into()?,
    ///     &macrostate,
    ///     microstate.translational_kinetic_energy().1,
    /// );
    /// microstate.increment_substep();
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn thermalized<M, R: Rng + ?Sized>(
        rng: &mut R,
        tau: PositiveReal,
        macrostate: &M,
        degrees_of_freedom: usize,
    ) -> Self
    where
        M: Temperature,
    {
        let sigma_0 = 1.0 / (degrees_of_freedom as f64).sqrt() / tau.get();
        let sigma_other = 1.0 / tau.get();

        let mut xi = [0.0; N];

        xi[0] = Normal::new(0.0, sigma_0)
            .expect("Normal distribution should be valid")
            .sample(rng);

        for xi_i in xi.iter_mut().skip(1) {
            *xi_i = Normal::new(0.0, sigma_other)
                .expect("Normal distribution should be valid")
                .sample(rng);
        }

        let mut result = Self {
            tau,
            xi,
            eta: [0.0; N],
            g: [0.0; N],
            energy: 0.0,
        };

        let q = result.q(*macrostate.temperature(), degrees_of_freedom);
        result.energy = result.thermostat_energy(*macrostate.temperature(), degrees_of_freedom, &q);

        result
    }

    /// Calculate q.
    #[inline]
    fn q(&self, temperature: f64, degrees_of_freedom: usize) -> [f64; N] {
        let n_k_t = (degrees_of_freedom as f64) * temperature;
        let mut result = [temperature * self.tau.get().powi(2); N];

        result[0] = n_k_t * self.tau.get().powi(2);

        result
    }

    /// Calculate the thermostat's energy.
    #[inline]
    fn thermostat_energy(
        &self,
        temperature_set_point: f64,
        degrees_of_freedom: usize,
        q: &[f64; N],
    ) -> f64 {
        let mut energy = 0.0;
        energy += (degrees_of_freedom as f64) * temperature_set_point * self.eta[0]
            + 0.5 * q[0] * (self.xi[0]).powi(2);

        for (eta_i, (q_i, xi_i)) in self.eta.iter().zip(q.iter().zip(self.xi)).skip(1) {
            energy += temperature_set_point * eta_i + 0.5 * q_i * (xi_i).powi(2);
        }
        energy
    }

    /// The energy contributions from the extra degrees of freedom.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::thermostat::NoséHooverChain;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let thermostat = NoséHooverChain::<3>::zero(0.5.try_into()?);
    ///
    /// let energy = thermostat.energy();
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn energy(&self) -> f64 {
        self.energy
    }

    /// The chain of thermostat positions.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::thermostat::NoséHooverChain;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let thermostat = NoséHooverChain::<3>::zero(0.5.try_into()?);
    ///
    /// let eta = thermostat.eta();
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn eta(&self) -> &[f64; N] {
        &self.eta
    }

    /// The chain of thermostat velocities.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::thermostat::NoséHooverChain;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let thermostat = NoséHooverChain::<3>::zero(0.5.try_into()?);
    ///
    /// let xi = thermostat.xi();
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn xi(&self) -> &[f64; N] {
        &self.xi
    }
}

impl<const N: usize, M> Thermostat<M> for NoséHooverChain<N>
where
    M: Temperature,
{
    /// Integrate `xi` and `eta` forward a half step for each ensemble and return the rescaling factor.
    #[inline]
    fn integrate_half_step_one<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        macrostate: &M,
        delta_t: f64,
        kinetic_energy: f64,
        degrees_of_freedom: usize,
    ) -> f64 {
        // Integrate extra degrees-of-freedom and
        // return the velocity rescaling factor, following
        // Tuckerman's work <https://doi.org/10.1088/0305-4470/39/19/S18>.

        let n_k_t = (degrees_of_freedom as f64) * *macrostate.temperature();
        let q = self.q(*macrostate.temperature(), degrees_of_freedom);

        // Update the thermostat acceleration coupled to the real system
        self.g[0] = (2.0 * kinetic_energy - n_k_t) / q[0];

        // Update the chain of velocity
        // start from the last one
        self.xi[N - 1] += 0.25 * delta_t * self.g[N - 1];
        // update the rest
        for idx in (0..N - 1).rev() {
            let xi_rescaling_factor = (-0.125 * delta_t * self.xi[idx + 1]).exp();
            self.xi[idx] *= xi_rescaling_factor;
            self.xi[idx] += 0.25 * delta_t * self.g[idx];
            self.xi[idx] *= xi_rescaling_factor;
        }

        // calculate real velocity rescaling factor
        let rescaling_factor = (-0.5 * delta_t * self.xi[0]).exp();

        // Expected temperature update
        let kinetic_energy_new = kinetic_energy * rescaling_factor.powi(2);

        // Update the thermostat acceleration coupled to the real system
        self.g[0] = (2.0 * kinetic_energy_new - n_k_t) / q[0];

        // Update the chain of position
        for idx in 0..N {
            self.eta[idx] += 0.5 * delta_t * self.xi[idx];
        }

        // Update the chain of velocity
        // start from the first one
        if N > 1 {
            let xi_rescaling_factor = (-0.125 * delta_t * self.xi[1]).exp();
            self.xi[0] *= xi_rescaling_factor;
            self.xi[0] += 0.25 * delta_t * self.g[0];
            self.xi[0] *= xi_rescaling_factor;
        } else {
            self.xi[0] += 0.25 * delta_t * self.g[0];
        }
        // update the rest
        // the chain of acceleration need to be updated here (have done the first one)
        for idx in 1..N - 1 {
            let xi_rescaling_factor = (-0.125 * delta_t * self.xi[idx + 1]).exp();
            self.xi[idx] *= xi_rescaling_factor;
            self.g[idx] =
                (q[idx - 1] * (self.xi[idx - 1]).powi(2) - *macrostate.temperature()) / q[idx];
            self.xi[idx] += 0.25 * delta_t * self.g[idx];
            self.xi[idx] *= xi_rescaling_factor;
        }
        // special for the last one
        if N > 1 {
            self.g[N - 1] =
                (q[N - 2] * (self.xi[N - 2]).powi(2) - *macrostate.temperature()) / q[N - 1];
            self.xi[N - 1] += 0.25 * delta_t * self.g[N - 1];
        }

        self.energy = self.thermostat_energy(*macrostate.temperature(), degrees_of_freedom, &q);
        rescaling_factor
    }

    /// Integrate `xi` and `eta` forward a half step for each ensemble and return the rescaling factor.
    #[inline]
    fn integrate_half_step_two<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        macrostate: &M,
        delta_t: f64,
        kinetic_energy: f64,
        degrees_of_freedom: usize,
    ) -> f64 {
        self.integrate_half_step_one(rng, macrostate, delta_t, kinetic_energy, degrees_of_freedom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approxim::assert_relative_eq;
    use assert2::check;
    use rand::{SeedableRng, rngs::StdRng};

    use crate::{compute::TranslationalKineticEnergy, thermostat::MartynaTuckermanTobiasKlein};
    use hoomd_microstate::{
        Body, Microstate,
        property::{DynamicPoint, Point},
    };
    use hoomd_simulation::macrostate::Isothermal;
    use hoomd_vector::Cartesian;

    #[test]
    fn test_zero() -> anyhow::Result<()> {
        let thermostat = NoséHooverChain::<10>::zero(0.5.try_into()?);

        check!(thermostat.tau.get() == 0.5);
        check!(thermostat.xi() == &[0.0; 10]);
        check!(thermostat.eta() == &[0.0; 10]);
        check!(thermostat.energy() == 0.0);

        Ok(())
    }

    #[test]
    fn test_thermalized() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .bodies([
                Body {
                    properties: DynamicPoint {
                        position: Cartesian::from([1.0, 2.0]),
                        ..Default::default()
                    },
                    sites: vec![Point::default()],
                },
                Body {
                    properties: DynamicPoint {
                        position: Cartesian::from([-2.0, 3.0]),
                        ..Default::default()
                    },
                    sites: vec![Point::default()],
                },
            ])
            .try_build()?;

        let macrostate = Isothermal { temperature: 1.5 };
        let mut rng = microstate.counter().make_rng();
        let thermostat = NoséHooverChain::<10>::thermalized(
            &mut rng,
            0.5.try_into()?,
            &macrostate,
            microstate.translational_kinetic_energy().1,
        );

        check!(thermostat.tau.get() == 0.5);
        check!(thermostat.xi() != &[0.0; 10]);
        check!(thermostat.eta() == &[0.0; 10]);
        check!(thermostat.energy() != 0.0);

        Ok(())
    }

    /// Integrate a thermostat for several steps with a kinetic energy far from the set point.
    fn integrate<T: Thermostat<Isothermal>>(thermostat: &mut T, degrees_of_freedom: usize) {
        let macrostate = Isothermal { temperature: 1.5 };
        let mut rng = StdRng::seed_from_u64(0);
        let mut kinetic_energy = 3.0 * degrees_of_freedom as f64;
        for _ in 0..10 {
            let scale = thermostat.integrate_half_step_one(
                &mut rng,
                &macrostate,
                0.005,
                kinetic_energy,
                degrees_of_freedom,
            );
            kinetic_energy *= scale.powi(2);
        }
    }

    #[test]
    fn energy_counts_each_chain_element_once() -> anyhow::Result<()> {
        let degrees_of_freedom = 12;
        let temperature = 1.5;
        let tau = 0.5;
        let mut thermostat = NoséHooverChain::<3>::zero(tau.try_into()?);
        integrate(&mut thermostat, degrees_of_freedom);

        let q_0 = degrees_of_freedom as f64 * temperature * tau.powi(2);
        let q_i = temperature * tau.powi(2);
        let (eta, xi) = (thermostat.eta(), thermostat.xi());
        let expected = degrees_of_freedom as f64 * temperature * eta[0]
            + 0.5 * q_0 * xi[0].powi(2)
            + temperature * (eta[1] + eta[2])
            + 0.5 * q_i * (xi[1].powi(2) + xi[2].powi(2));

        check!(xi.iter().all(|xi_i| *xi_i != 0.0));
        assert_relative_eq!(thermostat.energy(), expected, epsilon = 1e-12);

        Ok(())
    }

    #[test]
    fn single_element_energy_matches_mttk() -> anyhow::Result<()> {
        let degrees_of_freedom = 12;
        let tau = 0.5.try_into()?;
        let mut chain = NoséHooverChain::<1>::zero(tau);
        let mut mttk = MartynaTuckermanTobiasKlein::zero(tau);
        integrate(&mut chain, degrees_of_freedom);
        integrate(&mut mttk, degrees_of_freedom);

        check!(chain.energy() != 0.0);
        assert_relative_eq!(chain.energy(), mttk.energy(), epsilon = 1e-12);

        Ok(())
    }
}

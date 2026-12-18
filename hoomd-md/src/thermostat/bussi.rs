// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `Bussi`

use rand::Rng;
use rand_distr::{Distribution, Gamma, Normal};
use serde::{Deserialize, Serialize};

use crate::Thermostat;
use hoomd_simulation::macrostate::Temperature;

/// Stochastic momentum rescaling based on the canonical kinetic energy distribution.
///
/// `Bussi` implements the Bussi-Donadio-Parrinello algorithm following
/// [Bussi et al. 2007](https://doi.org/10.1063/1.2408420). This algorithm
/// rescales momentum and angular momentum separately by a factor $`\alpha`$,
/// which is derived by sampling the canonical equilibrium distribution for
/// kinetic energy.
///
/// The time-scale of thermal equilibration is controlled via the parameter
/// `tau` ($`\tau`$). The relationship between $`\tau`$ and $`\alpha`$ is given
/// by
///
/// ```math
/// \alpha = \sqrt{e^{-\delta t / \tau}
///      + (1 - e^{-\delta t / \tau}) \frac{(2 g_{(N-1)/2} + n^2) kT}{2 K}
///      + 2 n \sqrt{e^{-\delta t / \tau} (1-e^{-\delta t / \tau})
///         \frac{kT}{2 K}}}
/// ```
///
/// where
///
/// * $`\delta t`$ is the integration time step size,
/// * $`n`$ is a random value sampled from the standard normal distribution
///   $`\mathcal{N}(0, 1)`$,
/// * $`N`$ is the number of translational or rotational degrees of freedom,
/// * $`K`$ is the instantaneous kinetic energy of the translational or
///   rotational degrees of freedom, and
/// * $`g_a`$ is a random value sampled from the [gamma distribution]
///   $`\Gamma(a, 1)`$ with the probability density function
///   ```math
///   f_a(g) = \frac{1}{\Gamma(a)} g^{a-1} e^{-g}
///   ```
///
/// [gamma distribution]: https://en.wikipedia.org/wiki/Gamma_distribution
///
/// When $`N = 1`$, omit the gamma variate and use only $`n^2`$ in place
/// of $`2g_{(N-1)/2} + n^2`$.
///
/// When $`\tau`$ is 0, the system is instantly thermalized and the above
/// relation simplifies to
///
/// ```math
/// \alpha = \sqrt{\frac{g_{N/2} kT}{K}}
/// ```
///
/// `Bussi` rescales momenta only in the first integration half step.
///
/// # Panics
///
/// `Bussi` rescales the existing momenta (or angular momenta), so it cannot
/// heat degrees of freedom that have zero kinetic energy. The thermostat
/// panics when the kinetic energy is zero and there is at least one degree of
/// freedom to thermostat. Use [`ThermalizeMomentum`] and
/// [`ThermalizeAngularMomentum`] to assign thermal momenta before integrating
/// with `Bussi`. This is especially important for rotational thermostats:
/// default body properties have zero angular momentum.
///
/// [`ThermalizeMomentum`]: crate::modify::ThermalizeMomentum
/// [`ThermalizeAngularMomentum`]: crate::modify::ThermalizeAngularMomentum
///
/// # Example
///
/// ```
/// use hoomd_md::thermostat::Bussi;
///
/// let bussi = Bussi::new(0.5);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bussi {
    /// Thermostat time constant $`[ \mathrm{time} ]`$.
    tau: f64,

    /// Cumulative energy absorbed by the thermostat $`[ \mathrm{energy} ]`$
    energy: f64,
}

impl Bussi {
    /// Construct a new thermostat with a given `tau`.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::thermostat::Bussi;
    ///
    /// let bussi = Bussi::new(0.5);
    /// ```
    #[inline]
    pub const fn new(tau: f64) -> Self {
        Self { tau, energy: 0.0 }
    }
    /// Calculate the energy drift on one time step.
    #[inline]
    fn energy_drift(kinetic_energy_old: f64, rescaling_factor: f64) -> f64 {
        kinetic_energy_old * (1.0 - rescaling_factor.powi(2))
    }

    /// The total energy absorbed by the thermostat.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_md::thermostat::Bussi;
    ///
    /// let bussi = Bussi::new(0.1);
    /// assert_eq!(bussi.energy(), 0.0);
    /// ```
    #[inline]
    pub const fn energy(&self) -> f64 {
        self.energy
    }
}

impl<M> Thermostat<M> for Bussi
where
    M: Temperature,
{
    /// Accumulate the absorbed energy for this time step and return the rescaling factor.
    ///
    /// # Panics
    ///
    /// Panics when `kinetic_energy` is 0 and `degrees_of_freedom` is not 0.
    /// See [`Bussi`] for details.
    #[inline]
    fn integrate_half_step_one<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        macrostate: &M,
        delta_t: f64,
        kinetic_energy: f64,
        degrees_of_freedom: usize,
    ) -> f64 {
        // Calculate velocity rescaling factor following
        // the Appendix in https://doi.org/10.1063/1.2408420.
        if degrees_of_freedom == 0 {
            return 1.0;
        }

        assert!(
            kinetic_energy != 0.0,
            "The Bussi thermostat requires non-zero kinetic energy. Thermalize the momenta \
             (or angular momenta) before integrating."
        );

        let time_decay_factor = if self.tau == 0.0 {
            0.0
        } else {
            (-delta_t / self.tau).exp()
        };

        let random_normal_one: f64 = Normal::new(0.0, 1.0)
            .expect("normal distribution should be valid")
            .sample(rng);

        let random_gamma = if degrees_of_freedom > 1 {
            2.0 * Gamma::new((degrees_of_freedom as f64 - 1.0) / 2.0, 1.0)
                .expect("gamma distribution should be valid")
                .sample(rng)
        } else {
            0.0
        };

        let v = macrostate.temperature() / 2.0 / kinetic_energy;
        let term1 = v * (1.0 - time_decay_factor) * (random_gamma + random_normal_one.powi(2));
        let term2 =
            2.0 * random_normal_one * (v * (1.0 - time_decay_factor) * time_decay_factor).sqrt();
        let rescaling_factor = (time_decay_factor + term1 + term2).sqrt();

        self.energy += Self::energy_drift(kinetic_energy, rescaling_factor);
        rescaling_factor
    }

    /// Return `1.0`. Momenta are not rescaled in the second half step.
    #[inline]
    fn integrate_half_step_two<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        _macrostate: &M,
        _delta_t: f64,
        _kinetic_energy: f64,
        _degrees_of_freedom: usize,
    ) -> f64 {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert2::check;
    use rand::{SeedableRng, rngs::StdRng};

    use hoomd_simulation::macrostate::Isothermal;

    #[test]
    fn test_init() {
        let tau = 1.0;
        let bussi = Bussi::new(tau);

        check!(bussi.tau == tau);
        check!(bussi.energy() == 0.0);
    }

    #[test]
    fn single_rotational_degree_of_freedom() {
        let mut bussi = Bussi::new(0.0);
        let macrostate = Isothermal { temperature: 2.0 };
        let mut rng = StdRng::seed_from_u64(0);
        let mut reference_rng = StdRng::seed_from_u64(0);
        let normal: f64 = Normal::new(0.0, 1.0).unwrap().sample(&mut reference_rng);

        // With instantaneous thermalization, the rotor's final energy is kT n² / 2.
        let kinetic_energy = 3.0;
        let alpha = bussi.integrate_half_step_one(&mut rng, &macrostate, 0.01, kinetic_energy, 1);
        approxim::assert_relative_eq!(
            kinetic_energy * alpha.powi(2),
            macrostate.temperature * normal.powi(2) / 2.0
        );
    }

    #[test]
    fn zero_degrees_of_freedom_do_not_panic() {
        let mut bussi = Bussi::new(0.0);
        let macrostate = Isothermal { temperature: 1.0 };
        let mut rng = StdRng::seed_from_u64(0);

        let alpha = bussi.integrate_half_step_one(&mut rng, &macrostate, 0.01, 0.0, 0);

        check!(alpha == 1.0);
        check!(bussi.energy() == 0.0);
    }

    #[test]
    #[should_panic(expected = "requires non-zero kinetic energy")]
    fn zero_kinetic_energy_panics() {
        let mut bussi = Bussi::new(0.0);
        let macrostate = Isothermal { temperature: 1.0 };
        let mut rng = StdRng::seed_from_u64(0);

        bussi.integrate_half_step_one(&mut rng, &macrostate, 0.01, 0.0, 3);
    }

    #[test]
    fn test_scale_down() {
        let tau = 0.0;
        let mut bussi = Bussi::new(tau);

        let mut rng = StdRng::seed_from_u64(0);
        let macrostate = Isothermal { temperature: 0.4 };
        let alpha = bussi.integrate_half_step_one(&mut rng, &macrostate, 0.01, 1000.0, 100);

        check!(alpha < 1.0);
        check!(bussi.energy() > 0.0);
    }

    #[test]
    fn test_scale_up() {
        let tau = 0.0;
        let mut bussi = Bussi::new(tau);

        let mut rng = StdRng::seed_from_u64(0);
        let macrostate = Isothermal { temperature: 0.4 };
        let alpha = bussi.integrate_half_step_one(&mut rng, &macrostate, 0.01, 1000.0, 10_000);

        check!(alpha > 1.0);
        check!(bussi.energy() < 0.0);
    }
}

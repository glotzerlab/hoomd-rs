/// Apply a trial move to the boundary of a microstate.

/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundaryMove<T>(pub T);

impl<P1, P2, B, S, X, C, T, H, MA> Trial<Microstate<B, S, X, C>, H, MA> for BoundaryMove<T>
where
    P1: Copy,
    P2: Copy,
    B: Copy + Default + Transform<S> + Position<Position = P1>,
    S: Copy + Default + Position<Position = P2>,
    X: PointUpdate<P2, SiteKey>,
    L: BoundaryTrial<B>,
    H: DeltaEnergyOne<B, S, X, C>,
    C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
    // Microstate: TotalEnergy,
    MA: Temperature,
{
    type Count = Count;

    /// Apply a boundary move to the microstate.
    /// ```
    #[inline]
    fn apply(
        &mut self,
        microstate: &mut Microstate<B, S, X, C>,
        hamiltonian: &H,
        macrostate: &MA,
    ) -> Self::Count {
        self.apply_with_filter(microstate, hamiltonian, macrostate, |_| true)
    }
}

impl<T> BoundaryMove<T> {
    pub fn apply_with_filter<P1, P2, B, S, X, C, H, MA, F>(
        &self,
        microstate: &mut Microstate<B, S, X, C>,
        hamiltonian: &H,
        macrostate: &MA,
        should_move_body: F,
    ) -> Count
    where
        P1: Copy,
        P2: Copy,
        B: Copy + Default + Transform<S> + Position<Position = P1>,
        S: Copy + Default + Position<Position = P2>,
        X: PointUpdate<P2, SiteKey>,
        L: BoundaryTrial<B>,
        H: TotalEnergy<B, S, X, C>, // TODO
        C: Wrap<B> + Wrap<S> + GenerateGhosts<S>,
        MA: Temperature + Pressure,
        F: Fn(&Tagged<Body<B, S>>) -> bool,
    {
        match self.0.propose(&mut rng, microstate.boundary) {
            Ok(proposed_boundary) => {
                let proposed_microstate =
                    microstate.clone_with_boundary(proposed_boundary, should_move_body);
                let delta_h = macrostate.pressure()
                    * (proposed_microstate.boundary.shape().volume
                        - microstate.boundary.shape().volume);
                let log_V_term = (microstate.bodies().len() + 1)
                    * (proposed_microstate.boundary.shape().volume
                        / microstate.boundary.shape().volume)
                        .ln();
                let delta_u = hamiltonian.delta_energy_total(microstate, proposed_microstate);
                // In general, box move acceptance requires different pieces of information depending on which type of move is being proposed.
                //let delta_v -- Will have to figure how to best incorporate for general moves...
                if delta_h != f64::INFINITY
                    && (delta_h <= 0.0
                        || rng.random::<f64>() < (-(delta_h + delta_u + log_V_term) / kt).exp())
                    && microstate.update_boundary().is_ok()
                {
                    count.accepted += 1;
                    microstate = proposed_microstate;
                } else {
                    count.rejected += 1;
                }
            }
            Err(_) => count.rejected += 1,
        }
    }
}



//Tests: TODO
#[cfg(test)]
    use super::*;
    use hoomd_microstate::property::Point;
    use hoomd_vector::{Cartesian, InnerProduct};
    use rand::{SeedableRng, rngs::StdRng};
    use rstest::*;
    use hoomd_geometry::{Volume, shape::Cuboid};

    /// Number of trial moves to test.
    const N: usize = 2048;

    let cube = Cuboid::with_equal_edges(16.0.try_into()?);

    let mut microstate = Microstate::builder()
    .boundary(Periodic::new(1.0, cube)?)
    .try_build()?;
        for j in 0..4 {
            let y = -8.0 + j as f64 * 4.0;
            for i in 0..4 {
                let x = -8.0 + i as f64 * 4.0;
                microstate.add_body(Body::point(Cartesian::from([x, y])))?;
            }
    }

    
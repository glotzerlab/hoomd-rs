// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Implement `AppendMicrostate` for built-in site and boundary types.

use hoomd_geometry::shape::{Hypercuboid, Rhomboid, Triclinic};
use hoomd_gsd::hoomd::{AppendError, Dimensions, Frame, HoomdGsdFile};
use hoomd_manifold::{Hyperbolic, Spherical};
use hoomd_vector::{Angle, Cartesian, Versor};

use crate::{
    AppendMicrostate, Microstate,
    boundary::{Closed, Periodic},
    property::{OrientedHyperbolicPoint, OrientedPoint, Point},
};

// These macros reduce code duplication as we implement `AppendMicrostate` for a large number of
// site and boundary type combinations.

/// Write `configuration_box` to the frame.
macro_rules! configuration_box {
    ($frame:ident, $microstate:ident, $S:ty, Closed<$shape:ty>) => {
        $frame.configuration_box($microstate.boundary().0.to_gsd_box())
    };
    ($frame:ident, $microstate:ident, $S:ty, Periodic<$shape:ty>) => {
        $frame.configuration_box($microstate.boundary().shape().to_gsd_box())
    };
}

/// Write `configuration_dimensions` to the frame.
macro_rules! configuration_dimensions {
    ($frame:ident, $microstate:ident, $S:ty, $boundary:ident<Rhomboid>) => {
        $frame.configuration_dimensions(Dimensions::Two)?
    };
    ($frame:ident, $microstate:ident, $S:ty, $boundary:ident<Triclinic>) => {
        $frame.configuration_dimensions(Dimensions::Three)?
    };
    ($frame:ident, $microstate:ident, $S:ty, $boundary:ident<$shape:ident<2>>) => {
        $frame.configuration_dimensions(Dimensions::Two)?
    };
    ($frame:ident, $microstate:ident, $S:ty, $boundary:ident<$shape:ident<3>>) => {
        $frame.configuration_dimensions(Dimensions::Three)?
    };
}

/// Write `Cartesian<2>` positions to the frame
macro_rules! cartesian_2 {
    ($frame:ident, $microstate:ident) => {
        $frame.particles_position(
            $microstate
                .iter_sites_tag_order()
                .map(|s| s.properties.position)
                .map(|p| [p[0], p[1], 0.0].into()),
        )?
    };
}

/// Write `Cartesian<3>` positions to the frame
macro_rules! cartesian_3 {
    ($frame:ident, $microstate:ident) => {
        $frame.particles_position(
            $microstate
                .iter_sites_tag_order()
                .map(|s| s.properties.position),
        )?
    };
}

/// Write `particles_position` to the frame.
macro_rules! particles_position {
    ($frame:ident, $microstate:ident, $container:ident<Cartesian<2>, $R:ty>, $C: ty) => {
        cartesian_2!($frame, $microstate)
    };
    ($frame:ident, $microstate:ident, $container:ident<Cartesian<2>>, $C: ty) => {
        cartesian_2!($frame, $microstate)
    };
    ($frame:ident, $microstate:ident, $container:ident<Cartesian<3>, $R:ty>, $C: ty) => {
        cartesian_3!($frame, $microstate)
    };
    ($frame:ident, $microstate:ident, $container:ident<Cartesian<3>>, $C: ty) => {
        cartesian_3!($frame, $microstate)
    };
}

/// Write `particles_orientation` to the frame.
macro_rules! particles_orientation {
    ($frame:ident, $microstate:ident, $container:ident<$V:ty>, $C: ty) => {
        $frame
    };
    ($frame:ident, $microstate:ident, $container:ident<$V:ty, Angle>, $C: ty) => {
        $frame.particles_orientation(
            $microstate
                .iter_sites_tag_order()
                .map(|s| s.properties.orientation.theta)
                .map(|a| {
                    Versor::from_axis_angle(
                        [0.0, 0.0, 1.0]
                            .try_into()
                            .expect("hard-coded vector can be normalized"),
                        a,
                    )
                }),
        )?
    };
    ($frame:ident, $microstate:ident, $container:ident<$V:ty, Versor>, $C: ty) => {
        $frame.particles_orientation(
            $microstate
                .iter_sites_tag_order()
                .map(|s| s.properties.orientation),
        )?
    };
}

/// Implement `AppendMicrostate` for a site type / boundary type combination.
macro_rules! impl_append_microstate {
 ([$($S:tt)*], [$($C:tt)*]) => { impl<B, X> AppendMicrostate<B, $($S)*, X, $($C)*> for HoomdGsdFile
    {
    #[inline]
    fn append_microstate(
        &mut self,
        microstate: &Microstate<B, $($S)*, X, $($C)*>,
    ) -> Result<Frame<'_>, AppendError> {
        let frame = self.append_frame(microstate.step())?;
        let frame = particles_position!(frame, microstate, $($S)*, $($C)*);
        let frame = particles_orientation!(frame, microstate, $($S)*, $($C)*);
        let frame = configuration_dimensions!(frame, microstate, $($S)*, $($C)*);
        configuration_box!(frame, microstate, $($S)*, $($C)*)
    }

} }
}

impl_append_microstate!([Point<Cartesian<2>>], [Closed<Hypercuboid<2>>]);
impl_append_microstate!([Point<Cartesian<2>>], [Periodic<Hypercuboid<2>>]);
impl_append_microstate!(
    [OrientedPoint<Cartesian<2>, Angle>],
    [Closed<Hypercuboid<2>>]
);
impl_append_microstate!(
    [OrientedPoint<Cartesian<2>, Angle>],
    [Periodic<Hypercuboid<2>>]
);
impl_append_microstate!([Point<Cartesian<2>>], [Closed<Rhomboid>]);
impl_append_microstate!([Point<Cartesian<2>>], [Periodic<Rhomboid>]);
impl_append_microstate!([OrientedPoint<Cartesian<2>, Angle>], [Closed<Rhomboid>]);
impl_append_microstate!([OrientedPoint<Cartesian<2>, Angle>], [Periodic<Rhomboid>]);

impl_append_microstate!([Point<Cartesian<3>>], [Closed<Hypercuboid<3>>]);
impl_append_microstate!([Point<Cartesian<3>>], [Periodic<Hypercuboid<3>>]);
impl_append_microstate!([Point<Cartesian<3>>], [Closed<Triclinic>]);
impl_append_microstate!([Point<Cartesian<3>>], [Periodic<Triclinic>]);
impl_append_microstate!(
    [OrientedPoint<Cartesian<3>, Versor>],
    [Closed<Hypercuboid<3>>]
);
impl_append_microstate!(
    [OrientedPoint<Cartesian<3>, Versor>],
    [Periodic<Hypercuboid<3>>]
);
impl_append_microstate!([OrientedPoint<Cartesian<3>, Versor>], [Closed<Triclinic>]);
impl_append_microstate!([OrientedPoint<Cartesian<3>, Versor>], [Periodic<Triclinic>]);

impl<B, X, C> AppendMicrostate<B, Point<Spherical<3>>, X, C> for HoomdGsdFile {
    #[inline]
    fn append_microstate(
        &mut self,
        microstate: &Microstate<B, Point<Spherical<3>>, X, C>,
    ) -> Result<Frame<'_>, AppendError> {
        self.append_frame(microstate.step())?
            .configuration_box([2.0, 2.0, 2.0, 0.0, 0.0, 0.0])?
            .configuration_dimensions(Dimensions::Three)?
            .particles_position(
                microstate
                    .iter_sites_tag_order()
                    .map(|s| *s.properties.position.point()),
            )
    }
}

impl<B, X, C> AppendMicrostate<B, Point<Spherical<4>>, X, C> for HoomdGsdFile {
    #[inline]
    fn append_microstate(
        &mut self,
        microstate: &Microstate<B, Point<Spherical<4>>, X, C>,
    ) -> Result<Frame<'_>, AppendError> {
        self.append_frame(microstate.step())?
            .configuration_box([2.0, 2.0, 2.0, 0.0, 0.0, 0.0])?
            .configuration_dimensions(Dimensions::Three)?
            .particles_position(microstate.iter_sites_tag_order().map(|s| {
                let proj: Vec<f64> = s.properties.position.stereographic_projection();
                [proj[0], proj[1], proj[2]].into()
            }))
    }
}

impl<B, X, C> AppendMicrostate<B, OrientedHyperbolicPoint<3, Angle>, X, C> for HoomdGsdFile {
    #[inline]
    fn append_microstate(
        &mut self,
        microstate: &Microstate<B, OrientedHyperbolicPoint<3, Angle>, X, C>,
    ) -> Result<Frame<'_>, AppendError> {
        self.append_frame(microstate.step())?
            .configuration_box([2.0, 2.0, 0.0, 0.0, 0.0, 0.0])?
            .configuration_dimensions(Dimensions::Two)?
            .particles_position(
                microstate
                    .iter_sites_tag_order()
                    .map(|s| s.properties.position.to_poincare())
                    .map(|p| [p[0], p[1], 0.0].into()),
            )?
            .particles_orientation(
                microstate
                    .iter_sites_tag_order()
                    .map(|s| s.properties.orientation.theta)
                    .map(|a| {
                        Versor::from_axis_angle(
                            [0.0, 0.0, 1.0]
                                .try_into()
                                .expect("hard-coded vector can be normalized"),
                            a,
                        )
                    }),
            )
    }
}

impl<B, X, C> AppendMicrostate<B, Point<Hyperbolic<3>>, X, C> for HoomdGsdFile {
    #[inline]
    fn append_microstate(
        &mut self,
        microstate: &Microstate<B, Point<Hyperbolic<3>>, X, C>,
    ) -> Result<Frame<'_>, AppendError> {
        self.append_frame(microstate.step())?
            .configuration_box([2.0, 2.0, 0.0, 0.0, 0.0, 0.0])?
            .configuration_dimensions(Dimensions::Two)?
            .particles_position(
                microstate
                    .iter_sites_tag_order()
                    .map(|s| s.properties.position.to_poincare())
                    .map(|p| [p[0], p[1], 0.0].into()),
            )
    }
}

impl<B, X, C> AppendMicrostate<B, Point<Hyperbolic<4>>, X, C> for HoomdGsdFile {
    #[inline]
    fn append_microstate(
        &mut self,
        microstate: &Microstate<B, Point<Hyperbolic<4>>, X, C>,
    ) -> Result<Frame<'_>, AppendError> {
        self.append_frame(microstate.step())?
            .configuration_box([2.0, 2.0, 0.0, 0.0, 0.0, 0.0])?
            .configuration_dimensions(Dimensions::Three)?
            .particles_position(
                microstate
                    .iter_sites_tag_order()
                    .map(|s| s.properties.position.to_poincare())
                    .map(|p| [p[0], p[1], p[2]].into()),
            )
    }
}

#[cfg(test)]
mod test {
    use approxim::assert_relative_eq;
    use std::f64::consts::PI;
    use tempfile::tempdir;

    use super::*;
    use crate::{Body, boundary::Open};
    use hoomd_geometry::shape::{EightEight, Rectangle};
    use hoomd_gsd::file_layer::{GsdFile, Mode};

    #[test]
    fn point_closed_rectangle_2d() -> anyhow::Result<()> {
        let boundary = Closed(Rectangle {
            edge_lengths: [12.0.try_into()?, 18.0.try_into()?],
        });

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([
                Body::point(Cartesian::from([1.0, 0.0])),
                Body::point(Cartesian::from([-1.0, 2.0])),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 0.0], [-1.0, 2.0, 0.0]]);

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [2]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 0.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn point_periodic_rectangle_2d() -> anyhow::Result<()> {
        let boundary = Periodic::new(
            0.0,
            Rectangle {
                edge_lengths: [12.0.try_into()?, 18.0.try_into()?],
            },
        )?;

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([
                Body::point(Cartesian::from([1.0, 0.0])),
                Body::point(Cartesian::from([-1.0, 2.0])),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 0.0], [-1.0, 2.0, 0.0]]);

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [2]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 0.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn point_spherical_2d() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Open)
            .bodies([
                Body::point(Spherical::from_cartesian_coordinates(Cartesian::from([
                    -1.0, 0.0, 0.0,
                ]))),
                Body::point(Spherical::from_cartesian_coordinates(Cartesian::from([
                    0.0,
                    f64::sqrt(0.5),
                    f64::sqrt(0.5),
                ]))),
                Body::point(Spherical::from_cartesian_coordinates(Cartesian::from([
                    -f64::sqrt(0.25),
                    0.0,
                    f64::sqrt(0.75),
                ]))),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(positions[0][0], -1.0);
        assert_relative_eq!(positions[0][1], 0.0);
        assert_relative_eq!(positions[0][2], 0.0);
        assert_relative_eq!(positions[1][0], 0.0);
        assert_relative_eq!(positions[1][1], f32::sqrt(0.5));
        assert_relative_eq!(positions[1][2], f32::sqrt(0.5));
        assert_relative_eq!(positions[2][0], -f32::sqrt(0.25));
        assert_relative_eq!(positions[2][1], 0.0);
        assert_relative_eq!(positions[2][2], f32::sqrt(0.75));
        Ok(())
    }

    #[test]
    fn point_spherical_3d() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Open)
            .bodies([
                Body::point(Spherical::from_cartesian_coordinates(Cartesian::from([
                    1.0, 0.0, 0.0, 0.0,
                ]))),
                Body::point(Spherical::from_cartesian_coordinates(Cartesian::from([
                    f64::sqrt(1.0 / 3.0),
                    -f64::sqrt(1.0 / 3.0),
                    f64::sqrt(1.0 / 3.0),
                    0.0,
                ]))),
                Body::point(Spherical::from_cartesian_coordinates(Cartesian::from([
                    0.0,
                    0.0,
                    f64::sqrt(0.5),
                    f64::sqrt(0.5),
                ]))),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(positions[0][0], 1.0);
        assert_relative_eq!(positions[0][1], 0.0);
        assert_relative_eq!(positions[0][2], 0.0);
        assert_relative_eq!(positions[1][0], f32::sqrt(1.0 / 3.0));
        assert_relative_eq!(positions[1][1], -f32::sqrt(1.0 / 3.0));
        assert_relative_eq!(positions[1][2], f32::sqrt(1.0 / 3.0));
        assert_relative_eq!(positions[2][0], 0.0);
        assert_relative_eq!(positions[2][1], 0.0);
        assert_relative_eq!(positions[2][2], f32::sqrt(0.5) / (1.0 - f32::sqrt(0.5)));
        Ok(())
    }

    #[test]
    fn point_hyperbolic_2d_open() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Open)
            .bodies([
                Body::point(Hyperbolic::<3>::from_polar_coordinates(1.2, 0.0)),
                Body::point(Hyperbolic::<3>::from_polar_coordinates(0.6, 1.5)),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(positions[0][0], (f32::sinh(1.2)) / (1.0 + f32::cosh(1.2)));
        assert_relative_eq!(positions[0][1], 0.0);
        assert_relative_eq!(
            positions[1][0],
            (f32::sinh(0.6) * f32::cos(1.5)) / (1.0 + f32::cosh(0.6))
        );
        assert_relative_eq!(
            positions[1][1],
            (f32::sinh(0.6) * f32::sin(1.5)) / (1.0 + f32::cosh(0.6))
        );
        Ok(())
    }

    #[test]
    fn point_hyperbolic_3d_open() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Open)
            .bodies([
                Body::point(Hyperbolic::<4>::from_polar_coordinates(1.2, PI / 2.0, 0.4)),
                Body::point(Hyperbolic::<4>::from_polar_coordinates(0.6, 1.5, 6.0)),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(positions[0][0], 0.0);
        assert_relative_eq!(
            positions[0][1],
            (f32::sinh(1.2) * f32::cos(0.4)) / (1.0 + f32::cosh(1.2))
        );
        assert_relative_eq!(
            positions[0][2],
            (f32::sinh(1.2) * f32::sin(0.4)) / (1.0 + f32::cosh(1.2))
        );
        assert_relative_eq!(
            positions[1][0],
            (f32::sinh(0.6) * f32::cos(1.5)) / (1.0 + f32::cosh(0.6))
        );
        assert_relative_eq!(
            positions[1][1],
            (f32::sinh(0.6) * f32::sin(1.5) * f32::cos(6.0)) / (1.0 + f32::cosh(0.6))
        );
        assert_relative_eq!(
            positions[1][2],
            (f32::sinh(0.6) * f32::sin(1.5) * f32::sin(6.0)) / (1.0 + f32::cosh(0.6))
        );
        Ok(())
    }

    #[test]
    fn point_hyperbolic_2d_eighteight_periodic() -> anyhow::Result<()> {
        let boundary = Periodic::new(0.6, EightEight {})?;
        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([
                Body::point(Hyperbolic::<3>::from_polar_coordinates(0.2, 0.3)),
                Body::point(Hyperbolic::<3>::from_polar_coordinates(0.6, 0.7)),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(
            positions[0][0],
            (f32::sinh(0.2) * f32::cos(0.3)) / (1.0 + f32::cosh(0.2))
        );
        assert_relative_eq!(
            positions[0][1],
            (f32::sinh(0.2) * f32::sin(0.3)) / (1.0 + f32::cosh(0.2))
        );
        assert_relative_eq!(
            positions[1][0],
            (f32::sinh(0.6) * f32::cos(0.7)) / (1.0 + f32::cosh(0.6))
        );
        assert_relative_eq!(
            positions[1][1],
            (f32::sinh(0.6) * f32::sin(0.7)) / (1.0 + f32::cosh(0.6))
        );
        Ok(())
    }

    #[test]
    fn oriented_point_hyperbolic_2d_open() -> anyhow::Result<()> {
        let microstate = Microstate::builder()
            .boundary(Open)
            .bodies([
                Body {
                    properties: OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::from_polar_coordinates(0.5, 0.6),
                        orientation: Angle::from(0.3),
                    },
                    sites: vec![OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::default(),
                        orientation: Angle::default(),
                    }],
                },
                Body {
                    properties: OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::from_polar_coordinates(0.9, 0.3),
                        orientation: Angle::from(1.2),
                    },
                    sites: vec![OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::default(),
                        orientation: Angle::default(),
                    }],
                },
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(
            positions[0][0],
            (f32::sinh(0.5) * f32::cos(0.6)) / (1.0 + f32::cosh(0.5))
        );
        assert_relative_eq!(
            positions[0][1],
            (f32::sinh(0.5) * f32::sin(0.6)) / (1.0 + f32::cosh(0.5))
        );
        assert_relative_eq!(
            positions[1][0],
            (f32::sinh(0.9) * f32::cos(0.3)) / (1.0 + f32::cosh(0.9))
        );
        assert_relative_eq!(
            positions[1][1],
            (f32::sinh(0.9) * f32::sin(0.3)) / (1.0 + f32::cosh(0.9))
        );
        Ok(())
    }

    #[test]
    fn oriented_point_hyperbolic_2d_periodic_eighteight() -> anyhow::Result<()> {
        let boundary = Periodic::new(0.6, EightEight {})?;
        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([
                Body {
                    properties: OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::from_polar_coordinates(0.5, 0.6),
                        orientation: Angle::from(0.3),
                    },
                    sites: vec![OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::default(),
                        orientation: Angle::default(),
                    }],
                },
                Body {
                    properties: OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::from_polar_coordinates(0.9, 0.3),
                        orientation: Angle::from(1.2),
                    },
                    sites: vec![OrientedHyperbolicPoint {
                        position: Hyperbolic::<3>::default(),
                        orientation: Angle::default(),
                    }],
                },
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions: Vec<[f32; 3]> = gsd_file
            .iter_arrays::<f32, 3>(0, "particles/position")?
            .collect();
        assert_relative_eq!(
            positions[0][0],
            (f32::sinh(0.5) * f32::cos(0.6)) / (1.0 + f32::cosh(0.5))
        );
        assert_relative_eq!(
            positions[0][1],
            (f32::sinh(0.5) * f32::sin(0.6)) / (1.0 + f32::cosh(0.5))
        );
        assert_relative_eq!(
            positions[1][0],
            (f32::sinh(0.9) * f32::cos(0.3)) / (1.0 + f32::cosh(0.9))
        );
        assert_relative_eq!(
            positions[1][1],
            (f32::sinh(0.9) * f32::sin(0.3)) / (1.0 + f32::cosh(0.9))
        );
        Ok(())
    }

    #[test]
    fn oriented_point_closed_rectangle_2d() -> anyhow::Result<()> {
        let boundary = Closed(Rectangle {
            edge_lengths: [12.0.try_into()?, 18.0.try_into()?],
        });

        let site = OrientedPoint {
            position: Cartesian::from([0.0, 0.0]),
            orientation: Angle::default(),
        };
        let a = OrientedPoint {
            position: Cartesian::from([1.0, 0.0]),
            orientation: Angle::from(PI / 2.0),
        };
        let b = OrientedPoint {
            position: Cartesian::from([-1.0, 2.0]),
            orientation: Angle::from(PI),
        };
        let body_a = Body {
            properties: a,
            sites: [site].into(),
        };
        let body_b = Body {
            properties: b,
            sites: [site].into(),
        };

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([body_a, body_b])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 0.0], [-1.0, 2.0, 0.0]]);

        assert_eq!(
            gsd_file
                .iter_arrays::<f32, 4>(0, "particles/orientation")?
                .count(),
            2
        );

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [2]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 0.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn oriented_point_periodic_rectangle_2d() -> anyhow::Result<()> {
        let boundary = Periodic::new(
            0.0,
            Rectangle {
                edge_lengths: [12.0.try_into()?, 18.0.try_into()?],
            },
        )?;

        let site = OrientedPoint {
            position: Cartesian::from([0.0, 0.0]),
            orientation: Angle::default(),
        };
        let a = OrientedPoint {
            position: Cartesian::from([1.0, 0.0]),
            orientation: Angle::from(PI / 2.0),
        };
        let b = OrientedPoint {
            position: Cartesian::from([-1.0, 2.0]),
            orientation: Angle::from(PI),
        };
        let body_a = Body {
            properties: a,
            sites: [site].into(),
        };
        let body_b = Body {
            properties: b,
            sites: [site].into(),
        };

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([body_a, body_b])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 0.0], [-1.0, 2.0, 0.0]]);

        assert_eq!(
            gsd_file
                .iter_arrays::<f32, 4>(0, "particles/orientation")?
                .count(),
            2
        );

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [2]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 0.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn point_closed_cuboid_3d() -> anyhow::Result<()> {
        let boundary = Closed(Hypercuboid {
            edge_lengths: [12.0.try_into()?, 18.0.try_into()?, 24.0.try_into()?],
        });

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([
                Body::point(Cartesian::from([1.0, 0.0, 4.0])),
                Body::point(Cartesian::from([-1.0, 2.0, -2.0])),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 4.0], [-1.0, 2.0, -2.0]]);

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [3]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 24.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn point_periodic_cuboid_3d() -> anyhow::Result<()> {
        let boundary = Periodic::new(
            0.0,
            Hypercuboid {
                edge_lengths: [12.0.try_into()?, 18.0.try_into()?, 24.0.try_into()?],
            },
        )?;

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([
                Body::point(Cartesian::from([1.0, 0.0, 4.0])),
                Body::point(Cartesian::from([-1.0, 2.0, -2.0])),
            ])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 4.0], [-1.0, 2.0, -2.0]]);

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [3]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 24.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn oriented_point_closed_cuboid_3d() -> anyhow::Result<()> {
        let boundary = Closed(Hypercuboid {
            edge_lengths: [12.0.try_into()?, 18.0.try_into()?, 24.0.try_into()?],
        });

        let site = OrientedPoint {
            position: Cartesian::default(),
            orientation: Versor::default(),
        };
        let a = OrientedPoint {
            position: Cartesian::from([1.0, 0.0, 4.0]),
            orientation: Versor::from_axis_angle([1.0, 0.0, 0.0].try_into()?, PI / 2.0),
        };
        let b = OrientedPoint {
            position: Cartesian::from([-1.0, 2.0, -2.0]),
            orientation: Versor::from_axis_angle([0.0, 1.0, 0.0].try_into()?, PI / 2.0),
        };
        let body_a = Body {
            properties: a,
            sites: [site].into(),
        };
        let body_b = Body {
            properties: b,
            sites: [site].into(),
        };

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([body_a, body_b])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 4.0], [-1.0, 2.0, -2.0]]);

        assert_eq!(
            gsd_file
                .iter_arrays::<f32, 4>(0, "particles/orientation")?
                .count(),
            2
        );

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [3]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 24.0, 0.0, 0.0, 0.0]);

        Ok(())
    }

    #[test]
    fn oriented_point_periodic_cuboid_3d() -> anyhow::Result<()> {
        let boundary = Periodic::new(
            0.0,
            Hypercuboid {
                edge_lengths: [12.0.try_into()?, 18.0.try_into()?, 24.0.try_into()?],
            },
        )?;

        let site = OrientedPoint {
            position: Cartesian::from([0.0, 0.0, 0.0]),
            orientation: Versor::default(),
        };
        let a = OrientedPoint {
            position: Cartesian::from([1.0, 0.0, 4.0]),
            orientation: Versor::from_axis_angle([1.0, 0.0, 0.0].try_into()?, PI / 2.0),
        };
        let b = OrientedPoint {
            position: Cartesian::from([-1.0, 2.0, -2.0]),
            orientation: Versor::from_axis_angle([0.0, 1.0, 0.0].try_into()?, PI / 2.0),
        };
        let body_a = Body {
            properties: a,
            sites: [site].into(),
        };
        let body_b = Body {
            properties: b,
            sites: [site].into(),
        };

        let microstate = Microstate::builder()
            .boundary(boundary)
            .bodies([body_a, body_b])
            .step(1234)
            .try_build()?;

        let tmp_dir = tempdir()?;
        let path = tmp_dir.path().join("test.gsd");
        let mut hoomd_gsd_file = HoomdGsdFile::create(path.clone())?;
        hoomd_gsd_file.append_microstate(&microstate)?;

        drop(hoomd_gsd_file);

        let gsd_file = GsdFile::open(path, Mode::Read)?;

        assert_eq!(gsd_file.n_frames(), 1);

        let step = gsd_file.iter_scalars::<u64>(0, "configuration/step")?;
        itertools::assert_equal(step, [1234]);

        let positions = gsd_file.iter_arrays::<f32, 3>(0, "particles/position")?;
        itertools::assert_equal(positions, [[1.0, 0.0, 4.0], [-1.0, 2.0, -2.0]]);

        assert_eq!(
            gsd_file
                .iter_arrays::<f32, 4>(0, "particles/orientation")?
                .count(),
            2
        );

        let dimensions = gsd_file.iter_scalars::<u8>(0, "configuration/dimensions")?;
        itertools::assert_equal(dimensions, [3]);

        let box_ = gsd_file.iter_scalars::<f32>(0, "configuration/box")?;
        itertools::assert_equal(box_, [12.0_f32, 18.0, 24.0, 0.0, 0.0, 0.0]);

        Ok(())
    }
}

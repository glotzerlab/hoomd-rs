// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Test `derive_dynamic_oriented_point`

use hoomd_derive::derive_dynamic_oriented_point;
use hoomd_microstate::property::{RotationalDrag, RotationalMotionTypes};
use hoomd_vector::{Angle, Cartesian, Outer, Rotate, Rotation, Vector, Versor, Wedge};

// Compile error
// #[derive_dynamic_oriented_point(Cartesian::<2>, Angle)]
// struct Tuple(f64);

// Compile error
// #[derive_dynamic_oriented_point(Cartesian::<2>, Angle)]
// struct Unit;

// Compile error
// #[derive_dynamic_oriented_point(Cartesian::<2>, Angle)]
// enum Enum {
//     A,B
// };

// Compile error
// #[derive_dynamic_oriented_point(Cartesian::<2>, Angle)]
// union Union {
//     f1: u32,
//     f2: f32,
// }

// Compile error
// #[derive_dynamic_oriented_point]
// struct Named {
//     other: f64,
// }

#[derive_dynamic_oriented_point(Cartesian::<2>, Angle)]
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct MyDynamicOrientedPoint<'a> {
    pub int: i32,
    pub float: f64,
    pub arr: [f64; 3],
    pub name: &'a str,
}

#[test]
fn test_derive_dynamic_oriented_point() {
    let mdop1 = MyDynamicOrientedPoint {
        name: "Jimothy",
        ..Default::default()
    };

    assert_eq!(mdop1.position, Cartesian::<2>::default());
    assert_eq!(mdop1.orientation, Angle::default());
    assert_eq!(mdop1.mass, 1.0);
    assert_eq!(mdop1.momentum, Cartesian::<2>::default());
    assert_eq!(mdop1.net_force, Cartesian::<2>::default());
    assert_eq!(mdop1.net_virial, <Cartesian<2> as Outer>::Tensor::default());
    assert_eq!(mdop1.moment_of_inertia, 1.0);
    assert_eq!(mdop1.angular_momentum, 0.0);
    assert_eq!(mdop1.net_torque, 0.0);
    assert_eq!(mdop1.drag, 1.0);
    assert_eq!(mdop1.rotational_drag, 1.0);
    assert_eq!(mdop1.int, 0_i32);
    assert_eq!(mdop1.float, 0.0_f64);
    assert_eq!(mdop1.arr, [0.0, 0.0, 0.0]);
    assert_eq!(mdop1.name, "Jimothy");
}

/// The macro should support user structs with generic type parameters.
#[derive_dynamic_oriented_point(Cartesian::<2>, Angle)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct GenericDynamicOrientedPoint<T> {
    pub extra: T,
}

#[test]
fn test_derive_dynamic_oriented_point_generic_default() {
    let point = GenericDynamicOrientedPoint::<f64>::default();
    assert_eq!(point.position, Cartesian::<2>::default());
    assert_eq!(point.orientation, Angle::default());
    assert_eq!(point.mass, 1.0);
    assert_eq!(point.moment_of_inertia, 1.0);
    assert_eq!(point.rotational_drag, 1.0);
    assert_eq!(point.extra, 0.0);

    let point = GenericDynamicOrientedPoint::<[i32; 2]>::default();
    assert_eq!(point.extra, [0, 0]);
}

#[derive_dynamic_oriented_point(V, R)]
struct GenericRotationPoint<V, R>
where
    V: Vector + Outer + Wedge,
    R: RotationalMotionTypes + Rotation + Rotate<V>, {}

#[test]
fn derive_generic_rotation_default() {
    let planar = GenericRotationPoint::<Cartesian<2>, Angle>::default();
    assert_eq!(planar.orientation, Angle::identity());
    assert_eq!(planar.angular_momentum, 0.0);
    assert_eq!(planar.moment_of_inertia, 1.0);
    assert_eq!(planar.rotational_drag(), 1.0);

    let spatial = GenericRotationPoint::<Cartesian<3>, Versor>::default();
    assert_eq!(spatial.orientation, Versor::identity());
    assert_eq!(spatial.angular_momentum, Cartesian::default());
    assert_eq!(spatial.moment_of_inertia, [1.0; 3]);
    assert_eq!(spatial.rotational_drag(), [1.0; 3]);
}

#[test]
fn optional_metadata_defaults_without_a_default_payload() {
    struct Tag;

    #[derive_dynamic_oriented_point(Cartesian<2>, Angle)]
    struct Body<T> {
        pub metadata: Option<T>,
    }

    assert!(Body::<Tag>::default().metadata.is_none());
}

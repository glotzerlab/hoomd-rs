// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Test `derive_dynamic_point`

use hoomd_derive::derive_dynamic_point;
use hoomd_microstate::{
    Transform,
    property::{DynamicPoint, OrientedPoint, Point},
};
use hoomd_vector::{Angle, Cartesian, Outer};

// Compile error
// #[derive_dynamic_point(Cartesian::<2>)]
// struct Tuple(f64);

// Compile error
// #[derive_dynamic_point(Cartesian::<2>)]
// struct Unit;

// Compile error
// #[derive_dynamic_point(Cartesian::<2>)]
// enum Enum {
//     A,B
// };

// Compile error
// #[derive_dynamic_point(Cartesian::<2>)]
// union Union {
//     f1: u32,
//     f2: f32,
// }

// Compile error
// #[derive_dynamic_point]
// struct Named {
//     other: f64,
// }
#[derive_dynamic_point(Cartesian::<3>)]
struct MyDynamicPoint<'a> {
    pub int: i32,
    pub float: f64,
    pub arr: [f64; 3],
    pub name: &'a str,
}

#[test]
fn test_derive_dynamic_point() {
    let mdp1 = MyDynamicPoint {
        name: "Conrad",
        ..Default::default()
    };

    assert_eq!(mdp1.position, Cartesian::<3>::default());
    assert_eq!(mdp1.mass, 1.0);
    assert_eq!(mdp1.momentum, Cartesian::<3>::default());
    assert_eq!(mdp1.net_force, Cartesian::<3>::default());
    assert_eq!(mdp1.net_virial, <Cartesian<3> as Outer>::Tensor::default());
    assert_eq!(mdp1.drag, 1.0);
    assert_eq!(mdp1.int, 0_i32);
    assert_eq!(mdp1.float, 0.0_f64);
    assert_eq!(mdp1.arr, [0.0, 0.0, 0.0]);
    assert_eq!(mdp1.name, "Conrad");
}

/// The macro should support user structs with generic type parameters.
#[derive_dynamic_point(Cartesian::<3>)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct GenericDynamicPoint<T> {
    pub extra: T,
}

#[test]
fn test_derive_dynamic_point_generic_default() {
    let point = GenericDynamicPoint::<f64>::default();
    assert_eq!(point.position, Cartesian::<3>::default());
    assert_eq!(point.mass, 1.0);
    assert_eq!(point.drag, 1.0);
    assert_eq!(point.extra, 0.0);

    let point = GenericDynamicPoint::<[i32; 2]>::default();
    assert_eq!(point.extra, [0, 0]);
}

#[test]
fn optional_metadata_defaults_without_a_default_payload() {
    struct Tag;

    #[derive_dynamic_point(Cartesian<3>)]
    struct Body<T> {
        pub metadata: Option<T>,
    }

    assert!(Body::<Tag>::default().metadata.is_none());
}

#[test]
fn transform_point() {
    let body = GenericDynamicPoint {
        position: [1.0, -2.0, 3.0].into(),
        extra: 0.0,
        ..Default::default()
    };
    let site = Point {
        position: Cartesian::from([0.5, 0.25, -1.0]),
    };

    let transformed = body.transform(&site);

    assert_eq!(transformed.position, [1.5, -1.75, 2.0].into());
    let reference = DynamicPoint {
        position: body.position,
        ..Default::default()
    };
    assert_eq!(transformed, reference.transform(&site));
}

#[test]
fn transform_oriented_point() {
    let body = GenericDynamicPoint {
        position: [1.0, -2.0, 3.0].into(),
        extra: 0.0,
        ..Default::default()
    };
    let site = OrientedPoint {
        position: Cartesian::from([0.5, 0.25, -1.0]),
        orientation: Angle::from(0.75),
    };

    let transformed = body.transform(&site);

    assert_eq!(transformed.position, [1.5, -1.75, 2.0].into());
    assert_eq!(transformed.orientation, site.orientation);
    let reference = DynamicPoint {
        position: body.position,
        ..Default::default()
    };
    assert_eq!(transformed, reference.transform(&site));
}

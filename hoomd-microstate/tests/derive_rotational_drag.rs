// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Test derive(RotationalDrag)

use hoomd_microstate::property::RotationalDrag;

// Compile error
// #[derive(RotationalDrag)]
// struct Tuple(f64);

// Compile error
// #[derive(RotationalDrag)]
// struct Unit;

// Compile error
// #[derive(RotationalDrag)]
// enum Enum {
//     A,B
// };

// Compile error
// #[derive(RotationalDrag)]
// union Union {
//     f1: u32,
//     f2: f32,
// }

// Compile Error
// #[derive(RotationalDrag)]
// struct InvalidNamed {
//     rotational_drags: f64,
// }

#[derive(RotationalDrag)]
struct Named {
    rotational_drag: f64,
}

#[test]
fn derive_rotational_drag() {
    let test = Named {
        rotational_drag: 15.0,
    };
    assert_eq!(test.rotational_drag(), 15.0);
}

#[derive(RotationalDrag)]
struct Generic<T>
where
    T: PartialEq,
{
    rotational_drag: T,
}

#[test]
fn derive_generic_rotational_drag() {
    let scalar = Generic {
        rotational_drag: 2.0,
    };
    assert_eq!(scalar.rotational_drag(), 2.0);

    let components = Generic {
        rotational_drag: [1.0, 2.0, 3.0],
    };
    assert_eq!(components.rotational_drag(), [1.0, 2.0, 3.0]);
}

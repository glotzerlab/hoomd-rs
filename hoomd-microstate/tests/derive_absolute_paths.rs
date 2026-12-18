// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Test that derive macros generate absolute paths.
//!
//! Local items with the same names as the crates and traits that the macros
//! refer to must not change the generated code.

#![expect(
    dead_code,
    reason = "the shadowing items exist only to break relative paths"
)]

mod hoomd_microstate {}
mod hoomd_vector {}
mod std {}
trait Default {}
trait Copy {}

mod dynamic_point {
    #[expect(
        unused_imports,
        reason = "bring the shadowing items into scope; generated code must not use them"
    )]
    use super::*;
    use hoomd_derive::derive_dynamic_point;

    #[derive_dynamic_point(::hoomd_vector::Cartesian::<3>)]
    #[derive(Clone, ::core::marker::Copy)]
    pub struct Shadowed<T> {
        pub extra: T,
    }
}

mod dynamic_oriented_point {
    #[expect(
        unused_imports,
        reason = "bring the shadowing items into scope; generated code must not use them"
    )]
    use super::*;
    use hoomd_derive::derive_dynamic_oriented_point;

    #[derive_dynamic_oriented_point(::hoomd_vector::Cartesian::<3>, ::hoomd_vector::Versor)]
    #[derive(Clone, ::core::marker::Copy)]
    pub struct Shadowed<T> {
        pub extra: T,
    }
}

#[test]
fn derive_macros_use_absolute_paths() {
    use ::hoomd_microstate::{
        Transform,
        property::{Mass, Momentum, Point},
    };

    let mut point = <dynamic_point::Shadowed<f64> as ::core::default::Default>::default();
    point.set_velocity([1.0, 2.0, 3.0].into());
    assert_eq!(point.mass(), 1.0);
    assert_eq!(*point.momentum(), [1.0, 2.0, 3.0].into());
    let _ = point.transform(&Point::<::hoomd_vector::Cartesian<3>>::default());

    let oriented_point =
        <dynamic_oriented_point::Shadowed<f64> as ::core::default::Default>::default();
    assert_eq!(oriented_point.mass(), 1.0);
    let _ = oriented_point.transform(&Point::<::hoomd_vector::Cartesian<3>>::default());
}

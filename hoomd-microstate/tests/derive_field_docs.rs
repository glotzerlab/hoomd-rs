// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Test that the fields added by derive macros are documented.

#![deny(missing_docs)]

use hoomd_derive::{derive_dynamic_oriented_point, derive_dynamic_point};
use hoomd_vector::{Cartesian, Versor};

/// A public body type with documented user fields.
#[derive_dynamic_point(Cartesian<3>)]
pub struct DocumentedPoint {
    /// Extra user data.
    pub extra: u32,
}

/// A public oriented body type with documented user fields.
#[derive_dynamic_oriented_point(Cartesian<3>, Versor)]
pub struct DocumentedOrientedPoint {
    /// Extra user data.
    pub extra: u32,
}

#[test]
fn generated_fields_are_documented() {
    // This file compiles only when every generated field has a doc comment.
    assert_eq!(DocumentedPoint::default().extra, 0);
    assert_eq!(DocumentedOrientedPoint::default().extra, 0);
}

# Release Notes

## Next release

*Added:*

* `[analysis]`: New crate (source only, not published) and *row* workflow to run physical validation tests (#531).
* `[analysis]`: Add python scripts to analyze validation tests and produce a result dashboard (#531).
* `[hoomd-derive]`: Add derive macros for `AngularMomentum`, `Drag`, `Mass`, `MomentOfInertia`, `Momentum`, `NetForce`, `NetTorque`, `NetVirial`, and `RotationalDrag` (#520).
* `[hoomd-derive]`: Add `derive_dynamic_point` and `derive_dynamic_oriented_point` macros to help create custom dynamic body properties (#520).
* `[hoomd-geometry]`: New `ConvexHull` trait that computes convex hulls of points in two and three dimensions (#426).
* `[hoomd-geometry]`: New `ConvexSurfaceMesh3d` type for explicit convex faceted bodies in three dimensions (#426).
* `[hoomd-geometry]`: Add `ConvexPolyhedron::icosahedron` and `ConvexPolyhedron::dodecahedron` (#426).
* `[hoomd-geometry]`: Add `Error::NotFinite`, returned by convex hull construction when a coordinate is not finite (#426).
* `[hoomd-interaction]`: Add `BondCutoff` that applies pairwise interactions to specific bonded site-pairs (#527).
* `[hoomd-mc]`: Add `Translate::limit_to` and `Rotate::limit_to` to cap translation and rotation trial move size parameters (#527).
* `[hoomd-md]`: New `compute::IsotropicVirialPressure` and `compute::IsotropicVirialPressureWithKineticEnergy` traits that compute the virial pressure of a microstate (#531).
* `[hoomd-md]`: Add `Langevin` and `Brownian` integration methods (#520).
* `[hoomd-md]`: Add `compute` and `modify` modules to organize the large number of traits (#520).
* `[hoomd-md]`: Add the `method::SymplecticIntegrateRotation`, `method::DragAndRandomTorque`, and `method::BrownianIntegrateRotation` traits. Implement them on custom orientation types to integrate rotational motion with `ConstantVolume`, `Langevin`, and `Brownian` (#520).
* `[hoomd-md]`: Add the `compute::BodyRotationalKineticEnergy`, `modify::ThermalizeRotation`, and `modify::ZeroCenterRotation` traits. Implement them on custom orientation (or position) types to compute, thermalize, and zero rotational motion (#520).
* `[hoomd-microstate]`: Add `Microstate::site_with_tag` to access a site by tag (#527).
* `[hoomd-microstate]`: Add `Drag` and `RotationalDrag` body property traits (#520).
* `[hoomd-microstate]`: Add `AngularMomentum`, `Drag`, `Mass`, `MomentOfInertia`, `Momentum`, `NetForce`, `NetTorque`, `NetVirial`, and `RotationalDrag` derive macros, all exported in `hoomd_microstate::property` (#520).
* `[hoomd-order]`: Add `KNearestSitesInBall` that finds up to the *k* nearest sites in a ball (#519).

*Changed:*

* `[hoomd-manifold]`: Optimize `Spherical<4>::to_versor` (#487).
* `[hoomd-mc]`: Improve translation performance for points on the 2-sphere and 3-sphere (#487).
* `[hoomd-md]`: `ConstantVolume` implements `RotationalMotion` for any body properties type with the required property traits, not only `DynamicOrientedPoint` (#520).
* `[hoomd-md]`: `integrate_translation`, `integrate_translation_and_rotation`, and their `_with_filter` variants now take `interaction_model` before `macrostate`, matching the argument order of `Trial::apply` in `hoomd-mc` (#520).
* `[hoomd-md]`: `RotationalKineticEnergy`, `ThermalizeAngularMomentum`, and `ZeroCenterAngularMomentum` are implemented for any body properties type with the required property traits, not only `DynamicPoint` and `DynamicOrientedPoint`. These blanket implementations may conflict with existing implementations on custom types (#520).
* `[hoomd-microstate]`: `Periodic` caches its maximum allowable interaction range (#527).
* `[hoomd-microstate]`: The serialized format of `Periodic` boundaries now includes the cached maximum allowable interaction range. Data written by earlier versions is incompatible (#527).
* `[hoomd-microstate]`: Add the `RotationalDrag` associated type and the required `default_moment_of_inertia` and `default_rotational_drag` methods to `RotationalMotionTypes` (#520).
* `[hoomd-microstate]`: `DynamicPoint` adds a `drag` field used for `Langevin` and `Brownian` dynamics integration. This breaks deserialization of old restart files (#520).
* `[hoomd-microstate]`: `DynamicOrientedPoint` adds `drag` and `rotational_drag` fields used for `Langevin` and `Brownian` dynamics integration. This breaks deserialization of old restart files (#520).
* Many existing functions across several crates can now be used in const contexts (#492).
* Bumped the `bevy` dependency to version 0.20.
* Bumped the `bevy_egui` dependency to version 0.43.0.

*Deprecated:*

*Removed:*

* `[hoomd-geometry]`: Removed `ConvexSurfaceMesh2d::construct_convex_hull`. Use `ConvexHull::convex_hull` (#426).
* `[hoomd-md]`: Moved `hoomd_md::RotationalKineticEnergy` to `hoomd_md::compute::RotationalKineticEnergy` (#520).
* `[hoomd-md]`: Moved `hoomd_md::TranslationalKineticEnergy` to `hoomd_md::compute::TranslationalKineticEnergy` (#520).
* `[hoomd-md]`: Moved `hoomd_md::ThermalizeAngularMomentum` to `hoomd_md::modify::ThermalizeAngularMomentum` (#520).
* `[hoomd-md]`: Moved `hoomd_md::ThermalizeMomentum` to `hoomd_md::modify::ThermalizeMomentum` (#520).
* `[hoomd-md]`: Moved `hoomd_md::ZeroCenterAngularMomentum` to `hoomd_md::modify::ZeroCenterAngularMomentum` (#520).
* `[hoomd-md]`: Moved `hoomd_md::ZeroCenterMomentum` to `hoomd_md::modify::ZeroCenterMomentum` (#520).

*Fixed:*

* `[documentation]`: Fixed rendering of KaTeX equations in sections that are closed by default (#520).
* `[hoomd-manifold]`: Sample `SphericalDisk<4>` uniformly in volume, independent of the disk center (#487).
* `[hoomd-md]`: `NoséHooverChain::energy` no longer counts the first element of the chain twice (#531).
* `[hoomd-md]`: `ConstantVolume` now properly thermostats when applied to a subset of the bodies (#520).
* `[hoomd-md]`: `Bussi` no longer panics when there is only one degree of freedom (#520).
* `[hoomd-md]`: `ConstantVolume` no longer integrates thermostats when there are no rotational degrees of freedom. Previously, `MartynaTuckermanTobiasKlein` and `NoséHooverChain` produced `NaN` values (#520).
* `[hoomd-md]`: `ZeroCenterMomentum` now subtracts the center of mass velocity from each body. Previously, it subtracted the average momentum, which changed the angular momentum about the center of mass when bodies had different masses (#520).
* `[hoomd-md]`: `ZeroCenterAngularMomentum` no longer removes real momentum from a single body or from bodies on a line, where round-off made the system moment of inertia slightly non-zero (#520).
* `[hoomd-spatial]`: Correct conversion from geodesic distances to Euclidean chord distances in `SphericalVecCell` (#487).

## 1.5.1 (2026-12-02)

*Changed:*

* `[documentation]`: Continually tune move sizes in the tutorials and examples (#511).
* `[documentation]`: Demonstrate optional state point parameters in the workflow tutorial (#511).

*Fixed:*

* `[hoomd-mc]`: Fix `QuickCompress` default parameters (#512).

## 1.5.0 (2026-11-30)

*Highlights:*

**hoomd-rs 1.5** adds the new `hoomd-order` crate, which computes order parameters such as Steinhardt, *k-atic*, spherical harmonics, and rotational autocorrelation. It also adds the `PinPositions` and `PinOrientations` external potentials for Frenkel–Ladd free energy calculations. More shapes now support scaling, point containment tests, and point mapping, and GSD files can now store particle shapes for visualization.

*Added:*

* `[hoomd-geometry]`: Implement `Scale` for `Capsule`, `ConvexPolytope`, `Cylinder`, and `Hyperellipsoid` (#484).
* `[hoomd-geometry]`: Implement `IsPointInside` for `Capsule`, `Cylinder`, and `Hyperellipsoid` (#484).
* `[hoomd-geometry]`: Implement `MapPoint` for `Cylinder` and `Hyperellipsoid` (#484).
* `[hoomd-gsd]`: Add `Frame::particles_type_shapes` to write `particles/type_shapes` (#477).
* `[hoomd-interaction]`: Add `PinPositions` and `PinOrientations` harmonic external potentials for Frenkel–Ladd free energy calculations (#486).
* `[hoomd-microstate]`: Implement `IsPointInside` for `Open`, `Closed`, and `Periodic` (#420).
* `[hoomd-microstate]`: Add `GenerateMinimumImageCandidates` to generate periodic image candidates within the boundary's maximum allowable interaction range. Implement it for Cartesian periodic boundaries, `Open`, `Closed`, and `OpenSpherical` (#486).
* `[hoomd-microstate]`: Implement `MaximumAllowableInteractionRange` for `Open`, `Closed`, and `Periodic` (#486).
* `[hoomd-order]`: Add the `hoomd-order` crate. It implements rotational autocorrelation, spherical harmonics, Steinhardt and *k-atic* order parameters, neighbor queries, and neighbor averaging (#293, #420, #481).
* `[hoomd-utility]`: Implement `Add`, `AddAssign`, `cbrt`, and `sqrt` for `PositiveReal` (#466).
* `[hoomd-vector]`: Implement `from_spherical_coordinates` for `Unit<Cartesian<3>>` (#293).
* `[hoomd-vector]`: Add `RotationalDistance` and implement it for `Angle` and `Versor` to compute the smallest angle separating two rotations (#486).
* `[hoomd-workspace]`: Explain how to add new optional fields to state points (#482).

*Changed:*

* `[examples]`: Load interactive examples from readthedocs. Previous versions of examples will now be visible when you view the documentation for a specific version (#494).
* `[hoomd-gsd]`: Remove the 63 character type name limit (#477).
* `[hoomd-mc]`: Make the `TuneOptions` fields public so users can set non-default values (#483).
* `[hoomd-microstate]`: Panic in `iter_sites_near` when the search radius is larger than the boundary's maximum interaction range. Adds a `C: GenerateGhosts<S>` bound to some implementations, but all boundaries must already implement `GenerateGhosts<S>` (#420).

*Fixed:*

* `[benchmarks]`: Fix inconsistencies in the output (#489).
* `[hoomd-geometry]`: Fix `Hyperparallelepiped::fractional`, `is_point_inside`, and `MapPoint` when using rotated boxes (#495).
* `[hoomd-mc]`: `ParallelSweep` no longer separately tracks `TrialStatus::Invalid` moves, fixing a subtle inconsistency in the statistics of parallel MC simulations. Moves proposed in empty cells are marked with the new `TrialStatus::EmptySpace` to keep move counts reasonable (#490).
* `[hoomd-microstate]`: Generate ghosts for wrapped positions that lie on or slightly outside sheared periodic boundaries due to floating point round-off (#486).
* `[hoomd-microstate]`: Fix `Periodic<Hyperparallelepiped>` ghost generation when using rotated boxes (#495).

## 1.4.0 (2026-10-26)

*Highlights:*

**hoomd-rs 1.4** brings a number of performance improvements, bug fixes, and new features. It fixes a critical bug where *hoomd-rs* processes would sometimes freeze when writing GSD files. It also includes new functionality to enable the cell list data structure in spherical space and to support rotations in 4D.

*Added:*

* `[hoomd-microstate]`: Add the `max_ghosts_12`, `max_ghosts_16`, `max_ghosts_32`, and `max_ghosts_64` cargo features that set the maximum number of ghosts per site. The largest enabled feature is used when multiple are set simultaneously.
* `[hoomd-microstate]`: Add the `OpenSpherical` boundary condition for use with the `SphericalVecCell` data structure (#313).
* `[hoomd-spatial]`: Add `SphericalVecCell` that can perform efficient spatial searches in spherical space (#313).
* `[hoomd-utility]`: Add the `positive_real` macro that generates compile-time-checked `PositiveReal` values (#421).
* `[hoomd-vector]`: Add the `DoubleVersor` type for rotations of `Cartesian<4>` (#346)
* `[hoomd-mc]`: Add `DoubleVersor` sampling distribution for MC moves in 4D (#346)

*Changed:*

* `[hoomd-geometry]`: `MinkowskiDifference::composite_support_mapping` is now `inline(always)` for better performance (#416).
* `[hoomd-interaction]`: `Isotropic::site_pair_energy` now compares squared distances in the pre-filter step (#416).
* `[hoomd-microstate]`: Lower the default maximum number of ghosts per site from 12 to 8. This covers 2D and 3D Cartesian periodic boundaries and the 8-8 tiling. Simulations with the 12-12 hyperbolic tiling must now enable the `max_ghosts_12` feature, as do higher-dimensional Cartesian simulations.
* `[hoomd-spatial]`: `PointsIterator::next` is now `inline(always)` for better performance (#416).
* `[tutorials]`: The workflow tutorial now uses `hoomd-workspace` (#403).
* `[hoomd-microstate]`: `Periodic<Hypercuboid<N>>::GenerateGhosts` now works for arbitrary dimension (#338)

*Fixed:*

* `[hoomd-linear-algebra]`: `Matrix::add_assign` no longer uses excess memory (#416).
* `[hoomd-geometry]`: `Simplex3::IntersectsAt` now matches Xenocollide in all cases (#458).
* `[hoomd-gsd]`: Fix random hang when writing GSD files (#467).

## 1.3.0 (2026-08-26)

*Highlights:*

**hoomd-rs 1.3** can now perform simulations in sheared boxes. Use `Rhomboid` for 2D, `Triclinic` for 3D or `Hyperparallelepiped` for N-D simulations. It can also perform Monte Carlo simulations in the grand canonical distribution, replicate periodic microstates, perform simulations with N-D bodies constrained to (N-1)-D manifolds, and interoperate directly with [signac] workspaces.

Check out the many new examples and learn how to use **hoomd-rs** for your simulation models.

[signac]: https://signac.readthedocs.io

*Added:*

* `[examples]`: Add "Melt an ideal hexagonal structure of hexagons" example (#393).
* `[examples]`: Add "Multi-site patchy shapes" example (#395).
* `[examples]`: Add "3D shapes confined to a 2D plane" example (#397).
* `[examples]`: Add "Binary hard shape systems" example (#401).
* `[examples]`: Use the mouse wheel to zoom examples with 3D cameras (#397).
* `[examples]`: Click and drag to orbit the camera in examples with 3D cameras (#397).
* `[hoomd-geometry]`: Add `Hyperparallelepiped`, `Triclinic`, and `Rhomboid` shapes (#88).
* `[hoomd-geometry]`: Implement `Scale` for `ConvexSurfaceMesh2d` (#401).
* `[hoomd-linear-algebra]` Add `matrix::qr` module with methods to compute the QR factorization of matrices (#88).
* `[hoomd-linear-algebra]` Add methods `iter_column_slice`, `iter_column_slice_mut`, `iter_submatrix`, to `Matrix<N, M>` (#88).
* `[hoomd-macrostate]`: Add `Fugacity` trait that access the fugacity of a macrostate (#354).
* `[hoomd-macrostate]`: Add `IsothermoalIsofugacity` type that stores the system's temperature and fugacity (#354).
* `[hoomd-mc]`: Add `GrandCanonical` trial move type. It inserts and removes bodies and samples from the constant chemical potential, constant volume, constant temperature ensemble (#354).
* `[hoomd-mc`]: Add `InsertRemoveCount` type that counts the accepted and rejected insertion and removal moves (#354).
* `[hoomd-microstate`]: Implement all traits necessary to use `Hyperparallelepiped`, `Triclinic`, and `Rhomboid` as simulation boundaries (#88).
* `[hoomd-microstate`]: Implement `AppendMicrostate` for microstates with `Triclinic` and `Rhomboid` boundaries (#88).
* `[hoomd-microstate`]: Add `Microstate::iter_bodies_tag_order` method that iterates over all bodies in tag order (#393).
* `[hoomd-microstate`]: Add `Replicate` trait and implement it for microstates with periodic `Rhomboid`, `Triclinic`, and `Hypercuboid` boundaries.
   Call `microstate.replicate` to repeat a periodic structure N x N (...) x N times (#393).
* `[hoomd-vector`]: Implement `Mul<Cartesian<N>> for f64`, `Mul<PositiveReal> for Cartesian<N>`, `Mul<Cartesian<N>> for PositiveReal`, `MulAssign<f64> for Cartesian<N>`, and `MulAssign<PositiveReal> for Cartesian<N>` (#88).
* `[hoomd-vector`]: Add `Cartesian::basis` method that constructs Cartesian basis vectors (#393).
* `[hoomd-workspace`]: Add the `hoomd-workspace` crate. Use it to initialize and read state points in a signac workspace (#359).

*Changed:*

* Build the documentation with mdBook 0.5.4 and KaTeX 0.18.1 (#376).
* `[hoomd-microstate]`: Relax trait bounds to allow bodie and site positions to
  have different types (#397).
* `[hoomd-mc]`: Relax trait bounds to allow bodie and site positions to
  have different types (#397).

*Fixed:*

* `[examples]`: Properly auto size egui parameter windows (#354).
* `[examples]`: Reduce the zoom speed (#393).
* `[hoomd-interaction]`: Fix typos in documentation (#358).
* `[hoomd-microstate]`: Fix typos in documentation (#358).

## 1.2.0 (2026-07-07)

*Highlights:*

**hoomd-rs** 1.2 can perform molecular dynamics simulations with the new `hoomd-md` crate! The release also expands the Monte Carlo capabilities of high dimensional and curved space simulations.

*Added:*

* `[hoomd-derive`]: Derive macros for `NetSiteForceAndVirial` and `NetSiteForceVirialAndTorque` (#222).
* `[hoomd-geometry]`: Add `TwelveTwelve` hyperbolic space boundary condition (#296).
* `[hoomd-interaction]`: Add `SiteForceAndVirial`, `SiteForceVirialAndTorque`, `NetSiteForceAndVirial`, and `NetSiteForceVirialAndTorque` traits. Implement them for all applicable types (#222).
* `[hoomd-interaction]`: Add `NetBodyForceAndVirial` and `NetBodyForceVirialAndTorque` traits. Implement them for the new `Rigid` force interaction model type (#222).
* `[hoomd-interaction]`: Add `ConstantForce` and `ConstantTorque` types that apply a constant force or torque to all sites (#222).
* `[hoomd-manifold]`: Add `Spherical<4>::from_versor` and the corresponding `::to_versor` (#285).
* `[hoomd-mc]`: Implement translation moves for `Point<Spherical<4>>` (#287).
* `[hoomd-mc]`: Implement `BodyDistribution` for `DynamicPoint` and `DynamicOrientedPoint` (#222).
* `[hoomd-md]`: Add the `hoomd-md` crate that implements constant volume integration for translational and rotational degrees of freedom, momentum scaling thermostats, and methods to thermalize and zero system momentum (#222).
* `[hoomd-microstate]`: Implement `AppendMicrostate` for the site types `Point<Spherical<3>>`, `Point<Spherical<4>>`, `OrientedHyperbolicPoint<3, Angle>`, and `Point<Hyperbolic<3>>` (#286).
* `[hoomd-microstate]`: Add `Mass`, `Momentum`, `MomentOfInertia`, `AngularMomentum`, `NetForce`, and `NetTorque` traits (#222).
* `[hoomd-microstate`]: Add `DynamicPoint` and `DynamicOrientedPoint` body property types. Implement boundary and transform traits for them (#222).
* `[hoomd-utility]`: Implement `Eq`, `PartialOrd`, and `Ord` for `PositiveReal` (#287).
* `[hoomd-vector]`: Implement `Cartesian<4>::counary_cross` (#305).
* `[hoomd-vector]`: Implement wedge and outer product traits (#222).
* `[hoomd-vector]`: Add `Quaternion::pure` constructor that forms a pure quaternion from a vector (#222).

*Changed:*

* `[hoomd-mc]`: Improve the numerical stability of translation moves for `Point<Spherical<3>>` (#287).
* `[hoomd-geometry`]: Improve performance `ConvexPolytope` intersection tests (#332).
* `[hoomd-mc]`: `HypercuboidCheckerboard` now builds in an arbitrary number of dimensions (#318).
* `[hoomd-vector]`: `n_dimensions` is now an associated method (#222).
* Build the documentation with mdBook 0.5.3 (#295).

*Fixed:*

* `[hoomd-manifold]`: Fixed numerical stability issue in `Spherical<3>::distance` where the dot product could result in an out of bounds value (#285).
* `[hoomd-manifold]`: Improved numerical stability of Hyperbolic space (#303).

## 1.1.0 (2026-04-17)

*Highlights:*

**hoomd-rs** 1.1 adds a new shape type, `ConvexSurfaceMesh2d`. Provide a set
of points and `ConvexSurfaceMesh2d` will construct the vertices and edges
of the convex hull. Intersection tests between two `ConvexSurfaceMesh2d`
shapes take approximately half the time of intersection tests between
two `Convex(ConvexPolygon)` shapes. Therefore, you should prefer
`ConvexSurfaceMesh2d` for simulations of hard convex polygons. Use
`ConvexPolygon` when you have mixed shape types or are modeling spheropolygons.
`ConvexSurfaceMesh2d` implements `Volume` and `IsPointInside`, making it
viable for use as a closed boundary condition.

**hoomd-rs** 1.1 also adds `apply_with_filter` and related methods to `Sweep`.
Use `apply_with_filter` to model systems where some bodies remain fixed in
space. The new *Seeded Self-Assembly* tutorial demonstrates `apply_with_filter`.

*Added:*

* `[hoomd-geometry]`: Add `ConvexSurfaceMesh2d` shape that stores the vertices and
  edges of a convex polygon. Initialize a `ConvexSurfaceMesh2d` as the convex hull
  of a point set (#259).
* `[hoomd-geometry]`: Implement `IntersectsAt` for `ConvexSurfaceMesh2d` intersection tests.
  The separating planes method is faster for small *n* than the Xenocollide
  algorithm implemented for `Convex<ConvexPolygon>` (#260).
* `[hoomd-mc]`: Add `TuneOptions` type that describes move size tuning options (#268).
* `[hoomd-mc]`: Added `Tune::tune_with_options` associated method that tunes trial move
  sizes with options passed via `TuneOptions` (#268).
* `[hoomd-mc]`: Added `Sweep::apply_with_filter` associated method that applies trial
  moves only to bodies that match a filter. For example, use `apply_with_filter`
  to keep a crystal seed fixed during the simulation (#268).
* `[hoomd-mc]`: Added `Sweep::tune_with_options_and_filter` associated method that
  tunes trial move sizes while only applying trial moves to bodies that match
  a filter. Use `tune_with_options_and_filter` with the same filter given to
  `apply_with_filter` to accurately tune move sizes (#268).
* `[tutorial]`: Added *Seeded Self-Assembly* tutorial (#268).

*Changed:*

* `[benchmarks]`: Adjust benchmark parameters to make accurate comparisons with HOOMD-blue (#260).
* `[hoomd-geometry]`: Store `ConvexPolytope` vertices using an `ArrayVec` so that
  `ConvexPolytope` can now be stored on the stack (#259).
* `[hoomd-geometry]`: Remove unnecessary trait bounds on `IntersectsAt` implementation (#260).

*Deprecated:*

* `[hoomd-mc]`: Deprecated `Tune::tune`. Use `tune_with_options` (#268).
* `[hoomd-mc]`: Deprecated `Tune::tune_default`. Use `tune_with_options(..., &TuneOptions::default())` (#268).

## 1.0.2 (2026-03-20)

*Fixed:*

* Trusted publishing workflow.

## 1.0.1 (2026-03-20)

*Fixed:*

* `hoomd-microstate` documentation builds on docs.rs (#253).
* Unit tests pass on the Windows native platform (#253).

## 1.0.0 (2026-03-17)

*Initial release*.

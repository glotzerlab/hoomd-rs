// Copyright (c) 2024-2026 The Regents of the University of Michigan.
// Part of hoomd-rs, released under the BSD 3-Clause License.

//! Convex polyhedron represented by vertices and triangular facets.

use crate::{
    BoundingSphereRadius, Error, Volume,
    hull::{Facet, incremental_hull},
    shape::ConvexPolytope,
};
use hoomd_linear_algebra::matrix::Matrix33;
use serde::{Deserialize, Serialize};

use hoomd_utility::valid::PositiveReal;
use hoomd_vector::Cartesian;

/// The vertices and triangular facets that make up a convex polyhedron.
///
/// [`ConvexPolytope::<3>`] and [`ConvexSurfaceMesh3d`] can both represent
/// 3d convex polyhedra. The first is defined *implicitly* as the convex hull
/// of a set of points. It stores the given point set without any modification,
/// and can therefore be constructed quickly. The *implicit* convex hull is
/// formed by the support mapping of `Convex` during intersection tests of
/// `Convex(ConvexPolyhedron)` with other `Convex(_)` types.
///
/// In contrast, [`ConvexSurfaceMesh3d`] *explicitly* computes the convex hull
/// on construction, with the same incremental algorithm that backs
/// [`ConvexHull`](crate::hull::ConvexHull). After construction, the [`vertices`] of
/// the shape include only the points on the convex hull, and the [`facets`] are
/// the triangular faces of the body. Using this representation, [`ConvexSurfaceMesh3d`]
/// is able to provide an implementation of [`Volume`].
///
/// The convex hull construction aims to provide a hull with a minimal number of
/// vertices. Depending on input order, it may include unnecessary points that
/// lie exactly on the hull.
///
/// [`vertices`]: Self::vertices
/// [`facets`]: Self::facets
///
/// # Examples
///
/// Construction:
/// ```
/// use hoomd_geometry::shape::ConvexSurfaceMesh3d;
///
/// # fn main() -> Result<(), hoomd_geometry::Error> {
/// let tetrahedron = ConvexSurfaceMesh3d::from_point_set([
///     [1.0, 1.0, 1.0].into(),
///     [1.0, -1.0, -1.0].into(),
///     [-1.0, 1.0, -1.0].into(),
///     [-1.0, -1.0, 1.0].into(),
/// ])?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvexSurfaceMesh3d {
    /// The vertices of the polyhedron.
    vertices: Vec<Cartesian<3>>,
    /// The triangular faces of the polyhedron, as indices into `vertices`.
    faces: Vec<[usize; 3]>,
    /// The radius of a bounding sphere of the geometry.
    bounding_radius: PositiveReal,
}

impl ConvexSurfaceMesh3d {
    /// Create a convex surface mesh from the convex hull of the given set of points.
    ///
    /// The resulting shape contains a subset of the given points, including only the
    /// non-degenerate points on the convex hull, in the order of the input. The faces
    /// of the result are the triangles of the hull, given as indices into its vertices.
    ///
    /// # Errors
    ///
    /// * [`Error::NotFinite`] when any coordinate input is not finite.
    /// * [`Error::DegeneratePolytope`] when there are fewer than 4 non-coplanar points.
    ///
    /// # Example
    /// ```
    /// use hoomd_geometry::shape::ConvexSurfaceMesh3d;
    ///
    /// # fn main() -> Result<(), hoomd_geometry::Error> {
    /// let tetrahedron = ConvexSurfaceMesh3d::from_point_set([
    ///     [1.0, 1.0, 1.0].into(),
    ///     [1.0, -1.0, -1.0].into(),
    ///     [-1.0, 1.0, -1.0].into(),
    ///     [-1.0, -1.0, 1.0].into(),
    /// ])?;
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[expect(
        clippy::missing_panics_doc,
        reason = "Panic would occur due to a bug in hoomd-rs."
    )]
    pub fn from_point_set<I>(points: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = Cartesian<3>>,
    {
        let points: Vec<Cartesian<3>> = points.into_iter().collect();
        let (indices, faces) = incremental_hull(&points)?;

        // The faces index the input points, so remap them to the compacted list of
        // hull vertices the mesh stores. The vertex indices are sorted, so a binary
        // search locates the new position of each vertex.
        let position = |i: usize| {
            indices
                .binary_search(&i)
                .expect("the vertices of a face are vertices of the hull")
        };
        let faces = faces
            .iter()
            .map(|&[a, b, c]| [position(a), position(b), position(c)])
            .collect();
        let vertices: Vec<Cartesian<3>> = indices.iter().map(|&i| points[i]).collect();

        Ok(Self {
            bounding_radius: ConvexPolytope::<3>::bounding_radius(&vertices),
            vertices,
            faces,
        })
    }

    /// The vertices of the convex polyhedron, in the order of the input points.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_geometry::shape::ConvexSurfaceMesh3d;
    ///
    /// # fn main() -> Result<(), hoomd_geometry::Error> {
    /// let tetrahedron = ConvexSurfaceMesh3d::from_point_set([
    ///     [1.0, 1.0, 1.0].into(),
    ///     [0.0, 0.0, 0.0].into(), // Inside the tetrahedron.
    ///     [1.0, -1.0, -1.0].into(),
    ///     [-1.0, 1.0, -1.0].into(),
    ///     [-1.0, -1.0, 1.0].into(),
    /// ])?;
    ///
    /// let vertices = tetrahedron.vertices();
    ///
    /// assert_eq!(vertices.len(), 4);
    /// assert_eq!(vertices[0], [1.0, 1.0, 1.0].into());
    /// assert_eq!(vertices[1], [1.0, -1.0, -1.0].into());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub fn vertices(&self) -> &[Cartesian<3>] {
        &self.vertices
    }

    /// The triangular facets of the convex polyhedron.
    ///
    /// Each facet is bound to [`Self::vertices`], the points its indices correspond to.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_geometry::{hull::Side, shape::ConvexSurfaceMesh3d};
    ///
    /// # fn main() -> Result<(), hoomd_geometry::Error> {
    /// let tetrahedron = ConvexSurfaceMesh3d::from_point_set([
    ///     [1.0, 1.0, 1.0].into(),
    ///     [1.0, -1.0, -1.0].into(),
    ///     [-1.0, 1.0, -1.0].into(),
    ///     [-1.0, -1.0, 1.0].into(),
    /// ])?;
    ///
    /// assert_eq!(tetrahedron.facets().count(), 4);
    ///
    /// // The facets have outward normals, so a point inside the shape is below them all.
    /// for facet in tetrahedron.facets() {
    ///     assert_eq!(facet.orientation(&[0.0, 0.0, 0.0].into())?, Side::Below);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn facets(&self) -> impl Iterator<Item = Facet<'_, 3>> + '_ {
        self.faces
            .iter()
            .map(|&indices| Facet::new(&self.vertices, indices))
    }

    /// The edges of the convex polyhedron, as vertex index pairs.
    ///
    /// Edges are returned sorted, as tuples `(i, j)` with `i < j`: one per edge of the
    /// triangulation.
    ///
    /// # Example
    ///
    /// ```
    /// use hoomd_geometry::shape::ConvexSurfaceMesh3d;
    ///
    /// # fn main() -> Result<(), hoomd_geometry::Error> {
    /// let tetrahedron = ConvexSurfaceMesh3d::from_point_set([
    ///     [1.0, 1.0, 1.0].into(),
    ///     [1.0, -1.0, -1.0].into(),
    ///     [-1.0, 1.0, -1.0].into(),
    ///     [-1.0, -1.0, 1.0].into(),
    /// ])?;
    ///
    /// assert_eq!(
    ///     tetrahedron.edges(),
    ///     [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    /// );
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub fn edges(&self) -> Vec<(usize, usize)> {
        let mut edges: Vec<(usize, usize)> = self
            .faces
            .iter()
            .flat_map(|&[i, j, k]| [(i, j), (j, k), (k, i)])
            .filter(|&(i, j)| i < j)
            .collect();
        edges.sort_unstable();
        edges
    }
}

impl BoundingSphereRadius for ConvexSurfaceMesh3d {
    /// Radius of a sphere that bounds the shape.
    ///
    /// The sphere has the same local origin as the shape `self`.
    ///
    /// # Example
    ///
    /// ```
    /// use approxim::assert_relative_eq;
    /// use hoomd_geometry::{BoundingSphereRadius, shape::ConvexSurfaceMesh3d};
    ///
    /// # fn main() -> Result<(), hoomd_geometry::Error> {
    /// let tetrahedron = ConvexSurfaceMesh3d::from_point_set([
    ///     [1.0, 1.0, 1.0].into(),
    ///     [1.0, -1.0, -1.0].into(),
    ///     [-1.0, 1.0, -1.0].into(),
    ///     [-1.0, -1.0, 1.0].into(),
    /// ])?;
    ///
    /// let bounding_radius = tetrahedron.bounding_sphere_radius();
    ///
    /// assert_relative_eq!(bounding_radius.get(), 3.0_f64.sqrt());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    fn bounding_sphere_radius(&self) -> PositiveReal {
        self.bounding_radius
    }
}

impl Volume for ConvexSurfaceMesh3d {
    /// Compute the volume of the polyhedron.
    ///
    /// # Example
    ///
    /// ```
    /// use approxim::assert_relative_eq;
    /// use hoomd_geometry::{Volume, shape::ConvexSurfaceMesh3d};
    ///
    /// # fn main() -> Result<(), hoomd_geometry::Error> {
    /// // Cube with edge length 2.0
    /// let cube = ConvexSurfaceMesh3d::from_point_set([
    ///     [-1.0, -1.0, -1.0].into(),
    ///     [1.0, -1.0, -1.0].into(),
    ///     [1.0, 1.0, -1.0].into(),
    ///     [-1.0, 1.0, -1.0].into(),
    ///     [-1.0, -1.0, 1.0].into(),
    ///     [1.0, -1.0, 1.0].into(),
    ///     [1.0, 1.0, 1.0].into(),
    ///     [-1.0, 1.0, 1.0].into(),
    /// ])?;
    ///
    /// assert_relative_eq!(cube.volume(), 8.0);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    fn volume(&self) -> f64 {
        self.faces
            .iter()
            .map(|face| {
                Matrix33 {
                    rows: face.map(|i| (self.vertices[i] - self.vertices[0]).coordinates),
                }
                .determinant()
            })
            .sum::<f64>()
            / 6.0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::{hull::Side, shape::Simplex3};
    use approxim::assert_relative_eq;
    use hoomd_vector::InnerProduct;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use rstest::*;

    /// The 8 vertices of a cube with edge length 2.
    fn cube() -> Vec<Cartesian<3>> {
        let mut points = Vec::with_capacity(8);
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                for z in [-1.0, 1.0] {
                    points.push(Cartesian::from([x, y, z]));
                }
            }
        }
        points
    }

    /// The 6 vertices of an octahedron with edge length `sqrt(2)`.
    fn octahedron() -> Vec<Cartesian<3>> {
        let mut points = Vec::with_capacity(6);
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let mut p = [0.0; 3];
                p[axis] = sign;
                points.push(Cartesian::from(p));
            }
        }
        points
    }

    /// Points strictly inside the cube with edge length 2.
    const INTERIOR: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [0.5, -0.25, 0.125],
        [-0.75, 0.5, 0.25],
        [0.125, 0.75, -0.5],
    ];

    /// Validate the facets of a mesh.
    ///
    /// * Every vertex is a corner of some facet.
    /// * The facets form a closed oriented surface: every directed edge is unique and
    ///   matched by its reverse.
    /// * Every facet has an outward normal.
    /// * Euler's formula `V - E + F = 2` holds.
    fn validate_mesh(mesh: &ConvexSurfaceMesh3d) {
        let n_vertices = mesh.vertices().len();
        let faces: Vec<[usize; 3]> = mesh.facets().map(|f| f.indices()).collect();

        let referenced: HashSet<usize> = faces.iter().flatten().copied().collect();
        assert_eq!(
            referenced,
            (0..n_vertices).collect(),
            "every vertex must be a corner of some facet"
        );

        let directed: HashSet<(usize, usize)> = faces
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
            .collect();
        assert_eq!(
            directed.len(),
            3 * faces.len(),
            "a directed edge appears twice"
        );
        for &(u, v) in &directed {
            assert!(
                directed.contains(&(v, u)),
                "the edge ({u}, {v}) has no matching reverse"
            );
        }

        for facet in mesh.facets() {
            assert!(
                std::ptr::eq(facet.vertices(), mesh.vertices()),
                "facets must be bound to the vertices of the mesh"
            );
            for (i, v) in mesh.vertices().iter().enumerate() {
                assert_ne!(
                    facet.orientation(v),
                    Ok(Side::Above),
                    "vertex {i} lies outside the facet {:?}",
                    facet.indices()
                );
            }
        }

        assert_eq!(
            n_vertices + faces.len(),
            mesh.edges().len() + 2,
            "V - E + F = 2 must hold"
        );
    }

    #[rstest]
    #[case::none(&[])]
    #[case::leading(&[0, 1, 2, 3])]
    #[case::interleaved(&[1, 4, 6, 11])]
    #[case::trailing(&[8, 9, 10, 11])]
    fn interior_points_dropped(#[case] interior_positions: &[usize]) {
        // Place the interior points at the given (increasing) positions among the
        // corners of the cube, so the hull vertices are not the leading input points.
        let mut points = cube();
        for (&position, interior) in interior_positions.iter().zip(INTERIOR) {
            points.insert(position, Cartesian::from(interior));
        }

        let mesh = ConvexSurfaceMesh3d::from_point_set(points)
            .expect("hard-coded points should form a convex body");

        // Only the corners of the cube remain, in input order.
        assert_eq!(mesh.vertices(), cube());
        assert_eq!(mesh.facets().count(), 12);
        validate_mesh(&mesh);
        assert_relative_eq!(mesh.volume(), 8.0);
        assert_relative_eq!(mesh.bounding_sphere_radius().get(), 3.0_f64.sqrt());
    }

    #[rstest]
    fn facets_of_random_point_clouds(#[values(0, 1, 2, 3, 4)] seed: u64) {
        // The points are drawn from the uniform distribution over the cube [-1, 1]^3,
        // so most of them are interior to the hull.
        let mut rng = StdRng::seed_from_u64(seed);
        let points: Vec<Cartesian<3>> = (0..50).map(|_| rng.random()).collect();

        let (indices, faces) =
            incremental_hull(&points).expect("random points should form a convex body");
        let mesh = ConvexSurfaceMesh3d::from_point_set(points.iter().copied())
            .expect("random points should form a convex body");

        assert!(
            indices.len() < points.len(),
            "the test needs interior points"
        );

        // The vertices are the points on the hull, in input order.
        let hull_points: Vec<Cartesian<3>> = indices.iter().map(|&i| points[i]).collect();
        assert_eq!(mesh.vertices(), hull_points);

        // The facets index the vertices of the mesh, and span the same triangles as
        // the faces of the hull, which index the input points.
        let mesh_triangles: Vec<[Cartesian<3>; 3]> =
            mesh.facets().map(|f| f.as_simplex()).collect();
        let hull_triangles: Vec<[Cartesian<3>; 3]> =
            faces.iter().map(|face| face.map(|i| points[i])).collect();
        assert_eq!(mesh_triangles, hull_triangles);

        validate_mesh(&mesh);

        // The volume is the sum of the volumes of the tetrahedra formed by the facets
        // and any interior point, such as the centroid of the vertices.
        let centroid = mesh
            .vertices()
            .iter()
            .fold(Cartesian::from([0.0; 3]), |acc, &v| acc + v)
            / mesh.vertices().len() as f64;
        let expected: f64 = mesh
            .facets()
            .map(|f| {
                let [a, b, c] = f.as_simplex();
                Simplex3::from([a, b, c, centroid]).volume()
            })
            .sum();
        assert_relative_eq!(mesh.volume(), expected, max_relative = 1e-12);

        // Every input point is inside the bounding sphere.
        let radius = mesh.bounding_sphere_radius().get();
        assert!(points.iter().all(|p| p.norm() <= radius));
    }

    #[rstest]
    #[case::tetrahedron(Simplex3::default().vertices().to_vec(), 8.0 / 3.0)]
    #[case::cube(cube(), 8.0)]
    #[case::octahedron(octahedron(), 4.0 / 3.0)]
    #[case::icosahedron(
        ConvexPolytope::<3, 32>::icosahedron().vertices().to_vec(),
        10.0 * (3.0 + 5.0_f64.sqrt()) / 3.0
    )]
    #[case::dodecahedron(
        ConvexPolytope::<3, 32>::dodecahedron().vertices().to_vec(),
        2.0 * (5.0 + 5.0_f64.sqrt())
    )]
    fn volume_of_platonic_solids(
        #[case] points: Vec<Cartesian<3>>,
        #[case] expected: f64,
        // The origin is outside the solid when it is translated by the second offset.
        #[values([0.0, 0.0, 0.0], [3.0, -2.0, 5.0])] offset: [f64; 3],
    ) {
        let offset = Cartesian::from(offset);
        let mesh = ConvexSurfaceMesh3d::from_point_set(points.iter().map(|&p| p + offset))
            .expect("platonic solid vertices form a convex body");

        validate_mesh(&mesh);
        assert_relative_eq!(mesh.volume(), expected, max_relative = 1e-12);
    }

    #[rstest]
    #[case::centered([0.0, 0.0, 0.0], 3.0_f64.sqrt())]
    #[case::shifted([1.0, 0.0, 0.0], 6.0_f64.sqrt())]
    #[case::origin_outside([-3.0, 4.0, 12.0], 210.0_f64.sqrt())]
    fn bounding_sphere_radius_of_cube(#[case] offset: [f64; 3], #[case] expected: f64) {
        let offset = Cartesian::from(offset);
        let mesh = ConvexSurfaceMesh3d::from_point_set(cube().iter().map(|&p| p + offset))
            .expect("hard-coded points should form a convex body");

        // The bounding sphere is centered on the origin, not on the shape.
        let radius = mesh.bounding_sphere_radius().get();
        assert_relative_eq!(radius, expected);
        assert!(mesh.vertices().iter().all(|v| v.norm() <= radius));
    }

    #[rstest]
    #[case::icosahedron(ConvexPolytope::<3, 32>::icosahedron(), 30)]
    #[case::dodecahedron(ConvexPolytope::<3, 32>::dodecahedron(), 54)]
    fn edges_of_platonic_triangulations(
        #[case] solid: ConvexPolytope<3, 32>,
        #[case] expected: usize,
    ) {
        let mesh = ConvexSurfaceMesh3d::from_point_set(solid.vertices().iter().copied())
            .expect("platonic solid vertices form a convex body");
        let edges = mesh.edges();
        let mut face_edges: Vec<(usize, usize)> = mesh
            .facets()
            .map(|f| f.indices())
            .flat_map(|[a, b, c]| [(a, b), (b, c), (c, a)])
            .collect::<HashSet<_>>()
            .into_iter()
            .filter(|&(i, j)| i < j)
            .collect();
        face_edges.sort_unstable();
        assert_eq!(
            edges, face_edges,
            "edges must be sorted, unique, and match the reference"
        );
        assert_eq!(edges.len(), expected, "E must satisfy V - E + F = 2");
    }
}

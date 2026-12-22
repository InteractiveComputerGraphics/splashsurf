//! Basic mesh types used by the library and implementation of VTK export
//!
//! This modules provides four basic types of meshes embedded in three dimensional spaces used
//! by the library:
//!  - [`TriMesh3d`]: triangle surface mesh in 3D space
//!  - [`MixedTriQuadMesh3d`]: surface mesh in 3D space with triangle and/or quadrilateral cells
//!  - [`PointCloud3d`]: points without connectivity in 3D space
//!  - [`HexMesh3d`]: mesh with volumetric hexahedral cells
//!
//! Furthermore, it provides the [`MeshWithData`] type that can be used to attach additional
//! attributes to vertices (e.g. normals) or cells (e.g. areas/aspect ratios) of the mesh.
//!
//! If the `vtk_extras` feature is enabled, this module also provides traits to convert these
//! meshes to [`vtkio`] data types for serialization to `VTK` files. For example:
//!  - [`IntoVtkUnstructuredGridPiece`] to convert basic meshes and meshes with attached attributes to the
//!  - [`IntoVtkDataSet`] for all meshes implementing [`IntoVtkUnstructuredGridPiece`] to directly save a mesh as a VTK file

use crate::utils::{UnsafeSlice, par_for_each_range_mut, par_offsets_from_lengths};
use crate::{Aabb3d, MapType, Real, RealConvert, limits, new_map, profile};
use bytemuck_derive::{Pod, Zeroable};
use nalgebra::{Scalar, Unit, Vector3};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Debug;
#[cfg(feature = "vtk_extras")]
use vtkio::model::{Attribute, UnstructuredGridPiece};

#[cfg(feature = "vtk_extras")]
pub use crate::mesh::vtk_helper::{IntoVtkDataSet, IntoVtkUnstructuredGridPiece};

/// Computes the unsigned area of the given triangle
pub fn tri_area<RIn: Real, RComp: Real>(
    a: &Vector3<RIn>,
    b: &Vector3<RIn>,
    c: &Vector3<RIn>,
) -> RComp {
    let a = a.convert::<RComp>();
    let b = b.convert::<RComp>();
    let c = c.convert::<RComp>();
    ((b - a).cross(&(c - a)))
        .norm()
        .unscale(RComp::one() + RComp::one())
}

/// Computes the face normal of the given triangle
pub fn tri_normal<RIn: Real, RComp: Real>(
    a: &Vector3<RIn>,
    b: &Vector3<RIn>,
    c: &Vector3<RIn>,
) -> Vector3<RComp> {
    let a = a.convert::<RComp>();
    let b = b.convert::<RComp>();
    let c = c.convert::<RComp>();
    ((b - a).cross(&(c - a))).normalize()
}

/// Normalizes the given vertex normal direction, directions with zero length (i.e. vertices without a defined normal) stay zero
fn normalize_or_zero<R: Real>(normal: &mut Unit<Vector3<R>>) {
    let norm = (normal.x * normal.x + normal.y * normal.y + normal.z * normal.z).sqrt();
    if norm > R::zero() {
        *normal.as_mut_unchecked() /= norm;
    }
}

/// Computes the angle at vertex `b` of the given triangle
pub fn angle_between<RIn: Real, RComp: Real>(
    a: &Vector3<RIn>,
    b: &Vector3<RIn>,
    c: &Vector3<RIn>,
) -> RComp {
    let a = a.convert::<RComp>();
    let b = b.convert::<RComp>();
    let c = c.convert::<RComp>();
    ((a - b).dot(&(c - b)) / ((a - b).norm() * (c - b).norm())).acos()
}

/// Computes the minimum and maximum angle in the given triangle
pub fn tri_min_max_angles<RIn: Real, RComp: Real>(
    a: &Vector3<RIn>,
    b: &Vector3<RIn>,
    c: &Vector3<RIn>,
) -> (RComp, RComp) {
    let a = a.convert::<RComp>();
    let b = b.convert::<RComp>();
    let c = c.convert::<RComp>();
    let alpha1: RComp = angle_between(&a, &b, &c);
    let alpha2: RComp = angle_between(&b, &c, &a);
    let alpha3 = RComp::pi() - alpha1 - alpha2;

    (
        alpha1.min(alpha2.min(alpha3)),
        alpha1.max(alpha2.max(alpha3)),
    )
}

/// Computes the aspect ratio of the given triangle
///
/// The aspect ratio is computed as the inverse of the "stretch ratio" `S` given by
/// ```txt
/// S = sqrt(12) * (r_in / l_max)
/// ```
/// where `r_in` is the radius of the in-circle and `l_max` is the longest edge of the triangle.
/// See e.g.: <https://www.engmorph.com/2d-element-aspect-ratio-diff-simula>.
pub fn tri_aspect_ratio<RIn: Real, RComp: Real>(
    a: &Vector3<RIn>,
    b: &Vector3<RIn>,
    c: &Vector3<RIn>,
) -> RComp {
    let two = RComp::from_i32(2).unwrap();
    let sqrt_twelve = RComp::from_i32(12).unwrap().sqrt();

    let a = a.convert::<RComp>();
    let b = b.convert::<RComp>();
    let c = c.convert::<RComp>();

    let l0 = (a - b).norm();
    let l1 = (b - c).norm();
    let l2 = (c - a).norm();
    let s = (l0 + l1 + l2) / two;

    let area: RComp = tri_area(&a, &b, &c);
    let r_in = area / s;
    let l_max = l0.max(l1.max(l2));

    l_max / (sqrt_twelve * r_in)
}

/// Utility functions for triangles meshes
pub trait TriMesh3dExt<R: Real> {
    /// Returns the slice of all triangle vertices of the mesh
    fn tri_vertices(&self) -> &[Vector3<R>];

    /// Computes the area of the triangle with the given vertices
    fn tri_area_ijk<RComp: Real>(&self, ijk: &[usize; 3]) -> RComp {
        let v = self.tri_vertices();
        tri_area(&v[ijk[0]], &v[ijk[1]], &v[ijk[2]])
    }

    /// Computes the face normal of the triangle with the given vertices
    fn tri_normal_ijk<RComp: Real>(&self, ijk: &[usize; 3]) -> Vector3<RComp> {
        let v = self.tri_vertices();
        tri_normal(&v[ijk[0]], &v[ijk[1]], &v[ijk[2]])
    }

    /// Computes the minimum and maximum angle in the triangle with the given vertices
    fn tri_min_max_angles_ijk<RComp: Real>(&self, ijk: &[usize; 3]) -> (RComp, RComp) {
        let v = self.tri_vertices();
        tri_min_max_angles(&v[ijk[0]], &v[ijk[1]], &v[ijk[2]])
    }

    /// Computes the aspect ratio of the triangle with the given vertices
    fn tri_aspect_ratio<RComp: Real>(&self, ijk: &[usize; 3]) -> RComp {
        let v = self.tri_vertices();
        tri_aspect_ratio(&v[ijk[0]], &v[ijk[1]], &v[ijk[2]])
    }
}

impl<R: Real> TriMesh3dExt<R> for TriMesh3d<R> {
    fn tri_vertices(&self) -> &[Vector3<R>] {
        &self.vertices
    }
}

/// A named attribute with data that can be attached to the vertices or cells of a mesh
///
/// The attribute data can be owned or borrowed.
#[derive(Clone, Debug)]
pub struct MeshAttribute<'a, R: Scalar> {
    /// Name of the attribute
    pub name: String,
    /// Data of the attribute
    pub data: AttributeData<'a, R>,
}

/// Owned version of [`MeshAttribute`] (with static lifetime)
pub type OwnedMeshAttribute<R> = MeshAttribute<'static, R>;

/// Data of an [`MeshAttribute`] that can be attached to the vertices or cells of a mesh
///
/// Each value in the data-set is associated to a point or cell of the mesh.
/// Data can be owned or borrowed.
#[derive(Clone, Debug)]
pub enum AttributeData<'a, R: Scalar> {
    ScalarU64(Cow<'a, [u64]>),
    ScalarReal(Cow<'a, [R]>),
    Vector3Real(Cow<'a, [Vector3<R>]>),
}

/// Owned version of [`AttributeData`] (with static lifetime)
pub type OwnedAttributeData<R> = AttributeData<'static, R>;

/// A triangle (surface) mesh in 3D
#[derive(Clone, Debug, Default)]
pub struct TriMesh3d<R: Scalar> {
    /// Coordinates of all vertices of the mesh
    pub vertices: Vec<Vector3<R>>,
    /// The triangles of the mesh identified by their vertex indices
    pub triangles: Vec<[usize; 3]>,
}

/// Cell type for [`MixedTriQuadMesh3d`]
#[derive(Clone, Debug)]
pub enum TriangleOrQuadCell {
    /// Vertex indices representing a triangle
    Tri([usize; 3]),
    /// Vertex indices representing a quadrilateral
    Quad([usize; 4]),
}

impl TriangleOrQuadCell {
    /// Returns the number of actual number of vertices of this cell (3 if triangle, 4 if quad)
    fn num_vertices(&self) -> usize {
        match self {
            TriangleOrQuadCell::Tri(_) => 3,
            TriangleOrQuadCell::Quad(_) => 4,
        }
    }

    /// Returns a reference to the vertex indices of this cell
    fn vertices(&self) -> &[usize] {
        match self {
            TriangleOrQuadCell::Tri(v) => v,
            TriangleOrQuadCell::Quad(v) => v,
        }
    }

    /// Returns a mutable reference to the vertex indices of this cell
    fn vertices_mut(&mut self) -> &mut [usize] {
        match self {
            TriangleOrQuadCell::Tri(v) => v,
            TriangleOrQuadCell::Quad(v) => v,
        }
    }
}

/// A surface mesh in 3D containing cells representing either triangles or quadrilaterals
#[derive(Clone, Debug, Default)]
pub struct MixedTriQuadMesh3d<R: Scalar> {
    /// Coordinates of all vertices of the mesh
    pub vertices: Vec<Vector3<R>>,
    /// All triangle and quad cells of the mesh
    pub cells: Vec<TriangleOrQuadCell>,
}

/// A hexahedral (volumetric) mesh in 3D
#[derive(Clone, Debug, Default)]
pub struct HexMesh3d<R: Scalar> {
    /// Coordinates of all vertices of the mesh
    pub vertices: Vec<Vector3<R>>,
    /// The hexahedral cells of the mesh identified by their vertex indices
    pub cells: Vec<[usize; 8]>,
}

/// A point cloud in 3D
#[derive(Clone, Debug, Default)]
pub struct PointCloud3d<R: Scalar> {
    /// Coordinates of all points in the point cloud
    points: Vec<Vector3<R>>,
    /// Indices of the points (for `CellConnectivity`)
    indices: Vec<usize>,
}

impl<R: Real> PointCloud3d<R> {
    pub fn new(points: impl Into<Vec<Vector3<R>>>) -> Self {
        let points = points.into();
        let indices = (0..points.len()).collect();
        Self { points, indices }
    }
}

/// Vertex-vertex connectivity of a mesh: the neighbor vertices of every vertex
///
/// The neighbor lists of all vertices are stored contiguously in a single flat array (instead of a
/// separate `Vec` per vertex, which is costly to create and to free for large meshes). The neighbors
/// of vertex `i` are `neighbors[offsets[i]..offsets[i + 1]]`. The particle neighborhood lists
/// [`FlatNeighborhoodList`](crate::neighborhood_search::FlatNeighborhoodList) use the same layout and
/// accessors (with `usize` neighbor indices).
///
/// The neighbor indices are stored as `u32` (half the memory and memory traffic of `usize`, e.g. in the
/// mesh smoothing), therefore the connectivity can only be built for meshes with at most
/// [`limits::MAX_CONNECTIVITY_VERTICES`] vertices (about 4.29 billion, the same limit as for the
/// [`HalfEdgeTriMesh`](crate::halfedge_mesh::HalfEdgeTriMesh)). The offsets are stored as `usize`, so
/// the total number of neighbors is not limited.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexVertexConnectivity {
    /// Offsets of the neighbor lists of all vertices (one more entry than the number of vertices)
    offsets: Vec<usize>,
    /// Neighbor lists of all vertices
    neighbors: Vec<u32>,
}

/// Converts a vertex index to the neighbor index type of [`VertexVertexConnectivity`], panics if it does not fit
#[inline(always)]
fn connectivity_index(v: usize) -> u32 {
    u32::try_from(v).expect(
        "vertex index does not fit into the u32 neighbor indices of the vertex-vertex connectivity",
    )
}

/// Panics if a mesh with the given number of vertices is too large for a [`VertexVertexConnectivity`] (see [`limits::check_vertex_connectivity`])
fn assert_connectivity_vertex_count(num_vertices: usize) {
    if let Err(err) = limits::check_vertex_connectivity(num_vertices) {
        panic!("{err}");
    }
}

impl Default for VertexVertexConnectivity {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            neighbors: Vec::new(),
        }
    }
}

impl VertexVertexConnectivity {
    /// Constructs the connectivity from the offsets of the neighbor lists and the flat neighbor storage
    ///
    /// The offsets have to start with zero, be non-decreasing and end with the length of `neighbors`.
    /// Panics if this is not the case.
    pub fn from_offsets_and_neighbors(offsets: Vec<usize>, neighbors: Vec<u32>) -> Self {
        assert_eq!(offsets.first(), Some(&0), "offsets have to start with zero");
        assert_eq!(
            offsets.last(),
            Some(&neighbors.len()),
            "the last offset has to be the number of neighbors"
        );
        assert!(
            offsets.windows(2).all(|w| w[0] <= w[1]),
            "offsets have to be non-decreasing"
        );
        Self { offsets, neighbors }
    }

    /// Returns the number of vertices
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Returns whether the connectivity contains no vertices
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the neighbor vertices of the given vertex
    #[inline(always)]
    pub fn neighbors(&self, vertex: usize) -> &[u32] {
        &self.neighbors[self.offsets[vertex]..self.offsets[vertex + 1]]
    }

    /// Returns the neighbor vertices of the given vertex or `None` if the vertex index is out of bounds
    #[inline]
    pub fn get_neighbors(&self, vertex: usize) -> Option<&[u32]> {
        let start = *self.offsets.get(vertex)?;
        let end = *self.offsets.get(vertex + 1)?;
        Some(&self.neighbors[start..end])
    }

    /// Iterator over the neighbor lists of all vertices
    pub fn iter(&self) -> VertexVertexConnectivityIter<'_> {
        VertexVertexConnectivityIter {
            offsets: self.offsets.windows(2),
            neighbors: &self.neighbors,
        }
    }

    /// Returns the offsets of the neighbor lists of all vertices (one more entry than the number of vertices)
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Returns the flat storage of the neighbor lists of all vertices
    pub fn flat_neighbors(&self) -> &[u32] {
        &self.neighbors
    }

    /// Converts the connectivity into a separate `Vec` of neighbors per vertex
    pub fn to_vec_vec(&self) -> Vec<Vec<usize>> {
        self.iter()
            .map(|n| n.iter().map(|&j| j as usize).collect())
            .collect()
    }

    /// Returns the offsets and the flat storage of the neighbor lists without copying (see [`Self::offsets`] and [`Self::flat_neighbors`])
    pub fn into_offsets_and_neighbors(self) -> (Vec<usize>, Vec<u32>) {
        (self.offsets, self.neighbors)
    }
}

impl std::ops::Index<usize> for VertexVertexConnectivity {
    type Output = [u32];

    /// Returns the neighbor vertices of the given vertex (see [`VertexVertexConnectivity::neighbors`])
    #[inline(always)]
    fn index(&self, vertex: usize) -> &[u32] {
        self.neighbors(vertex)
    }
}

/// Iterator over the neighbor lists of all vertices of a [`VertexVertexConnectivity`]
#[derive(Clone, Debug)]
pub struct VertexVertexConnectivityIter<'a> {
    offsets: std::slice::Windows<'a, usize>,
    neighbors: &'a [u32],
}

impl<'a> Iterator for VertexVertexConnectivityIter<'a> {
    type Item = &'a [u32];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.offsets.next().map(|w| &self.neighbors[w[0]..w[1]])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.offsets.size_hint()
    }
}

impl DoubleEndedIterator for VertexVertexConnectivityIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.offsets
            .next_back()
            .map(|w| &self.neighbors[w[0]..w[1]])
    }
}

impl ExactSizeIterator for VertexVertexConnectivityIter<'_> {}

impl std::iter::FusedIterator for VertexVertexConnectivityIter<'_> {}

impl<'a> IntoIterator for &'a VertexVertexConnectivity {
    type Item = &'a [u32];
    type IntoIter = VertexVertexConnectivityIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl From<Vec<Vec<usize>>> for VertexVertexConnectivity {
    /// Converts separate neighbor lists per vertex into the flat representation (copies the lists)
    ///
    /// Panics if a neighbor index does not fit into `u32`.
    fn from(lists: Vec<Vec<usize>>) -> Self {
        Self::from(lists.as_slice())
    }
}

impl<L: AsRef<[usize]>> FromIterator<L> for VertexVertexConnectivity {
    /// Collects neighbor lists of consecutive vertices into the flat representation
    ///
    /// Panics if a neighbor index does not fit into `u32`.
    fn from_iter<T: IntoIterator<Item = L>>(lists: T) -> Self {
        let lists = lists.into_iter();
        let mut connectivity = Self::default();
        connectivity.offsets.reserve(lists.size_hint().0);
        for list in lists {
            connectivity
                .neighbors
                .extend(list.as_ref().iter().map(|&j| connectivity_index(j)));
            connectivity.offsets.push(connectivity.neighbors.len());
        }
        connectivity
    }
}

impl From<&[Vec<usize>]> for VertexVertexConnectivity {
    /// Converts separate neighbor lists per vertex into the flat representation
    ///
    /// Panics if a neighbor index does not fit into `u32`.
    fn from(lists: &[Vec<usize>]) -> Self {
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        offsets.push(0);
        let mut n = 0;
        for list in lists {
            n += list.len();
            offsets.push(n);
        }
        let mut neighbors = Vec::with_capacity(n);
        for list in lists {
            neighbors.extend(list.iter().map(|&j| connectivity_index(j)));
        }
        Self { offsets, neighbors }
    }
}

/// Returns the neighbors of all vertices in the order of their first occurrence in the cells
fn sequential_vertex_vertex_connectivity<C: CellConnectivity>(
    num_vertices: usize,
    cells: &[C],
) -> VertexVertexConnectivity {
    assert_connectivity_vertex_count(num_vertices);
    let mut connectivity_map: Vec<Vec<usize>> = vec![Vec::with_capacity(4); num_vertices];
    for cell in cells {
        for &i in cell.vertices() {
            for &j in cell.vertices() {
                if i != j && !connectivity_map[i].contains(&j) {
                    connectivity_map[i].push(j);
                }
            }
        }
    }

    VertexVertexConnectivity::from(connectivity_map.as_slice())
}

/// Basic functionality that is provided by all meshes of the library
///
/// Meshes consist of vertices and cells. Cells identify their associated vertices using indices
/// into the mesh's slice of vertices.
pub trait Mesh3d<R: Real>
where
    Self: Sized,
{
    /// The cell connectivity type of the mesh
    type Cell: CellConnectivity + Clone;

    /// Returns a slice of all vertices of the mesh
    fn vertices(&self) -> &[Vector3<R>];
    /// Returns a mutable slice of all vertices of the mesh
    fn vertices_mut(&mut self) -> &mut [Vector3<R>];
    /// Returns a slice of all cells of the mesh
    fn cells(&self) -> &[Self::Cell];

    /// Constructs a mesh from the given vertices and connectivity (does not check inputs for validity)
    fn from_vertices_and_connectivity(
        vertices: Vec<Vector3<R>>,
        connectivity: Vec<Self::Cell>,
    ) -> Self;

    /// Returns a mapping of all mesh vertices to the set of their connected neighbor vertices
    fn vertex_vertex_connectivity(&self) -> VertexVertexConnectivity {
        profile!("vertex_vertex_connectivity");
        sequential_vertex_vertex_connectivity(self.vertices().len(), self.cells())
    }

    /// Returns a mapping of all mesh vertices to the set of the cells they belong to
    fn vertex_cell_connectivity(&self) -> Vec<Vec<usize>> {
        profile!("vertex_cell_connectivity");
        let mut connectivity_map: Vec<Vec<usize>> = vec![Vec::new(); self.vertices().len()];
        for (cell_idx, cell) in self.cells().iter().enumerate() {
            for &v_i in cell.vertices() {
                if !connectivity_map[v_i].contains(&cell_idx) {
                    connectivity_map[v_i].push(cell_idx);
                }
            }
        }

        connectivity_map
    }

    /// Returns a new mesh containing only the specified cells and removes all unreferenced vertices
    fn keep_cells(&self, cell_indices: &[usize], keep_vertices: bool) -> Self {
        if keep_vertices {
            keep_cells_impl(self, cell_indices, &[])
        } else {
            let vertex_keep_table = vertex_keep_table(self, cell_indices);
            keep_cells_impl(self, cell_indices, &vertex_keep_table)
        }
    }

    /// Removes all cells from the mesh that are completely outside the given AABB and clamps the remaining cells to the boundary
    fn par_clamp_with_aabb(
        &self,
        aabb: &Aabb3d<R>,
        clamp_vertices: bool,
        keep_vertices: bool,
    ) -> Self
    where
        Self::Cell: Sync,
    {
        // Find all triangles with at least one vertex inside of AABB
        let vertices = self.vertices();
        let cells_to_keep = self
            .cells()
            .par_iter()
            .enumerate()
            .filter(|(_, cell)| {
                cell.vertices()
                    .iter()
                    .copied()
                    .any(|v| aabb.contains_point(&vertices[v]))
            })
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        // Remove all other cells from mesh
        let mut new_mesh = self.keep_cells(&cells_to_keep, keep_vertices);
        // Clamp remaining vertices to AABB
        if clamp_vertices {
            new_mesh.vertices_mut().par_iter_mut().for_each(|v| {
                let min = aabb.min();
                let max = aabb.max();
                v.x = v.x.clamp(min.x, max.x);
                v.y = v.y.clamp(min.y, max.y);
                v.z = v.z.clamp(min.z, max.z);
            });
        }

        new_mesh
    }
}

/// Returns the list of vertices that should remain in the given mesh after keeping only the given cells
fn vertex_keep_table<R: Real, MeshT: Mesh3d<R>>(mesh: &MeshT, cell_indices: &[usize]) -> Vec<bool> {
    let vertices = mesh.vertices();
    let cells = mesh.cells();

    // Each entry is true if this vertex should be kept, false otherwise

    {
        let mut table = vec![false; vertices.len()];
        for cell in cell_indices.iter().copied().map(|c_i| &cells[c_i]) {
            for &vertex_index in cell.vertices() {
                table[vertex_index] = true;
            }
        }
        table
    }
}

/// Returns a new mesh keeping only the given cells and vertices in the mesh
fn keep_cells_impl<R: Real, MeshT: Mesh3d<R>>(
    mesh: &MeshT,
    cell_indices: &[usize],
    vertex_keep_table: &[bool],
) -> MeshT {
    let vertices = mesh.vertices();
    let cells = mesh.cells();

    if vertex_keep_table.is_empty() {
        MeshT::from_vertices_and_connectivity(
            mesh.vertices().to_vec(),
            cell_indices.iter().map(|&i| &cells[i]).cloned().collect(),
        )
    } else {
        assert_eq!(mesh.vertices().len(), vertex_keep_table.len());

        let old_to_new_label_map = {
            let mut label_map = MapType::default();
            let mut next_label = 0;
            for (i, keep) in vertex_keep_table.iter().enumerate() {
                if *keep {
                    label_map.insert(i, next_label);
                    next_label += 1;
                }
            }
            label_map
        };

        let relabeled_cells: Vec<_> = cell_indices
            .iter()
            .map(|&i| &cells[i])
            .cloned()
            .map(|mut cell| {
                for index in cell.vertices_mut() {
                    *index = *old_to_new_label_map
                        .get(index)
                        .expect("Index must be in map");
                }
                cell
            })
            .collect();

        let relabeled_vertices: Vec<_> = vertex_keep_table
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(i, should_keep)| if should_keep { Some(i) } else { None })
            .map(|index| vertices[index])
            .collect();

        MeshT::from_vertices_and_connectivity(relabeled_vertices, relabeled_cells)
    }
}

/// Basic interface for mesh cells consisting of a collection of vertex indices
pub trait CellConnectivity {
    /// Returns the number of vertices per cell (may vary between cells)
    fn num_vertices(&self) -> usize {
        Self::expected_num_vertices()
    }
    /// Returns the expected number of vertices per cell (helpful for connectivities with a constant or upper bound on the number of vertices to reserve storage)
    fn expected_num_vertices() -> usize;
    /// Returns a reference to the vertex indices connected by this cell
    fn vertices(&self) -> &[usize];
    /// Returns a reference to the vertex indices connected by this cell
    fn vertices_mut(&mut self) -> &mut [usize];
}

/// Cell type for [`TriMesh3d`]
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(transparent)]
pub struct TriangleCell(pub [usize; 3]);
/// Cell type for [`HexMesh3d`]
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(transparent)]
pub struct HexCell(pub [usize; 8]);
/// Cell type for [`PointCloud3d`]
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(transparent)]
pub struct PointCell(pub usize);

impl CellConnectivity for TriangleCell {
    fn expected_num_vertices() -> usize {
        3
    }

    fn vertices(&self) -> &[usize] {
        &self.0[..]
    }

    fn vertices_mut(&mut self) -> &mut [usize] {
        &mut self.0[..]
    }
}

impl CellConnectivity for HexCell {
    fn expected_num_vertices() -> usize {
        8
    }

    fn vertices(&self) -> &[usize] {
        &self.0[..]
    }

    fn vertices_mut(&mut self) -> &mut [usize] {
        &mut self.0[..]
    }
}

impl CellConnectivity for TriangleOrQuadCell {
    fn expected_num_vertices() -> usize {
        4
    }

    fn num_vertices(&self) -> usize {
        self.num_vertices()
    }

    fn vertices(&self) -> &[usize] {
        TriangleOrQuadCell::vertices(self)
    }

    fn vertices_mut(&mut self) -> &mut [usize] {
        TriangleOrQuadCell::vertices_mut(self)
    }
}

impl CellConnectivity for PointCell {
    fn expected_num_vertices() -> usize {
        1
    }

    fn vertices(&self) -> &[usize] {
        std::slice::from_ref(&self.0)
    }

    fn vertices_mut(&mut self) -> &mut [usize] {
        std::slice::from_mut(&mut self.0)
    }
}

impl<R: Real> Mesh3d<R> for TriMesh3d<R> {
    type Cell = TriangleCell;

    fn vertices(&self) -> &[Vector3<R>] {
        self.vertices.as_slice()
    }

    fn vertices_mut(&mut self) -> &mut [Vector3<R>] {
        self.vertices.as_mut_slice()
    }

    fn cells(&self) -> &[TriangleCell] {
        self.triangle_cells()
    }

    /// Returns a mapping of all mesh vertices to the set of their connected neighbor vertices (parallel implementation)
    fn vertex_vertex_connectivity(&self) -> VertexVertexConnectivity {
        profile!("vertex_vertex_connectivity");
        self.par_vertex_vertex_connectivity().unwrap_or_else(|| {
            sequential_vertex_vertex_connectivity(self.vertices.len(), self.cells())
        })
    }

    fn from_vertices_and_connectivity(
        vertices: Vec<Vector3<R>>,
        triangles: Vec<Self::Cell>,
    ) -> Self {
        Self {
            vertices,
            triangles: bytemuck::cast_vec::<TriangleCell, [usize; 3]>(triangles),
        }
    }
}

impl<R: Real> Mesh3d<R> for HexMesh3d<R> {
    type Cell = HexCell;

    fn vertices(&self) -> &[Vector3<R>] {
        self.vertices.as_slice()
    }

    fn vertices_mut(&mut self) -> &mut [Vector3<R>] {
        self.vertices.as_mut_slice()
    }

    fn cells(&self) -> &[HexCell] {
        bytemuck::cast_slice::<[usize; 8], HexCell>(self.cells.as_slice())
    }

    fn from_vertices_and_connectivity(vertices: Vec<Vector3<R>>, cells: Vec<HexCell>) -> Self {
        Self {
            vertices,
            cells: bytemuck::cast_vec::<HexCell, [usize; 8]>(cells),
        }
    }
}

impl<R: Real> Mesh3d<R> for MixedTriQuadMesh3d<R> {
    type Cell = TriangleOrQuadCell;

    fn vertices(&self) -> &[Vector3<R>] {
        self.vertices.as_slice()
    }

    fn vertices_mut(&mut self) -> &mut [Vector3<R>] {
        self.vertices.as_mut_slice()
    }

    fn cells(&self) -> &[TriangleOrQuadCell] {
        &self.cells
    }

    fn from_vertices_and_connectivity(
        vertices: Vec<Vector3<R>>,
        cells: Vec<TriangleOrQuadCell>,
    ) -> Self {
        Self { vertices, cells }
    }
}

impl<R: Real> Mesh3d<R> for PointCloud3d<R> {
    type Cell = PointCell;

    fn vertices(&self) -> &[Vector3<R>] {
        self.points.as_slice()
    }

    fn vertices_mut(&mut self) -> &mut [Vector3<R>] {
        self.points.as_mut_slice()
    }

    fn cells(&self) -> &[PointCell] {
        bytemuck::cast_slice::<usize, PointCell>(self.indices.as_slice())
    }

    fn from_vertices_and_connectivity(points: Vec<Vector3<R>>, cells: Vec<PointCell>) -> Self {
        Self {
            points,
            indices: bytemuck::cast_vec::<PointCell, usize>(cells),
        }
    }
}

impl<R: Real, MeshT: Mesh3d<R> + Clone> Mesh3d<R> for std::borrow::Cow<'_, MeshT> {
    type Cell = MeshT::Cell;

    fn vertices(&self) -> &[Vector3<R>] {
        (*self.as_ref()).vertices()
    }

    fn vertices_mut(&mut self) -> &mut [Vector3<R>] {
        (self.to_mut()).vertices_mut()
    }

    fn cells(&self) -> &[MeshT::Cell] {
        (*self.as_ref()).cells()
    }

    fn vertex_vertex_connectivity(&self) -> VertexVertexConnectivity {
        (*self.as_ref()).vertex_vertex_connectivity()
    }

    fn from_vertices_and_connectivity(vertices: Vec<Vector3<R>>, cells: Vec<Self::Cell>) -> Self {
        std::borrow::Cow::Owned(MeshT::from_vertices_and_connectivity(vertices, cells).to_owned())
    }
}

impl TriangleCell {
    /// Returns an iterator over all edges of this triangle
    pub fn edges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..3).map(|i| (self.0[i], self.0[(i + 1) % 3]))
    }
}

pub struct MeshEdgeInformation {
    /// Map from sorted edge to `(edge_idx, edge_count)`
    edge_counts: MapType<[usize; 2], (usize, usize)>,
    /// For each edge_idx: (edge, face_idx, local_edge_idx)
    edge_info: Vec<([usize; 2], usize, usize)>,
}

pub struct EdgeInformation {
    /// The vertices of the edge
    pub edge: [usize; 2],
    /// The vertices of the edge in ascending order
    pub edge_sorted: [usize; 2],
    /// Total number of incident faces to the edge
    pub incident_faces: usize,
    /// One representative face that contains the edge with the given index
    pub face: usize,
    /// Local index of this edge in the representative face
    pub local_edge_index: usize,
}

impl MeshEdgeInformation {
    /// Iterator over all edge information stored in this struct
    pub fn iter(&self) -> impl Iterator<Item = EdgeInformation> + '_ {
        self.edge_counts.iter().map(|(e, (edge_idx, count))| {
            let info = &self.edge_info[*edge_idx];
            EdgeInformation {
                edge: info.0,
                edge_sorted: *e,
                incident_faces: *count,
                face: info.1,
                local_edge_index: info.2,
            }
        })
    }

    /// Returns the number of boundary edges (i.e. edges with 1 incident face)
    pub fn count_boundary_edges(&self) -> usize {
        self.edge_counts
            .values()
            .filter(|(_, count)| *count == 1)
            .count()
    }

    /// Returns the number of non-manifold edges (i.e. edges with more than 2 incident face)
    pub fn count_non_manifold_edges(&self) -> usize {
        self.edge_counts
            .values()
            .filter(|(_, count)| *count > 2)
            .count()
    }

    /// Iterator over all boundary edges
    pub fn boundary_edges(&self) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.edge_counts
            .values()
            .filter(|(_, count)| *count == 1)
            .map(move |(edge_idx, _)| self.edge_info[*edge_idx].0)
    }

    /// Iterator over all non-manifold edges
    pub fn non_manifold_edges(&self) -> impl Iterator<Item = [usize; 2]> + '_ {
        self.edge_counts
            .values()
            .filter(|(_, count)| *count > 2)
            .map(move |(edge_idx, _)| self.edge_info[*edge_idx].0)
    }
}

pub struct MeshManifoldInformation {
    /// List of all edges with only one incident face
    pub boundary_edges: Vec<[usize; 2]>,
    /// List of all non-manifold edges (edges with more than two incident faces)
    pub non_manifold_edges: Vec<[usize; 2]>,
    /// List of all non-manifold vertices (vertices with more than one fan of faces)
    pub non_manifold_vertices: Vec<usize>,
}

impl MeshManifoldInformation {
    /// Returns whether the associated mesh is closed (has no boundary edges)
    pub fn is_closed(&self) -> bool {
        self.boundary_edges.is_empty()
    }

    /// Returns whether the associated mesh is a 2-manifold (no non-manifold edges and no non-manifold vertices)
    pub fn is_manifold(&self) -> bool {
        self.non_manifold_edges.is_empty() && self.non_manifold_vertices.is_empty()
    }
}

impl<R: Real> TriMesh3d<R> {
    /// Returns a slice of all triangles of the mesh as `TriangleCell`s
    pub fn triangle_cells(&self) -> &[TriangleCell] {
        bytemuck::cast_slice::<[usize; 3], TriangleCell>(self.triangles.as_slice())
    }

    /// Clears the vertex and triangle storage, preserves allocated memory
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.triangles.clear();
    }

    /// Appends the other mesh to this mesh
    ///
    /// This operation appends the content of the other mesh's vertex and triangle storage tho this mesh.
    /// The vertex indices of the appended triangles are adjusted accordingly.
    /// The other mesh will be empty after this operation.
    pub fn append(&mut self, other: &mut TriMesh3d<R>) {
        let TriMesh3d {
            vertices: new_verts,
            triangles: new_tris,
        } = other;

        let vertex_offset = self.vertices.len();
        let tri_offset = self.triangles.len();

        self.vertices.append(new_verts);
        self.triangles.append(new_tris);

        // Update the vertex indices per triangle
        for tri in self.triangles.iter_mut().skip(tri_offset) {
            tri[0] += vertex_offset;
            tri[1] += vertex_offset;
            tri[2] += vertex_offset;
        }
    }

    /// Same as [`Self::vertex_normal_directions_inplace`] but assumes that the output is already zeroed
    fn vertex_normal_directions_inplace_assume_zeroed(&self, normal_directions: &mut [Vector3<R>]) {
        assert_eq!(normal_directions.len(), self.vertices.len());

        for tri_verts in self.triangles.iter() {
            let v0 = &self.vertices[tri_verts[0]];
            let v1 = &self.vertices[tri_verts[1]];
            let v2 = &self.vertices[tri_verts[2]];
            let normal = (v1 - v0).cross(&(v2 - v1));

            normal_directions[tri_verts[0]] += normal;
            normal_directions[tri_verts[1]] += normal;
            normal_directions[tri_verts[2]] += normal;
        }
    }

    /// Same as [`Self::vertex_normal_directions_inplace`] but assumes that the output is already zeroed
    ///
    /// The result is deterministic and bit-identical to the sequential version: every vertex sums the
    /// normals of its adjacent triangles in the order of the triangle indices.
    fn par_vertex_normal_directions_inplace_assume_zeroed(
        &self,
        normal_directions: &mut [Vector3<R>],
    ) {
        assert_eq!(normal_directions.len(), self.vertices.len());

        // The adjacent triangles are stored with 32-bit indices
        let Some((offsets, adjacent_triangles)) = self.par_vertex_adjacent_triangles() else {
            self.vertex_normal_directions_inplace_assume_zeroed(normal_directions);
            return;
        };

        // Sum the normals of the adjacent triangles of each vertex in the order of their indices, the normal
        // of a triangle (weighted by twice its area) is computed for each of its vertices. Computing them three
        // times is faster than storing the normals of all triangles first: the cross products are cheap, while
        // the temporary vector (one vector per triangle) is large and its first use is slow on Windows.
        normal_directions
            .par_iter_mut()
            .with_min_len(1024)
            .enumerate()
            .for_each(|(v, out_normal)| {
                for &t in &adjacent_triangles[offsets[v]..offsets[v + 1]] {
                    let tri_verts = &self.triangles[t as usize];
                    let v0 = &self.vertices[tri_verts[0]];
                    let v1 = &self.vertices[tri_verts[1]];
                    let v2 = &self.vertices[tri_verts[2]];
                    *out_normal += (v1 - v0).cross(&(v2 - v1));
                }
            });
    }

    /// Returns the indices of the adjacent triangles of each vertex in ascending order (parallel implementation)
    ///
    /// The adjacent triangles of vertex `v` are `adjacent_triangles[offsets[v]..offsets[v + 1]]` (a triangle
    /// appears once per occurrence of the vertex). Returns `None` if the total number of triangle corners does not
    /// fit into `u32` (more than about 1.43 billion triangles).
    fn par_vertex_adjacent_triangles(&self) -> Option<(Vec<usize>, Vec<u32>)> {
        use std::sync::atomic::{AtomicU32, Ordering};

        // The counters below are only 32 bits wide to touch less memory. A vertex can occur at most once per
        // triangle corner, so with this limit they cannot overflow (the soundness of the unsafe code relies on it).
        // It also ensures that the triangle indices fit into `u32`.
        if self.triangles.len() > u32::MAX as usize / 3 {
            return None;
        }
        let num_vertices = self.vertices.len();

        // Count the adjacent triangles of each vertex
        let counts = (0..num_vertices)
            .into_par_iter()
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>();
        self.triangles
            .par_iter()
            .with_min_len(1024)
            .for_each(|tri_verts| {
                for &v in tri_verts {
                    counts[v].fetch_add(1, Ordering::Relaxed);
                }
            });
        let offsets =
            par_offsets_from_lengths(num_vertices, |v| counts[v].load(Ordering::Relaxed) as usize);
        let total = offsets[num_vertices];

        // Fill in the adjacent triangles of each vertex (in arbitrary order), the counters are reused for the
        // number of triangles that were already stored per vertex
        counts
            .par_iter()
            .with_min_len(4096)
            .for_each(|c| c.store(0, Ordering::Relaxed));
        let mut adjacent_triangles = vec![0_u32; total];
        {
            let adjacent_triangles = UnsafeSlice::new(&mut adjacent_triangles);
            self.triangles
                .par_iter()
                .with_min_len(1024)
                .enumerate()
                .for_each(|(tri_idx, tri_verts)| {
                    for &v in tri_verts {
                        let pos = offsets[v] + counts[v].fetch_add(1, Ordering::Relaxed) as usize;
                        assert!(pos < offsets[v + 1]);
                        // SAFETY: the counter of `v` starts at zero and only grows (it cannot overflow due to
                        // the limit above), so every position in the range `offsets[v]..offsets[v + 1]` is
                        // used at most once (checked above). The ranges of the vertices are disjoint and in
                        // bounds of the slice.
                        unsafe { *adjacent_triangles.get_mut_unchecked(pos) = tri_idx as u32 };
                    }
                });
        }

        // Sort the adjacent triangles of each vertex
        par_for_each_range_mut(&mut adjacent_triangles, &offsets, |_, triangles| {
            triangles.sort_unstable()
        });

        Some((offsets, adjacent_triangles))
    }

    /// Parallel implementation of [`Mesh3d::vertex_vertex_connectivity`], the neighbors of each vertex are
    /// in the order of their first occurrence in its adjacent triangles (in the order of the triangle indices)
    fn par_vertex_vertex_connectivity(&self) -> Option<VertexVertexConnectivity> {
        let num_vertices = self.vertices.len();
        assert_connectivity_vertex_count(num_vertices);
        let (offsets, adjacent_triangles) = self.par_vertex_adjacent_triangles()?;

        // Writes the neighbors of a vertex into the output (that has space for two neighbors per adjacent
        // triangle) and returns their number
        #[allow(clippy::manual_contains)] // See below
        let write_neighbors = |v: usize, out: &mut [u32]| -> usize {
            let mut len = 0;
            for &t in &adjacent_triangles[offsets[v]..offsets[v + 1]] {
                for &j in &self.triangles[t as usize] {
                    // Lossless: all vertex indices are smaller than the number of vertices (the adjacent
                    // triangles were counted per vertex index), which fits into `u32` (checked above)
                    let j = j as u32;
                    // A plain loop instead of `contains`, which was slower for these short `u32` lists
                    if j as usize != v && !out[..len].iter().any(|&n| n == j) {
                        out[len] = j;
                        len += 1;
                    }
                }
            }
            len
        };

        let counts = (0..num_vertices)
            .into_par_iter()
            .with_min_len(1024)
            .map_init(Vec::new, |buffer, v| {
                buffer.resize(2 * (offsets[v + 1] - offsets[v]), 0);
                write_neighbors(v, buffer)
            })
            .collect::<Vec<_>>();
        let neighbor_offsets = par_offsets_from_lengths(num_vertices, |v| counts[v]);

        let mut neighbors = vec![0; neighbor_offsets[num_vertices]];
        par_for_each_range_mut(&mut neighbors, &neighbor_offsets, |v, out| {
            assert_eq!(write_neighbors(v, out), out.len());
        });

        Some(VertexVertexConnectivity::from_offsets_and_neighbors(
            neighbor_offsets,
            neighbors,
        ))
    }

    /// Computes the mesh's vertex normal directions inplace using an area weighted average of the adjacent triangle faces
    ///
    /// Note that this function only computes the normal directions, these vectors are **not normalized**!
    /// See [`Self::vertex_normals_inplace`] if actual normal vectors are needed.
    ///
    /// The method will panic if the length of the output slice is different from the number of vertices of the mesh.
    ///
    /// The method does not make any assumptions about the values in the output slice.
    pub fn vertex_normal_directions_inplace(&self, normal_directions: &mut [Vector3<R>]) {
        assert_eq!(normal_directions.len(), self.vertices.len());

        for normal in normal_directions.iter_mut() {
            normal.fill(R::zero());
        }

        self.vertex_normal_directions_inplace_assume_zeroed(normal_directions);
    }

    /// Computes the mesh's vertex normal directions using an area weighted average of the adjacent triangle faces
    ///
    /// Note that this function only computes the normal directions, these vectors are **not normalized**!
    /// See [`Self::vertex_normals`] if actual normal vectors are needed.
    pub fn vertex_normal_directions(&self) -> Vec<Vector3<R>> {
        let mut normal_directions = vec![Vector3::zeros(); self.vertices.len()];
        self.vertex_normal_directions_inplace_assume_zeroed(normal_directions.as_mut_slice());
        normal_directions
    }

    /// Same as [`Self::vertex_normals_inplace`] but assumes that the output is already zeroed
    fn vertex_normals_inplace_assume_zeroed(&self, normals: &mut [Unit<Vector3<R>>]) {
        assert_eq!(normals.len(), self.vertices.len());

        // First, compute the directions of the normals...
        {
            let normal_directions =
                bytemuck::cast_slice_mut::<Unit<Vector3<R>>, Vector3<R>>(normals);
            self.vertex_normal_directions_inplace_assume_zeroed(normal_directions);
        }

        // ...then actually normalize them.
        normals.iter_mut().for_each(normalize_or_zero);
    }

    /// Same as [`Self::par_vertex_normals_inplace`] but assumes that the output is already zeroed
    fn par_vertex_normals_inplace_assume_zeroed(&self, normals: &mut [Unit<Vector3<R>>]) {
        assert_eq!(normals.len(), self.vertices.len());

        // First, compute the directions of the normals...
        {
            let normal_directions =
                bytemuck::cast_slice_mut::<Unit<Vector3<R>>, Vector3<R>>(normals);
            self.par_vertex_normal_directions_inplace_assume_zeroed(normal_directions);
        }

        // ...then actually normalize them.
        normals.par_chunks_mut(256).for_each(|normal_chunk| {
            normal_chunk.iter_mut().for_each(normalize_or_zero);
        });
    }

    /// Computes the mesh's vertex normals inplace using an area weighted average of the adjacent triangle faces
    ///
    /// Vertices without a defined normal get the zero vector: this is the case if the normals of the adjacent
    /// triangles sum to zero, e.g. if all adjacent triangles are degenerate or if they cancel each other out
    /// (like two triangles back to back) or if the vertex has no adjacent triangles.
    ///
    /// The method will panic if the length of the output slice is different from the number of vertices of the mesh.
    ///
    /// The method does not make any assumptions about the values in the output slice.
    pub fn vertex_normals_inplace(&self, normals: &mut [Unit<Vector3<R>>]) {
        assert_eq!(normals.len(), self.vertices.len());

        for normal in normals.iter_mut() {
            normal.as_mut_unchecked().fill(R::zero());
        }

        self.vertex_normals_inplace_assume_zeroed(normals);
    }

    /// Computes the mesh's vertex normals using an area weighted average of the adjacent triangle faces
    ///
    /// Vertices without a defined normal get the zero vector, see [`Self::vertex_normals_inplace`].
    pub fn vertex_normals(&self) -> Vec<Unit<Vector3<R>>> {
        let mut normals = vec![Unit::new_unchecked(Vector3::zeros()); self.vertices.len()];
        self.vertex_normals_inplace_assume_zeroed(normals.as_mut_slice());
        normals
    }

    /// Computes the mesh's vertex normals inplace using an area weighted average of the adjacent triangle faces (parallelized version)
    ///
    /// Vertices without a defined normal get the zero vector: this is the case if the normals of the adjacent
    /// triangles sum to zero, e.g. if all adjacent triangles are degenerate or if they cancel each other out
    /// (like two triangles back to back) or if the vertex has no adjacent triangles.
    ///
    /// The method will panic if the length of the output slice is different from the number of vertices of the mesh.
    ///
    /// The method does not make any assumptions about the values in the output slice.
    pub fn par_vertex_normals_inplace(&self, normals: &mut [Unit<Vector3<R>>]) {
        assert_eq!(normals.len(), self.vertices.len());

        normals.par_chunks_mut(256).for_each(|normal_chunk| {
            for normal in normal_chunk {
                normal.as_mut_unchecked().fill(R::zero())
            }
        });

        self.par_vertex_normals_inplace_assume_zeroed(normals);
    }

    /// Computes the mesh's vertex normals using an area weighted average of the adjacent triangle faces (parallelized version)
    ///
    /// Vertices without a defined normal get the zero vector, see [`Self::vertex_normals_inplace`].
    pub fn par_vertex_normals(&self) -> Vec<Unit<Vector3<R>>> {
        let mut normals = vec![Unit::new_unchecked(Vector3::zeros()); self.vertices.len()];
        self.par_vertex_normals_inplace_assume_zeroed(normals.as_mut_slice());
        normals
    }

    /// Computes a helper struct with information about all edges in the mesh (i.e. number of incident triangles etc.)
    pub fn compute_edge_information(&self) -> MeshEdgeInformation {
        let mut sorted_edges = Vec::new();
        let mut edge_info = Vec::new();

        // Local indices into the triangle connectivity to obtain all edges
        let tri_edges: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

        // For each triangle collect
        //  - each edge (with sorted vertices to use as unique key)
        //  - each edge with the index of the triangle and local index in the triangle
        for (tri_idx, tri_conn) in self.triangles.iter().enumerate() {
            for (local_idx, (v0, v1)) in tri_edges
                .iter()
                .copied()
                .map(|(i0, i1)| (tri_conn[i0], tri_conn[i1]))
                .enumerate()
            {
                // Sort the edge
                if v0 < v1 {
                    sorted_edges.push([v0, v1])
                } else {
                    sorted_edges.push([v1, v0])
                };

                edge_info.push(([v0, v1], tri_idx, local_idx));
            }
        }

        // Count the number of occurrences of "equivalent" edges (in the sense that they refer
        // to the same vertex indices).
        let mut edge_counts = new_map();
        for (edge_idx, edge) in sorted_edges.iter().copied().enumerate() {
            edge_counts
                .entry(edge)
                .and_modify(|(_, count)| *count += 1)
                .or_insert((edge_idx, 1));
        }

        MeshEdgeInformation {
            edge_counts,
            edge_info,
        }
    }

    /// Returns all non-manifold vertices of this mesh
    ///
    /// A non-manifold vertex is generated by pinching two surface sheets together at that vertex
    /// such that the vertex is incident to more than one fan of triangles.
    ///
    /// Note: This function assumes that all edges in the mesh are manifold edges! If there are
    ///  non-manifold edges, it is possible to connect two triangle fans using a third fan which is
    ///  not detected by this function.
    pub fn find_non_manifold_vertices(&self) -> Vec<usize> {
        let mut non_manifold_verts = Vec::new();
        let mut tri_fan = Vec::new();

        let sort_edge = |edge: (usize, usize)| -> (usize, usize) {
            if edge.0 > edge.1 {
                (edge.1, edge.0)
            } else {
                edge
            }
        };

        let is_fan_triangle =
            |vert: usize, next_tri: &TriangleCell, current_fan: &[TriangleCell]| -> bool {
                let mut is_fan_tri = false;

                // Check each edge of the tri against all triangles in the fan
                'edge_loop: for edge in next_tri.edges().map(sort_edge) {
                    // Only edges connected to the current vertex are relevant
                    if edge.0 == vert || edge.1 == vert {
                        // Check against all triangles of the current fan
                        for fan_tri in current_fan {
                            for fan_edge in fan_tri.edges().map(sort_edge) {
                                if edge == fan_edge {
                                    // Triangle is part of the current fan
                                    is_fan_tri = true;
                                    break 'edge_loop;
                                }
                            }
                        }
                    }
                }

                is_fan_tri
            };

        let tris = self.triangle_cells();
        let vert_face_connectivity = self.vertex_cell_connectivity();
        for vert in 0..self.vertices.len() {
            let mut remaining_faces = vert_face_connectivity[vert]
                .iter()
                .cloned()
                .collect::<BTreeSet<_>>();

            if remaining_faces.len() > 1 {
                // Pick an arbitrary first face of the fan
                tri_fan.push(tris[remaining_faces.pop_first().unwrap()]);
                // Try to match all other faces
                while !remaining_faces.is_empty() {
                    let mut found_next = None;

                    // Check all remaining faces against the current fan
                    for &next_candidate in &remaining_faces {
                        if is_fan_triangle(vert, &tris[next_candidate], &tri_fan) {
                            found_next = Some(next_candidate);
                            break;
                        }
                    }

                    if let Some(next) = found_next {
                        // New fan triangle found
                        tri_fan.push(tris[next]);
                        remaining_faces.remove(&next);
                    } else {
                        // None of the remaining faces are part of the fan
                        break;
                    }
                }

                if !remaining_faces.is_empty() {
                    // At least one triangle is not part of the current fan
                    //  -> Non-manifold vertex was found
                    non_manifold_verts.push(vert);
                }

                tri_fan.clear();
            }
        }

        non_manifold_verts
    }

    /// Returns a struct with lists of all boundary edges, non-manifold edges and non-manifold vertices
    ///
    /// Note that the output order is not necessarily deterministic due to the internal use of hashmaps.
    pub fn compute_manifold_information(&self) -> MeshManifoldInformation {
        let edges = self.compute_edge_information();
        let boundary_edges = edges.boundary_edges().collect();
        let non_manifold_edges = edges.non_manifold_edges().collect();

        let non_manifold_vertices = self.find_non_manifold_vertices();

        MeshManifoldInformation {
            boundary_edges,
            non_manifold_edges,
            non_manifold_vertices,
        }
    }
}

#[cfg(test)]
mod tri_mesh_tests {
    use super::*;

    #[test]
    fn test_par_vertex_vertex_connectivity_matches_sequential() {
        // Pseudo-random triangles (including degenerate ones), more triangles than vertices and unused
        // vertices, so that the per-vertex lists have varying lengths and orders
        let num_vertices = 20_000;
        let mut state = 12345_u64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % n
        };
        let triangles = (0..50_000)
            .map(|_| {
                let v0 = next(num_vertices - 10);
                // Mostly local triangles, sometimes with repeated vertices
                [v0, v0 + next(8), v0 + next(8)]
            })
            .collect::<Vec<_>>();
        let mesh = TriMesh3d::<f32> {
            vertices: vec![Vector3::zeros(); num_vertices],
            triangles,
        };

        let parallel = mesh.vertex_vertex_connectivity();
        let sequential = sequential_vertex_vertex_connectivity(num_vertices, mesh.cells());
        assert_eq!(parallel.len(), num_vertices);
        for v in 0..num_vertices {
            assert_eq!(parallel.neighbors(v), sequential.neighbors(v), "vertex {v}");
        }
        // Also through the wrappers of the mesh
        let wrapped = MeshWithData::new(std::borrow::Cow::Borrowed(&mesh));
        assert_eq!(
            wrapped
                .vertex_vertex_connectivity()
                .neighbors(num_vertices / 2),
            sequential.neighbors(num_vertices / 2)
        );
    }

    #[test]
    fn test_vertex_normals_zero_without_defined_normal() {
        // Two triangles back to back (normals cancel), a triangle with coincident vertices and an unused vertex
        let mesh = TriMesh3d::<f64> {
            vertices: vec![
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(2.0, 0.0, 0.0),
                Vector3::new(2.0, 0.0, 0.0),
                Vector3::new(3.0, 1.0, 0.0),
                Vector3::new(5.0, 5.0, 5.0),
                // A regular triangle
                Vector3::new(0.0, 0.0, 1.0),
                Vector3::new(1.0, 0.0, 1.0),
                Vector3::new(0.0, 1.0, 1.0),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 1], [3, 4, 5], [7, 8, 9]],
        };
        for normals in [mesh.vertex_normals(), mesh.par_vertex_normals()] {
            for (i, n) in normals.iter().enumerate() {
                if i < 7 {
                    assert_eq!(n.into_inner(), Vector3::zeros(), "vertex {i}");
                } else {
                    assert_eq!(n.into_inner(), Vector3::new(0.0, 0.0, 1.0), "vertex {i}");
                }
            }
        }
    }

    fn mesh_one_tri() -> TriMesh3d<f64> {
        TriMesh3d::<f64> {
            vertices: vec![
                Vector3::new_random(),
                Vector3::new_random(),
                Vector3::new_random(),
            ],
            triangles: vec![[0, 1, 2]],
        }
    }

    fn mesh_non_manifold_edge() -> TriMesh3d<f64> {
        TriMesh3d::<f64> {
            vertices: vec![
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(1.0, 1.0, 0.0),
                Vector3::new(0.0, 0.0, 1.0),
            ],
            triangles: vec![[0, 1, 2], [1, 3, 2], [1, 2, 4]],
        }
    }

    fn mesh_non_manifold_edge_double() -> TriMesh3d<f64> {
        TriMesh3d::<f64> {
            vertices: vec![
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(1.0, 1.0, 0.0),
                Vector3::new(0.0, 0.0, 1.0),
            ],
            triangles: vec![[0, 1, 2], [1, 3, 2], [1, 2, 4], [4, 2, 1]],
        }
    }

    fn mesh_non_manifold_vertex() -> TriMesh3d<f64> {
        TriMesh3d::<f64> {
            vertices: vec![
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(1.0, 1.0, 0.0),
                Vector3::new(2.0, 1.0, 1.0),
                Vector3::new(1.0, 2.0, 1.0),
            ],
            triangles: vec![[0, 2, 1], [2, 3, 4]],
        }
    }

    #[test]
    fn test_tri_mesh_edge_info() {
        let mesh = mesh_non_manifold_edge();
        let edges = mesh.compute_edge_information();

        for ei in edges.iter() {
            if ei.edge_sorted == [1, 2] {
                assert_eq!(ei.incident_faces, 3);
            } else {
                assert_eq!(ei.incident_faces, 1);
            }
        }

        assert_eq!(edges.count_boundary_edges(), 6);
        assert_eq!(edges.count_non_manifold_edges(), 1);
    }

    #[test]
    fn test_tri_mesh_non_manifold_vertex_info() {
        let mesh = mesh_non_manifold_vertex();
        let non_manifold_vertes = mesh.find_non_manifold_vertices();
        assert_eq!(non_manifold_vertes, [2]);
    }

    #[test]
    fn test_tri_mesh_manifold_info() {
        {
            let mesh = mesh_one_tri();
            let info = mesh.compute_manifold_information();
            assert!(!info.is_closed());
            assert!(info.is_manifold());
            assert_eq!(info.non_manifold_edges.len(), 0);
            assert_eq!(info.non_manifold_vertices.len(), 0);
        }

        {
            let mesh = mesh_non_manifold_edge();
            let info = mesh.compute_manifold_information();
            assert!(!info.is_closed());
            assert!(!info.is_manifold());
            assert_eq!(info.non_manifold_edges.len(), 1);
            assert_eq!(info.non_manifold_vertices.len(), 0);
        }

        {
            let mesh = mesh_non_manifold_edge_double();
            let info = mesh.compute_manifold_information();
            assert!(!info.is_closed());
            assert!(!info.is_manifold());
            assert_eq!(info.non_manifold_edges.len(), 1);
            assert_eq!(info.non_manifold_vertices.len(), 0);
        }

        {
            let mesh = mesh_non_manifold_vertex();
            let info = mesh.compute_manifold_information();
            assert!(!info.is_closed());
            assert!(!info.is_manifold());
            assert_eq!(info.non_manifold_edges.len(), 0);
            assert_eq!(info.non_manifold_vertices.len(), 1);
        }
    }
}

/// Wrapper type for meshes with attached point or cell data
#[derive(Clone, Debug)]
pub struct MeshWithData<R: Real, MeshT: Mesh3d<R>> {
    /// The mesh geometry itself
    pub mesh: MeshT,
    /// Data attached to each vertex or point of the mesh
    pub point_attributes: Vec<OwnedMeshAttribute<R>>,
    /// Data attached to each cell of the mesh
    pub cell_attributes: Vec<OwnedMeshAttribute<R>>,
}

impl<R: Real, MeshT: Mesh3d<R>> Mesh3d<R> for MeshWithData<R, MeshT> {
    type Cell = MeshT::Cell;

    fn vertices(&self) -> &[Vector3<R>] {
        self.mesh.vertices()
    }

    fn vertices_mut(&mut self) -> &mut [Vector3<R>] {
        self.mesh.vertices_mut()
    }

    fn cells(&self) -> &[MeshT::Cell] {
        self.mesh.cells()
    }

    fn vertex_vertex_connectivity(&self) -> VertexVertexConnectivity {
        self.mesh.vertex_vertex_connectivity()
    }

    fn from_vertices_and_connectivity(
        vertices: Vec<Vector3<R>>,
        connectivity: Vec<Self::Cell>,
    ) -> Self {
        MeshWithData::new(MeshT::from_vertices_and_connectivity(
            vertices,
            connectivity,
        ))
    }

    /// Returns a new mesh containing only the specified cells and removes all unreferenced vertices and attributes
    fn keep_cells(&self, cell_indices: &[usize], keep_all_vertices: bool) -> Self {
        // Filter internal mesh
        let mut new_mesh = if keep_all_vertices {
            let mut new_mesh = keep_cells_impl(self, cell_indices, &[]);
            new_mesh.point_attributes = self.point_attributes.clone();
            new_mesh
        } else {
            let vertex_keep_table = vertex_keep_table(self, cell_indices);
            let mut new_mesh = keep_cells_impl(self, cell_indices, &vertex_keep_table);

            let vertex_indices = vertex_keep_table
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(i, should_keep)| if should_keep { Some(i) } else { None })
                .collect::<Vec<_>>();

            // Filter the point attributes
            new_mesh.point_attributes = self
                .point_attributes
                .iter()
                .map(|attr| attr.keep_indices(&vertex_indices))
                .collect();

            new_mesh
        };

        // Filter the cell attributes
        let cell_attributes = self
            .cell_attributes
            .iter()
            .map(|attr| attr.keep_indices(cell_indices))
            .collect();
        new_mesh.cell_attributes = cell_attributes;

        new_mesh
    }
}

/// Returns an mesh data wrapper with a default mesh and without attached attributes
impl<R: Real, MeshT: Mesh3d<R> + Default> Default for MeshWithData<R, MeshT> {
    fn default() -> Self {
        Self::new(MeshT::default())
    }
}

impl<R: Real, MeshT: Mesh3d<R>> MeshWithData<R, MeshT> {
    /// Wraps the given mesh such that point and cell data can be attached
    pub fn new(mesh: MeshT) -> Self {
        Self {
            mesh,
            point_attributes: Vec::new(),
            cell_attributes: Vec::new(),
        }
    }

    /// Replaces the mesh but keeps the data
    pub fn with_mesh<NewMeshT: Mesh3d<R>>(self, new_mesh: NewMeshT) -> MeshWithData<R, NewMeshT> {
        if !self.point_attributes.is_empty() {
            assert_eq!(
                self.mesh.vertices().len(),
                new_mesh.vertices().len(),
                "number of vertices should match if there are point attributes"
            );
        }
        if !self.cell_attributes.is_empty() {
            assert_eq!(
                self.mesh.cells().len(),
                new_mesh.cells().len(),
                "number of cells should match if there are cell attributes"
            )
        }
        MeshWithData {
            mesh: new_mesh,
            point_attributes: self.point_attributes,
            cell_attributes: self.cell_attributes,
        }
    }

    /// Attaches an attribute to the points of the mesh, panics if the length of the data does not match the mesh's number of points
    pub fn with_point_data(mut self, point_attribute: impl Into<OwnedMeshAttribute<R>>) -> Self {
        let point_attribute = point_attribute.into();
        assert_eq!(point_attribute.data.len(), self.mesh.vertices().len());
        self.point_attributes.push(point_attribute);
        self
    }

    /// Attaches an attribute to the cells of the mesh, panics if the length of the data does not match the mesh's number of cells
    pub fn with_cell_data(mut self, cell_attribute: impl Into<OwnedMeshAttribute<R>>) -> Self {
        let cell_attribute = cell_attribute.into();
        assert_eq!(cell_attribute.data.len(), self.mesh.cells().len());
        self.cell_attributes.push(cell_attribute);
        self
    }
}

impl<'a, R: Real> MeshAttribute<'a, R> {
    /// Creates a new named mesh attribute with the given data
    pub fn new<S: Into<String>>(name: S, data: impl Into<AttributeData<'a, R>>) -> Self {
        Self {
            name: name.into(),
            data: data.into(),
        }
    }

    /// Returns a new attribute keeping only the entries with the given index
    fn keep_indices(&self, indices: &[usize]) -> OwnedMeshAttribute<R> {
        let data: OwnedAttributeData<R> = match &self.data {
            AttributeData::ScalarU64(d) => OwnedAttributeData::ScalarU64(Cow::Owned(
                indices.iter().copied().map(|i| d[i]).collect(),
            )),
            AttributeData::ScalarReal(d) => OwnedAttributeData::ScalarReal(Cow::Owned(
                indices.iter().copied().map(|i| d[i]).collect(),
            )),
            AttributeData::Vector3Real(d) => OwnedAttributeData::Vector3Real(Cow::Owned(
                indices.iter().copied().map(|i| d[i]).collect::<Vec<_>>(),
            )),
        };

        OwnedMeshAttribute {
            name: self.name.clone(),
            data,
        }
    }
}

impl<R: Real> OwnedMeshAttribute<R> {
    /// Creates a new named mesh attribute with scalar values implementing the [`Real`] trait
    pub fn new_real_scalar<S: Into<String>>(name: S, data: impl Into<Vec<R>>) -> Self {
        Self {
            name: name.into(),
            data: OwnedAttributeData::ScalarReal(Cow::Owned(data.into())),
        }
    }

    /// Creates a new named mesh attribute with scalar values implementing the [`Real`] trait
    pub fn new_real_vector3<S: Into<String>>(name: S, data: impl Into<Vec<Vector3<R>>>) -> Self {
        Self {
            name: name.into(),
            data: OwnedAttributeData::Vector3Real(Cow::Owned(data.into())),
        }
    }

    /// Converts the mesh attribute to a [`vtkio::model::Attribute`])
    #[cfg(feature = "vtk_extras")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    fn to_vtk_attribute(&self) -> Attribute {
        match &self.data {
            OwnedAttributeData::ScalarU64(u64_vec) => {
                Attribute::scalars(&self.name, 1).with_data(u64_vec.clone().into_owned())
            }
            OwnedAttributeData::ScalarReal(real_vec) => {
                Attribute::scalars(&self.name, 1).with_data(real_vec.clone().into_owned())
            }
            OwnedAttributeData::Vector3Real(vec3r_vec) => Attribute::scalars(&self.name, 3)
                .with_data(bytemuck::cast_slice::<Vector3<R>, R>(vec3r_vec).to_vec()),
        }
    }
}

impl<'a, R: Real> AttributeData<'a, R> {
    /// Returns the number of entries in the data set
    fn len(&self) -> usize {
        match self {
            AttributeData::ScalarU64(v) => v.len(),
            AttributeData::ScalarReal(v) => v.len(),
            AttributeData::Vector3Real(v) => v.len(),
        }
    }
}

impl<R: Real, V: Into<Vec<u64>>> From<V> for OwnedAttributeData<R> {
    fn from(data: V) -> Self {
        Self::ScalarU64(Cow::Owned(data.into()))
    }
}

#[cfg(feature = "vtk_extras")]
impl<R, MeshT> MeshWithData<R, MeshT>
where
    R: Real,
    MeshT: Mesh3d<R>,
    for<'a> &'a MeshT: IntoVtkUnstructuredGridPiece,
{
    /// Creates a [`vtkio::model::UnstructuredGridPiece`] representing this mesh including its attached [`MeshAttribute`]s
    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    fn unstructured_grid(&self) -> UnstructuredGridPiece {
        let mut grid_piece: UnstructuredGridPiece = (&self.mesh).into_unstructured_grid();
        for point_attribute in &self.point_attributes {
            grid_piece
                .data
                .point
                .push(point_attribute.to_vtk_attribute())
        }
        for cell_attribute in &self.cell_attributes {
            grid_piece.data.cell.push(cell_attribute.to_vtk_attribute())
        }
        grid_piece
    }
}

macro_rules! impl_into_vtk {
    ($name:tt) => {
        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<R: Real> IntoVtkUnstructuredGridPiece for $name<R> {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                vtk_helper::mesh_to_unstructured_grid(&self)
            }
        }

        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<R: Real> IntoVtkUnstructuredGridPiece for &$name<R> {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                vtk_helper::mesh_to_unstructured_grid(self)
            }
        }

        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<'a, R: Real> IntoVtkUnstructuredGridPiece for std::borrow::Cow<'a, $name<R>> {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                vtk_helper::mesh_to_unstructured_grid(&self)
            }
        }

        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<'a, R: Real> IntoVtkUnstructuredGridPiece for &std::borrow::Cow<'a, $name<R>> {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                vtk_helper::mesh_to_unstructured_grid(self)
            }
        }

        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<R: Real> IntoVtkUnstructuredGridPiece for &MeshWithData<R, $name<R>> {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                self.unstructured_grid()
            }
        }

        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<R: Real> IntoVtkUnstructuredGridPiece for MeshWithData<R, $name<R>> {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                self.unstructured_grid()
            }
        }

        #[cfg(feature = "vtk_extras")]
        #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
        impl<'a, R: Real> IntoVtkUnstructuredGridPiece
            for &MeshWithData<R, std::borrow::Cow<'a, $name<R>>>
        {
            fn into_unstructured_grid(self) -> UnstructuredGridPiece {
                self.unstructured_grid()
            }
        }
    };
}

impl_into_vtk!(TriMesh3d);
impl_into_vtk!(MixedTriQuadMesh3d);
impl_into_vtk!(HexMesh3d);
impl_into_vtk!(PointCloud3d);

/// Trait implementations to convert meshes into types supported by [`vtkio`]
#[cfg(feature = "vtk_extras")]
#[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
pub mod vtk_helper {
    use rayon::prelude::*;
    use vtkio::IOBuffer;
    use vtkio::model::{
        Attributes, CellType, Cells, DataSet, UnstructuredGridPiece, VertexNumbers,
    };

    use super::{
        CellConnectivity, HexCell, Mesh3d, PointCell, Real, TriangleCell, TriangleOrQuadCell,
    };

    /// Trait that can be implemented by mesh cells to return the corresponding [`vtkio::model::CellType`]
    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    pub trait HasVtkCellType {
        /// Returns the corresponding [`vtkio::model::CellType`] of the cell
        fn vtk_cell_type(&self) -> CellType;
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    impl HasVtkCellType for TriangleCell {
        fn vtk_cell_type(&self) -> CellType {
            CellType::Triangle
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    impl HasVtkCellType for TriangleOrQuadCell {
        fn vtk_cell_type(&self) -> CellType {
            match self {
                TriangleOrQuadCell::Tri(_) => CellType::Triangle,
                TriangleOrQuadCell::Quad(_) => CellType::Quad,
            }
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    impl HasVtkCellType for HexCell {
        fn vtk_cell_type(&self) -> CellType {
            CellType::Hexahedron
        }
    }

    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    impl HasVtkCellType for PointCell {
        fn vtk_cell_type(&self) -> CellType {
            CellType::Vertex
        }
    }

    /// Conversion of meshes into a [`vtkio::model::UnstructuredGridPiece`]
    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    pub trait IntoVtkUnstructuredGridPiece {
        fn into_unstructured_grid(self) -> UnstructuredGridPiece;
    }

    /// Direct conversion of meshes into a full [`vtkio::model::DataSet`]
    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    pub trait IntoVtkDataSet {
        fn into_dataset(self) -> DataSet;
    }

    impl IntoVtkUnstructuredGridPiece for UnstructuredGridPiece {
        fn into_unstructured_grid(self) -> UnstructuredGridPiece {
            self
        }
    }

    impl<T: IntoVtkUnstructuredGridPiece> IntoVtkDataSet for T {
        fn into_dataset(self) -> DataSet {
            DataSet::inline(self.into_unstructured_grid())
        }
    }

    impl IntoVtkDataSet for DataSet {
        fn into_dataset(self) -> DataSet {
            self
        }
    }

    /// Converts any supported mesh to a [`vtkio::model::UnstructuredGridPiece`]
    #[cfg_attr(docsrs, doc(cfg(feature = "vtk_extras")))]
    pub fn mesh_to_unstructured_grid<'a, R, MeshT>(mesh: &'a MeshT) -> UnstructuredGridPiece
    where
        R: Real,
        MeshT: Mesh3d<R> + 'a,
        <MeshT as Mesh3d<R>>::Cell: HasVtkCellType + Sync,
    {
        let points = mesh
            .vertices()
            .par_iter()
            .map(|p| [p.x, p.y, p.z])
            .collect::<Vec<_>>()
            .into_flattened();

        // Legacy cell connectivity: number of vertices of the cell followed by its vertex indices
        let expected_num_vertices = MeshT::Cell::expected_num_vertices();
        let vertices = if mesh
            .cells()
            .par_iter()
            .all(|c| c.num_vertices() == expected_num_vertices)
        {
            // All cells have the same number of vertices: fill the connectivity in parallel
            let mut vertices = vec![0_u32; mesh.cells().len() * (expected_num_vertices + 1)];
            vertices
                .par_chunks_mut(expected_num_vertices + 1)
                .zip(mesh.cells().par_iter())
                .for_each(|(out, cell)| {
                    out[0] = expected_num_vertices as u32;
                    for (o, &v) in out[1..].iter_mut().zip(cell.vertices()) {
                        *o = v as u32;
                    }
                });
            vertices
        } else {
            let mut vertices = Vec::with_capacity(mesh.cells().len() * (expected_num_vertices + 1));
            for cell in mesh.cells().iter() {
                vertices.push(cell.num_vertices() as u32);
                cell.vertices()
                    .iter()
                    .copied()
                    .for_each(|v| vertices.push(v as u32));
            }
            vertices
        };

        let cell_types = mesh
            .cells()
            .par_iter()
            .map(|c| c.vtk_cell_type())
            .collect::<Vec<_>>();

        new_unstructured_grid_piece(points, vertices, cell_types)
    }

    fn new_unstructured_grid_piece<B: Into<IOBuffer>>(
        points: B,
        vertices: Vec<u32>,
        cell_types: Vec<CellType>,
    ) -> UnstructuredGridPiece {
        UnstructuredGridPiece {
            points: points.into(),
            cells: Cells {
                cell_verts: VertexNumbers::Legacy {
                    num_cells: cell_types.len() as u32,
                    vertices,
                },
                types: cell_types,
            },
            data: Attributes::new(),
        }
    }
}

//! Basic implementation of a half-edge based triangle mesh
//!
//! See [`HalfEdgeTriMesh`] for more information.

use crate::mesh::{Mesh3d, TriMesh3d, TriMesh3dExt, VertexVertexConnectivity};
use crate::utils::{
    UnsafeSlice, exclusive_prefix_sum, par_compacted_indices, par_filter_indexed,
    par_filter_map_indices, par_for_each_range_mut, par_offsets_from_lengths,
};
use crate::{Real, profile};
use nalgebra::{Scalar, Vector3};
use rayon::prelude::*;
use std::ops::{Index, IndexMut};
use thiserror::Error as ThisError;

impl<R: Real> TriMesh3dExt<R> for HalfEdgeTriMesh<R> {
    fn tri_vertices(&self) -> &[Vector3<R>] {
        &self.vertices
    }
}

/// A half-edge in a [`HalfEdgeTriMesh`]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HalfEdge {
    /// Unique global index of this half-edge in the mesh
    pub idx: usize,
    /// Vertex this half-edge points to
    pub to: usize,
    /// Enclosed face of this half-edge loop (or `None` if boundary)
    pub face: Option<usize>,
    /// The next half-edge along the half-edge loop (or `None` if boundary)
    pub next: Option<usize>,
    /// Index of the half-edge going into the opposite direction
    pub opposite: usize,
}

impl HalfEdge {
    /// Returns whether the given half-edge is a boundary edge
    pub fn is_boundary(&self) -> bool {
        self.face.is_none()
    }
}

/// Marker for a missing index in a [`PackedHalfEdge`]
const NO_INDEX: u32 = u32::MAX;

// All indices of a mesh with the maximum number of elements are smaller than the marker
const _: () = assert!(crate::limits::MAX_HALF_EDGE_MESH_ELEMENTS < NO_INDEX as usize);

/// Converts an index of a vertex, triangle or half-edge to the compact representation, panics if the index is too large (see [`HalfEdgeTriMesh`])
#[inline(always)]
fn packed_index(i: usize) -> u32 {
    u32::try_from(i)
        .ok()
        .filter(|&i| i != NO_INDEX)
        .expect("half-edge mesh is too large: all vertex, triangle and half-edge indices have to be smaller than u32::MAX")
}

/// Compact storage of a [`HalfEdge`] in a [`HalfEdgeTriMesh`] (16 instead of 56 bytes, its index is implied by its position in the mesh)
#[derive(Copy, Clone, Debug)]
pub(crate) struct PackedHalfEdge {
    /// Vertex this half-edge points to
    to: u32,
    /// Enclosed face of this half-edge loop ([`NO_INDEX`] if boundary)
    face: u32,
    /// The next half-edge along the half-edge loop ([`NO_INDEX`] if boundary)
    next: u32,
    /// Index of the half-edge going into the opposite direction
    opposite: u32,
}

impl PackedHalfEdge {
    #[inline(always)]
    fn new(to: usize, face: Option<usize>, next: Option<usize>, opposite: usize) -> Self {
        Self {
            to: packed_index(to),
            face: face.map_or(NO_INDEX, packed_index),
            next: next.map_or(NO_INDEX, packed_index),
            opposite: packed_index(opposite),
        }
    }

    #[inline(always)]
    fn unpack(self, idx: usize) -> HalfEdge {
        let optional = |i: u32| (i != NO_INDEX).then_some(i as usize);
        HalfEdge {
            idx,
            to: self.to as usize,
            face: optional(self.face),
            next: optional(self.next),
            opposite: self.opposite as usize,
        }
    }
}

/// A half-edge based triangle mesh data structure
///
/// The main purpose of this data structure is to provide methods to perform consistent collapses of
/// half-edges for decimation procedures.
///
/// As [`splashsurf_lib`](crate) is focused on closed meshes, handling of holes is not specifically tested.
/// In particular, it is not directly possible to walk along a mesh boundary using the half-edges of
/// this implementation.
///
/// A [`HalfEdgeTriMesh`] can be easily constructed from a [`TriMesh3d`] using a [`From`](HalfEdgeTriMesh::from::<TriMesh3d>) implementation.
///
/// Note that affected vertex/face/half-edge indices become "invalid" after half-edge collapse is performed.
/// The corresponding data still exist (i.e. they can be retrieved from the mesh) but following these
/// indices amounts to following outdated connectivity.
/// Therefore, it should be checked if an index was marked as removed after a collapse using the
/// [`is_valid_vertex`](HalfEdgeTriMesh::is_valid_vertex)/[`is_valid_triangle`](HalfEdgeTriMesh::is_valid_triangle)/[`is_valid_half_edge`](HalfEdgeTriMesh::is_valid_half_edge)
/// methods.
///
/// Internally, the half-edges are stored in a compact representation with 32-bit indices. Therefore,
/// the number of vertices, triangles and half-edges of a mesh is limited to
/// [`MAX_HALF_EDGE_MESH_ELEMENTS`](crate::limits::MAX_HALF_EDGE_MESH_ELEMENTS) (about 4.29 billion)
/// each, i.e. a closed mesh can have at most about 1.43 billion triangles (three half-edges per
/// triangle). Constructing a half-edge mesh from a larger triangle mesh panics (see
/// [`check_half_edge_mesh`](crate::limits::check_half_edge_mesh) to check this beforehand).
#[derive(Clone, Debug, Default)]
pub struct HalfEdgeTriMesh<R: Scalar> {
    /// All vertices in the mesh
    pub vertices: Vec<Vector3<R>>,
    /// All triangles in the mesh
    pub triangles: Vec<[usize; 3]>,
    /// All half-edges in the mesh (use [`HalfEdgeTriMesh::half_edge_at`] to access them)
    half_edges: Vec<PackedHalfEdge>,
    /// Connectivity map of all vertices to their outgoing half-edges
    vertex_half_edge_map: VertexHalfEdgeMap,
    /// Reusable buffer for the half-edge collapse
    collapse_buffer: Vec<u32>,
    /// Set of all vertices marked for removal
    removed_vertices: IndexFlags,
    /// Set of all triangles marked for removal
    removed_triangles: IndexFlags,
    /// Set of all half edges marked for removal
    removed_half_edges: IndexFlags,
}

/// Lists of the outgoing half-edges of all vertices, stored in a single flat array
///
/// Each vertex has a slot (a range of the flat array) that holds its list. A list that outgrows its
/// slot is moved to a new slot at the end of the array (the old slot is not reused). This avoids a
/// separate allocation per vertex, which would be costly to create and to free for large meshes.
#[derive(Clone, Debug, Default, PartialEq)]
struct VertexHalfEdgeMap {
    /// Slot of each vertex
    slots: Vec<Slot>,
    /// Storage of all slots
    data: Vec<u32>,
}

/// Range of a list in the flat storage of a [`VertexHalfEdgeMap`]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct Slot {
    /// Start of the slot
    start: usize,
    /// Number of entries
    len: u32,
    /// Capacity of the slot
    cap: u32,
}

impl VertexHalfEdgeMap {
    /// Creates empty lists with slots of the given capacities
    fn with_capacities(capacities: &[usize]) -> Self {
        let mut slots = Vec::with_capacity(capacities.len());
        let mut start = 0;
        for &cap in capacities {
            slots.push(Slot {
                start,
                len: 0,
                cap: packed_index(cap),
            });
            start += cap;
        }
        Self {
            slots,
            data: vec![0; start],
        }
    }

    /// Returns the number of vertices
    fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns the list of the given vertex
    #[inline(always)]
    fn get(&self, v: usize) -> &[u32] {
        let slot = self.slots[v];
        &self.data[slot.start..slot.start + slot.len as usize]
    }

    /// Appends a half-edge to the list of the given vertex
    fn push(&mut self, v: usize, he: u32) {
        let slot = self.slots[v];
        if slot.len == slot.cap {
            self.relocate(v, (2 * slot.cap as usize).max(4));
        }
        let slot = &mut self.slots[v];
        self.data[slot.start + slot.len as usize] = he;
        slot.len += 1;
    }

    /// Moves the list of the given vertex to a new slot with the given capacity at the end of the storage
    fn relocate(&mut self, v: usize, cap: usize) {
        let slot = self.slots[v];
        let start = self.data.len();
        self.data
            .extend_from_within(slot.start..slot.start + slot.len as usize);
        self.data.resize(start + cap, 0);
        self.slots[v] = Slot {
            start,
            len: slot.len,
            cap: packed_index(cap),
        };
    }

    /// Replaces the list of the given vertex
    fn set(&mut self, v: usize, list: &[u32]) {
        if list.len() > self.slots[v].cap as usize {
            self.relocate(v, list.len());
        }
        let slot = &mut self.slots[v];
        self.data[slot.start..slot.start + list.len()].copy_from_slice(list);
        slot.len = list.len() as u32;
    }

    /// Removes all half-edges from the list of the given vertex that do not satisfy the predicate (keeps the order)
    fn retain(&mut self, v: usize, mut keep: impl FnMut(u32) -> bool) {
        let slot = &mut self.slots[v];
        let list = &mut self.data[slot.start..slot.start + slot.len as usize];
        let mut n = 0;
        for i in 0..list.len() {
            if keep(list[i]) {
                list[n] = list[i];
                n += 1;
            }
        }
        slot.len = n as u32;
    }

    /// Clears the list of the given vertex (keeps its slot)
    fn clear(&mut self, v: usize) {
        self.slots[v].len = 0;
    }

    /// Exchanges the slots (and the lists) of two vertices
    fn swap_slots(&mut self, a: usize, b: usize) {
        self.slots.swap(a, b);
    }

    /// Returns the lists of all vertices (for tests)
    #[cfg(test)]
    fn to_vec_vec(&self) -> Vec<Vec<usize>> {
        (0..self.len())
            .map(|v| self.get(v).iter().map(|&he| he as usize).collect())
            .collect()
    }
}

/// Set of indices stored as dense flags (much faster than a hash set for the dense index ranges of a mesh)
#[derive(Clone, Debug, Default)]
struct IndexFlags {
    flags: Vec<bool>,
}

impl IndexFlags {
    /// Inserts the given index into the set
    fn insert(&mut self, index: usize) {
        if index >= self.flags.len() {
            self.flags.resize(index + 1, false);
        }
        self.flags[index] = true;
    }

    /// Returns whether the given index is contained in the set
    fn contains(&self, index: &usize) -> bool {
        self.flags.get(*index).copied().unwrap_or(false)
    }

    /// Removes all indices from the set
    fn clear(&mut self) {
        self.flags.clear();
    }

    /// Ensures that the flags of all indices smaller than `n` are stored explicitly
    fn ensure_len(&mut self, n: usize) {
        if self.flags.len() < n {
            self.flags.resize(n, false);
        }
    }
}

/// Error indicating why a specific half-edge collapse is illegal
#[derive(Copy, Clone, Debug, Eq, PartialEq, ThisError)]
pub enum IllegalHalfEdgeCollapse {
    /// Trying to collapse an edge with boundary vertices at both ends
    #[error("trying to collapse an edge with boundary vertices at both ends")]
    BoundaryCollapse,
    /// Trying to collapse an edge with vertices that share incident vertices other than the vertices directly opposite to the edge
    #[error(
        "trying to collapse an edge with vertices that share incident vertices other than the vertices directly opposite to the edge"
    )]
    IntersectionOfOneRing,
    /// Trying to collapse an edge without faces
    #[error("trying to collapse an edge without faces")]
    FacelessEdge,
}

impl<R: Real> HalfEdgeTriMesh<R> {
    /// Converts this mesh into a simple triangle mesh and a vertex-vertex connectivity map
    pub fn into_parts(mut self, keep_vertices: bool) -> (TriMesh3d<R>, VertexVertexConnectivity) {
        profile!("into_parts");
        let vertex_connectivity = self.garbage_collection_for_trimesh(keep_vertices);
        let mesh = TriMesh3d {
            vertices: self.vertices,
            triangles: self.triangles,
        };
        (mesh, vertex_connectivity)
    }

    /// Returns the valence of a vertex (size of its one-ring)
    pub fn vertex_one_ring_len(&self, vertex: usize) -> usize {
        self.vertex_half_edge_map.get(vertex).len()
    }

    /// Returns the index of the `i`-th vertex from the one-ring of the given vertex
    pub fn vertex_one_ring_ith(&self, vertex: usize, i: usize) -> usize {
        self.half_edges[self.vertex_half_edge_map.get(vertex)[i] as usize].to as usize
    }

    /// Iterator over the one-ring vertex neighbors of the given vertex
    pub fn vertex_one_ring(&self, vertex: usize) -> impl Iterator<Item = usize> + '_ {
        self.vertex_half_edge_map
            .get(vertex)
            .iter()
            .map(|&he_i| self.half_edges[he_i as usize].to as usize)
    }

    /// Iterator over the outgoing half-edges of the given vertex
    pub fn outgoing_half_edges(&self, vertex: usize) -> impl Iterator<Item = HalfEdge> + '_ {
        self.vertex_half_edge_map
            .get(vertex)
            .iter()
            .map(|&he_i| self.half_edges[he_i as usize].unpack(he_i as usize))
    }

    /// Iterator over all incident faces of the given vertex
    pub fn incident_faces(&self, vertex: usize) -> impl Iterator<Item = usize> + '_ {
        self.outgoing_half_edges(vertex).filter_map(|he| he.face)
    }

    /// Returns the half-edge between the "from" and "to" vertex if it exists in the mesh
    pub fn half_edge(&self, from: usize, to: usize) -> Option<HalfEdge> {
        assert!(
            from < self.vertex_half_edge_map.len(),
            "vertex must be part of the mesh"
        );
        self.find_half_edge(from, to)
    }

    /// Returns whether the given half-edge or its opposite half-edge is a boundary edge
    pub fn is_boundary_edge(&self, half_edge: HalfEdge) -> bool {
        half_edge.is_boundary() || self.opposite(half_edge).is_boundary()
    }

    /// Returns whether the given vertex is a boundary vertex
    pub fn is_boundary_vertex(&self, vert_idx: usize) -> bool {
        assert!(
            vert_idx < self.vertex_half_edge_map.len(),
            "vertex must be part of the mesh"
        );
        self.vertex_half_edge_map
            .get(vert_idx)
            .iter()
            .any(|&he_idx| self.half_edges[he_idx as usize].face == NO_INDEX)
    }

    /// Returns whether the given triangle is valid (i.e. not marked as removed)
    pub fn is_valid_triangle(&self, triangle_idx: usize) -> bool {
        !self.removed_triangles.contains(&triangle_idx)
    }

    /// Returns whether the given vertex is valid (i.e. not marked as removed)
    pub fn is_valid_vertex(&self, vertex_idx: usize) -> bool {
        !self.removed_vertices.contains(&vertex_idx)
    }

    /// Returns whether the given vertex is valid (i.e. not marked as removed)
    pub fn is_valid_half_edge(&self, half_edge_idx: usize) -> bool {
        !self.removed_half_edges.contains(&half_edge_idx)
    }

    /// Returns the next half-edge in the loop of the given half-edge, panics if there is none
    pub fn next(&self, half_edge: HalfEdge) -> HalfEdge {
        let next = half_edge
            .next
            .expect("half edge must have a next reference");
        self.half_edge_at(next)
    }

    /// Returns the next half-edge in the loop of the given half-edge if it exists
    pub fn try_next(&self, half_edge: HalfEdge) -> Option<HalfEdge> {
        half_edge.next.map(|n| self.half_edge_at(n))
    }

    /// Returns the opposite half-edge of the given half-edge
    pub fn opposite(&self, half_edge: HalfEdge) -> HalfEdge {
        self.half_edge_at(half_edge.opposite)
    }

    /// Returns the half-edge with the given index
    #[inline(always)]
    pub fn half_edge_at(&self, idx: usize) -> HalfEdge {
        self.half_edges[idx].unpack(idx)
    }

    /// Returns an iterator over all half-edges of the mesh in index order
    ///
    /// Includes removed half-edges, use [`Self::is_valid_half_edge`] to skip them.
    pub fn half_edges(&self) -> impl ExactSizeIterator<Item = HalfEdge> + '_ {
        self.half_edges
            .iter()
            .enumerate()
            .map(|(idx, half_edge)| half_edge.unpack(idx))
    }

    /// Returns the number of half-edges in the mesh (including removed half-edges)
    pub fn num_half_edges(&self) -> usize {
        self.half_edges.len()
    }

    /// Checks if the collapse of the given half-edge is topologically legal
    pub fn is_collapse_ok(&self, half_edge: HalfEdge) -> Result<(), IllegalHalfEdgeCollapse> {
        self.check_collapse(half_edge)
    }

    /// Collapses the given half-edge if the collapse is topologically legal
    pub fn try_half_edge_collapse(
        &mut self,
        half_edge: HalfEdge,
    ) -> Result<(), IllegalHalfEdgeCollapse> {
        self.check_collapse(half_edge)?;
        self.collapse(half_edge);
        Ok(())
    }

    /// Collapses the given half-edge (without checking if the collapse is legal): the start vertex of the half-edge is merged into its target vertex
    pub fn half_edge_collapse(&mut self, half_edge: HalfEdge) {
        self.collapse(half_edge);
    }

    /// Computes the largest angle in radians by which a face normals rotates of triangles affect by the given half edge collapse, assumes that the given half edge is valid
    pub fn half_edge_collapse_max_normal_change(&self, half_edge: HalfEdge) -> R {
        let he = half_edge;
        let he_o = self.opposite(he);

        let v_to = he.to;
        let v_from = he_o.to;

        let mut max_normal_change_angle = R::zero();
        for face in self.incident_faces(v_from) {
            let tri_old = self.triangles[face];
            let tri_new = tri_old.map(|i| if i == v_from { v_to } else { i });

            // Skip faces that will be collapsed
            if tri_new.iter().copied().filter(|i| *i == v_to).count() > 1 {
                continue;
            }

            let new_area = self.tri_area_ijk::<R>(&tri_new);
            if new_area > R::default_epsilon() {
                let old_normal = self.tri_normal_ijk::<R>(&tri_old);
                let new_normal = self.tri_normal_ijk::<R>(&tri_new);

                let alpha = old_normal.dot(&new_normal).acos();
                max_normal_change_angle = max_normal_change_angle.max(alpha);
            }
        }

        max_normal_change_angle
    }

    /// Computes the largest ratio (`new/old`) of triangle aspect ratio of triangles affect by the given half edge collapse, assumes that the given half edge is valid
    pub fn half_edge_collapse_max_aspect_ratio_change(&self, half_edge: HalfEdge) -> R {
        let he = half_edge;
        let he_o = self.opposite(he);

        let v_to = he.to;
        let v_from = he_o.to;

        let mut max_aspect_ratio_change = R::one();
        for face in self.incident_faces(v_from) {
            let tri_old = self.triangles[face];
            let tri_new = tri_old.map(|i| if i == v_from { v_to } else { i });

            // Skip faces that will be collapsed
            if tri_new.iter().copied().filter(|i| *i == v_to).count() > 1 {
                continue;
            }

            let old_aspect_ratio = self.tri_aspect_ratio::<R>(&tri_old);
            let new_aspect_ratio = self.tri_aspect_ratio::<R>(&tri_new);

            max_aspect_ratio_change =
                max_aspect_ratio_change.max(new_aspect_ratio / old_aspect_ratio)
        }

        max_aspect_ratio_change
    }

    /// Clean mesh of deleted elements (vertices, faces) for conversion into a triangle mesh (does not clean-up half-edges and their references), returns the vertex-vertex connectivity of the remaining vertices
    fn garbage_collection_for_trimesh(&mut self, keep_vertices: bool) -> VertexVertexConnectivity {
        let is_kept_triangle = |i: usize| !self.removed_triangles.contains(&i);

        let vertex_connectivity = if !keep_vertices {
            let is_kept = |i: usize| !self.removed_vertices.contains(&i);
            let (new_vertex_indices, num_kept) =
                par_compacted_indices(self.vertices.len(), is_kept);

            // Filter vertices
            self.vertices = par_filter_indexed(&self.vertices, is_kept);
            assert_eq!(self.vertices.len(), num_kept);

            // Vertex-vertex connectivity of the remaining vertices with the new vertex indices
            let kept_vertices =
                par_filter_map_indices(self.vertex_half_edge_map.len(), is_kept, |v| v);
            let vertex_connectivity =
                self.flat_vertex_connectivity(&kept_vertices, |v| new_vertex_indices[v]);

            // Filter triangles and update their vertex indices
            self.triangles = par_filter_map_indices(self.triangles.len(), is_kept_triangle, |i| {
                self.triangles[i].map(|v| new_vertex_indices[v])
            });

            self.removed_vertices.clear();
            vertex_connectivity
        } else {
            self.triangles = par_filter_indexed(&self.triangles, is_kept_triangle);
            let all_vertices = (0..self.vertex_half_edge_map.len()).collect::<Vec<_>>();
            self.flat_vertex_connectivity(&all_vertices, |v| v)
        };

        self.removed_triangles.clear();
        vertex_connectivity
    }

    /// Returns the vertex-vertex connectivity of the given vertices (with vertex indices mapped by the given function)
    fn flat_vertex_connectivity(
        &self,
        vertices: &[usize],
        new_vertex_index: impl Fn(usize) -> usize + Sync,
    ) -> VertexVertexConnectivity {
        let vertex_map = &self.vertex_half_edge_map;
        let half_edges = &self.half_edges;

        // Offsets of the lists of the vertices
        let offsets = par_offsets_from_lengths(vertices.len(), |i| {
            vertex_map.slots[vertices[i]].len as usize
        });
        let n = offsets[vertices.len()];

        let mut neighbors = vec![0_u32; n];
        par_for_each_range_mut(&mut neighbors, &offsets, |i, out| {
            for (neighbor, &he) in out.iter_mut().zip(vertex_map.get(vertices[i])) {
                // Lossless: the new vertex indices are at most the old ones, which fit into `u32`
                // like all indices of the half-edge mesh
                *neighbor = new_vertex_index(half_edges[he as usize].to as usize) as u32;
            }
        });

        VertexVertexConnectivity::from_offsets_and_neighbors(offsets, neighbors)
    }
}

/// Element access of a half-edge mesh required by half-edge collapses
///
/// The half-edge collapse is implemented once (as default methods of this trait) for the mesh itself
/// ([`HalfEdgeTriMesh`]) and for views of a mesh that is modified concurrently in disjoint regions
/// ([`BlockCollapseView`]). A collapse of a half-edge between the vertices `v0` and `v1` only accesses
/// elements "owned" by the vertices of the closed one-rings of `v0` and `v1`: the vertices themselves,
/// their lists of outgoing half-edges, the outgoing half-edges (owned by their start vertex) and the
/// triangles incident to them.
pub(crate) trait CollapseAccess<R: Real> {
    /// Returns the half-edge with the given index in its compact representation
    fn packed_half_edge(&self, idx: usize) -> PackedHalfEdge;
    /// Sets the target vertex of a half-edge
    fn set_half_edge_to(&mut self, idx: usize, to: u32);
    /// Sets the opposite half-edge of a half-edge
    fn set_half_edge_opposite(&mut self, idx: usize, opposite: u32);
    /// Returns the outgoing half-edges of a vertex
    fn outgoing(&self, v: usize) -> &[u32];
    /// Returns the capacity of the slot of the outgoing half-edges of a vertex
    fn outgoing_capacity(&self, v: usize) -> usize;
    /// Exchanges the slots (and the lists) of the outgoing half-edges of two vertices
    fn swap_outgoing_slots(&mut self, a: usize, b: usize);
    /// Replaces the list of outgoing half-edges of a vertex (moves it to a new slot if necessary)
    fn set_outgoing(&mut self, v: usize, list: &[u32]);
    /// Removes all outgoing half-edges of a vertex that do not satisfy the predicate (keeps the order)
    fn retain_outgoing(&mut self, v: usize, keep: impl FnMut(u32) -> bool);
    /// Removes all outgoing half-edges of a vertex
    fn clear_outgoing(&mut self, v: usize);
    /// Returns a mutable reference to the vertex indices of a triangle
    fn triangle_mut(&mut self, f: usize) -> &mut [usize; 3];
    /// Returns whether a vertex was removed
    fn is_removed_vertex(&self, v: usize) -> bool;
    /// Marks a vertex as removed
    fn remove_vertex(&mut self, v: usize);
    /// Marks a triangle as removed
    fn remove_triangle(&mut self, f: usize);
    /// Marks a half-edge as removed
    fn remove_half_edge(&mut self, idx: usize);
    /// Takes the reusable buffer for the half-edge collapse
    fn take_collapse_buffer(&mut self) -> Vec<u32>;
    /// Returns the reusable buffer for the half-edge collapse
    fn put_collapse_buffer(&mut self, buffer: Vec<u32>);
    /// Returns the position of a vertex
    fn vertex(&self, v: usize) -> Vector3<R>;
    /// Sets the position of a vertex
    fn set_vertex(&mut self, v: usize, position: Vector3<R>);

    /// Replaces the vertex `v_from` by `v_to` in all triangles incident to `v_from`
    fn replace_vertex_in_incident_triangles(&mut self, v_from: usize, v_to: usize);

    /// Returns whether the given vertex is valid (i.e. not marked as removed)
    #[inline(always)]
    fn is_valid_vertex_(&self, v: usize) -> bool {
        !self.is_removed_vertex(v)
    }

    /// Iterator over the one-ring vertex neighbors of the given vertex
    #[inline(always)]
    fn one_ring(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.outgoing(v)
            .iter()
            .map(|&he| self.packed_half_edge(he as usize).to as usize)
    }

    /// Returns the half-edge with the given index
    #[inline(always)]
    fn half_edge_at_(&self, idx: usize) -> HalfEdge {
        self.packed_half_edge(idx).unpack(idx)
    }

    /// Returns the opposite half-edge of the given half-edge
    #[inline(always)]
    fn opposite_(&self, half_edge: HalfEdge) -> HalfEdge {
        self.half_edge_at_(half_edge.opposite)
    }

    /// Returns the next half-edge in the loop of the given half-edge, panics if there is none
    #[inline(always)]
    fn next_(&self, half_edge: HalfEdge) -> HalfEdge {
        let next = half_edge
            .next
            .expect("half edge must have a next reference");
        self.half_edge_at_(next)
    }

    /// Returns the next half-edge in the loop of the given half-edge if it exists
    #[inline(always)]
    fn try_next_(&self, half_edge: HalfEdge) -> Option<HalfEdge> {
        half_edge.next.map(|n| self.half_edge_at_(n))
    }

    /// Returns the half-edge between the "from" and "to" vertex if it exists in the mesh
    fn find_half_edge(&self, from: usize, to: usize) -> Option<HalfEdge> {
        for &he_idx in self.outgoing(from) {
            let he = self.packed_half_edge(he_idx as usize);
            if he.to as usize == to {
                return Some(he.unpack(he_idx as usize));
            }
        }
        None
    }

    /// Checks if the collapse of the given half-edge is topologically legal
    fn check_collapse(&self, half_edge: HalfEdge) -> Result<(), IllegalHalfEdgeCollapse> {
        // Based on PMP library:
        // https://github.com/pmp-library/pmp-library/blob/86099e4e274c310d23e8c46c4829f881242814d3/src/pmp/SurfaceMesh.cpp#L755

        let v0v1 = half_edge;
        let v1v0 = self.opposite_(v0v1);

        let v0 = v1v0.to; // From vertex
        let v1 = v0v1.to; // To vertex

        // Checks if edges to opposite vertex of half-edge are boundary edges and returns opposite vertex
        let check_opposite_vertex =
            |he: HalfEdge| -> Result<Option<usize>, IllegalHalfEdgeCollapse> {
                if !he.is_boundary() {
                    let h1 = self.next_(he);
                    let h2 = self.next_(h1);

                    if self.opposite_(h1).is_boundary() && self.opposite_(h2).is_boundary() {
                        return Err(IllegalHalfEdgeCollapse::BoundaryCollapse);
                    }

                    // Return the opposite vertex
                    Ok(Some(h1.to))
                } else {
                    Ok(None)
                }
            };

        // Notation:
        //   v_pos -> vertex opposite to the half-edge to collapse (v0v1)
        //   v_neg -> vertex opposite to the opposite half-edge to collapse (v1v0)
        let v_pos = check_opposite_vertex(v0v1)?;
        let v_neg = check_opposite_vertex(v1v0)?;

        if v_pos.is_none() || v_neg.is_none() {
            return Err(IllegalHalfEdgeCollapse::FacelessEdge);
        }

        // Test intersection of the one-rings of v0 and v1: a vertex `vv` of the one-ring of v0 is
        // connected to v1 if it is part of the one-ring of v1 (each half-edge has an opposite half-edge)
        let one_ring_v1 = self.outgoing(v1);
        for &he in self.outgoing(v0) {
            let vv = self.packed_half_edge(he as usize).to as usize;
            if vv != v1
                && Some(vv) != v_pos
                && Some(vv) != v_neg
                && one_ring_v1
                    .iter()
                    .any(|&he_v1| self.packed_half_edge(he_v1 as usize).to as usize == vv)
            {
                return Err(IllegalHalfEdgeCollapse::IntersectionOfOneRing);
            }
        }

        Ok(())
    }

    /// Collapses the given half-edge (without checking if the collapse is legal)
    fn collapse(&mut self, half_edge: HalfEdge) {
        let he = half_edge;
        let he_o = self.opposite_(he);

        let v_from = he_o.to;
        let v_to = he.to;

        // TODO: Support collapse of boundary edges

        let he_n = self
            .try_next_(he)
            .expect("encountered boundary (missing opposite vertex)");
        let he_nn = self.next_(he_n);

        let he_on = self
            .try_next_(he_o)
            .expect("encountered boundary (missing opposite vertex)");
        let he_onn = self.next_(he_on);

        // Vertices opposite to the edge to collapse
        let v_pos = he_n.to;
        let v_neg = he_on.to;

        // Mark faces and vertex for removal
        {
            if let Some(f) = he.face {
                self.remove_triangle(f);
            }
            if let Some(f) = he_o.face {
                self.remove_triangle(f);
            }
            self.remove_vertex(v_from);
        }

        // Collect half-edges to delete (inside collapsed triangles)
        self.remove_half_edge(he.idx);
        self.remove_half_edge(he_n.idx);
        self.remove_half_edge(he_nn.idx);
        self.remove_half_edge(he_o.idx);
        self.remove_half_edge(he_on.idx);
        self.remove_half_edge(he_onn.idx);

        // Handle case of two opposite but coincident faces
        if v_pos == v_neg {
            // Faces were already marked for removal above
            // Half-edges were already marked for removal above

            // Mark other vertices of triangles for removal
            self.remove_vertex(v_to);
            self.remove_vertex(v_pos);
            // Clear all connectivity of removed vertices
            self.clear_outgoing(v_from);
            self.clear_outgoing(v_to);
            self.clear_outgoing(v_pos);

            return;
        }

        // Update the faces referencing the removed vertex
        self.replace_vertex_in_incident_triangles(v_from, v_to);

        // Update the half-edges around the collapsed triangles (they become opposites)
        // Note: the casts below are lossless as all indices originate from the compact representation
        {
            let he_no = self.opposite_(he_n);
            let he_nno = self.opposite_(he_nn);

            self.set_half_edge_opposite(he_no.idx, he_nno.idx as u32);
            self.set_half_edge_opposite(he_nno.idx, he_no.idx as u32);

            let he_ono = self.opposite_(he_on);
            let he_onno = self.opposite_(he_onn);

            self.set_half_edge_opposite(he_ono.idx, he_onno.idx as u32);
            self.set_half_edge_opposite(he_onno.idx, he_ono.idx as u32);
        }

        // New connectivity of the target vertex: its half-edges without the collapsed half-edges,
        // followed by the half-edges of the collapsed vertex (without the collapsed half-edges)
        let mut conn_to = self.take_collapse_buffer();
        conn_to.clear();
        let (he_idx, he_n_idx, he_o_idx, he_on_idx) = (
            he.idx as u32,
            he_n.idx as u32,
            he_o.idx as u32,
            he_on.idx as u32,
        );
        conn_to.extend(
            self.outgoing(v_to)
                .iter()
                .copied()
                .filter(|&he_i| he_i != he_n_idx && he_i != he_o_idx),
        );
        conn_to.extend(
            self.outgoing(v_from)
                .iter()
                .copied()
                .filter(|&he_i| he_i != he_idx && he_i != he_on_idx),
        );
        // Update the targets of half-edges pointing to collapsed vertex
        for &he_i in &conn_to {
            let opp_idx = self.packed_half_edge(he_i as usize).opposite as usize;
            if self.packed_half_edge(opp_idx).to as usize == v_from {
                self.set_half_edge_to(opp_idx, v_to as u32);
            }
        }
        // Store the new connectivity of the target vertex, if it does not fit into its slot but into the
        // slot of the collapsed vertex, the two vertices exchange their slots
        if conn_to.len() > self.outgoing_capacity(v_to)
            && conn_to.len() <= self.outgoing_capacity(v_from)
        {
            self.swap_outgoing_slots(v_to, v_from);
        }
        self.set_outgoing(v_to, &conn_to);
        self.put_collapse_buffer(conn_to);
        // Clear all connectivity of the collapsed vertex
        self.clear_outgoing(v_from);

        // Remove collapsed half-edges from connectivity of vertices opposite to collapsed edge
        let (he_nn_idx, he_onn_idx) = (he_nn.idx as u32, he_onn.idx as u32);
        self.retain_outgoing(v_pos, |he_i| he_i != he_nn_idx);
        self.retain_outgoing(v_neg, |he_i| he_i != he_onn_idx);
    }
}

impl<R: Real> CollapseAccess<R> for HalfEdgeTriMesh<R> {
    #[inline(always)]
    fn packed_half_edge(&self, idx: usize) -> PackedHalfEdge {
        self.half_edges[idx]
    }
    #[inline(always)]
    fn set_half_edge_to(&mut self, idx: usize, to: u32) {
        self.half_edges[idx].to = to;
    }
    #[inline(always)]
    fn set_half_edge_opposite(&mut self, idx: usize, opposite: u32) {
        self.half_edges[idx].opposite = opposite;
    }
    #[inline(always)]
    fn outgoing(&self, v: usize) -> &[u32] {
        self.vertex_half_edge_map.get(v)
    }
    #[inline(always)]
    fn outgoing_capacity(&self, v: usize) -> usize {
        self.vertex_half_edge_map.slots[v].cap as usize
    }
    #[inline(always)]
    fn swap_outgoing_slots(&mut self, a: usize, b: usize) {
        self.vertex_half_edge_map.swap_slots(a, b);
    }
    #[inline(always)]
    fn set_outgoing(&mut self, v: usize, list: &[u32]) {
        self.vertex_half_edge_map.set(v, list);
    }
    #[inline(always)]
    fn retain_outgoing(&mut self, v: usize, keep: impl FnMut(u32) -> bool) {
        self.vertex_half_edge_map.retain(v, keep);
    }
    #[inline(always)]
    fn clear_outgoing(&mut self, v: usize) {
        self.vertex_half_edge_map.clear(v);
    }
    #[inline(always)]
    fn triangle_mut(&mut self, f: usize) -> &mut [usize; 3] {
        &mut self.triangles[f]
    }
    #[inline(always)]
    fn is_removed_vertex(&self, v: usize) -> bool {
        self.removed_vertices.contains(&v)
    }
    #[inline(always)]
    fn remove_vertex(&mut self, v: usize) {
        self.removed_vertices.insert(v);
    }
    #[inline(always)]
    fn remove_triangle(&mut self, f: usize) {
        self.removed_triangles.insert(f);
    }
    #[inline(always)]
    fn remove_half_edge(&mut self, idx: usize) {
        self.removed_half_edges.insert(idx);
    }
    #[inline(always)]
    fn take_collapse_buffer(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.collapse_buffer)
    }
    #[inline(always)]
    fn put_collapse_buffer(&mut self, buffer: Vec<u32>) {
        self.collapse_buffer = buffer;
    }
    #[inline(always)]
    fn vertex(&self, v: usize) -> Vector3<R> {
        self.vertices[v]
    }
    #[inline(always)]
    fn set_vertex(&mut self, v: usize, position: Vector3<R>) {
        self.vertices[v] = position;
    }
    #[inline(always)]
    fn replace_vertex_in_incident_triangles(&mut self, v_from: usize, v_to: usize) {
        for &he_idx in self.vertex_half_edge_map.get(v_from) {
            if let Some(f) = self.half_edges[he_idx as usize]
                .unpack(he_idx as usize)
                .face
            {
                self.triangles[f].iter_mut().for_each(|i| {
                    if *i == v_from {
                        *i = v_to;
                    }
                })
            }
        }
    }
}

/// Flag of [`Slot::start`] marking slots in the local storage of a [`BlockCollapseView`]
const LOCAL_SLOT_FLAG: usize = 1 << (usize::BITS - 1);

/// Shared mutable access to all elements of a [`HalfEdgeTriMesh`] for concurrent collapses in disjoint regions
struct SharedCollapseState<'a, R: Real> {
    vertices: UnsafeSlice<'a, Vector3<R>>,
    triangles: UnsafeSlice<'a, [usize; 3]>,
    half_edges: UnsafeSlice<'a, PackedHalfEdge>,
    slots: UnsafeSlice<'a, Slot>,
    data: UnsafeSlice<'a, u32>,
    removed_vertices: UnsafeSlice<'a, bool>,
    removed_triangles: UnsafeSlice<'a, bool>,
    removed_half_edges: UnsafeSlice<'a, bool>,
}

/// View of a [`HalfEdgeTriMesh`] for collapses in one region of the mesh, while other threads perform collapses in other regions
///
/// The view gives unsynchronized access to all elements of the mesh. Its user has to ensure that the
/// collapses performed through different views running at the same time only access elements
/// "owned" by disjoint sets of vertices (see [`CollapseAccess`]). Lists of outgoing half-edges that
/// outgrow their slots are moved to a storage local to the view, which is appended to the flat
/// storage of the mesh after all views are finished.
pub(crate) struct BlockCollapseView<'s, 'a, R: Real> {
    shared: &'s SharedCollapseState<'a, R>,
    /// Storage of the slots that were created by this view
    local: Vec<u32>,
    /// Vertices whose slots may point to the local storage
    local_slot_vertices: Vec<u32>,
    collapse_buffer: Vec<u32>,
}

impl<R: Real> BlockCollapseView<'_, '_, R> {
    #[inline(always)]
    fn slot(&self, v: usize) -> Slot {
        assert!(v < self.shared.slots.len());
        // SAFETY: in bounds, the caller of `parallel_collapses` ensures that the vertex is only accessed by this view
        unsafe { *self.shared.slots.get_unchecked(v) }
    }

    #[inline(always)]
    fn slot_mut(&mut self, v: usize) -> &mut Slot {
        assert!(v < self.shared.slots.len());
        // SAFETY: as above, `&mut self` ensures that this view holds no other reference to the slot
        unsafe { self.shared.slots.get_mut_unchecked(v) }
    }

    #[inline(always)]
    fn list_mut(&mut self, slot: Slot) -> &mut [u32] {
        if slot.start & LOCAL_SLOT_FLAG != 0 {
            let start = slot.start & !LOCAL_SLOT_FLAG;
            &mut self.local[start..start + slot.len as usize]
        } else {
            assert!(
                slot.len <= slot.cap && slot.start + slot.cap as usize <= self.shared.data.len()
            );
            // SAFETY: in bounds, the slots of different vertices do not overlap and the vertex is only accessed by this view
            unsafe {
                self.shared
                    .data
                    .slice_mut_unchecked(slot.start, slot.len as usize)
            }
        }
    }
}

impl<R: Real> CollapseAccess<R> for BlockCollapseView<'_, '_, R> {
    // Note: all accesses are bounds checked, the safety argument for the shared access to the elements
    // is the disjointness of the regions processed by concurrent views (see `parallel_collapses`)

    #[inline(always)]
    fn packed_half_edge(&self, idx: usize) -> PackedHalfEdge {
        assert!(idx < self.shared.half_edges.len());
        unsafe { *self.shared.half_edges.get_unchecked(idx) }
    }
    #[inline(always)]
    fn set_half_edge_to(&mut self, idx: usize, to: u32) {
        assert!(idx < self.shared.half_edges.len());
        unsafe { self.shared.half_edges.get_mut_unchecked(idx).to = to }
    }
    #[inline(always)]
    fn set_half_edge_opposite(&mut self, idx: usize, opposite: u32) {
        assert!(idx < self.shared.half_edges.len());
        unsafe { self.shared.half_edges.get_mut_unchecked(idx).opposite = opposite }
    }
    #[inline(always)]
    fn outgoing(&self, v: usize) -> &[u32] {
        let slot = self.slot(v);
        if slot.start & LOCAL_SLOT_FLAG != 0 {
            let start = slot.start & !LOCAL_SLOT_FLAG;
            &self.local[start..start + slot.len as usize]
        } else {
            assert!(
                slot.len <= slot.cap && slot.start + slot.cap as usize <= self.shared.data.len()
            );
            // SAFETY: as in `list_mut`
            unsafe {
                self.shared
                    .data
                    .slice_unchecked(slot.start, slot.len as usize)
            }
        }
    }
    #[inline(always)]
    fn outgoing_capacity(&self, v: usize) -> usize {
        self.slot(v).cap as usize
    }
    #[inline(always)]
    fn swap_outgoing_slots(&mut self, a: usize, b: usize) {
        let (slot_a, slot_b) = (self.slot(a), self.slot(b));
        *self.slot_mut(a) = slot_b;
        *self.slot_mut(b) = slot_a;
        if (slot_a.start | slot_b.start) & LOCAL_SLOT_FLAG != 0 {
            self.local_slot_vertices.push(a as u32);
            self.local_slot_vertices.push(b as u32);
        }
    }
    #[inline(always)]
    fn set_outgoing(&mut self, v: usize, list: &[u32]) {
        let slot = self.slot(v);
        if list.len() > slot.cap as usize {
            // Move the list to a new slot in the local storage
            let start = self.local.len();
            self.local.extend_from_slice(list);
            *self.slot_mut(v) = Slot {
                start: start | LOCAL_SLOT_FLAG,
                len: list.len() as u32,
                cap: packed_index(list.len()),
            };
            self.local_slot_vertices.push(v as u32);
        } else {
            let slot = Slot {
                len: list.len() as u32,
                ..slot
            };
            self.list_mut(slot).copy_from_slice(list);
            self.slot_mut(v).len = slot.len;
        }
    }
    #[inline(always)]
    fn retain_outgoing(&mut self, v: usize, mut keep: impl FnMut(u32) -> bool) {
        let slot = self.slot(v);
        let list = self.list_mut(slot);
        let mut n = 0;
        for i in 0..list.len() {
            if keep(list[i]) {
                list[n] = list[i];
                n += 1;
            }
        }
        self.slot_mut(v).len = n as u32;
    }
    #[inline(always)]
    fn clear_outgoing(&mut self, v: usize) {
        self.slot_mut(v).len = 0;
    }
    #[inline(always)]
    fn triangle_mut(&mut self, f: usize) -> &mut [usize; 3] {
        assert!(f < self.shared.triangles.len());
        unsafe { self.shared.triangles.get_mut_unchecked(f) }
    }
    #[inline(always)]
    fn is_removed_vertex(&self, v: usize) -> bool {
        assert!(v < self.shared.removed_vertices.len());
        unsafe { *self.shared.removed_vertices.get_unchecked(v) }
    }
    #[inline(always)]
    fn remove_vertex(&mut self, v: usize) {
        assert!(v < self.shared.removed_vertices.len());
        unsafe { *self.shared.removed_vertices.get_mut_unchecked(v) = true }
    }
    #[inline(always)]
    fn remove_triangle(&mut self, f: usize) {
        assert!(f < self.shared.removed_triangles.len());
        unsafe { *self.shared.removed_triangles.get_mut_unchecked(f) = true }
    }
    #[inline(always)]
    fn remove_half_edge(&mut self, idx: usize) {
        assert!(idx < self.shared.removed_half_edges.len());
        unsafe { *self.shared.removed_half_edges.get_mut_unchecked(idx) = true }
    }
    #[inline(always)]
    fn take_collapse_buffer(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.collapse_buffer)
    }
    #[inline(always)]
    fn put_collapse_buffer(&mut self, buffer: Vec<u32>) {
        self.collapse_buffer = buffer;
    }
    #[inline(always)]
    fn vertex(&self, v: usize) -> Vector3<R> {
        assert!(v < self.shared.vertices.len());
        unsafe { *self.shared.vertices.get_unchecked(v) }
    }
    #[inline(always)]
    fn set_vertex(&mut self, v: usize, position: Vector3<R>) {
        assert!(v < self.shared.vertices.len());
        unsafe { *self.shared.vertices.get_mut_unchecked(v) = position }
    }
    #[inline(always)]
    fn replace_vertex_in_incident_triangles(&mut self, v_from: usize, v_to: usize) {
        for i in 0..self.outgoing(v_from).len() {
            let he_idx = self.outgoing(v_from)[i];
            if let Some(f) = self.half_edge_at_(he_idx as usize).face {
                self.triangle_mut(f).iter_mut().for_each(|i| {
                    if *i == v_from {
                        *i = v_to;
                    }
                })
            }
        }
    }
}

/// Additional per vertex data of a mesh for concurrent collapses in disjoint regions (see [`BlockCollapseView`])
///
/// The data of a vertex is owned by the vertex: it may only be accessed by the view of the region that
/// owns the vertex. All accesses are bounds checked.
pub(crate) struct BlockVertexData<'s, 'a, D> {
    data: &'s UnsafeSlice<'a, D>,
}

impl<D> Index<usize> for BlockVertexData<'_, '_, D> {
    type Output = D;
    #[inline(always)]
    fn index(&self, v: usize) -> &D {
        assert!(v < self.data.len());
        // SAFETY: in bounds, the caller of `parallel_collapses` ensures that the vertex is only accessed by this view
        unsafe { self.data.get_unchecked(v) }
    }
}

impl<D> IndexMut<usize> for BlockVertexData<'_, '_, D> {
    #[inline(always)]
    fn index_mut(&mut self, v: usize) -> &mut D {
        assert!(v < self.data.len());
        // SAFETY: as above, `&mut self` ensures that this view holds no other reference to the data
        unsafe { self.data.get_mut_unchecked(v) }
    }
}

impl<R: Real> HalfEdgeTriMesh<R> {
    /// Performs collapses concurrently in disjoint regions of the mesh, returns the results of all regions (in the given order)
    ///
    /// For every region, `f` is called with a [`BlockCollapseView`] of the mesh and a view of the
    /// additional per vertex data `vertex_data`, possibly at the same time as for other regions. The
    /// function may read and modify the mesh and the per vertex data through the views. The result is
    /// deterministic if `f` is deterministic and if each call only accesses elements of the mesh and per
    /// vertex data that are owned by vertices of a vertex set that is disjoint to the vertex sets of all
    /// other calls. A half-edge is owned by its start vertex and a triangle by its vertices.
    ///
    /// # Safety
    /// Accessing elements of the mesh or per vertex data that are owned by vertices of another region is a
    /// data race and therefore undefined behavior. The collapse methods of [`CollapseAccess`] access the
    /// elements owned by the closed one-rings of the two vertices of the collapsed half-edge.
    ///
    /// # Panics
    /// Panics if the length of `vertex_data` is not the number of vertices of the mesh.
    pub(crate) unsafe fn parallel_collapses<T: Send, B: Sync, D: Send + Sync>(
        &mut self,
        vertex_data: &mut [D],
        regions: &[B],
        f: impl Fn(&B, &mut BlockCollapseView<R>, &mut BlockVertexData<D>) -> T + Sync,
    ) -> Vec<T> {
        assert_eq!(
            vertex_data.len(),
            self.vertices.len(),
            "there has to be one per vertex data entry per vertex"
        );
        let vertex_data = UnsafeSlice::new(vertex_data);

        self.removed_vertices.ensure_len(self.vertices.len());
        self.removed_triangles.ensure_len(self.triangles.len());
        self.removed_half_edges.ensure_len(self.half_edges.len());

        let results: Vec<(T, Vec<u32>, Vec<u32>)> = {
            let shared = SharedCollapseState {
                vertices: UnsafeSlice::new(&mut self.vertices),
                triangles: UnsafeSlice::new(&mut self.triangles),
                half_edges: UnsafeSlice::new(&mut self.half_edges),
                slots: UnsafeSlice::new(&mut self.vertex_half_edge_map.slots),
                data: UnsafeSlice::new(&mut self.vertex_half_edge_map.data),
                removed_vertices: UnsafeSlice::new(&mut self.removed_vertices.flags),
                removed_triangles: UnsafeSlice::new(&mut self.removed_triangles.flags),
                removed_half_edges: UnsafeSlice::new(&mut self.removed_half_edges.flags),
            };

            regions
                .par_iter()
                .map(|region| {
                    let mut view = BlockCollapseView {
                        shared: &shared,
                        local: Vec::new(),
                        local_slot_vertices: Vec::new(),
                        collapse_buffer: Vec::new(),
                    };
                    let mut vertex_data = BlockVertexData { data: &vertex_data };
                    let result = f(region, &mut view, &mut vertex_data);
                    (result, view.local, view.local_slot_vertices)
                })
                .collect()
        };

        // Append the local storages of the views to the flat storage and update their slots
        let map = &mut self.vertex_half_edge_map;
        results
            .into_iter()
            .map(|(result, local, local_slot_vertices)| {
                if !local.is_empty() {
                    let offset = map.data.len();
                    map.data.extend_from_slice(&local);
                    for v in local_slot_vertices {
                        let slot = &mut map.slots[v as usize];
                        if slot.start & LOCAL_SLOT_FLAG != 0 {
                            slot.start = offset + (slot.start & !LOCAL_SLOT_FLAG);
                        }
                    }
                }
                result
            })
            .collect()
    }
}

impl<R: Real> From<TriMesh3d<R>> for HalfEdgeTriMesh<R> {
    fn from(mesh: TriMesh3d<R>) -> Self {
        profile!("construct_half_edge_mesh");

        // Fail early with a clear message if the mesh is too large for the compact indices
        if let Err(err) =
            crate::limits::check_half_edge_mesh(mesh.vertices.len(), mesh.triangles.len())
        {
            panic!("{err}");
        }

        // Closed, manifold meshes (e.g. from marching cubes) can be constructed in parallel
        if let Some((half_edges, vertex_half_edge_map)) =
            closed_mesh_half_edges_parallel(mesh.vertices.len(), &mesh.triangles)
        {
            return HalfEdgeTriMesh {
                vertices: mesh.vertices,
                triangles: mesh.triangles,
                half_edges,
                vertex_half_edge_map,
                ..Default::default()
            };
        }

        half_edge_mesh_sequential(mesh)
    }
}

/// Constructs a half-edge mesh from a triangle mesh by sequentially iterating over all triangles
fn half_edge_mesh_sequential<R: Real>(mesh: TriMesh3d<R>) -> HalfEdgeTriMesh<R> {
    let mut he_mesh = HalfEdgeTriMesh::default();

    // Pre-allocate the connectivity of each vertex: a vertex has one outgoing half-edge per
    // incident triangle (plus one more on boundaries/non-manifold configurations in rare cases)
    {
        let mut incident_triangles = vec![0_usize; mesh.vertices().len()];
        for tri in mesh.triangles.iter() {
            for &v in tri {
                incident_triangles[v] += 1;
            }
        }
        incident_triangles.iter_mut().for_each(|n| *n += 1);
        he_mesh.vertex_half_edge_map = VertexHalfEdgeMap::with_capacities(&incident_triangles);
    }
    // Each triangle creates at most three new pairs of half-edges, for closed meshes it is
    // exactly 1.5 pairs on average
    he_mesh.half_edges.reserve(3 * mesh.triangles.len() + 6);
    he_mesh.vertices = mesh.vertices;

    for (tri_idx, tri) in mesh.triangles.iter().copied().enumerate() {
        // Storage for inner half-edge indices
        let mut tri_hes = [0, 0, 0];

        // Loop over inner-half edges
        for i in 0..3 {
            let from = tri[i];
            let to = tri[(i + 1) % 3];

            // Check if half-edge exists already
            if let Some(he) = he_mesh.half_edge(from, to) {
                // Store the current half-edge for later use
                tri_hes[i] = he.idx;
                // Update the face of the half-edge
                he_mesh.half_edges[he.idx].face = packed_index(tri_idx);
            } else {
                let he_idx = he_mesh.half_edges.len();
                // Inner (counter-clockwise) edge
                let he_ccw = HalfEdge {
                    idx: he_idx,
                    to,
                    face: Some(tri_idx),
                    next: None,
                    opposite: he_idx + 1,
                };
                // Outer (counter-clockwise) edge
                let he_cw = HalfEdge {
                    idx: he_idx + 1,
                    to: from,
                    face: None,
                    next: None,
                    opposite: he_idx,
                };
                tri_hes[i] = he_idx;

                // Store half-edges
                he_mesh.half_edges.push(PackedHalfEdge::new(
                    to,
                    he_ccw.face,
                    None,
                    he_ccw.opposite,
                ));
                he_mesh
                    .half_edges
                    .push(PackedHalfEdge::new(from, None, None, he_cw.opposite));
                // Update vertex connectivity
                he_mesh
                    .vertex_half_edge_map
                    .push(from, packed_index(he_idx));
                he_mesh
                    .vertex_half_edge_map
                    .push(to, packed_index(he_idx + 1));
            }
        }

        // Update inner half-edge next pointers
        for i in 0..3 {
            let j = (i + 1) % 3;
            he_mesh.half_edges[tri_hes[i]].next = packed_index(tri_hes[j]);
        }
    }

    he_mesh.triangles = mesh.triangles;
    he_mesh
}

/// Constructs the half-edges and the vertex connectivity of a closed, manifold triangle mesh in parallel
///
/// The result is identical to the sequential construction in [`HalfEdgeTriMesh::from`]: the pair of
/// half-edges of each edge is created at the first occurrence of the edge when iterating over the
/// triangles (and their edges) in order. Each vertex lists its outgoing half-edges in the order of
/// their creation.
///
/// Returns `None` if the mesh is not closed and manifold (i.e. if not every directed edge has exactly
/// one opposite directed edge) or if it contains degenerate triangles. In this case, the sequential
/// construction has to be used.
fn closed_mesh_half_edges_parallel(
    num_vertices: usize,
    triangles: &[[usize; 3]],
) -> Option<(Vec<PackedHalfEdge>, VertexHalfEdgeMap)> {
    use std::sync::atomic::{AtomicU32, Ordering};

    // Directed edges are identified by `k = 3 * triangle + i` for the edge from local vertex `i` to `i + 1`
    let num_edges = 3 * triangles.len();
    // All indices have to fit into the compact representation (the casts to `u32` below are lossless),
    // larger meshes are handled (i.e. rejected) by the sequential construction
    if num_edges == 0 || num_edges >= NO_INDEX as usize || num_vertices >= NO_INDEX as usize {
        return None;
    }
    let edge_from = |k: usize| triangles[k / 3][k % 3];
    let edge_to = |k: usize| triangles[k / 3][(k % 3 + 1) % 3];
    let next_edge = |k: usize| 3 * (k / 3) + (k % 3 + 1) % 3;

    // The directed edges (and vertices) are processed in chunks of this size
    const CHUNK_SIZE: usize = 1 << 16;

    // Sort the directed edges into buckets by their start vertex
    let (bucket_start, bucket_to, bucket_edge) = {
        profile!("sort edges by vertex");
        // Number of directed edges starting at each vertex
        let counts = (0..num_vertices)
            .into_par_iter()
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>();
        let degenerate = triangles.par_iter().any(|tri| {
            for &v in tri {
                counts[v].fetch_add(1, Ordering::Relaxed);
            }
            tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]
        });
        if degenerate {
            return None;
        }

        // Start of the bucket of each vertex (exclusive prefix sum of the counts in parallel chunks),
        // the counters are reused as cursors to fill the buckets
        let chunk_sums = counts
            .par_chunks(CHUNK_SIZE)
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|c| c.load(Ordering::Relaxed) as usize)
                    .sum::<usize>()
            })
            .collect::<Vec<_>>();
        let chunk_offsets = exclusive_prefix_sum(&chunk_sums);
        let mut bucket_start = vec![0; num_vertices + 1];
        bucket_start[..num_vertices]
            .par_chunks_mut(CHUNK_SIZE)
            .zip(counts.par_chunks(CHUNK_SIZE))
            .zip(chunk_offsets.par_iter())
            .for_each(|((starts, counts), &offset)| {
                let mut start = offset;
                for (s, c) in starts.iter_mut().zip(counts) {
                    *s = start;
                    start += c.load(Ordering::Relaxed) as usize;
                    c.store(*s as u32, Ordering::Relaxed);
                }
            });
        bucket_start[num_vertices] = num_edges;

        // The buckets store the end vertices and the indices of the directed edges (in separate arrays,
        // the search for opposite edges mostly reads the end vertices)
        let mut bucket_to = vec![0_u32; num_edges];
        let mut bucket_edge = vec![0_u32; num_edges];
        {
            let bucket_to = UnsafeSlice::new(&mut bucket_to);
            let bucket_edge = UnsafeSlice::new(&mut bucket_edge);
            (0..num_edges).into_par_iter().for_each(|k| {
                let from = edge_from(k);
                let pos = counts[from].fetch_add(1, Ordering::Relaxed) as usize;
                assert!(pos < bucket_start[from + 1]);
                // SAFETY: the cursor of `from` starts at `bucket_start[from]` and only grows, so it hands
                // out every position of the bucket of `from` at most once (checked above). The buckets
                // of the vertices are disjoint and in bounds of the arrays.
                unsafe {
                    *bucket_to.get_mut_unchecked(pos) = edge_to(k) as u32;
                    *bucket_edge.get_mut_unchecked(pos) = k as u32;
                }
            });
        }
        (bucket_start, bucket_to, bucket_edge)
    };

    // Find the opposite directed edge of every directed edge. The pair of half-edges of an edge is
    // created by the first of its two directed edges (in the order of the triangles), the first edges
    // of each chunk are numbered consecutively (the numbering is completed by the chunk offsets below).
    let mut opposite_edge = vec![0_u32; num_edges];
    let mut pair_in_chunk = vec![0_u32; num_edges];
    let chunk_counts = {
        profile!("find opposite edges");
        opposite_edge
            .par_chunks_mut(CHUNK_SIZE)
            .zip(pair_in_chunk.par_chunks_mut(CHUNK_SIZE))
            .enumerate()
            .map(|(chunk, (opposites, pairs))| {
                let mut count = 0_u32;
                for (j, (opposite, pair)) in opposites.iter_mut().zip(pairs).enumerate() {
                    let k = chunk * CHUNK_SIZE + j;
                    let (from, to) = (edge_from(k), edge_to(k));
                    // Every directed edge needs exactly one opposite directed edge. This also rules out
                    // duplicate directed edges: the opposite of a duplicate edge would have two opposites.
                    let bucket = bucket_start[to]..bucket_start[to + 1];
                    let mut num_opposite = 0;
                    for (i, &o_to) in bucket.clone().zip(&bucket_to[bucket]) {
                        if o_to as usize == from {
                            *opposite = bucket_edge[i];
                            num_opposite += 1;
                        }
                    }
                    if num_opposite != 1 {
                        return None;
                    }
                    if k < *opposite as usize {
                        *pair = count;
                        count += 1;
                    }
                }
                Some(count as usize)
            })
            .collect::<Option<Vec<_>>>()?
    };
    let chunk_offsets = exclusive_prefix_sum(&chunk_counts);
    let num_pairs = chunk_offsets.last().unwrap() + chunk_counts.last().unwrap();

    // Index of the half-edge of every directed edge (computed in place of the numbering of the pairs):
    // the first directed edge of an edge corresponds to the first half-edge of its pair, the other
    // directed edge to the second half-edge of the pair
    let is_first = |k: usize| k < opposite_edge[k] as usize;
    let half_edge_of_edge = {
        profile!("number half-edges");
        let mut half_edge_of_edge = pair_in_chunk;
        half_edge_of_edge
            .par_chunks_mut(CHUNK_SIZE)
            .zip(chunk_offsets.par_iter())
            .enumerate()
            .for_each(|(chunk, (half_edges, &offset))| {
                for (j, he) in half_edges.iter_mut().enumerate() {
                    if is_first(chunk * CHUNK_SIZE + j) {
                        *he = 2 * (offset as u32 + *he);
                    }
                }
            });
        {
            let half_edges = UnsafeSlice::new(&mut half_edge_of_edge);
            (0..num_edges).into_par_iter().for_each(|k| {
                if !is_first(k) {
                    let o = opposite_edge[k] as usize;
                    // `o` is a first directed edge (`o < k`) whose opposite is `k`
                    assert!(o < k && opposite_edge[o] as usize == k);
                    // SAFETY: only the entries of the other directed edges are written and only the
                    // entries of the first directed edges are read (checked above), the indices are in
                    // bounds (`o < k < num_edges`)
                    unsafe {
                        *half_edges.get_mut_unchecked(k) = *half_edges.get_unchecked(o) + 1;
                    }
                }
            });
        }
        half_edge_of_edge
    };

    let half_edges = {
        profile!("create half-edges");
        let mut pairs: Vec<[PackedHalfEdge; 2]> = Vec::with_capacity(num_pairs);

        // Split the (uninitialized) storage into the ranges of pairs created by each chunk of edges
        let mut chunk_pairs = Vec::with_capacity(chunk_counts.len());
        let mut rest = &mut pairs.spare_capacity_mut()[..num_pairs];
        for &count in chunk_counts.iter() {
            let (current, remaining) = rest.split_at_mut(count);
            chunk_pairs.push(current);
            rest = remaining;
        }

        chunk_pairs
            .into_par_iter()
            .enumerate()
            .for_each(|(chunk, chunk_pairs)| {
                let first_edges = (chunk * CHUNK_SIZE..((chunk + 1) * CHUNK_SIZE).min(num_edges))
                    .filter(|&k| is_first(k));
                let mut written = 0;
                for (pair, k) in chunk_pairs.iter_mut().zip(first_edges) {
                    written += 1;
                    let o = opposite_edge[k] as usize;
                    let he = half_edge_of_edge[k] as usize;
                    pair.write([
                        PackedHalfEdge {
                            to: edge_to(k) as u32,
                            face: (k / 3) as u32,
                            next: half_edge_of_edge[next_edge(k)],
                            opposite: (he + 1) as u32,
                        },
                        PackedHalfEdge {
                            to: edge_from(k) as u32,
                            face: (o / 3) as u32,
                            next: half_edge_of_edge[next_edge(o)],
                            opposite: he as u32,
                        },
                    ]);
                }
                // Required for soundness of `set_len` below: every element has to be initialized
                assert_eq!(written, chunk_pairs.len());
            });

        // SAFETY: The ranges of the chunks cover all `num_pairs` elements and every chunk initialized its
        // range completely (checked above)
        unsafe { pairs.set_len(num_pairs) };
        pairs.into_flattened()
    };

    // The outgoing half-edges of each vertex, sorted by index (i.e. in the order of their creation)
    // (the buckets of the vertices are the slots of the flat connectivity storage)
    let vertex_half_edge_map = {
        profile!("collect vertex connectivity");
        // The storage of the opposite edges is not needed anymore and is reused (avoids touching new memory)
        let mut data = opposite_edge;
        data.par_iter_mut()
            .zip(bucket_edge.par_iter())
            .for_each(|(he, &k)| *he = half_edge_of_edge[k as usize]);

        // Sort the half-edges of each vertex, the vertices are processed in parallel blocks
        const BLOCK_SIZE: usize = 1 << 12;
        let mut blocks = Vec::with_capacity(num_vertices.div_ceil(BLOCK_SIZE));
        let mut rest = data.as_mut_slice();
        for block_start in (0..num_vertices).step_by(BLOCK_SIZE) {
            let block_end = (block_start + BLOCK_SIZE).min(num_vertices);
            let (block, remaining) =
                rest.split_at_mut(bucket_start[block_end] - bucket_start[block_start]);
            blocks.push((block_start..block_end, block));
            rest = remaining;
        }
        blocks.into_par_iter().for_each(|(vertices, block)| {
            let offset = bucket_start[vertices.start];
            for v in vertices {
                block[bucket_start[v] - offset..bucket_start[v + 1] - offset].sort_unstable();
            }
        });

        let slots = (0..num_vertices)
            .into_par_iter()
            .map(|v| {
                let len = (bucket_start[v + 1] - bucket_start[v]) as u32;
                Slot {
                    start: bucket_start[v],
                    len,
                    cap: len,
                }
            })
            .collect();
        VertexHalfEdgeMap { slots, data }
    };

    Some((half_edges, vertex_half_edge_map))
}

#[test]
fn test_parallel_half_edge_construction_is_identical() {
    // Reconstruct a closed surface mesh from a small block of particles
    let mut particles = Vec::new();
    for i in 0..12 {
        for j in 0..9 {
            for k in 0..7 {
                let jitter = ((i * 7 + j * 13 + k * 29) % 11) as f32 * 0.001;
                particles.push(Vector3::new(i as f32, j as f32, k as f32 + jitter) * 0.05);
            }
        }
    }
    let parameters = crate::Parameters::new_relative(0.025_f32, 4.0, 0.5);
    let mesh = crate::reconstruct_surface::<i64, f32>(&particles, &parameters)
        .unwrap()
        .mesh;
    assert!(mesh.triangles.len() > 1000);

    let (half_edges, vertex_half_edge_map) =
        closed_mesh_half_edges_parallel(mesh.vertices.len(), &mesh.triangles)
            .expect("mesh should be closed and manifold");
    let sequential = half_edge_mesh_sequential(mesh);

    assert_eq!(half_edges.len(), sequential.half_edges.len());
    for (i, (a, b)) in half_edges
        .iter()
        .zip(sequential.half_edges.iter())
        .enumerate()
    {
        let (a, b) = (a.unpack(i), b.unpack(i));
        assert_eq!(
            (a.idx, a.to, a.face, a.next, a.opposite),
            (b.idx, b.to, b.face, b.next, b.opposite)
        );
    }
    assert_eq!(
        vertex_half_edge_map.to_vec_vec(),
        sequential.vertex_half_edge_map.to_vec_vec()
    );
}

#[test]
fn test_parallel_half_edge_construction_rejects_open_meshes() {
    // Two triangles sharing an edge: open mesh, has to use the sequential construction
    let triangles = vec![[0, 1, 2], [1, 3, 2]];
    assert!(closed_mesh_half_edges_parallel(4, &triangles).is_none());
    // Duplicate triangle (each edge occurs twice in the same direction)
    let triangles = vec![[0, 1, 2], [0, 2, 1], [0, 1, 2]];
    assert!(closed_mesh_half_edges_parallel(3, &triangles).is_none());
    // Degenerate triangle
    let triangles = vec![[0, 0, 1]];
    assert!(closed_mesh_half_edges_parallel(2, &triangles).is_none());
    // Closed tetrahedron is accepted, but not twice (every directed edge occurs twice)
    let tetrahedron = vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]];
    assert!(closed_mesh_half_edges_parallel(4, &tetrahedron).is_some());
    let triangles = [tetrahedron.clone(), tetrahedron].concat();
    assert!(closed_mesh_half_edges_parallel(4, &triangles).is_none());
}

#[test]
fn test_packed_half_edge_roundtrip() {
    let max = NO_INDEX as usize - 1;
    for (to, face, next, opposite) in [
        (0, Some(0), Some(0), 0),
        (7, None, None, 3),
        (max, Some(max), Some(max), max),
    ] {
        let he = PackedHalfEdge::new(to, face, next, opposite).unpack(42);
        assert_eq!(
            (he.idx, he.to, he.face, he.next, he.opposite),
            (42, to, face, next, opposite)
        );
    }
}

#[test]
#[should_panic(expected = "half-edge mesh is too large")]
fn test_packed_index_limit() {
    packed_index(NO_INDEX as usize);
}

#[test]
fn test_half_edge_mesh() {
    let tri_mesh = TriMesh3d::<f32> {
        vertices: vec![
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(1.0, 2.0, 0.0),
            Vector3::new(2.0, 1.0, 0.0),
        ],
        triangles: vec![[0, 1, 2], [1, 3, 2]],
    };

    let he_mesh = crate::halfedge_mesh::HalfEdgeTriMesh::from(tri_mesh.clone());

    let vert_map = tri_mesh.vertex_vertex_connectivity();
    let (_new_tri_mesh, new_vert_map) = he_mesh.into_parts(true);

    let mut a = vert_map.to_vec_vec();
    let mut b = new_vert_map.to_vec_vec();
    assert_eq!(a.len(), b.len());

    a.par_iter_mut().for_each(|l| l.sort_unstable());
    b.par_iter_mut().for_each(|l| l.sort_unstable());

    assert_eq!(a, b);
}

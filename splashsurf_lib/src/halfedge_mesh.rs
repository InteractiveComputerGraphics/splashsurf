//! Basic implementation of a half-edge based triangle mesh
//!
//! See [`HalfEdgeTriMesh`] for more information.

use crate::mesh::{Mesh3d, TriMesh3d, TriMesh3dExt};
use crate::utils::{par_compacted_indices, par_filter_indexed};
use crate::{Real, profile};
use nalgebra::{Scalar, Vector3};
use rayon::prelude::*;
use thiserror::Error as ThisError;

impl<R: Real> TriMesh3dExt<R> for HalfEdgeTriMesh<R> {
    fn tri_vertices(&self) -> &[Vector3<R>] {
        &self.vertices
    }
}

/// A half-edge in a [`HalfEdgeTriMesh`]
#[derive(Copy, Clone, Debug, Default)]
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
struct PackedHalfEdge {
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
/// the number of vertices, triangles and half-edges of a mesh is limited to `u32::MAX - 1` (about 4.29
/// billion) each, i.e. a closed mesh can have at most about 1.43 billion triangles (three half-edges per
/// triangle). Constructing a half-edge mesh from a larger triangle mesh panics.
#[derive(Clone, Debug, Default)]
pub struct HalfEdgeTriMesh<R: Scalar> {
    /// All vertices in the mesh
    pub vertices: Vec<Vector3<R>>,
    /// All triangles in the mesh
    pub triangles: Vec<[usize; 3]>,
    /// All half-edges in the mesh (use [`HalfEdgeTriMesh::half_edge_at`] to access them)
    half_edges: Vec<PackedHalfEdge>,
    /// Connectivity map of all vertices to their connected neighbors
    vertex_half_edge_map: Vec<Vec<usize>>,
    /// Set of all vertices marked for removal
    removed_vertices: IndexFlags,
    /// Set of all triangles marked for removal
    removed_triangles: IndexFlags,
    /// Set of all half edges marked for removal
    removed_half_edges: IndexFlags,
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
    pub fn into_parts(mut self, keep_vertices: bool) -> (TriMesh3d<R>, Vec<Vec<usize>>) {
        profile!("into_parts");
        Self::compute_vertex_vertex_connectivity(&mut self.vertex_half_edge_map, &self.half_edges);
        self.garbage_collection_for_trimesh(keep_vertices);
        let mesh = TriMesh3d {
            vertices: self.vertices,
            triangles: self.triangles,
        };
        (mesh, self.vertex_half_edge_map)
    }

    /// Returns the valence of a vertex (size of its one-ring)
    pub fn vertex_one_ring_len(&self, vertex: usize) -> usize {
        self.vertex_half_edge_map[vertex].len()
    }

    /// Returns the index of the `i`-th vertex from the one-ring of the given vertex
    pub fn vertex_one_ring_ith(&self, vertex: usize, i: usize) -> usize {
        self.half_edges[self.vertex_half_edge_map[vertex][i]].to as usize
    }

    /// Iterator over the one-ring vertex neighbors of the given vertex
    pub fn vertex_one_ring(&self, vertex: usize) -> impl Iterator<Item = usize> + '_ {
        self.vertex_half_edge_map[vertex]
            .iter()
            .copied()
            .map(|he_i| self.half_edges[he_i].to as usize)
    }

    /// Iterator over the outgoing half-edges of the given vertex
    pub fn outgoing_half_edges(&self, vertex: usize) -> impl Iterator<Item = HalfEdge> + '_ {
        self.vertex_half_edge_map[vertex]
            .iter()
            .copied()
            .map(|he_i| self.half_edges[he_i].unpack(he_i))
    }

    /// Iterator over all incident faces of the given vertex
    pub fn incident_faces(&self, vertex: usize) -> impl Iterator<Item = usize> + '_ {
        self.outgoing_half_edges(vertex).filter_map(|he| he.face)
    }

    /// Returns the half-edge between the "from" and "to" vertex if it exists in the mesh
    pub fn half_edge(&self, from: usize, to: usize) -> Option<HalfEdge> {
        let from_edges = self
            .vertex_half_edge_map
            .get(from)
            .expect("vertex must be part of the mesh");
        for &he_idx in from_edges {
            let he = self.half_edges[he_idx];
            if he.to as usize == to {
                return Some(he.unpack(he_idx));
            }
        }

        None
    }

    /// Returns whether the given half-edge or its opposite half-edge is a boundary edge
    pub fn is_boundary_edge(&self, half_edge: HalfEdge) -> bool {
        half_edge.is_boundary() || self.opposite(half_edge).is_boundary()
    }

    /// Returns whether the given vertex is a boundary vertex
    pub fn is_boundary_vertex(&self, vert_idx: usize) -> bool {
        let hes = self
            .vertex_half_edge_map
            .get(vert_idx)
            .expect("vertex must be part of the mesh");
        hes.iter()
            .copied()
            .any(|he_idx| self.half_edges[he_idx].face == NO_INDEX)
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

    /// Returns the number of half-edges in the mesh (including removed half-edges)
    pub fn num_half_edges(&self) -> usize {
        self.half_edges.len()
    }

    /// Checks if the collapse of the given half-edge is topologically legal
    pub fn is_collapse_ok(&self, half_edge: HalfEdge) -> Result<(), IllegalHalfEdgeCollapse> {
        // Based on PMP library:
        // https://github.com/pmp-library/pmp-library/blob/86099e4e274c310d23e8c46c4829f881242814d3/src/pmp/SurfaceMesh.cpp#L755

        let v0v1 = half_edge;
        let v1v0 = self.opposite(v0v1);

        let v0 = v1v0.to; // From vertex
        let v1 = v0v1.to; // To vertex

        // Checks if edges to opposite vertex of half-edge are boundary edges and returns opposite vertex
        let check_opposite_vertex =
            |he: HalfEdge| -> Result<Option<usize>, IllegalHalfEdgeCollapse> {
                if !he.is_boundary() {
                    let h1 = self.next(he);
                    let h2 = self.next(h1);

                    if self.opposite(h1).is_boundary() && self.opposite(h2).is_boundary() {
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
        let one_ring_v1 = &self.vertex_half_edge_map[v1];
        for &he in &self.vertex_half_edge_map[v0] {
            let vv = self.half_edges[he].to as usize;
            if vv != v1
                && Some(vv) != v_pos
                && Some(vv) != v_neg
                && one_ring_v1
                    .iter()
                    .any(|&he_v1| self.half_edges[he_v1].to as usize == vv)
            {
                return Err(IllegalHalfEdgeCollapse::IntersectionOfOneRing);
            }
        }

        Ok(())
    }

    pub fn try_half_edge_collapse(
        &mut self,
        half_edge: HalfEdge,
    ) -> Result<(), IllegalHalfEdgeCollapse> {
        self.is_collapse_ok(half_edge)?;

        self.half_edge_collapse(half_edge);
        Ok(())
    }

    pub fn half_edge_collapse(&mut self, half_edge: HalfEdge) {
        let he = half_edge;
        let he_o = self.opposite(he);

        let v_from = he_o.to;
        let v_to = he.to;

        // TODO: Support collapse of boundary edges

        let he_n = self
            .try_next(he)
            .expect("encountered boundary (missing opposite vertex)");
        let he_nn = self.next(he_n);

        let he_on = self
            .try_next(he_o)
            .expect("encountered boundary (missing opposite vertex)");
        let he_onn = self.next(he_on);

        // Vertices opposite to the edge to collapse
        let v_pos = he_n.to;
        let v_neg = he_on.to;

        // Move the connectivity out of the map (both are either cleared or replaced below)
        let conn_from = std::mem::take(&mut self.vertex_half_edge_map[v_from]);
        let mut conn_to = std::mem::take(&mut self.vertex_half_edge_map[v_to]);

        // Mark faces and vertex for removal
        {
            he.face.map(|f| self.removed_triangles.insert(f));
            he_o.face.map(|f| self.removed_triangles.insert(f));
            self.removed_vertices.insert(v_from);
        }

        // Collect half-edges to delete (inside collapsed triangles)
        self.removed_half_edges.insert(he.idx);
        self.removed_half_edges.insert(he_n.idx);
        self.removed_half_edges.insert(he_nn.idx);
        self.removed_half_edges.insert(he_o.idx);
        self.removed_half_edges.insert(he_on.idx);
        self.removed_half_edges.insert(he_onn.idx);

        // Handle case of two opposite but coincident faces
        if v_pos == v_neg {
            // Faces were already marked for removal above
            // Half-edges were already marked for removal above

            // Mark other vertices of triangles for removal
            self.removed_vertices.insert(v_to);
            self.removed_vertices.insert(v_pos);
            // Clear all connectivity of removed vertices
            self.vertex_half_edge_map[v_from].clear();
            self.vertex_half_edge_map[v_to].clear();
            self.vertex_half_edge_map[v_pos].clear();

            return;
        }

        // Update the faces referencing the removed vertex
        for &he_idx in &conn_from {
            if let Some(f) = self.half_edge_at(he_idx).face {
                self.triangles[f].iter_mut().for_each(|i| {
                    if *i == v_from {
                        *i = v_to;
                    }
                })
            }
        }

        // Update the half-edges around the collapsed triangles (they become opposites)
        // Note: the casts below are lossless as all indices originate from the compact representation
        {
            let he_no = self.opposite(he_n);
            let he_nno = self.opposite(he_nn);

            self.half_edges[he_no.idx].opposite = he_nno.idx as u32;
            self.half_edges[he_nno.idx].opposite = he_no.idx as u32;

            let he_ono = self.opposite(he_on);
            let he_onno = self.opposite(he_onn);

            self.half_edges[he_ono.idx].opposite = he_onno.idx as u32;
            self.half_edges[he_onno.idx].opposite = he_ono.idx as u32;
        }

        // Remove collapsed half-edges from connectivity of target vertex
        conn_to.retain(|he_i| *he_i != he_n.idx && *he_i != he_o.idx);
        // Transfer half-edge connectivity from collapsed to target vertex
        for &he_i in &conn_from {
            if he_i != he.idx && he_i != he_on.idx {
                conn_to.push(he_i);
            }
        }
        // Update the targets of half-edges pointing to collapsed vertex
        for &he_i in &conn_to {
            let opp_idx = self.half_edges[he_i].opposite as usize;
            let opp = &mut self.half_edges[opp_idx];
            if opp.to as usize == v_from {
                opp.to = v_to as u32;
            }
        }
        self.vertex_half_edge_map[v_to] = conn_to;
        // Clear all connectivity of the collapsed vertex (keeps the allocation to avoid freeing it here)
        let mut conn_from = conn_from;
        conn_from.clear();
        self.vertex_half_edge_map[v_from] = conn_from;

        // Remove collapsed half-edges from connectivity of vertices opposite to collapsed edge
        self.vertex_half_edge_map[v_pos].retain(|he_i| *he_i != he_nn.idx);
        self.vertex_half_edge_map[v_neg].retain(|he_i| *he_i != he_onn.idx);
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

    fn compute_vertex_vertex_connectivity(
        vertex_half_edge_map: &mut [Vec<usize>],
        half_edges: &[PackedHalfEdge],
    ) {
        vertex_half_edge_map.par_iter_mut().for_each(|hes| {
            for he in hes {
                *he = half_edges[*he].to as usize;
            }
        });
    }

    /// Clean mesh of deleted elements (vertices, faces) for conversion into a triangle mesh (does not clean-up half-edges and their references)
    fn garbage_collection_for_trimesh(&mut self, keep_vertices: bool) {
        // Filter and update triangles
        self.triangles =
            par_filter_indexed(&self.triangles, |i| !self.removed_triangles.contains(&i));

        if !keep_vertices {
            let is_kept = |i: usize| !self.removed_vertices.contains(&i);
            let (new_vertex_indices, num_kept) =
                par_compacted_indices(self.vertices.len(), is_kept);

            // Filter vertices
            self.vertices = par_filter_indexed(&self.vertices, is_kept);
            assert_eq!(self.vertices.len(), num_kept);

            // Filter the vertex connectivity: free the removed lists in parallel, then compact the
            // (now empty) list storage and update the vertex indices of the remaining lists
            let mut vertex_map = std::mem::take(&mut self.vertex_half_edge_map);
            vertex_map
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, neighbors)| {
                    if is_kept(i) {
                        for v in neighbors.iter_mut() {
                            *v = new_vertex_indices[*v];
                        }
                    } else {
                        *neighbors = Vec::new();
                    }
                });
            let mut i = 0;
            vertex_map.retain(|_| {
                i += 1;
                is_kept(i - 1)
            });
            self.vertex_half_edge_map = vertex_map;

            // Update triangles
            self.triangles.par_iter_mut().for_each(|tri| {
                tri[0] = new_vertex_indices[tri[0]];
                tri[1] = new_vertex_indices[tri[1]];
                tri[2] = new_vertex_indices[tri[2]];
            });

            self.removed_vertices.clear();
        }

        self.removed_triangles.clear();
    }
}

impl<R: Real> From<TriMesh3d<R>> for HalfEdgeTriMesh<R> {
    fn from(mesh: TriMesh3d<R>) -> Self {
        profile!("construct_half_edge_mesh");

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
        he_mesh.vertex_half_edge_map = incident_triangles
            .into_par_iter()
            .map(|n| Vec::with_capacity(n + 1))
            .collect();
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
                he_mesh.vertex_half_edge_map[from].push(he_idx);
                he_mesh.vertex_half_edge_map[to].push(he_idx + 1);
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
) -> Option<(Vec<PackedHalfEdge>, Vec<Vec<usize>>)> {
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    // Directed edges are identified by `k = 3 * triangle + i` for the edge from local vertex `i` to `i + 1`
    let num_edges = 3 * triangles.len();
    // All indices have to fit into the compact representation (the casts to `u32` below are lossless),
    // larger meshes are handled (i.e. rejected) by the sequential construction
    if num_edges == 0 || num_edges >= NO_INDEX as usize {
        return None;
    }
    let edge_from = |k: usize| triangles[k / 3][k % 3];
    let edge_to = |k: usize| triangles[k / 3][(k % 3 + 1) % 3];
    let next_edge = |k: usize| 3 * (k / 3) + (k % 3 + 1) % 3;

    // Sort the directed edges into buckets by their start vertex
    let (bucket_start, bucket_edges) = {
        profile!("sort edges by vertex");
        if num_vertices >= NO_INDEX as usize {
            return None;
        }
        let counts = (0..num_vertices)
            .into_par_iter()
            .map(|_| AtomicUsize::new(0))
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

        let mut bucket_start = Vec::with_capacity(num_vertices + 1);
        let mut offset = 0;
        bucket_start.push(0);
        for c in counts.iter() {
            offset += c.load(Ordering::Relaxed);
            bucket_start.push(offset);
        }

        // Reuse the counters as cursors to fill the buckets
        counts
            .par_iter()
            .zip(bucket_start.par_iter())
            .for_each(|(c, &start)| c.store(start, Ordering::Relaxed));
        // Each bucket entry stores the end vertex and the index of the directed edge
        let bucket_edges = (0..num_edges)
            .into_par_iter()
            .map(|_| [AtomicU32::new(0), AtomicU32::new(0)])
            .collect::<Vec<_>>();
        (0..num_edges).into_par_iter().for_each(|k| {
            let pos = counts[edge_from(k)].fetch_add(1, Ordering::Relaxed);
            bucket_edges[pos][0].store(edge_to(k) as u32, Ordering::Relaxed);
            bucket_edges[pos][1].store(k as u32, Ordering::Relaxed);
        });
        (bucket_start, bucket_edges)
    };
    // Iterator over the end vertices and indices of the directed edges starting at the given vertex
    let bucket = |v: usize| {
        bucket_edges[bucket_start[v]..bucket_start[v + 1]]
            .iter()
            .map(|[to, k]| [to.load(Ordering::Relaxed), k.load(Ordering::Relaxed)])
    };

    // Find the opposite directed edge of every directed edge
    let opposite_edge = {
        profile!("find opposite edges");
        let opposite_edge = (0..num_edges)
            .into_par_iter()
            .map(|k| {
                let (from, to) = (edge_from(k), edge_to(k));
                let mut opposite = None;
                let mut num_opposite = 0;
                for [o_to, o] in bucket(to) {
                    if o_to as usize == from {
                        opposite = Some(o);
                        num_opposite += 1;
                    }
                }
                let num_same = bucket(from)
                    .filter(|&[o_to, _]| o_to as usize == to)
                    .count();
                // Exactly one opposite and no duplicate edge in the same direction
                match opposite {
                    Some(o) if num_opposite == 1 && num_same == 1 => o,
                    _ => u32::MAX,
                }
            })
            .collect::<Vec<u32>>();
        if opposite_edge.par_iter().any(|&o| o == u32::MAX) {
            return None;
        }
        opposite_edge
    };

    // The pair of half-edges of an edge is created by the first of its two directed edges (in the
    // order of the triangles), the pairs are numbered in this order (exclusive prefix sum)
    let is_first = |k: usize| k < opposite_edge[k] as usize;
    const CHUNK_SIZE: usize = 1 << 16;
    let (chunk_counts, chunk_offsets, half_edge_of_edge) = {
        profile!("number half-edges");
        let chunk_counts = (0..num_edges)
            .into_par_iter()
            .step_by(CHUNK_SIZE)
            .map(|start| {
                (start..(start + CHUNK_SIZE).min(num_edges))
                    .filter(|&k| is_first(k))
                    .count()
            })
            .collect::<Vec<_>>();
        let chunk_offsets = chunk_counts
            .iter()
            .scan(0, |acc, &c| {
                let offset = *acc;
                *acc += c;
                Some(offset)
            })
            .collect::<Vec<_>>();

        // Index of the pair of each first directed edge
        let mut pair_index = vec![0_u32; num_edges];
        pair_index
            .par_chunks_mut(CHUNK_SIZE)
            .zip(chunk_offsets.par_iter())
            .enumerate()
            .for_each(|(chunk, (pairs, &offset))| {
                let mut p = offset as u32;
                for (j, pair) in pairs.iter_mut().enumerate() {
                    if is_first(chunk * CHUNK_SIZE + j) {
                        *pair = p;
                        p += 1;
                    }
                }
            });

        // The first directed edge corresponds to the first half-edge of the pair, the other directed
        // edge to the second half-edge of the pair
        let half_edge_of_edge = (0..num_edges)
            .into_par_iter()
            .map(|k| {
                if is_first(k) {
                    2 * pair_index[k] as usize
                } else {
                    2 * pair_index[opposite_edge[k] as usize] as usize + 1
                }
            })
            .collect::<Vec<_>>();
        (chunk_counts, chunk_offsets, half_edge_of_edge)
    };

    let half_edges = {
        profile!("create half-edges");
        let num_pairs = chunk_offsets.last().unwrap() + chunk_counts.last().unwrap();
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
                for (pair, k) in chunk_pairs.iter_mut().zip(first_edges) {
                    let o = opposite_edge[k] as usize;
                    let he = half_edge_of_edge[k];
                    pair.write([
                        PackedHalfEdge {
                            to: edge_to(k) as u32,
                            face: (k / 3) as u32,
                            next: half_edge_of_edge[next_edge(k)] as u32,
                            opposite: (he + 1) as u32,
                        },
                        PackedHalfEdge {
                            to: edge_from(k) as u32,
                            face: (o / 3) as u32,
                            next: half_edge_of_edge[next_edge(o)] as u32,
                            opposite: he as u32,
                        },
                    ]);
                }
            });

        // SAFETY: Each chunk contains exactly `chunk_counts[chunk]` first edges (counted with the same
        // predicate above), so every one of the `num_pairs` elements was initialized by the loop above
        unsafe { pairs.set_len(num_pairs) };
        pairs.into_flattened()
    };

    // The outgoing half-edges of each vertex, sorted by index (i.e. in the order of their creation)
    let vertex_half_edge_map = {
        profile!("collect vertex connectivity");
        (0..num_vertices)
            .into_par_iter()
            .map(|v| {
                let mut hes = Vec::with_capacity(bucket_start[v + 1] - bucket_start[v] + 1);
                hes.extend(bucket(v).map(|[_, k]| half_edge_of_edge[k as usize]));
                hes.sort_unstable();
                hes
            })
            .collect::<Vec<_>>()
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
    assert_eq!(vertex_half_edge_map, sequential.vertex_half_edge_map);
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

    let mut a = vert_map;
    let mut b = new_vert_map;

    a.par_iter_mut().for_each(|l| l.sort_unstable());
    b.par_iter_mut().for_each(|l| l.sort_unstable());

    for (la, lb) in a.iter().zip(b.iter()) {
        assert_eq!(la, lb);
    }
}

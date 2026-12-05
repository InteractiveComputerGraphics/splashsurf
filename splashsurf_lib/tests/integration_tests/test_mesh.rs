use splashsurf_lib::halfedge_mesh::HalfEdgeTriMesh;
use splashsurf_lib::io;
use splashsurf_lib::mesh::{Mesh3d, MeshWithData, VertexVertexConnectivity};

#[test]
fn test_halfedge_ico() -> Result<(), anyhow::Error> {
    let mesh = io::obj_format::surface_mesh_from_obj::<f32, _>("../data/icosphere.obj")?.mesh;
    let mut he_mesh = HalfEdgeTriMesh::from(mesh);

    he_mesh.try_half_edge_collapse(he_mesh.half_edge(12, 0).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(18, 2).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(2, 17).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(17, 0).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(27, 7).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(34, 7).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(39, 7).unwrap())?;
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(26, 7).unwrap())?;

    he_mesh.try_half_edge_collapse(he_mesh.half_edge(0, 16).unwrap())?;

    // The iterator over all half-edges (including removed ones) has to match the indexed access
    let half_edges = he_mesh.half_edges().collect::<Vec<_>>();
    assert_eq!(half_edges.len(), he_mesh.num_half_edges());
    for (idx, half_edge) in half_edges.iter().enumerate() {
        assert_eq!(*half_edge, he_mesh.half_edge_at(idx));
    }
    assert!(
        (0..he_mesh.num_half_edges()).any(|idx| !he_mesh.is_valid_half_edge(idx)),
        "the collapses have to remove half-edges"
    );

    let (tri_mesh, vertex_map) = he_mesh.into_parts(true);
    let tri_vertex_map = tri_mesh.vertex_vertex_connectivity();

    // The connectivity of the half-edge mesh has to contain the same neighbors as the triangle mesh
    let sorted = |c: &VertexVertexConnectivity| {
        let mut lists = c.to_vec_vec();
        lists.iter_mut().for_each(|l| l.sort_unstable());
        lists
    };
    assert_eq!(vertex_map.len(), tri_mesh.vertices.len());
    assert_eq!(sorted(&vertex_map), sorted(&tri_vertex_map));

    io::obj_format::mesh_to_obj(&MeshWithData::new(tri_mesh), "../out/icosphere_new.obj")?;
    Ok(())
}

#[test]
fn test_halfedge_plane() -> Result<(), anyhow::Error> {
    let mut mesh = io::obj_format::surface_mesh_from_obj::<f32, _>("../data/plane.obj")?.mesh;

    // Make mesh curved
    for v in mesh.vertices.iter_mut() {
        v.y = -0.1 * (v.x * v.x + v.z * v.z);
    }

    io::obj_format::mesh_to_obj(&MeshWithData::new(mesh.clone()), "../out/plane_new_0.obj")?;

    let mut he_mesh = HalfEdgeTriMesh::from(mesh);

    //he_mesh.vertices[246].y = 0.01;
    //he_mesh.vertices[267].y = 0.02;

    dbg!(he_mesh.half_edge_collapse_max_normal_change(he_mesh.half_edge(224, 223).unwrap()));
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(224, 223).unwrap())?;

    dbg!(he_mesh.half_edge_collapse_max_normal_change(he_mesh.half_edge(223, 225).unwrap()));
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(223, 225).unwrap())?;

    dbg!(he_mesh.half_edge_collapse_max_normal_change(he_mesh.half_edge(225, 246).unwrap()));
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(225, 246).unwrap())?;

    dbg!(he_mesh.half_edge_collapse_max_normal_change(he_mesh.half_edge(246, 267).unwrap()));
    he_mesh.try_half_edge_collapse(he_mesh.half_edge(246, 267).unwrap())?;

    //dbg!(he_mesh.half_edge_collapse_max_normal_change(he_mesh.half_edge(223, 202).unwrap()));
    //he_mesh.try_half_edge_collapse(he_mesh.half_edge(223, 202).unwrap())?;
    //dbg!(he_mesh.half_edge_collapse_max_normal_change(he_mesh.half_edge(202, 181).unwrap()));
    //he_mesh.try_half_edge_collapse(he_mesh.half_edge(202, 181).unwrap())?;

    let (tri_mesh, _vertex_map) = he_mesh.into_parts(true);
    let _tri_vertex_map = tri_mesh.vertex_vertex_connectivity();

    io::obj_format::mesh_to_obj(&MeshWithData::new(tri_mesh), "../out/plane_new_1.obj")?;
    Ok(())
}

#[test]
fn test_vertex_vertex_connectivity() {
    let lists = vec![vec![1, 2], vec![], vec![0]];
    let connectivity = VertexVertexConnectivity::from(lists.as_slice());

    assert_eq!(connectivity.len(), 3);
    assert!(!connectivity.is_empty());
    assert_eq!(connectivity.neighbors(0), &[1, 2]);
    assert!(connectivity.neighbors(1).is_empty());
    assert_eq!(connectivity.neighbors(2), &[0]);
    assert_eq!(connectivity.offsets(), &[0, 2, 2, 3]);
    assert_eq!(connectivity.flat_neighbors(), &[1, 2, 0]);
    assert_eq!(connectivity.iter().len(), 3);
    assert_eq!(connectivity.to_vec_vec(), lists);
    assert_eq!(
        connectivity,
        VertexVertexConnectivity::from_offsets_and_neighbors(vec![0, 2, 2, 3], vec![1, 2, 0])
    );

    let empty = VertexVertexConnectivity::default();
    assert!(empty.is_empty());
    assert_eq!(empty.offsets(), &[0]);
}

/// The conversions and accessors that let code written for `Vec<Vec<usize>>` work with the flat connectivity
#[test]
fn test_vertex_vertex_connectivity_conversions() {
    let lists = vec![vec![1, 2], vec![], vec![0]];
    let connectivity = VertexVertexConnectivity::from(lists.clone());
    assert_eq!(
        connectivity,
        VertexVertexConnectivity::from(lists.as_slice())
    );
    assert_eq!(
        connectivity,
        lists.iter().collect::<VertexVertexConnectivity>()
    );

    // Indexing and iteration like a `Vec<Vec<usize>>`
    assert_eq!(&connectivity[0], &[1, 2]);
    assert!(connectivity[1].is_empty());
    let mut collected = Vec::new();
    for neighbors in &connectivity {
        collected.push(neighbors.iter().map(|&j| j as usize).collect::<Vec<_>>());
    }
    assert_eq!(collected, lists);
    assert_eq!(
        connectivity
            .iter()
            .rev()
            .map(<[u32]>::len)
            .collect::<Vec<_>>(),
        vec![1, 0, 2]
    );

    // Checked access
    assert_eq!(connectivity.get_neighbors(2), Some(&[0][..]));
    assert_eq!(connectivity.get_neighbors(3), None);

    // Taking the storage without copying
    let (offsets, neighbors) = connectivity.into_offsets_and_neighbors();
    assert_eq!(offsets, vec![0, 2, 2, 3]);
    assert_eq!(neighbors, vec![1, 2, 0]);
}

#[test]
#[should_panic(expected = "does not fit into the u32 neighbor indices")]
fn test_vertex_vertex_connectivity_index_too_large() {
    let _ = VertexVertexConnectivity::from(vec![vec![u32::MAX as usize + 1]]);
}

#[test]
#[should_panic(expected = "offsets have to be non-decreasing")]
fn test_vertex_vertex_connectivity_invalid_offsets() {
    VertexVertexConnectivity::from_offsets_and_neighbors(vec![0, 2, 1, 3], vec![1, 2, 0]);
}

/// The parallel vertex normals have to be bit-identical to the sequential ones (independent of the
/// number of threads), also for vertices with many adjacent triangles
#[test]
fn test_par_vertex_normals_identical_to_sequential() {
    use nalgebra::Vector3;
    use splashsurf_lib::mesh::TriMesh3d;

    let mut rng = super::TestRng::new(42);
    let mut random = || rng.next_f32();

    // Perturbed grid of quads split into triangles
    let n = 300;
    let mut vertices = Vec::new();
    for i in 0..n {
        for j in 0..n {
            vertices.push(Vector3::new(
                i as f32 + 0.3 * random(),
                j as f32 + 0.3 * random(),
                random(),
            ));
        }
    }
    let mut triangles = Vec::new();
    for i in 0..n - 1 {
        for j in 0..n - 1 {
            let v = i * n + j;
            triangles.push([v, v + n, v + 1]);
            triangles.push([v + 1, v + n, v + n + 1]);
        }
    }

    // Fan of triangles around a single vertex (more adjacent triangles than usual)
    let center = vertices.len();
    vertices.push(Vector3::new(-10.0, -10.0, 0.0));
    let num_fan = 100;
    for k in 0..num_fan {
        let angle = k as f32 / num_fan as f32 * std::f32::consts::TAU;
        vertices.push(Vector3::new(
            -10.0 + angle.cos(),
            -10.0 + angle.sin(),
            random(),
        ));
    }
    for k in 0..num_fan {
        triangles.push([center, center + 1 + k, center + 1 + (k + 1) % num_fan]);
    }

    // Shuffle the triangles
    for i in (1..triangles.len()).rev() {
        let j = (random() * i as f32) as usize % (i + 1);
        triangles.swap(i, j);
    }

    let mesh = TriMesh3d {
        vertices,
        triangles,
    };
    let sequential = mesh.vertex_normals();
    for num_threads in [1, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        let parallel = pool.install(|| mesh.par_vertex_normals());
        assert_eq!(sequential, parallel);
    }
}

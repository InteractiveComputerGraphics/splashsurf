//! Helper functions for the VTK file format

use crate::io::io_utils::IteratorExt;
use crate::mesh::vtk_helper::HasVtkCellType;
use crate::mesh::{
    IntoVtkDataSet, Mesh3d, MeshWithData, OwnedAttributeData, OwnedMeshAttribute, TriMesh3d,
};
use crate::{Real, RealConvert, io::io_utils, profile};
use anyhow::{Context, anyhow};
use nalgebra::Vector3;
use std::borrow::Cow;
use std::fs::create_dir_all;
use std::io::Write;
use std::path::Path;
use vtkio::IOBuffer;
use vtkio::model::{
    Attribute, Attributes, CellType, Cells, Piece, PolyDataPiece, UnstructuredGridPiece,
    VertexNumbers,
};
use vtkio::model::{ByteOrder, DataSet, Version, Vtk};
use vtkio::writer::WriteVtk;

pub struct VtkFile {
    pieces: Vec<DataPiece>,
}

pub enum DataPiece {
    UnstructuredGrid(UnstructuredGridPiece),
    PolyData(PolyDataPiece),
}

impl VtkFile {
    /// Loads all pieces of the given VTK struct
    pub fn from_vtk(vtk_file: Vtk) -> Result<Self, anyhow::Error> {
        let loaded_pieces =
            load_pieces(vtk_file).context(anyhow!("Failed to load all pieces from VTK file"))?;

        Ok(Self {
            pieces: loaded_pieces,
        })
    }

    /// Loads a VTK file from the given path and loads all its data pieces
    pub fn load_file<P: AsRef<Path>>(file_path: P) -> Result<Self, anyhow::Error> {
        let file_path = file_path.as_ref();
        let vtk_file = read_vtk(file_path)
            .with_context(|| anyhow!("Failed to load VTK file \"{}\"", file_path.display()))?;

        Self::from_vtk(vtk_file)
    }

    /// Returns all pieces that could be loaded from the VTK file
    pub fn into_pieces(self) -> Vec<DataPiece> {
        self.pieces
    }
}

impl DataPiece {
    /// Returns a slice of all point attributes of this data piece
    fn point_attributes(&self) -> &[Attribute] {
        match self {
            DataPiece::UnstructuredGrid(p) => &p.data.point,
            DataPiece::PolyData(p) => &p.data.point,
        }
    }

    /// Returns the names of all supported point attributes of the given piece
    pub fn point_attribute_names(&self) -> Vec<String> {
        attribute_names(self.point_attributes())
    }

    /// Tries to load a set of particles form this piece
    pub fn load_as_particles<R: Real>(&self) -> Result<Vec<Vector3<R>>, anyhow::Error> {
        let points = match self {
            DataPiece::UnstructuredGrid(p) => &p.points,
            DataPiece::PolyData(p) => &p.points,
        };

        match points {
            IOBuffer::F64(coords) => particles_from_coords(coords),
            IOBuffer::F32(coords) => particles_from_coords(coords),
            _ => Err(anyhow!(
                "Point coordinate IOBuffer does not contain f32 or f64 values"
            )),
        }
    }

    /// Tries to load a surface mesh from this piece
    pub fn load_as_surface_mesh<R: Real>(
        &self,
    ) -> Result<MeshWithData<R, TriMesh3d<R>>, anyhow::Error> {
        match self {
            DataPiece::UnstructuredGrid(p) => surface_mesh_from_unstructured_grid(p),
            //DataPiece::PolyData(p) => unimplemented!(),
            _ => Err(anyhow!("Unsupported piece type for loading surface mesh")),
        }
    }

    /// Tries to load attributes with the given names from the data piece, returns an error if the attribute does not exist
    pub fn load_point_attributes<R: Real>(
        &self,
        names: &[String],
    ) -> Result<Vec<OwnedMeshAttribute<R>>, anyhow::Error> {
        let mut mesh_attributes = Vec::new();

        'fields: for field_name in names {
            for attribute in self.point_attributes() {
                match attribute {
                    Attribute::DataArray(data_array) if data_array.name == *field_name => {
                        let attribute_data = try_convert_io_buffer_to_attribute(
                            &data_array.data,
                            data_array.num_comp(),
                        )
                        .with_context(|| anyhow!("Attribute \"{}\"", field_name))?;
                        let mesh_attribute = OwnedMeshAttribute::new(field_name, attribute_data);
                        mesh_attributes.push(mesh_attribute);
                        continue 'fields;
                    }
                    Attribute::Field { data_array, .. } => {
                        for field_array in data_array {
                            if field_array.name == *field_name {
                                let attribute_data = try_convert_io_buffer_to_attribute(
                                    &field_array.data,
                                    field_array.num_comp(),
                                )
                                .with_context(|| anyhow!("Attribute \"{}\"", field_name))?;
                                let mesh_attribute =
                                    OwnedMeshAttribute::new(field_name, attribute_data);
                                mesh_attributes.push(mesh_attribute);
                                continue 'fields;
                            }
                        }
                    }
                    _ => {}
                }
            }

            return Err(anyhow!("Attribute {} not found in VTK file", field_name));
        }

        Ok(mesh_attributes)
    }
}

/// Tries to read a set of particles from the VTK file at the given path
pub fn particles_from_vtk<R: Real, P: AsRef<Path>>(
    file_path: P,
) -> Result<Vec<Vector3<R>>, anyhow::Error> {
    let file_path = file_path.as_ref();
    VtkFile::load_file(file_path)?
        .into_pieces()
        .first()
        .ok_or_else(|| {
            anyhow!(
                "No supported pieces in VTK file \"{}\"",
                file_path.display()
            )
        })?
        .load_as_particles()
}

/// Tries to write a set of particles to a VTK file at the given path
pub fn particles_to_vtk<R: Real, P: AsRef<Path>>(
    particles: &[Vector3<R>],
    vtk_file: P,
) -> Result<(), anyhow::Error> {
    write_vtk(
        UnstructuredGridPiece::from(Particles(particles)),
        vtk_file,
        "particles",
    )
}

/// Tries to read a surface mesh from the VTK file at the given path
pub fn surface_mesh_from_vtk<R: Real, P: AsRef<Path>>(
    file_path: P,
) -> Result<MeshWithData<R, TriMesh3d<R>>, anyhow::Error> {
    let file_path = file_path.as_ref();
    VtkFile::load_file(file_path)?
        .into_pieces()
        .first()
        .ok_or_else(|| {
            anyhow!(
                "No supported pieces in VTK file \"{}\"",
                file_path.display()
            )
        })?
        .load_as_surface_mesh()
}

/// Tries to write `data` that is convertible to a VTK `DataSet` into a big endian VTK file
///
/// Unstructured grids with a single inline piece (legacy cell numbering) and scalar, vector, normal or field
/// attributes are encoded in parallel blocks overlapped with the file writes, all other data sets are encoded
/// by `vtkio`. To write a mesh, [`write_mesh_vtk`] is faster: it writes the same file without converting the
/// mesh to `vtkio` types first.
pub fn write_vtk<P: AsRef<Path>>(
    data: impl IntoVtkDataSet,
    filename: P,
    title: &str,
) -> Result<(), anyhow::Error> {
    profile!("write_vtk");
    let vtk_file = {
        profile!("convert to vtk data set");
        Vtk {
            version: Version::new_legacy(4, 2),
            title: title.to_string(),
            file_path: None,
            byte_order: ByteOrder::BigEndian,
            data: data.into_dataset(),
        }
    };

    if let Some(segments) = parallel_encoding::vtk_segments(&vtk_file) {
        write_segments(&segments, filename.as_ref())
    } else {
        // Unsupported data sets are encoded by `vtkio`. Encoding into memory and writing the file at
        // once is considerably faster than writing the (element-wise encoded) data through a buffered writer
        let buffer = {
            profile!("encode vtk file");
            // Reserving the buffer up front avoids copying it repeatedly while it grows
            let mut buffer = Vec::with_capacity(estimated_binary_size(&vtk_file.data));
            buffer
                .write_vtk_be(vtk_file)
                .context("Error while encoding VTK output")?;
            buffer
        };
        profile!("write file");
        let mut file = create_file(filename.as_ref())?;
        for chunk in buffer.chunks(WRITE_CHUNK_SIZE) {
            file.write_all(chunk)
                .context("Error while writing VTK output to file")?;
        }
        Ok(())
    }
}

/// Writes a mesh with its attributes to a legacy VTK file (binary, big endian)
///
/// Writes the same file as [`write_vtk`] for the mesh, but encodes the mesh directly (in parallel and
/// overlapped with the file writes) instead of converting it to `vtkio` types first, which saves the
/// time and memory of the conversion.
pub fn write_mesh_vtk<R, MeshT, P>(
    mesh: &MeshWithData<R, MeshT>,
    filename: P,
    title: &str,
) -> Result<(), anyhow::Error>
where
    R: Real,
    MeshT: Mesh3d<R>,
    MeshT::Cell: HasVtkCellType + Sync,
    P: AsRef<Path>,
{
    profile!("write_mesh_vtk");
    write_segments(
        &parallel_encoding::mesh_segments(mesh, title),
        filename.as_ref(),
    )
}

/// Size of the individual write calls
///
/// On Windows, a single write call larger than ~16-24 MiB apparently bypasses the write-back caching
/// and takes as long as the disk needs to store the data (about 10x slower for a 640 MB file on a
/// SATA SSD), while chunks of 1-16 MiB only copy into the cache. On macOS the chunk size makes no
/// difference.
const WRITE_CHUNK_SIZE: usize = 4 << 20;

/// Creates the file (and its parent directories)
fn create_file(filename: &Path) -> Result<std::fs::File, anyhow::Error> {
    if let Some(dir) = filename.parent() {
        create_dir_all(dir).context("Failed to create parent directory of output file")?;
    }
    std::fs::File::create(filename).context("Error while creating VTK output file")
}

/// Encodes the segments of a file in parallel blocks and writes them to the file
fn write_segments(
    segments: &[Box<dyn parallel_encoding::Segment + '_>],
    filename: &Path,
) -> Result<(), anyhow::Error> {
    profile!("encode and write file");
    let mut file = create_file(filename)?;
    parallel_encoding::write_segments(segments, &mut file)
        .context("Error while writing VTK output to file")
}

/// Estimates the size of the binary encoding of a data set (only for inline unstructured grids, zero otherwise)
///
/// The estimate is the size of the data plus a margin for the headers.
fn estimated_binary_size(data: &DataSet) -> usize {
    let attributes_size = |attributes: &Attributes| -> usize {
        attributes
            .point
            .iter()
            .chain(attributes.cell.iter())
            .map(|attribute| match attribute {
                Attribute::DataArray(array) => array.data.num_bytes(),
                Attribute::Field { data_array, .. } => {
                    data_array.iter().map(|array| array.data.num_bytes()).sum()
                }
            })
            .sum()
    };
    let cell_verts_size = |cell_verts: &VertexNumbers| match cell_verts {
        VertexNumbers::Legacy { vertices, .. } => vertices.len() * size_of::<u32>(),
        VertexNumbers::XML {
            connectivity,
            offsets,
        } => (connectivity.len() + offsets.len()) * size_of::<u32>(),
    };

    match data {
        DataSet::UnstructuredGrid { pieces, .. } => pieces
            .iter()
            .map(|piece| match piece {
                Piece::Inline(piece) => {
                    piece.points.num_bytes()
                        + cell_verts_size(&piece.cells.cell_verts)
                        + piece.cells.types.len() * size_of::<u32>()
                        + attributes_size(&piece.data)
                        + (64 << 10)
                }
                _ => 0,
            })
            .sum(),
        _ => 0,
    }
}

/// Tries to read the given VTK file
pub fn read_vtk<P: AsRef<Path>>(filename: P) -> Result<Vtk, anyhow::Error> {
    let filename = filename.as_ref();
    let mut vtk_file = Vtk::import(filename)?;
    vtk_file.load_all_pieces()?;
    Ok(vtk_file)
}

/// Loads all supported pieces of the given VTK file
fn load_pieces(vtk_file: Vtk) -> Result<Vec<DataPiece>, anyhow::Error> {
    let file_path = vtk_file.file_path.as_deref();

    let loaded_pieces = match vtk_file.data {
        DataSet::UnstructuredGrid { pieces, .. } => pieces
            .into_iter()
            .map(|p| p.into_loaded_piece_data(file_path))
            .map(|p| p.map(DataPiece::UnstructuredGrid))
            .collect::<Result<Vec<_>, _>>()?,
        DataSet::PolyData { pieces, .. } => pieces
            .into_iter()
            .map(|p| p.into_loaded_piece_data(file_path))
            .map(|p| p.map(DataPiece::PolyData))
            .collect::<Result<Vec<_>, _>>()?,
        _ => Err(anyhow!(
            "VTK file does not contain supported data set pieces"
        ))?,
    };

    Ok(loaded_pieces)
}

/// Collects the names of all supported attributes in the given slice
fn attribute_names(attributes: &[Attribute]) -> Vec<String> {
    let mut attribute_names = Vec::new();

    for attribute in attributes {
        match attribute {
            // A `DataArray` contains only a single attribute (with a name and values inside of an `IOBuffer`)
            Attribute::DataArray(data) => attribute_names.push(data.name.clone()),
            // A `Field` is an array of array, we only check its children and ignore its own name
            Attribute::Field { data_array, .. } => {
                for data in data_array {
                    attribute_names.push(data.name.clone());
                }
            }
        }
    }

    attribute_names
}

/// Tries to construct a surface mesh from the given grid piece
fn surface_mesh_from_unstructured_grid<R: Real>(
    piece: &UnstructuredGridPiece,
) -> Result<MeshWithData<R, TriMesh3d<R>>, anyhow::Error> {
    let vertices = match &piece.points {
        IOBuffer::F64(coords) => particles_from_coords(coords),
        IOBuffer::F32(coords) => particles_from_coords(coords),
        _ => Err(anyhow!(
            "Point coordinate IOBuffer does not contain f32 or f64 values"
        )),
    }?;

    let triangles = {
        let (num_cells, cell_verts) = match &piece.cells.cell_verts {
            VertexNumbers::Legacy {
                num_cells,
                vertices,
            } => (*num_cells, Cow::Borrowed(vertices)),
            xml @ VertexNumbers::XML { .. } => {
                let (num_cells, cell_verts) = xml.clone().into_legacy();
                (num_cells, Cow::Owned(cell_verts))
            }
        };

        // Sometimes VTK files from paraview start with an empty cell
        let has_empty_cell = cell_verts.first().map(|c| *c == 0).unwrap_or(false);
        let cell_verts = &cell_verts[cell_verts.len().min(has_empty_cell as usize)..];

        if cell_verts.len() % 4 != 0 {
            return Err(anyhow!(
                "Length of cell vertex array is invalid. Expected 4 values per cell (3 for each triangle vertex index + 1 for vertex count). There are {} values for {} cells.",
                cell_verts.len(),
                num_cells
            ));
        }

        cell_verts
            .as_chunks::<4>().0.iter()
            .enumerate()
            .map(|(cell_idx, cell)| {
                let is_triangle = cell[0] == 3;
                is_triangle
                    .then(|| [cell[1] as usize, cell[2] as usize, cell[3] as usize])
                    .ok_or_else(|| anyhow!("Expected only triangle cells. Invalid number of vertex indices ({}) of cell {}", cell[0], cell_idx))
            })
            .try_collect_with_capacity(num_cells as usize)?
    };

    Ok(MeshWithData::new(TriMesh3d {
        vertices,
        triangles,
    }))
}

/// Converts a VTK IOBuffer to the corresponding supported AttributeData
fn try_convert_io_buffer_to_attribute<R: Real>(
    io_buffer: &vtkio::model::IOBuffer,
    num_comp: usize,
) -> Result<OwnedAttributeData<R>, anyhow::Error> {
    match num_comp {
        1 => match &io_buffer {
            IOBuffer::U32(vec) => io_utils::try_convert_scalar_slice(vec, R::from_u32)
                .map(|v| OwnedAttributeData::ScalarReal(v.into())),
            IOBuffer::F32(vec) => io_utils::try_convert_scalar_slice(vec, R::from_f32)
                .map(|v| OwnedAttributeData::ScalarReal(v.into())),
            IOBuffer::F64(vec) => io_utils::try_convert_scalar_slice(vec, R::from_f64)
                .map(|v| OwnedAttributeData::ScalarReal(v.into())),
            _ => Err(anyhow!("Unsupported IOBuffer scalar data type")),
        },
        3 => match &io_buffer {
            IOBuffer::F32(coords) => {
                particles_from_coords(coords).map(|p| OwnedAttributeData::Vector3Real(p.into()))
            }
            IOBuffer::F64(coords) => {
                particles_from_coords(coords).map(|p| OwnedAttributeData::Vector3Real(p.into()))
            }
            _ => Err(anyhow!("Unsupported IOBuffer vector data type")),
        },
        _ => Err(anyhow!(
            "Unsupported number of components ({}) in VTK IO buffer",
            num_comp
        )),
    }
}

/// Tries to convert a vector of consecutive coordinate triplets into a vector of `Vector3`, also converts between floating point types
fn particles_from_coords<RealOut: Real, RealIn: Real>(
    coords: &[RealIn],
) -> Result<Vec<Vector3<RealOut>>, anyhow::Error> {
    io_utils::try_convert_scalar_slice_to_vectors(coords, |v| v.try_convert())
        .context(anyhow!("failed to convert particle coordinates"))
}

/// Wrapper for a slice of particle positions for converting it into a VTK `UnstructuredGridPiece`
struct Particles<'a, R: Real>(&'a [Vector3<R>]);

impl<'a, R> From<Particles<'a, R>> for UnstructuredGridPiece
where
    R: Real,
{
    fn from(particles: Particles<'a, R>) -> Self {
        let particles = particles.0;

        let points = {
            let mut points: Vec<R> = Vec::with_capacity(particles.len() * 3);
            for p in particles.iter() {
                points.extend(p.as_slice());
            }
            points
        };

        // Each particle has a cell of type `Vertex`
        let cell_types = vec![CellType::Vertex; particles.len()];

        let vertices = {
            let mut vertices = Vec::with_capacity(particles.len() * (1 + 1));
            for i in 0..particles.len() {
                // Number of vertices of the cell
                vertices.push(1);
                // Vertex index
                vertices.push(i as u32);
            }
            vertices
        };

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

#[cfg(test)]
pub mod test {
    use super::*;
    use crate::mesh::{MixedTriQuadMesh3d, TriangleOrQuadCell};

    #[test]
    fn test_estimated_binary_size() -> Result<(), anyhow::Error> {
        let n = 10_000;
        let mut mesh = MeshWithData::new(TriMesh3d::<f32> {
            vertices: (0..n).map(|i| Vector3::new(i as f32, 0.5, -1.0)).collect(),
            triangles: (0..n).map(|i| [i, (i + 1) % n, (i + 2) % n]).collect(),
        });
        mesh.point_attributes
            .push(OwnedMeshAttribute::new_real_vector3(
                "normals",
                vec![Vector3::new(0.0, 0.0, 1.0); n],
            ));
        mesh.point_attributes.push(OwnedMeshAttribute::new(
            "ids",
            (0..n as u64).collect::<Vec<_>>(),
        ));
        mesh.cell_attributes
            .push(OwnedMeshAttribute::new_real_scalar("quality", vec![1.0; n]));

        let data = (&mesh).into_dataset();
        let estimate = estimated_binary_size(&data);
        let mut buffer = Vec::new();
        buffer.write_vtk_be(Vtk {
            version: Version::new_legacy(4, 2),
            title: "test".to_string(),
            file_path: None,
            byte_order: ByteOrder::BigEndian,
            data,
        })?;

        // The estimate covers the whole file with a small margin for the headers
        assert!(estimate >= buffer.len(), "{estimate} < {}", buffer.len());
        assert!(estimate - buffer.len() <= 64 << 10);
        Ok(())
    }

    /// Encodes the data set with the parallel encoder and with `vtkio`, returns both results
    fn encode_both(data: DataSet) -> (Option<Vec<u8>>, Vec<u8>) {
        let vtk = Vtk {
            version: Version::new_legacy(4, 2),
            title: "test title".to_string(),
            file_path: None,
            byte_order: ByteOrder::BigEndian,
            data,
        };
        let parallel = parallel_encoding::encode_be(&vtk);
        let mut reference = Vec::new();
        reference.write_vtk_be(vtk).unwrap();
        (parallel, reference)
    }

    /// The parallel encoder has to write exactly the same bytes as `vtkio` for all data sets it supports
    #[test]
    fn test_parallel_encoding_identical_to_vtkio() {
        use vtkio::model::{
            Attribute, Attributes, CellType, Cells, DataArray, ElementType, FieldArray, Piece,
            UnstructuredGridPiece, VertexNumbers,
        };

        // Meshes as written by the reconstruction (large enough for several parallel chunks)
        let n = 70_000;
        let mut mesh = MeshWithData::new(TriMesh3d::<f32> {
            vertices: (0..n)
                .map(|i| Vector3::new(i as f32, 0.5, -1.0 / (i + 1) as f32))
                .collect(),
            triangles: (0..n).map(|i| [i, (i + 1) % n, (i + 2) % n]).collect(),
        });
        mesh.point_attributes
            .push(OwnedMeshAttribute::new_real_vector3(
                "normals",
                (0..n)
                    .map(|i| Vector3::new(0.0, i as f32, 1.0))
                    .collect::<Vec<_>>(),
            ));
        mesh.point_attributes.push(OwnedMeshAttribute::new(
            "ids",
            (0..n as u64).collect::<Vec<_>>(),
        ));
        mesh.cell_attributes
            .push(OwnedMeshAttribute::new_real_scalar(
                "quality",
                (0..n).map(|i| i as f32 * 0.25).collect::<Vec<_>>(),
            ));
        let mesh_f64 = MeshWithData::new(TriMesh3d::<f64> {
            vertices: (0..n)
                .map(|i| Vector3::new(i as f64, 0.5, -1.0 / (i + 1) as f64))
                .collect(),
            triangles: (0..n).map(|i| [i, (i + 1) % n, (i + 2) % n]).collect(),
        });
        let empty_mesh = MeshWithData::new(TriMesh3d::<f32>::default());

        // All supported attribute types and element types
        let piece = UnstructuredGridPiece {
            points: IOBuffer::F64(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            cells: Cells {
                cell_verts: VertexNumbers::Legacy {
                    num_cells: 2,
                    vertices: vec![3, 0, 1, 2, 2, 1, 2],
                },
                types: vec![CellType::Triangle, CellType::Line],
            },
            data: Attributes {
                point: vec![
                    Attribute::DataArray(DataArray {
                        name: "scalars2".to_string(),
                        elem: ElementType::Scalars {
                            num_comp: 2,
                            lookup_table: Some("table".to_string()),
                        },
                        data: IOBuffer::I16(vec![-1, 2, -3, 4, -5, 6]),
                    }),
                    Attribute::DataArray(DataArray {
                        name: "normals".to_string(),
                        elem: ElementType::Normals,
                        data: IOBuffer::F32(vec![0.5; 9]),
                    }),
                    Attribute::DataArray(DataArray {
                        name: "bytes".to_string(),
                        elem: ElementType::Scalars {
                            num_comp: 1,
                            lookup_table: None,
                        },
                        data: IOBuffer::U8(vec![1, 2, 255]),
                    }),
                    Attribute::Field {
                        name: "field".to_string(),
                        data_array: vec![
                            FieldArray {
                                name: "a".to_string(),
                                elem: 3,
                                data: IOBuffer::I8(vec![-1, 0, 1, 2, 3, 4, 5, 6, 7]),
                            },
                            FieldArray {
                                name: "b".to_string(),
                                elem: 1,
                                data: IOBuffer::U16(vec![7, 8, 9]),
                            },
                        ],
                    },
                ],
                cell: vec![
                    Attribute::DataArray(DataArray {
                        name: "vectors".to_string(),
                        elem: ElementType::Vectors,
                        data: IOBuffer::I64(vec![-1, 2, -3, 4, -5, 6]),
                    }),
                    Attribute::DataArray(DataArray {
                        name: "flags".to_string(),
                        elem: ElementType::Scalars {
                            num_comp: 1,
                            lookup_table: None,
                        },
                        data: IOBuffer::U32(vec![u32::MAX, 3]),
                    }),
                ],
            },
        };
        let custom = DataSet::UnstructuredGrid {
            meta: None,
            pieces: vec![Piece::Inline(Box::new(piece))],
        };

        for (case, data) in [
            ("mesh f32", (&mesh).into_dataset()),
            ("mesh f64", (&mesh_f64).into_dataset()),
            ("empty mesh", (&empty_mesh).into_dataset()),
            ("custom attributes", custom),
        ] {
            let (parallel, reference) = encode_both(data);
            let parallel = parallel.unwrap_or_else(|| panic!("{case} is not supported"));
            assert_eq!(parallel.len(), reference.len(), "{case}");
            assert!(parallel == reference, "{case}: encoded files differ");
        }

        // Unsupported element types fall back to `vtkio`
        let piece = UnstructuredGridPiece {
            points: IOBuffer::F32(vec![0.0; 3]),
            cells: Cells {
                cell_verts: VertexNumbers::Legacy {
                    num_cells: 1,
                    vertices: vec![1, 0],
                },
                types: vec![CellType::Vertex],
            },
            data: Attributes {
                point: vec![Attribute::DataArray(DataArray {
                    name: "generic".to_string(),
                    elem: ElementType::Generic(3),
                    data: IOBuffer::F32(vec![0.0; 3]),
                })],
                cell: Vec::new(),
            },
        };
        let (parallel, _) = encode_both(DataSet::UnstructuredGrid {
            meta: None,
            pieces: vec![Piece::Inline(Box::new(piece))],
        });
        assert!(parallel.is_none());
    }

    /// Encodes the mesh directly and through `vtkio` (also in tiny blocks), checks that all encodings are identical
    fn assert_mesh_encoding_identical_to_vtkio<R, MeshT>(case: &str, mesh: &MeshWithData<R, MeshT>)
    where
        R: Real,
        MeshT: Mesh3d<R>,
        MeshT::Cell: HasVtkCellType + Sync,
        for<'a> &'a MeshWithData<R, MeshT>: IntoVtkDataSet,
    {
        let (_, reference) = encode_both(mesh.into_dataset());
        let segments = parallel_encoding::mesh_segments(mesh, "test title");
        let mut direct = Vec::new();
        parallel_encoding::write_segments(&segments, &mut direct).unwrap();
        assert_eq!(direct.len(), reference.len(), "{case}");
        assert!(direct == reference, "{case}: encoded files differ");
        for block_size in parallel_encoding::test_block_sizes(reference.len()) {
            let blocks = parallel_encoding::encode_with_block_size(&segments, block_size);
            assert!(
                blocks == reference,
                "{case}: blocks of {block_size} bytes differ"
            );
        }
    }

    /// Encoding meshes directly has to write exactly the same bytes as `vtkio` for the data set of the mesh
    #[test]
    fn test_mesh_encoding_identical_to_vtkio() {
        // Large enough for several parallel chunks
        let n = 70_000;
        let mut mesh = MeshWithData::new(TriMesh3d::<f32> {
            vertices: (0..n)
                .map(|i| Vector3::new(i as f32, 0.5, -1.0 / (i + 1) as f32))
                .collect(),
            triangles: (0..n).map(|i| [i, (i + 1) % n, (i + 2) % n]).collect(),
        });
        mesh.point_attributes
            .push(OwnedMeshAttribute::new_real_vector3(
                "normals",
                (0..n)
                    .map(|i| Vector3::new(0.0, i as f32, 1.0))
                    .collect::<Vec<_>>(),
            ));
        mesh.point_attributes.push(OwnedMeshAttribute::new(
            "ids",
            (0..n as u64).map(|i| i << 40 | i).collect::<Vec<_>>(),
        ));
        mesh.cell_attributes
            .push(OwnedMeshAttribute::new_real_scalar(
                "quality",
                (0..n).map(|i| i as f32 * 0.25).collect::<Vec<_>>(),
            ));
        assert_mesh_encoding_identical_to_vtkio("mesh f32", &mesh);

        let mut mesh_f64 = MeshWithData::new(TriMesh3d::<f64> {
            vertices: (0..n)
                .map(|i| Vector3::new(i as f64, 0.5, -1.0 / (i + 1) as f64))
                .collect(),
            triangles: (0..n).map(|i| [i, (i + 1) % n, (i + 2) % n]).collect(),
        });
        mesh_f64
            .point_attributes
            .push(OwnedMeshAttribute::new_real_scalar(
                "values",
                (0..n).map(|i| i as f64 / 3.0).collect::<Vec<_>>(),
            ));
        mesh_f64
            .cell_attributes
            .push(OwnedMeshAttribute::new_real_vector3(
                "directions",
                (0..n)
                    .map(|i| Vector3::new(1.0, -(i as f64), 0.1))
                    .collect::<Vec<_>>(),
            ));
        assert_mesh_encoding_identical_to_vtkio("mesh f64", &mesh_f64);

        assert_mesh_encoding_identical_to_vtkio(
            "empty mesh",
            &MeshWithData::new(TriMesh3d::<f32>::default()),
        );

        // A small mesh with attributes, also written in blocks of a few bytes
        let m = 100;
        let mut small = MeshWithData::new(TriMesh3d::<f32> {
            vertices: (0..m).map(|i| Vector3::new(i as f32, 0.5, 2.0)).collect(),
            triangles: (0..m).map(|i| [i, (i + 1) % m, (i + 2) % m]).collect(),
        });
        small
            .point_attributes
            .push(OwnedMeshAttribute::new_real_vector3(
                "normals",
                (0..m)
                    .map(|i| Vector3::new(1.0, i as f32, 0.0))
                    .collect::<Vec<_>>(),
            ));
        small.cell_attributes.push(OwnedMeshAttribute::new(
            "ids",
            (0..m as u64).collect::<Vec<_>>(),
        ));
        assert_mesh_encoding_identical_to_vtkio("small mesh", &small);

        // Cells with different numbers of vertices and only quads
        let vertices = (0..n)
            .map(|i| Vector3::new(i as f32, 1.0, 2.0))
            .collect::<Vec<_>>();
        let mixed = MeshWithData::new(MixedTriQuadMesh3d::<f32> {
            vertices: vertices.clone(),
            cells: (0..n)
                .map(|i| match i % 3 {
                    0 => TriangleOrQuadCell::Tri([i, (i + 1) % n, (i + 2) % n]),
                    _ => TriangleOrQuadCell::Quad([i, (i + 1) % n, (i + 2) % n, (i + 3) % n]),
                })
                .collect(),
        });
        assert_mesh_encoding_identical_to_vtkio("triangles and quads", &mixed);
        let quads = MeshWithData::new(MixedTriQuadMesh3d::<f32> {
            vertices,
            cells: (0..n)
                .map(|i| TriangleOrQuadCell::Quad([i, (i + 1) % n, (i + 2) % n, (i + 3) % n]))
                .collect(),
        });
        assert_mesh_encoding_identical_to_vtkio("quads", &quads);
    }

    /// Writing a mesh file directly gives the same file as writing it through `vtkio` data sets
    #[test]
    fn test_write_mesh_vtk_identical_to_write_vtk() -> Result<(), anyhow::Error> {
        let n = 1000;
        let mut mesh = MeshWithData::new(TriMesh3d::<f32> {
            vertices: (0..n).map(|i| Vector3::new(i as f32, 0.5, -1.0)).collect(),
            triangles: (0..n).map(|i| [i, (i + 1) % n, (i + 2) % n]).collect(),
        });
        mesh.point_attributes
            .push(OwnedMeshAttribute::new_real_scalar("weights", vec![0.5; n]));

        let dir = std::env::temp_dir().join(format!("splashsurf_vtk_test_{}", std::process::id()));
        let direct = dir.join("direct.vtk");
        let via_vtkio = dir.join("via_vtkio.vtk");
        write_mesh_vtk(&mesh, &direct, "mesh")?;
        write_vtk(&mesh, &via_vtkio, "mesh")?;
        let identical = std::fs::read(&direct)? == std::fs::read(&via_vtkio)?;
        std::fs::remove_dir_all(&dir)?;
        assert!(identical, "the written files differ");
        Ok(())
    }

    fn test_load_num_particles<P: AsRef<Path>>(
        input_file: P,
        num_particles: usize,
    ) -> Result<(), anyhow::Error> {
        let input_file = input_file.as_ref();
        let particles: Vec<Vector3<f32>> = particles_from_vtk(input_file).with_context(|| {
            format!(
                "Failed to load surface mesh from file \"{}\"",
                input_file.display()
            )
        })?;

        assert_eq!(particles.len(), num_particles);

        Ok(())
    }

    #[test]
    #[ignore = "Disabled due to vtkio/XML parser not supporting raw embedded binary data (https://github.com/elrnv/vtkio/issues/27)"]
    fn test_cube_8_particles_from_vtu() -> Result<(), anyhow::Error> {
        test_load_num_particles("../data/cube_8_particles.vtu", 8)
    }

    #[test]
    #[ignore = "Disabled due to bug in vtkio, waiting for new release (https://github.com/elrnv/vtkio/issues/21#issuecomment-1513195315)"]
    fn test_cube_8_particles_from_vtk() -> Result<(), anyhow::Error> {
        test_load_num_particles("../data/cube_8_particles.vtk", 8)
    }

    #[test]
    fn test_double_dam_break_4732_particles_from_vtk() -> Result<(), anyhow::Error> {
        test_load_num_particles("../data/double_dam_break_frame_01_4732_particles.vtk", 4732)
    }

    #[test]
    fn test_fluid_250_particles_from_vtu_encoded() -> Result<(), anyhow::Error> {
        test_load_num_particles("../data/fluid_encoded_250_particles.vtu", 250)
    }

    #[test]
    #[ignore = "Disabled due to vtkio/XML parser not supporting raw embedded binary data (https://github.com/elrnv/vtkio/issues/27)"]
    fn test_fluid_250_particles_from_vtu() -> Result<(), anyhow::Error> {
        test_load_num_particles("../data/fluid_250_particles.vtu", 250)
    }
}

/// Parallel streaming big endian encoding of legacy VTK files with the same bytes as `vtkio`
///
/// Supports unstructured grids with a single inline piece (legacy cell numbering) and point/cell attributes
/// that are scalars, vectors, normals or fields, either given as a `vtkio` data set or directly as a mesh
/// with attributes (without converting it to `vtkio` types first). The file is described as a list of
/// segments (the headers and line breaks as written by `vtkio`, and the binary arrays). It is encoded in
/// blocks of 16 MiB: the arrays of a block are encoded in parallel while the previous block is written,
/// so the encoded file is never held in memory as a whole. Encoding the arrays element by element through
/// `vtkio` is sequential and takes a large part of the time to write big meshes.
///
/// The output has to stay byte-identical to `vtkio` (checked by the tests below): the separators of the text
/// segments (e.g. `"\n\nCELLS ..."`, `"\nCELL_DATA ..."` and the line breaks around attributes) reproduce the
/// `writeln!` calls of `vtkio`'s legacy writer (`write_buf`, `write_attrib_data` and `write_attributes` in
/// `vtkio::writer`), and [`vtk_segments`] and [`mesh_segments`] have to write the same sequence. To extend it:
/// - a new attribute kind needs its header in `push_attributes`/`push_mesh_attributes` and a
///   `buffer_segment`/`real_segment` for its values,
/// - a new cell type needs implementations of `HasVtkCellType` and `CellConnectivity`,
/// - for anything else, the builders return `None` and `write_vtk` falls back to `vtkio`.
mod parallel_encoding {
    use crate::Real;
    use crate::mesh::vtk_helper::HasVtkCellType;
    use crate::mesh::{AttributeData, CellConnectivity, Mesh3d, MeshWithData, OwnedMeshAttribute};
    use nalgebra::Vector3;
    use rayon::prelude::*;
    use std::io::{self, Write};
    use std::ops::Range;
    use vtkio::IOBuffer;
    use vtkio::model::{
        Attribute, Attributes, DataArray, DataSet, ElementType, Piece, ScalarType, VertexNumbers,
        Vtk,
    };

    /// Number of elements of a segment encoded per parallel task (256 KiB of `f32` points, 1 MiB of triangles:
    /// large enough to make the task overhead negligible, small enough for all threads to get work per block)
    const CHUNK_SIZE: usize = 1 << 16;
    /// Maximum size of the blocks that are encoded in parallel and written one after another (two of them are
    /// held in memory: large enough that the parallel encoding of a block stays hidden behind the write of the
    /// previous one, small compared to the file)
    const BLOCK_SIZE: usize = 16 << 20;
    /// Size of the individual write calls (see [`super::WRITE_CHUNK_SIZE`])
    const WRITE_SIZE: usize = super::WRITE_CHUNK_SIZE;

    /// Part of the encoded file: a sequence of elements with the same encoded size
    pub(super) trait Segment: Sync {
        /// Number of bytes of an encoded element
        fn element_size(&self) -> usize;
        /// Number of elements of the segment
        fn num_elements(&self) -> usize;
        /// Encodes the given range of elements into the buffer (of the length of the encoded elements)
        fn encode(&self, elements: Range<usize>, out: &mut [u8]);
    }

    pub(super) type Segments<'a> = Vec<Box<dyn Segment + 'a>>;

    /// Text of a header or line break (one byte per element)
    struct Text(String);

    impl Segment for Text {
        fn element_size(&self) -> usize {
            1
        }

        fn num_elements(&self) -> usize {
            self.0.len()
        }

        fn encode(&self, elements: Range<usize>, out: &mut [u8]) {
            out.copy_from_slice(&self.0.as_bytes()[elements]);
        }
    }

    /// Values encoded with a function returning the `N` bytes of a value
    struct Values<'a, T, F, const N: usize> {
        values: &'a [T],
        to_bytes: F,
    }

    impl<T: Sync, F: Fn(&T) -> [u8; N] + Sync, const N: usize> Segment for Values<'_, T, F, N> {
        fn element_size(&self) -> usize {
            N
        }

        fn num_elements(&self) -> usize {
            self.values.len()
        }

        fn encode(&self, elements: Range<usize>, out: &mut [u8]) {
            for (o, v) in out
                .as_chunks_mut::<N>()
                .0
                .iter_mut()
                .zip(&self.values[elements])
            {
                *o = (self.to_bytes)(v);
            }
        }
    }

    /// Cells that all have the same number of vertices, each encoded as its number of vertices followed by the vertex indices (as `u32`)
    struct UniformCells<'a, C> {
        cells: &'a [C],
        num_vertices: usize,
    }

    impl<C: CellConnectivity + Sync> Segment for UniformCells<'_, C> {
        fn element_size(&self) -> usize {
            (self.num_vertices + 1) * size_of::<u32>()
        }

        fn num_elements(&self) -> usize {
            self.cells.len()
        }

        fn encode(&self, elements: Range<usize>, out: &mut [u8]) {
            let count = (self.num_vertices as u32).to_be_bytes();
            for (o, cell) in out
                .chunks_exact_mut(self.element_size())
                .zip(&self.cells[elements])
            {
                let (o_count, o_vertices) = o.split_at_mut(size_of::<u32>());
                o_count.copy_from_slice(&count);
                for (o, &v) in o_vertices
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(cell.vertices())
                {
                    *o = (v as u32).to_be_bytes();
                }
            }
        }
    }

    /// Owned `u32` values (for the connectivity of cells with different numbers of vertices)
    struct OwnedU32(Vec<u32>);

    impl Segment for OwnedU32 {
        fn element_size(&self) -> usize {
            size_of::<u32>()
        }

        fn num_elements(&self) -> usize {
            self.0.len()
        }

        fn encode(&self, elements: Range<usize>, out: &mut [u8]) {
            for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(&self.0[elements]) {
                *o = v.to_be_bytes();
            }
        }
    }

    fn text<'a>(text: String) -> Box<dyn Segment + 'a> {
        Box::new(Text(text))
    }

    fn values<'a, T: Sync, const N: usize>(
        values: &'a [T],
        to_bytes: impl Fn(&T) -> [u8; N] + Sync + 'a,
    ) -> Box<dyn Segment + 'a> {
        Box::new(Values { values, to_bytes })
    }

    /// Returns the segment of a binary array, `None` for bit arrays (not supported)
    fn buffer_segment(buf: &IOBuffer) -> Option<Box<dyn Segment + '_>> {
        Some(match buf {
            IOBuffer::Bit(_) => return None,
            IOBuffer::U8(v) => values(v, |&x| [x]),
            IOBuffer::I8(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::U16(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::I16(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::U32(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::I32(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::U64(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::I64(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::F32(v) => values(v, |x| x.to_be_bytes()),
            IOBuffer::F64(v) => values(v, |x| x.to_be_bytes()),
        })
    }

    /// Returns the `vtkio` scalar type of the `Real` type (`f32` or `f64`)
    fn real_scalar_type<R: Real>() -> ScalarType {
        match size_of::<R>() {
            4 => ScalarType::F32,
            8 => ScalarType::F64,
            _ => unreachable!("Real is either f32 or f64"),
        }
    }

    /// Returns the segment of `Real` values, encoded like the `f32` or `f64` values `vtkio` gets from the mesh
    fn real_segment<R: Real>(reals: &[R]) -> Box<dyn Segment + '_> {
        match real_scalar_type::<R>() {
            ScalarType::F32 => values(bytemuck::cast_slice::<R, f32>(reals), |x| x.to_be_bytes()),
            _ => values(bytemuck::cast_slice::<R, f64>(reals), |x| x.to_be_bytes()),
        }
    }

    /// Returns the segments of the given `vtkio` data set or `None` if it is not supported (then use `vtkio`)
    pub(super) fn vtk_segments(vtk: &Vtk) -> Option<Segments<'_>> {
        let version = vtk.version.to_legacy();
        if version.0 >= 5 {
            return None;
        }
        let DataSet::UnstructuredGrid { pieces, .. } = &vtk.data else {
            return None;
        };
        let [Piece::Inline(piece)] = pieces.as_slice() else {
            return None;
        };
        // `vertices` contains the number of vertices of each cell followed by its vertex indices
        let VertexNumbers::Legacy {
            num_cells,
            vertices,
        } = &piece.cells.cell_verts
        else {
            return None;
        };
        let num_points = piece.points.len() / 3;

        let mut segments = vec![
            text(file_header(
                version,
                &vtk.title,
                num_points,
                piece.points.scalar_type(),
            )),
            buffer_segment(&piece.points)?,
            text(format!("\n\nCELLS {} {}\n", num_cells, vertices.len())),
            values(vertices, |x| x.to_be_bytes()),
            text(format!("\n\nCELL_TYPES {}\n", piece.cells.types.len())),
            values(&piece.cells.types, |&t| (t as i32).to_be_bytes()),
            text(format!("\n\nPOINT_DATA {}\n", num_points)),
        ];
        let Attributes { point, cell } = &piece.data;
        push_attributes(&mut segments, point)?;
        segments.push(text(format!("\nCELL_DATA {}\n", num_cells)));
        push_attributes(&mut segments, cell)?;
        segments.push(text("\n".to_string()));
        Some(segments)
    }

    /// Returns the segments of a mesh with its attributes (the same file as `vtkio` writes for the data set of the mesh)
    pub(super) fn mesh_segments<'a, R, MeshT>(
        mesh: &'a MeshWithData<R, MeshT>,
        title: &str,
    ) -> Segments<'a>
    where
        R: Real,
        MeshT: Mesh3d<R>,
        MeshT::Cell: HasVtkCellType + Sync,
    {
        let points = mesh.mesh.vertices();
        let cells = mesh.mesh.cells();
        let num_vertices = MeshT::Cell::expected_num_vertices();
        let (cell_segment, num_cell_values): (Box<dyn Segment>, usize) =
            if cells.par_iter().all(|c| c.num_vertices() == num_vertices) {
                let segment = UniformCells {
                    cells,
                    num_vertices,
                };
                let num_values = segment.element_size() / size_of::<u32>() * cells.len();
                (Box::new(segment), num_values)
            } else {
                // Cells with different numbers of vertices (e.g. the triangles and quads of meshes with
                // generated quads) are collected into one connectivity array first (sequentially)
                let mut vertices = Vec::with_capacity(cells.len() * (num_vertices + 1));
                for cell in cells {
                    vertices.push(cell.num_vertices() as u32);
                    vertices.extend(cell.vertices().iter().map(|&v| v as u32));
                }
                let num_values = vertices.len();
                (Box::new(OwnedU32(vertices)), num_values)
            };

        let mut segments = vec![
            text(file_header(
                (4, 2),
                title,
                points.len(),
                real_scalar_type::<R>(),
            )),
            real_segment(bytemuck::cast_slice::<Vector3<R>, R>(points)),
            text(format!("\n\nCELLS {} {}\n", cells.len(), num_cell_values)),
            cell_segment,
            text(format!("\n\nCELL_TYPES {}\n", cells.len())),
            values(cells, |c| (c.vtk_cell_type() as i32).to_be_bytes()),
            text(format!("\n\nPOINT_DATA {}\n", points.len())),
        ];
        push_mesh_attributes(&mut segments, &mesh.point_attributes);
        segments.push(text(format!("\nCELL_DATA {}\n", cells.len())));
        push_mesh_attributes(&mut segments, &mesh.cell_attributes);
        segments.push(text("\n".to_string()));
        segments
    }

    /// Header of the file up to the points
    fn file_header(
        version: (u32, u32),
        title: &str,
        num_points: usize,
        scalar_type: ScalarType,
    ) -> String {
        format!(
            "# vtk DataFile Version {}.{}\n{}\nBINARY\n\nDATASET UNSTRUCTURED_GRID\nPOINTS {} {}\n",
            version.0, version.1, title, num_points, scalar_type
        )
    }

    /// Adds the segments of the given attributes (with the same headers as `vtkio`), returns `None` for unsupported attributes
    fn push_attributes<'a>(segments: &mut Segments<'a>, attributes: &'a [Attribute]) -> Option<()> {
        for attribute in attributes {
            match attribute {
                Attribute::DataArray(DataArray { name, elem, data }) => {
                    let header = match elem {
                        ElementType::Scalars {
                            num_comp,
                            lookup_table,
                        } => scalars_header(
                            name,
                            data.scalar_type(),
                            *num_comp,
                            lookup_table.as_deref(),
                        ),
                        ElementType::Vectors => {
                            format!("\nVECTORS {} {}\n", name, data.scalar_type())
                        }
                        ElementType::Normals => {
                            format!("\nNORMALS {} {}\n", name, data.scalar_type())
                        }
                        _ => return None,
                    };
                    segments.push(text(header));
                    segments.push(buffer_segment(data)?);
                    segments.push(text("\n".to_string()));
                }
                Attribute::Field { name, data_array } => {
                    segments.push(text(format!("\nFIELD {} {}\n", name, data_array.len())));
                    for array in data_array {
                        if array.elem == 0 {
                            return None;
                        }
                        segments.push(text(format!(
                            "{} {} {} {}\n",
                            array.name,
                            array.elem,
                            array.data.len() / array.elem as usize,
                            array.data.scalar_type()
                        )));
                        segments.push(buffer_segment(&array.data)?);
                        segments.push(text("\n".to_string()));
                    }
                }
            }
        }
        Some(())
    }

    /// Adds the segments of mesh attributes, written as scalars like by `MeshAttribute::to_vtk_attribute`
    fn push_mesh_attributes<'a, R: Real>(
        segments: &mut Segments<'a>,
        attributes: &'a [OwnedMeshAttribute<R>],
    ) {
        for attribute in attributes {
            let (scalar_type, num_comp, data) = match &attribute.data {
                AttributeData::ScalarU64(v) => {
                    (ScalarType::U64, 1, values(v.as_ref(), |x| x.to_be_bytes()))
                }
                AttributeData::ScalarReal(v) => {
                    (real_scalar_type::<R>(), 1, real_segment(v.as_ref()))
                }
                AttributeData::Vector3Real(v) => (
                    real_scalar_type::<R>(),
                    3,
                    real_segment(bytemuck::cast_slice::<Vector3<R>, R>(v.as_ref())),
                ),
            };
            segments.push(text(scalars_header(
                &attribute.name,
                scalar_type,
                num_comp,
                None,
            )));
            segments.push(data);
            segments.push(text("\n".to_string()));
        }
    }

    fn scalars_header(
        name: &str,
        scalar_type: ScalarType,
        num_comp: u32,
        lookup_table: Option<&str>,
    ) -> String {
        format!(
            "\nSCALARS {} {} {}\nLOOKUP_TABLE {}\n",
            name,
            scalar_type,
            num_comp,
            lookup_table.unwrap_or("default")
        )
    }

    /// Ranges of elements of the segments that are encoded together
    type Block = Vec<(usize, Range<usize>)>;

    /// Splits the segments into blocks of at most `block_size` bytes (or a single element if it is larger)
    fn split_into_blocks(segments: &[Box<dyn Segment + '_>], block_size: usize) -> Vec<Block> {
        let mut blocks = Vec::new();
        let mut block = Block::new();
        let mut block_len = 0;
        for (index, segment) in segments.iter().enumerate() {
            let element_size = segment.element_size();
            let num_elements = segment.num_elements();
            let mut start = 0;
            while start < num_elements {
                let mut fitting = block_size.saturating_sub(block_len) / element_size;
                if fitting == 0 {
                    if block_len > 0 {
                        blocks.push(std::mem::take(&mut block));
                        block_len = 0;
                        continue;
                    }
                    fitting = 1;
                }
                let end = num_elements.min(start + fitting);
                block.push((index, start..end));
                block_len += (end - start) * element_size;
                start = end;
            }
        }
        if !block.is_empty() {
            blocks.push(block);
        }
        blocks
    }

    /// Encodes the block in parallel chunks into the buffer (resized to the length of the block)
    fn encode_block(segments: &[Box<dyn Segment + '_>], block: &Block, out: &mut Vec<u8>) {
        let len = block
            .iter()
            .map(|(index, range)| range.len() * segments[*index].element_size())
            .sum();
        out.resize(len, 0);

        let mut tasks = Vec::new();
        let mut rest = out.as_mut_slice();
        for (index, range) in block {
            let segment = &segments[*index];
            let mut start = range.start;
            while start < range.end {
                let end = range.end.min(start + CHUNK_SIZE);
                let (out, tail) = rest.split_at_mut((end - start) * segment.element_size());
                tasks.push((segment, start..end, out));
                rest = tail;
                start = end;
            }
        }
        tasks
            .into_par_iter()
            .for_each(|(segment, range, out)| segment.encode(range, out));
    }

    /// Encodes the segments block by block and writes them, encoding the next block while the previous one is written
    pub(super) fn write_segments<W: Write + Send>(
        segments: &[Box<dyn Segment + '_>],
        writer: &mut W,
    ) -> io::Result<()> {
        write_segments_with_block_size(segments, writer, BLOCK_SIZE)
    }

    /// Implementation of [`write_segments`] with blocks of at most `block_size` bytes (tests use tiny blocks)
    fn write_segments_with_block_size<W: Write + Send>(
        segments: &[Box<dyn Segment + '_>],
        writer: &mut W,
        block_size: usize,
    ) -> io::Result<()> {
        let blocks = split_into_blocks(segments, block_size);
        let mut current = Vec::new();
        let mut next = Vec::new();
        if let Some(first) = blocks.first() {
            encode_block(segments, first, &mut current);
        }
        for i in 0..blocks.len() {
            let (written, ()) = rayon::join(
                || {
                    current
                        .chunks(WRITE_SIZE)
                        .try_for_each(|chunk| writer.write_all(chunk))
                },
                || {
                    if let Some(block) = blocks.get(i + 1) {
                        encode_block(segments, block, &mut next);
                    }
                },
            );
            written?;
            std::mem::swap(&mut current, &mut next);
        }
        Ok(())
    }

    /// Returns the encoded file or `None` if the data set is not supported
    ///
    /// Also checks that writing the file in tiny blocks gives the same bytes (see [`encode_with_block_size`]).
    #[cfg(test)]
    pub(super) fn encode_be(vtk: &Vtk) -> Option<Vec<u8>> {
        let segments = vtk_segments(vtk)?;
        let mut buffer = Vec::new();
        write_segments(&segments, &mut buffer).unwrap();
        for block_size in test_block_sizes(buffer.len()) {
            assert!(
                encode_with_block_size(&segments, block_size) == buffer,
                "blocks of {block_size} bytes differ"
            );
        }
        Some(buffer)
    }

    /// Block sizes for the tests of a file of the given size
    ///
    /// The files of the tests are smaller than [`BLOCK_SIZE`], with these sizes they are written in many blocks,
    /// so that the double buffering of the write loop and the encoding across block boundaries are tested (the
    /// last block is usually shorter than the previous ones, the odd sizes split elements). Blocks of a few
    /// bytes are only used for small files to keep the number of blocks (and the test time) bounded.
    #[cfg(test)]
    pub(super) fn test_block_sizes(file_size: usize) -> Vec<usize> {
        let mut sizes = vec![4099, 1 << 16];
        if file_size <= 1 << 16 {
            sizes.push(7);
        }
        sizes
    }

    /// Encodes the file with the pipelined write loop in blocks of at most `block_size` bytes
    #[cfg(test)]
    pub(super) fn encode_with_block_size(
        segments: &[Box<dyn Segment + '_>],
        block_size: usize,
    ) -> Vec<u8> {
        let mut buffer = Vec::new();
        write_segments_with_block_size(segments, &mut buffer, block_size).unwrap();
        buffer
    }
}

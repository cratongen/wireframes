use std::path::PathBuf;

use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use wireframes_core::units::length_factor;
use wireframes_io::{Data, DxfEntity, Format, ReadOptions, WriteOptions};

use crate::containers::{PyMesh, PyPointSet, PyPolylines, PyUnstructuredGrid, register_items};
use crate::errors::{invalid, to_py};

fn load(
    py: Python,
    path: &PathBuf,
    crs: Option<String>,
    length_unit: Option<String>,
) -> PyResult<Data> {
    let data = py
        .detach(|| wireframes_io::read_with(path, &ReadOptions::default()))
        .map_err(to_py)?;
    let unit = match (length_unit, data.length_unit.clone()) {
        (Some(given), Some(file)) => {
            if length_factor(&given).map_err(to_py)? != length_factor(&file).map_err(to_py)? {
                return Err(invalid(format!(
                    "{}: length_unit {given:?} disagrees with the file unit {file:?}",
                    path.display()
                )));
            }
            Some(given)
        }
        (given, file) => given.or(file),
    };
    Ok(Data {
        mesh: data
            .mesh
            .map(|m| m.with_crs(crs.clone()).with_length_unit(unit.clone())),
        polylines: data
            .polylines
            .map(|p| p.with_crs(crs.clone()).with_length_unit(unit.clone())),
        points: data
            .points
            .map(|p| p.with_crs(crs.clone()).with_length_unit(unit.clone())),
        ..data
    })
}

/// ``(mesh, polylines, points, grid, length_unit, warnings)``; ``wireframes.read``
/// wraps it in a ``Dataset``.
#[pyfunction]
#[pyo3(signature = (path, *, crs=None, length_unit=None))]
fn _read(
    py: Python,
    path: PathBuf,
    crs: Option<String>,
    length_unit: Option<String>,
) -> PyResult<Py<PyAny>> {
    let d = load(py, &path, crs, length_unit)?;
    (
        d.mesh.map(PyMesh::from),
        d.polylines.map(PyPolylines::from),
        d.points.map(PyPointSet::from),
        d.grid.map(PyUnstructuredGrid::from),
        d.length_unit,
        d.warnings,
    )
        .into_py_any(py)
}

fn none_in(path: &std::path::Path, what: &str) -> PyErr {
    invalid(format!("{}: file holds no {what}", path.display()))
}

macro_rules! read_fn {
    ($name:ident, $field:ident, $ret:ty, $summary:literal, $examples:literal) => {
        #[doc = concat!($summary)]
        ///
        /// Parameters
        /// ----------
        /// path : str or PathLike
        ///     File to read; see ``wireframes.read`` for the formats.
        /// crs, length_unit : str, optional
        ///     Labels of the result; None takes the unit the file declares.
        ///
        /// Raises
        /// ------
        /// InvalidInput
        #[doc = concat!("    When the file holds no ", stringify!($field), ",")]
        ///     or `length_unit` disagrees with the unit the file declares.
        /// FileError
        ///     When the file cannot be read or its content is malformed.
        ///
        /// Examples
        /// --------
        #[doc = concat!($examples)]
        #[pyfunction]
        #[pyo3(signature = (path, *, crs=None, length_unit=None))]
        fn $name(
            py: Python,
            path: PathBuf,
            crs: Option<String>,
            length_unit: Option<String>,
        ) -> PyResult<$ret> {
            let d = load(py, &path, crs, length_unit)?;
            Ok(d.$field
                .ok_or_else(|| none_in(&path, stringify!($field)))?
                .into())
        }
    };
}

read_fn!(
    read_mesh,
    mesh,
    PyMesh,
    "The mesh in the file at `path`.",
    ">>> import pathlib, tempfile\n>>> folder = pathlib.Path(tempfile.mkdtemp())\n>>> wf.write(folder / \"box_tr.csv\", wf.datasets.box([0, 0, 0], [2, 2, 2]))\n>>> wf.read_mesh(folder / \"box_pt.csv\", crs=\"EPSG:31983\").crs\n'EPSG:31983'"
);
read_fn!(
    read_polylines,
    polylines,
    PyPolylines,
    "The polylines in the file at `path`; see ``read_mesh``.",
    ">>> import pathlib, tempfile\n>>> folder = pathlib.Path(tempfile.mkdtemp())\n>>> wf.write(folder / \"holes.dxf\", wf.datasets.drillholes(n=3), skip_unsupported_columns=True)\n>>> len(wf.read_polylines(folder / \"holes.dxf\"))\n3"
);
read_fn!(
    read_points,
    points,
    PyPointSet,
    "The points in the file at `path`; see ``read_mesh``.",
    ">>> import pathlib, tempfile\n>>> folder = pathlib.Path(tempfile.mkdtemp())\n>>> wf.write(folder / \"collars.vtk\", wf.PointSet([[0, 0, 0], [1, 1, 1]], {\"au\": [1.5, 2.0]}))\n>>> wf.read_points(folder / \"collars.vtk\")[\"au\"].tolist()\n[1.5, 2.0]"
);

fn data_arg(data: &Bound<PyAny>) -> PyResult<Data> {
    macro_rules! direct {
        ($($field:ident => $ty:ty),+ $(,)?) => {
            $(if let Ok(v) = data.cast::<$ty>() {
                return Ok(Data { $field: Some(v.get().inner.clone()), ..Data::default() });
            })+
        };
    }
    direct!(mesh => PyMesh, polylines => PyPolylines, points => PyPointSet, grid => PyUnstructuredGrid);

    let bad = || invalid("data must be a Mesh, Polylines, PointSet, UnstructuredGrid or Dataset");
    if !data.hasattr("warnings")? {
        return Err(bad());
    }
    let part = |name: &str| -> PyResult<Option<Bound<PyAny>>> {
        let v = data.getattr(name)?;
        Ok((!v.is_none()).then_some(v))
    };
    macro_rules! field {
        ($name:literal, $ty:ty) => {
            part($name)?
                .map(|m| Ok::<_, PyErr>(m.cast::<$ty>().map_err(|_| bad())?.get().inner.clone()))
                .transpose()?
        };
    }
    Ok(Data {
        mesh: field!("mesh", PyMesh),
        polylines: field!("polylines", PyPolylines),
        points: field!("points", PyPointSet),
        grid: field!("grid", PyUnstructuredGrid),
        length_unit: part("length_unit")?.map(|u| u.extract()).transpose()?,
        warnings: vec![],
    })
}

/// Writes `data` to `path`; the extension picks the format.
///
/// Parameters
/// ----------
/// path : str or PathLike
///     Target file; a Datamine pair writes both ``_pt.csv`` and ``_tr.csv``.
/// data : Mesh, Polylines, PointSet, UnstructuredGrid or Dataset
///     What to write.
/// ascii : bool
///     Text instead of binary for PLY, STL, VTK and Gmsh MSH.
/// dxf_entity : {"3dface", "polyface"}
///     How DXF stores triangles.
/// zlib : bool
///     Compress VTU arrays.
/// skip_unsupported_columns : bool
///     Leave out columns the format cannot store instead of raising.
///
/// Raises
/// ------
/// InvalidInput
///     When the format cannot hold part of `data`.
/// FileError
///     When the file cannot be written.
///
/// Warns
/// -----
/// UserWarning
///     When binary STL rounds coordinates to float32 (UTM coordinates do), naming
///     how many vertices moved and by how much.
///
/// Examples
/// --------
/// >>> import pathlib, tempfile
/// >>> folder = pathlib.Path(tempfile.mkdtemp())
/// >>> wf.write(folder / "box.stl", wf.datasets.box([0, 0, 0], [2, 2, 2]), ascii=True)
/// >>> wf.read_mesh(folder / "box.stl").volume
/// 8.0
#[pyfunction]
#[pyo3(signature = (path, data, *, ascii=false, dxf_entity="3dface", zlib=false, skip_unsupported_columns=false))]
fn write(
    py: Python,
    path: PathBuf,
    data: &Bound<PyAny>,
    ascii: bool,
    dxf_entity: &str,
    zlib: bool,
    skip_unsupported_columns: bool,
) -> PyResult<()> {
    let dxf_entity = match dxf_entity {
        "3dface" => DxfEntity::Face3d,
        "polyface" => DxfEntity::Polyface,
        _ => {
            return Err(invalid(format!(
                "dxf_entity must be \"3dface\" or \"polyface\", not {dxf_entity:?}"
            )));
        }
    };
    let data = data_arg(data)?;
    let opts = WriteOptions {
        ascii,
        dxf_entity,
        zlib,
        skip_unsupported_columns,
    };
    py.detach(|| wireframes_io::write_with(&path, &data, &opts))
        .map_err(to_py)?;
    let binary_stl = !ascii && wireframes_io::detect(&path).ok() == Some(Format::Stl);
    if let Some(m) = data.mesh.as_ref().filter(|_| binary_stl) {
        let (moved, worst) = wireframes_io::stl::f32_rounding(m);
        if moved > 0 {
            let msg = format!(
                "{}: binary stl stores coordinates as float32, so {moved} of {} vertices moved \
                 by up to {worst:.3e} and the mesh may no longer be valid; write ascii=True, \
                 or translate to a local origin first",
                path.display(),
                m.n_vertices()
            );
            let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
            PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 1)?;
        }
    }
    Ok(())
}

pub(crate) fn register(m: &Bound<PyModule>) -> PyResult<()> {
    register_items!(m; []; [_read, read_mesh, read_polylines, read_points, write])
}

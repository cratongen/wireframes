//! Readers and writers. Format modules are pure functions on bytes; this file
//! does all file access.

use std::path::{Path, PathBuf};

use wireframes_core::{Error, Mesh, PointSet, Polylines, Result};

use crate::common::{invalid, unsup};

pub mod common;
pub mod datamine_csv;
pub mod dxf;
pub mod grid;
pub mod medit;
pub mod msh;
pub mod obj;
pub mod off;
pub mod ply;
pub mod stl;
pub mod vtk;
pub mod vtu;

#[doc(hidden)]
pub use common::canonicalize;
pub use grid::UnstructuredGrid;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Data {
    pub mesh: Option<Mesh>,
    pub polylines: Option<Polylines>,
    pub points: Option<PointSet>,
    pub grid: Option<UnstructuredGrid>,
    /// From the file (DXF `$INSUNITS`), never applied as a rescale.
    pub length_unit: Option<String>,
    pub warnings: Vec<String>,
}

impl Data {
    pub(crate) fn as_ref(&self) -> DataRef<'_> {
        DataRef {
            mesh: self.mesh.as_ref(),
            polylines: self.polylines.as_ref(),
            points: self.points.as_ref(),
            grid: self.grid.as_ref(),
            length_unit: self.length_unit.as_deref(),
        }
    }

    pub(crate) fn apply_metadata(&mut self, crs: Option<&str>, length_unit: Option<&str>) {
        if let Some(crs) = crs {
            let c = || Some(crs.to_string());
            self.mesh = self.mesh.take().map(|m| m.with_crs(c()));
            self.polylines = self.polylines.take().map(|p| p.with_crs(c()));
            self.points = self.points.take().map(|p| p.with_crs(c()));
        }
        if let Some(unit) = length_unit {
            let u = || Some(unit.to_string());
            self.mesh = self.mesh.take().map(|m| m.with_length_unit(u()));
            self.polylines = self.polylines.take().map(|p| p.with_length_unit(u()));
            self.points = self.points.take().map(|p| p.with_length_unit(u()));
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct DataRef<'a> {
    pub mesh: Option<&'a Mesh>,
    pub polylines: Option<&'a Polylines>,
    pub points: Option<&'a PointSet>,
    pub grid: Option<&'a UnstructuredGrid>,
    pub length_unit: Option<&'a str>,
}

impl<'a> DataRef<'a> {
    pub(crate) fn from_mesh(mesh: &'a Mesh) -> Self {
        Self {
            mesh: Some(mesh),
            ..Self::default()
        }
    }

    pub(crate) fn first_length_unit(self) -> Option<&'a str> {
        self.length_unit
            .or_else(|| self.mesh.and_then(|m| m.length_unit.as_deref()))
            .or_else(|| self.polylines.and_then(|p| p.length_unit.as_deref()))
            .or_else(|| self.points.and_then(|p| p.length_unit.as_deref()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Obj,
    Ply,
    Off,
    Stl,
    Dxf,
    Vtk,
    Vtu,
    Vtp,
    DatamineCsv,
    Msh,
    Medit,
}

impl Format {
    pub(crate) fn read_bytes(self, bytes: &[u8]) -> Result<Data> {
        match self {
            Format::Obj => obj::read(bytes),
            Format::Ply => ply::read(bytes),
            Format::Off => off::read(bytes),
            Format::Stl => stl::read(bytes),
            Format::Dxf => dxf::read(bytes),
            Format::Vtk => vtk::read(bytes),
            Format::Vtu | Format::Vtp => vtu::read(bytes),
            Format::Msh => msh::read(bytes),
            Format::Medit => medit::read(bytes),
            Format::DatamineCsv => unreachable!("datamine csv is read as a pair"),
        }
    }

    pub(crate) fn write_ref(self, data: DataRef<'_>, opts: &WriteOptions) -> Result<Vec<u8>> {
        match self {
            Format::Obj => obj::write_ref(data, opts),
            Format::Ply => ply::write_ref(data, opts),
            Format::Off => off::write_ref(data, opts),
            Format::Stl => stl::write_ref(data, opts),
            Format::Dxf => dxf::write_ref(data, opts),
            Format::Vtk => vtk::write_ref(data, opts),
            Format::Vtu => vtu::write_ref(data, opts),
            Format::Vtp => vtu::write_vtp_ref(data, opts),
            Format::Msh => msh::write_ref(data, opts),
            Format::Medit => medit::write_ref(data, opts),
            Format::DatamineCsv => unreachable!("datamine csv is written as a pair"),
        }
    }
}

/// Labels set on every returned object.
#[derive(Clone, Debug, Default)]
pub struct ReadOptions {
    pub length_unit: Option<String>,
    pub crs: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DxfEntity {
    #[default]
    Face3d,
    Polyface,
}

#[derive(Clone, Debug, Default)]
pub struct WriteOptions {
    /// OBJ, OFF, DXF, Datamine and Medit are always text.
    pub ascii: bool,
    pub dxf_entity: DxfEntity,
    /// VTU only.
    pub zlib: bool,
    /// Else a column the format cannot store errors.
    pub skip_unsupported_columns: bool,
}

/// By extension, case-insensitive; `*_tr.csv` and `*_pt.csv` are Datamine pairs.
pub fn detect(path: &Path) -> Result<Format> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let ext = name.rsplit_once('.').map_or("", |(_, e)| e);
    Ok(match ext {
        "obj" => Format::Obj,
        "ply" => Format::Ply,
        "off" => Format::Off,
        "stl" => Format::Stl,
        "dxf" => Format::Dxf,
        "vtk" => Format::Vtk,
        "vtu" => Format::Vtu,
        "vtp" => Format::Vtp,
        "msh" => Format::Msh,
        "mesh" => Format::Medit,
        "csv" if name.ends_with("_tr.csv") || name.ends_with("_pt.csv") => Format::DatamineCsv,
        "csv" => {
            return Err(unsup!(
                "{}: a csv must be a datamine pair named <name>_tr.csv and <name>_pt.csv",
                path.display()
            ));
        }
        _ => {
            return Err(unsup!(
                "{}: unknown file extension {ext:?}; wireframes reads and writes .obj, .ply, \
                 .off, .stl, .dxf, .vtk, .vtu, .vtp, .msh, .mesh and datamine pairs named \
                 <name>_tr.csv and <name>_pt.csv",
                path.display()
            ));
        }
    })
}

/// `(points, triangles)` paths of the Datamine pair `path` belongs to.
fn datamine_pair(path: &Path) -> (PathBuf, PathBuf) {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let at = name.len() - "tr.csv".len();
    let kind = &name[at..at + 2];
    let is_pt = kind.eq_ignore_ascii_case("pt");
    let other_kind: String = (if is_pt { "tr" } else { "pt" })
        .chars()
        .zip(kind.chars())
        .map(|(c, o)| {
            if o.is_ascii_uppercase() {
                c.to_ascii_uppercase()
            } else {
                c
            }
        })
        .collect();
    let other = path.with_file_name(format!("{}{other_kind}{}", &name[..at], &name[at + 2..]));
    if is_pt {
        (path.to_path_buf(), other)
    } else {
        (other, path.to_path_buf())
    }
}

fn io_err(path: &Path, e: std::io::Error) -> Error {
    Error::Io(std::io::Error::new(
        e.kind(),
        format!("{}: {e}", path.display()),
    ))
}

fn load(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| io_err(path, e))
}

fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| io_err(path, e))
}

pub fn read(path: impl AsRef<Path>) -> Result<Data> {
    read_with(path, &ReadOptions::default())
}

pub fn read_with(path: impl AsRef<Path>, opts: &ReadOptions) -> Result<Data> {
    let path = path.as_ref();
    let format = detect(path)?;
    let parsed = match format {
        Format::DatamineCsv => {
            let (pt, tr) = datamine_pair(path);
            datamine_csv::read_pair(&load(&pt)?, &load(&tr)?, Some((&pt, &tr)))
        }
        _ => format.read_bytes(&load(path)?),
    };
    let mut data = parsed.map_err(|e| e.with_path(path))?;
    data.apply_metadata(opts.crs.as_deref(), opts.length_unit.as_deref());
    Ok(data)
}

pub fn write(path: impl AsRef<Path>, data: &Data) -> Result<()> {
    write_with(path, data, &WriteOptions::default())
}

pub fn write_with(path: impl AsRef<Path>, data: &Data, opts: &WriteOptions) -> Result<()> {
    write_ref_to_path(path.as_ref(), data.as_ref(), opts)
}

fn write_ref_to_path(path: &Path, data: DataRef<'_>, opts: &WriteOptions) -> Result<()> {
    match detect(path)? {
        Format::DatamineCsv => {
            let (pt_bytes, tr_bytes) = datamine_csv::write_ref(data, opts)?;
            let (pt, tr) = datamine_pair(path);
            save(&pt, &pt_bytes)?;
            save(&tr, &tr_bytes)
        }
        format => save(path, &format.write_ref(data, opts)?),
    }
}

fn read_only<T>(
    path: impl AsRef<Path>,
    what: &str,
    get: impl FnOnce(Data) -> Option<T>,
) -> Result<T> {
    let path = path.as_ref();
    get(read(path)?).ok_or_else(|| invalid!("{}: file holds no {what}", path.display()))
}

/// `InvalidInput("file holds no mesh")` when the file has none.
pub fn read_mesh(path: impl AsRef<Path>) -> Result<Mesh> {
    read_only(path, "mesh", |d| d.mesh)
}

pub fn write_mesh(path: impl AsRef<Path>, mesh: &Mesh, opts: &WriteOptions) -> Result<()> {
    write_ref_to_path(path.as_ref(), DataRef::from_mesh(mesh), opts)
}

pub fn read_polylines(path: impl AsRef<Path>) -> Result<Polylines> {
    read_only(path, "polylines", |d| d.polylines)
}

pub fn read_points(path: impl AsRef<Path>) -> Result<PointSet> {
    read_only(path, "points", |d| d.points)
}

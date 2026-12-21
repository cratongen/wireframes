use pyo3::prelude::*;
use pyo3::types::PyType;
use wireframes_core::Error;

use crate::containers::PyMesh;
use crate::validate::PyMeshReport;

/// An instance of `wireframes.errors.<kind>`, which subclasses both `WireframesError`
/// and a builtin exception.
pub(crate) fn error(kind: &str, message: impl ToString) -> PyErr {
    Python::attach(|py| {
        match py
            .import("wireframes.errors")
            .and_then(|m| m.getattr(kind))
            .and_then(|c| Ok(c.cast_into::<PyType>()?))
        {
            Ok(class) => PyErr::from_type(class, message.to_string()),
            Err(e) => e,
        }
    })
}

pub(crate) fn invalid(message: impl ToString) -> PyErr {
    error("InvalidInput", message)
}

fn error_with(
    kind: &str,
    message: &str,
    attach: impl FnOnce(Python, &Bound<PyAny>) -> PyResult<()>,
) -> PyErr {
    Python::attach(|py| {
        let err = error(kind, message);
        attach(py, err.value(py).as_any()).map_or_else(|e| e, |()| err)
    })
}

/// Maps a wireframes error to its Python class; `InvalidMesh` carries `.report`,
/// `KernelError` `.report` and `.mesh` (or `None`).
pub(crate) fn to_py(e: Error) -> PyErr {
    let message = e.to_string();
    match e {
        Error::InvalidMesh { report, .. } => error_with("InvalidMesh", &message, |py, value| {
            value.setattr("report", Py::new(py, PyMeshReport::from(*report))?)
        }),
        Error::Kernel { report, mesh, .. } => error_with("KernelError", &message, |py, value| {
            value.setattr(
                "report",
                report
                    .map(|r| Py::new(py, PyMeshReport::from(*r)))
                    .transpose()?,
            )?;
            value.setattr(
                "mesh",
                mesh.map(|m| Py::new(py, PyMesh::from(*m))).transpose()?,
            )
        }),
        Error::Format { .. } | Error::Io(_) => error("FileError", message),
        Error::MissingColumn { .. } => error("MissingColumn", message),
        Error::InvalidInput(_)
        | Error::Unsupported(_)
        | Error::CrsMismatch { .. }
        | Error::UnitMismatch { .. } => invalid(message),
    }
}

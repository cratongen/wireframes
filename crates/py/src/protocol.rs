//! `__minetypes__` protocol, version 1. Arrays that already match the stored
//! buffer are read-only views of it. A validity mask, a text column, or a
//! widened nullable int is copied; the copy is named in the method docstring.

use std::collections::HashMap;

use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::{Element, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use wireframes_core::{Column, ColumnData, Table};

use crate::containers::{
    PyMesh, PyPointSet, PyPolylines, PyTable, array1, frozen, frozen_array, numpy, py_dict,
    set_items,
};
use crate::errors::invalid;

fn view1<'py, T: Element>(data: &[T], owner: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let view = ArrayView1::from_shape(data.len(), data).map_err(|e| invalid(e.to_string()))?;
    // SAFETY: `data` is a field of the frozen object `owner`. That object does
    // not reallocate the field, and the array holds `owner` for its lifetime.
    Ok(frozen_array(unsafe { PyArray1::borrow_from_array(&view, owner.clone()) }).into_any())
}

fn view_rows<'py, T: Element, const N: usize>(
    rows: &[[T; N]],
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    debug_assert_eq!(size_of::<[T; N]>(), N * size_of::<T>());
    let len = rows
        .len()
        .checked_mul(N)
        .ok_or_else(|| invalid("coords is too large to view"))?;
    // SAFETY: `[T; N]` is `N` contiguous `T`s. `rows` lives in `owner`,
    // which the array holds, and the frozen object does not reallocate it.
    let slice = unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<T>(), len) };
    let view =
        ArrayView2::from_shape((rows.len(), N), slice).map_err(|e| invalid(e.to_string()))?;
    Ok(frozen_array(unsafe { PyArray2::borrow_from_array(&view, owner.clone()) }).into_any())
}

fn unicode<'py>(py: Python<'py>, values: &[String]) -> PyResult<Bound<'py, PyAny>> {
    let np = numpy(py)?;
    let list = PyList::new(py, values.iter().map(String::as_str))?;
    frozen(np.call_method1("asarray", (list, np.getattr("str_")?))?)
}

fn category<'py>(py: Python<'py>, names: &[impl AsRef<str>]) -> PyResult<Bound<'py, PyDict>> {
    py_dict!(
        py,
        "names" => PyList::new(py, names.iter().map(AsRef::as_ref))?,
        "colors" => py.None(),
        "mapping" => PyDict::new(py),
        "other" => py.None(),
    )
}

fn label(what: &str, value: &Option<String>) -> PyResult<()> {
    if value.as_ref().is_some_and(|s| s.trim().is_empty()) {
        return Err(invalid(format!(
            "{what} is blank; leave it unset when the object has none"
        )));
    }
    Ok(())
}

fn check_coords(coords: &[[f64; 3]], limit: Option<(usize, &str)>) -> PyResult<()> {
    if let Some((max, what)) = limit
        && coords.len() > max
    {
        return Err(invalid(format!(
            "coords has {} rows; {what} at most {max} rows",
            coords.len()
        )));
    }
    if coords.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("coords must be finite"));
    }
    Ok(())
}

fn export_column<'py>(
    py: Python<'py>,
    name: &str,
    column: &Column,
    owner: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyDict>>)> {
    if name.is_empty() {
        return Err(invalid("a column name is empty"));
    }
    if column.unit.as_ref().is_some_and(|u| u.trim().is_empty()) {
        return Err(invalid(format!("column {name:?} has a blank unit")));
    }
    let (n, masked) = (column.len(), column.valid.is_some());
    let masked_f64 = |get: &dyn Fn(usize) -> f64| {
        let out = (0..n)
            .map(|i| if column.is_valid(i) { get(i) } else { f64::NAN })
            .collect();
        frozen_array(array1(py, out)).into_any()
    };
    let (values, cat) = match &column.data {
        ColumnData::Float64(v) => {
            if let Some(i) = (0..n).find(|&i| column.is_valid(i) && v[i].is_infinite()) {
                return Err(invalid(format!(
                    "column {name:?} must be finite: row {i} is {}",
                    v[i]
                )));
            }
            (
                if masked {
                    masked_f64(&|i| v[i])
                } else {
                    view1(v, owner)?
                },
                None,
            )
        }
        ColumnData::Int64(v) => (
            if masked {
                masked_f64(&|i| v[i] as f64)
            } else {
                view1(v, owner)?
            },
            None,
        ),
        ColumnData::Bool(v) if masked => {
            let codes = (0..n)
                .map(|i| {
                    if column.is_valid(i) {
                        i32::from(v[i])
                    } else {
                        -1
                    }
                })
                .collect();
            (
                frozen_array(array1(py, codes)).into_any(),
                Some(category(py, &["false", "true"])?),
            )
        }
        ColumnData::Bool(v) => (view1(v, owner)?, None),
        ColumnData::Utf8(v) if masked => {
            let (mut names, mut index, mut codes) = (Vec::new(), HashMap::new(), vec![-1i32; n]);
            for (i, s) in v.iter().enumerate() {
                if !column.is_valid(i) {
                    continue;
                }
                if s.is_empty() {
                    return Err(invalid(format!(
                        "column {name:?} has an empty string; a category name is non-empty"
                    )));
                }
                codes[i] = match index.get(s.as_str()) {
                    Some(&code) => code,
                    None => {
                        let code = i32::try_from(names.len()).map_err(|_| {
                            invalid(format!("column {name:?} has too many category names"))
                        })?;
                        index.insert(s.as_str(), code);
                        names.push(s.as_str());
                        code
                    }
                };
            }
            if names.is_empty() {
                return Err(invalid(format!(
                    "column {name:?} has only missing values, so it has no category name"
                )));
            }
            (
                frozen_array(array1(py, codes)).into_any(),
                Some(category(py, &names)?),
            )
        }
        ColumnData::Utf8(v) => (unicode(py, v)?, None),
    };
    Ok((values, cat))
}

fn set_columns<'py>(
    d: &Bound<'py, PyDict>,
    prefix: &str,
    table: Option<&Table>,
    owner: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let py = d.py();
    let (columns, units, categories) = (PyDict::new(py), PyDict::new(py), PyDict::new(py));
    if let Some(table) = table {
        for (name, column) in table.names().iter().zip(table.columns()) {
            let (values, cat) = export_column(py, name, column, owner)?;
            columns.set_item(name, values)?;
            if let Some(u) = &column.unit {
                units.set_item(name, u)?;
            }
            if let Some(entry) = cat {
                categories.set_item(name, entry)?;
            }
        }
    }
    set_items!(
        d,
        format!("{prefix}columns") => columns,
        format!("{prefix}units") => units,
        format!("{prefix}categories") => categories,
    );
    Ok(())
}

fn common<'py>(
    py: Python<'py>,
    kind: &str,
    table: Option<&Table>,
    owner: &Bound<'py, PyAny>,
    crs: &Option<String>,
    length_unit: &Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    label("crs", crs)?;
    label("length_unit", length_unit)?;
    let d = py_dict!(py, "protocol" => 1, "kind" => kind)?;
    set_columns(&d, "", table, owner)?;
    set_items!(d, "crs" => crs.as_deref(), "length_unit" => length_unit.as_deref());
    Ok(d)
}

#[pymethods]
impl PyTable {
    /// A table of `n` rows and no columns.
    #[staticmethod]
    fn _with_rows(n: usize) -> PyTable {
        Table::new(n).into()
    }

    /// Protocol dict for this table.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``kind`` is ``"table"`` and ``rows`` is the row count. Each column
    ///     has shape ``(rows,)``. ``crs`` and ``length_unit`` are None: a
    ///     table does not store those labels.
    ///
    /// Notes
    /// -----
    /// An unmasked float64, int64 or bool column is a view of the stored
    /// buffer. A column with a validity mask is copied. A float null becomes
    /// NaN. An int column with a null widens to float64, and a null becomes
    /// NaN; an integer above 2**53 does not survive that widening exactly.
    /// A bool column with a null becomes int32 codes 0 and 1, with -1 for the
    /// null, and categories ``["false", "true"]``. Text with a null becomes
    /// int32 codes plus categories, in first-seen order. Text without a null
    /// is copied into a NumPy unicode array.
    ///
    /// Examples
    /// --------
    /// >>> t = wf.Table({"au": [1.0, None], "rock": ["ox", "fr"]})
    /// >>> d = t.__minetypes__()
    /// >>> d["kind"], d["rows"], d["columns"]["au"].tolist()
    /// ('table', 2, [1.0, nan])
    fn __minetypes__<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let table = &this.get().inner;
        let d = common(this.py(), "table", Some(table), this.as_any(), &None, &None)?;
        d.set_item("rows", table.rows())?;
        Ok(d)
    }
}

#[pymethods]
impl PyMesh {
    /// Protocol dict for this mesh.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``kind`` is ``"mesh"``. ``coords`` is float64 ``(V, 3)`` and
    ///     ``triangles`` is uint32 ``(F, 3)``, both views of the stored
    ///     arrays. ``vertex_columns`` has length ``V`` and ``face_columns``
    ///     length ``F``. ``columns``, ``units`` and ``categories`` are empty.
    ///     ``crs`` and ``length_unit`` are the stored labels, or None.
    ///
    /// Notes
    /// -----
    /// Column copies follow ``Table.__minetypes__``. Triangles stored as
    /// uint32 stay a view. ``V`` is at most 2**32 - 1.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [1, 1, 1])
    /// >>> d = m.__minetypes__()
    /// >>> d["kind"], d["triangles"].dtype.name
    /// ('mesh', 'uint32')
    fn __minetypes__<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let mesh = &this.get().inner;
        check_coords(mesh.vertices(), Some((u32::MAX as usize, "a mesh allows")))?;
        let owner = this.as_any();
        let d = common(this.py(), "mesh", None, owner, &mesh.crs, &mesh.length_unit)?;
        set_items!(
            d,
            "coords" => view_rows::<f64, 3>(mesh.vertices(), owner)?,
            "triangles" => view_rows::<u32, 3>(mesh.triangles(), owner)?,
        );
        set_columns(&d, "vertex_", Some(mesh.vertex_attributes()), owner)?;
        set_columns(&d, "face_", Some(mesh.face_attributes()), owner)?;
        Ok(d)
    }
}

#[pymethods]
impl PyPolylines {
    /// Protocol dict for these polylines.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``kind`` is ``"polylines"``. ``coords`` is float64 ``(V, 3)``.
    ///     ``part_offsets`` is uint32 ``(P + 1,)`` and ``feature_offsets``
    ///     is uint32 ``(M + 1,)``. ``closed`` is bool ``(P,)``. Those four
    ///     arrays are views of the stored buffers. ``columns`` holds the
    ///     feature attributes, one row per feature. ``vertex_columns`` has
    ///     length ``V``.
    ///
    /// Notes
    /// -----
    /// A closed part has at least 3 vertices and does not repeat its first
    /// vertex in storage. An open part has at least 2 vertices. One vertex
    /// is a ``PointSet``, and this method refuses that part.
    /// Column copies follow ``Table.__minetypes__``. ``V`` is at most
    /// 2**31 - 1.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], closed=True)
    /// >>> ring.__minetypes__()["part_offsets"].tolist()
    /// [0, 3]
    fn __minetypes__<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let lines = &this.get().inner;
        check_coords(
            lines.vertices(),
            Some((i32::MAX as usize, "polylines allow")),
        )?;
        let (parts, closed) = (lines.part_offsets(), lines.closed());
        for p in 0..lines.n_parts() {
            let (count, ring) = ((parts[p + 1] - parts[p]) as usize, closed[p]);
            let need = if ring { 3 } else { 2 };
            if count < need {
                let noun = if count == 1 { "vertex" } else { "vertices" };
                let which = if ring { "closed" } else { "open" };
                return Err(invalid(format!(
                    "part {p} has {count} {noun}; {which} parts need at least {need}. A single point belongs in a PointSet"
                )));
            }
        }
        let owner = this.as_any();
        let d = common(
            this.py(),
            "polylines",
            Some(lines.attributes()),
            owner,
            &lines.crs,
            &lines.length_unit,
        )?;
        set_items!(
            d,
            "coords" => view_rows::<f64, 3>(lines.vertices(), owner)?,
            "part_offsets" => view1(lines.part_offsets(), owner)?,
            "feature_offsets" => view1(lines.feature_offsets(), owner)?,
            "closed" => view1(lines.closed(), owner)?,
        );
        set_columns(&d, "vertex_", Some(lines.vertex_attributes()), owner)?;
        Ok(d)
    }
}

#[pymethods]
impl PyPointSet {
    /// Protocol dict for this point set.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``kind`` is ``"point_set"``. ``coords`` is a float64 ``(N, 3)``
    ///     view of the stored points. ``columns`` has length ``N``.
    ///
    /// Notes
    /// -----
    /// Column copies follow ``Table.__minetypes__``. A single polyline vertex
    /// is this kind, not an open part.
    ///
    /// Examples
    /// --------
    /// >>> p = wf.PointSet([[0, 0, 0], [1, 2, 3]], {"au": [0.5, 1.5]})
    /// >>> p.__minetypes__()["columns"]["au"].tolist()
    /// [0.5, 1.5]
    fn __minetypes__<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let points = &this.get().inner;
        check_coords(points.coords(), None)?;
        let owner = this.as_any();
        let d = common(
            this.py(),
            "point_set",
            Some(points.attributes()),
            owner,
            &points.crs,
            &points.length_unit,
        )?;
        d.set_item("coords", view_rows::<f64, 3>(points.coords(), owner)?)?;
        Ok(d)
    }
}

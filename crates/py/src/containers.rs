use std::ops::Deref;
use std::sync::OnceLock;

use numpy::ndarray::{ArrayView1, ArrayView2, Dimension};
use numpy::{
    Element, PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping};
use wireframes_core::{Column, ColumnData, Error, Mesh, PointSet, Polylines, Table};
use wireframes_io::UnstructuredGrid;
use wireframes_query::{SolidIndex, SurfaceIndex};

use crate::errors::{invalid, to_py};

macro_rules! impl_from {
    ($($inner:ty => $wrapper:ty),+ $(,)?) => {
        $(impl From<$inner> for $wrapper {
            fn from(inner: $inner) -> Self { Self { inner } }
        })+
    };
}
pub(crate) use impl_from;

macro_rules! set_items {
    ($d:expr, $($k:expr => $v:expr),+ $(,)?) => {{
        $($d.set_item($k, $v)?;)+
    }};
}
pub(crate) use set_items;

macro_rules! py_dict {
    ($py:expr, $($k:expr => $v:expr),+ $(,)?) => {{
        let d = pyo3::types::PyDict::new($py);
        $crate::containers::set_items!(d, $($k => $v),+);
        Ok::<_, pyo3::PyErr>(d)
    }};
}
pub(crate) use py_dict;

macro_rules! detach_into {
    ($py:expr, $expr:expr) => {
        Ok($py.detach(|| $expr).map_err(crate::errors::to_py)?.into())
    };
}
pub(crate) use detach_into;

macro_rules! py_getters {
    ($ty:ty; $(
        $(#[$meta:meta])*
        $name:ident -> $ret:ty : |$s:ident| $body:expr;
    )+) => {
        #[pymethods]
        impl $ty {
            $(
                $(#[$meta])*
                #[getter]
                fn $name(&$s) -> $ret { $body }
            )+
        }
    };
    ($ty:ty; <$lt:lifetime>; $(
        $(#[$meta:meta])*
        $name:ident -> $ret:ty : |$s:ident, $py:ident| $body:expr;
    )+) => {
        #[pymethods]
        impl $ty {
            $(
                $(#[$meta])*
                #[getter]
                fn $name<$lt>(&$s, $py: Python<$lt>) -> $ret { $body }
            )+
        }
    };
}
pub(crate) use py_getters;

macro_rules! register_items {
    ($m:expr; [$($cls:ty),* $(,)?]; [$($f:ident),* $(,)?]) => {{
        $($m.add_class::<$cls>()?;)*
        $($m.add_function(pyo3::wrap_pyfunction!($f, $m)?)?;)*
        Ok(())
    }};
}
pub(crate) use register_items;

pub(crate) fn numpy(py: Python) -> PyResult<Bound<PyModule>> {
    py.import("numpy")
}

fn asarray<'py>(obj: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    numpy(obj.py())?.call_method1("ascontiguousarray", (obj, dtype))
}

/// `asarray`, with an empty input as `(0, 3)` so `[]` means no rows.
fn asarray2<'py>(obj: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    let a = asarray(obj, dtype)?;
    if a.getattr("size")?.extract::<usize>()? == 0 {
        return a.call_method1("reshape", ((0, 3),));
    }
    Ok(a)
}

fn read_array2<'py, T: Element>(
    obj: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<PyReadonlyArray2<'py, T>> {
    Ok(asarray2(obj, dtype)?.extract()?)
}

fn extract_vec<T: Element + Clone>(obj: &Bound<PyAny>) -> PyResult<Vec<T>> {
    let arr = obj.extract::<PyReadonlyArray1<T>>()?;
    match arr.as_slice() {
        Ok(s) => Ok(s.to_vec()),
        Err(_) => Ok(arr.as_array().to_vec()),
    }
}

fn is_exact_ndarray(obj: &Bound<PyAny>) -> bool {
    obj.is_exact_instance_of::<PyUntypedArray>()
}

fn array1_arg<T: Element + Copy>(
    obj: &Bound<PyAny>,
    dtype: &str,
    what: &str,
    kind: &str,
) -> PyResult<Vec<T>> {
    if let Ok(arr) = obj.cast::<PyArray1<T>>()
        && is_exact_ndarray(obj)
    {
        let ro = arr.readonly();
        return Ok(match ro.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => ro.as_array().to_vec(),
        });
    }
    asarray(obj, dtype)
        .and_then(|a| extract_vec::<T>(&a))
        .map_err(|_| invalid(format!("{what} must be a 1-D array of {kind}")))
}

/// A 1-D array-like of floats.
pub(crate) fn floats(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<f64>> {
    array1_arg(obj, "float64", what, "numbers")
}

/// A 1-D array-like of booleans.
pub(crate) fn bools(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<bool>> {
    array1_arg(obj, "bool", what, "booleans")
}

/// A 1-D array-like of uint32 offsets.
pub(crate) fn u32s(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<u32>> {
    array1_arg(obj, "uint32", what, "uint32")
}

/// An `(N, N)` array-like of floats.
pub(crate) fn matrix<const N: usize>(obj: &Bound<PyAny>, what: &str) -> PyResult<[[f64; N]; N]> {
    let bad = || invalid(format!("{what} must be a ({N}, {N}) array of numbers"));
    if let Ok(arr) = obj.cast::<PyArray2<f64>>()
        && is_exact_ndarray(obj)
    {
        let ro = arr.readonly();
        let a = ro.as_array();
        return (a.dim() == (N, N))
            .then(|| std::array::from_fn(|i| std::array::from_fn(|j| a[[i, j]])))
            .ok_or_else(bad);
    }
    let a: PyReadonlyArray2<f64> = asarray(obj, "float64")
        .and_then(|a| Ok(a.extract()?))
        .map_err(|_| bad())?;
    let a = a.as_array();
    (a.dim() == (N, N))
        .then(|| std::array::from_fn(|i| std::array::from_fn(|j| a[[i, j]])))
        .ok_or_else(bad)
}

fn c_slice2<'a, T: Element>(arr: &'a PyReadonlyArray2<T>) -> Option<&'a [T]> {
    arr.is_c_contiguous().then(|| arr.as_slice().ok()).flatten()
}

fn copy_rows3_f64(
    arr: &PyReadonlyArray2<f64>,
    allow2: bool,
    bad: impl FnOnce() -> PyErr,
) -> PyResult<Vec<[f64; 3]>> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    match ncols {
        3 => {
            if nrows == 0 {
                return Ok(vec![]);
            }
            if let Some(slice) = c_slice2(arr) {
                let mut out = Vec::<[f64; 3]>::with_capacity(nrows);
                // SAFETY: `[f64; 3]` is 3 contiguous `f64`s; `slice` is C-contiguous with `nrows * 3` elements.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        slice.as_ptr(),
                        out.as_mut_ptr().cast::<f64>(),
                        nrows * 3,
                    );
                    out.set_len(nrows);
                }
                Ok(out)
            } else {
                Ok(arr
                    .as_array()
                    .rows()
                    .into_iter()
                    .map(|r| [r[0], r[1], r[2]])
                    .collect())
            }
        }
        2 if allow2 => {
            if nrows == 0 {
                return Ok(vec![]);
            }
            if let Some(slice) = c_slice2(arr) {
                Ok(slice.chunks_exact(2).map(|c| [c[0], c[1], 0.0]).collect())
            } else {
                Ok(arr
                    .as_array()
                    .rows()
                    .into_iter()
                    .map(|r| [r[0], r[1], 0.0])
                    .collect())
            }
        }
        _ if nrows == 0 => Ok(vec![]),
        _ => Err(bad()),
    }
}

/// Rows of a 2-D array-like of floats with `cols` columns, or 2 columns with
/// z = 0 when `allow2`.
pub(crate) fn rows3(obj: &Bound<PyAny>, what: &str, allow2: bool) -> PyResult<Vec<[f64; 3]>> {
    let shape = if allow2 { "(n, 3) or (n, 2)" } else { "(n, 3)" };
    let bad = || invalid(format!("{what} must be a {shape} array of numbers"));
    if let Ok(arr) = obj.cast::<PyArray2<f64>>()
        && is_exact_ndarray(obj)
    {
        return copy_rows3_f64(&arr.readonly(), allow2, bad);
    }
    let arr = read_array2::<f64>(obj, "float64").map_err(|_| bad())?;
    copy_rows3_f64(&arr, allow2, bad)
}

/// Borrowed coordinates from a frozen `Mesh`/`PointSet`, or owned coordinates
/// copied from an array-like.
pub(crate) enum PointsRef<'a> {
    Borrowed(&'a [[f64; 3]]),
    Owned(Vec<[f64; 3]>),
}

impl PointsRef<'_> {
    pub(crate) fn into_owned(self) -> Vec<[f64; 3]> {
        match self {
            Self::Borrowed(s) => s.to_vec(),
            Self::Owned(v) => v,
        }
    }
}

impl Deref for PointsRef<'_> {
    type Target = [[f64; 3]];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v,
        }
    }
}

/// Points given as an array-like, a `PointSet` or a `Mesh` (its vertices).
pub(crate) fn points_arg<'a, 'py>(
    obj: &'a Bound<'py, PyAny>,
    what: &str,
    allow2: bool,
) -> PyResult<PointsRef<'a>> {
    if let Ok(m) = obj.cast::<PyMesh>() {
        return Ok(PointsRef::Borrowed(m.get().inner.vertices()));
    }
    if let Ok(p) = obj.cast::<PyPointSet>() {
        return Ok(PointsRef::Borrowed(p.get().inner.coords()));
    }
    Ok(PointsRef::Owned(rows3(obj, what, allow2)?))
}

/// `(crs, length_unit)` of a `PointSet` or `Mesh`, none for anything else.
pub(crate) fn labels_of(obj: &Bound<PyAny>) -> (Option<String>, Option<String>) {
    if let Ok(m) = obj.cast::<PyMesh>() {
        let m = &m.get().inner;
        (m.crs.clone(), m.length_unit.clone())
    } else if let Ok(p) = obj.cast::<PyPointSet>() {
        let p = &p.get().inner;
        (p.crs.clone(), p.length_unit.clone())
    } else {
        (None, None)
    }
}

fn extract_plan_f64(
    arr: &PyReadonlyArray2<f64>,
    what: &str,
    bad: impl FnOnce() -> PyErr,
) -> PyResult<Vec<[f64; 2]>> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    if nrows == 0 {
        return Ok(vec![]);
    }
    match ncols {
        2 => {
            let mut out = Vec::with_capacity(nrows);
            if let Some(slice) = c_slice2(arr) {
                for (i, c) in slice.chunks_exact(2).enumerate() {
                    if !c[0].is_finite() || !c[1].is_finite() {
                        return Err(invalid(format!(
                            "{what} must be finite: row {i} is {:?}",
                            [c[0], c[1], 0.0]
                        )));
                    }
                    out.push([c[0], c[1]]);
                }
            } else {
                for (i, r) in arr.as_array().rows().into_iter().enumerate() {
                    if !r[0].is_finite() || !r[1].is_finite() {
                        return Err(invalid(format!(
                            "{what} must be finite: row {i} is {:?}",
                            [r[0], r[1], 0.0]
                        )));
                    }
                    out.push([r[0], r[1]]);
                }
            }
            Ok(out)
        }
        3 => {
            let mut out = Vec::with_capacity(nrows);
            if let Some(slice) = c_slice2(arr) {
                for (i, c) in slice.chunks_exact(3).enumerate() {
                    if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                        return Err(invalid(format!(
                            "{what} must be finite: row {i} is {:?}",
                            [c[0], c[1], c[2]]
                        )));
                    }
                    out.push([c[0], c[1]]);
                }
            } else {
                for (i, r) in arr.as_array().rows().into_iter().enumerate() {
                    if !r[0].is_finite() || !r[1].is_finite() || !r[2].is_finite() {
                        return Err(invalid(format!(
                            "{what} must be finite: row {i} is {:?}",
                            [r[0], r[1], r[2]]
                        )));
                    }
                    out.push([r[0], r[1]]);
                }
            }
            Ok(out)
        }
        _ => Err(bad()),
    }
}

/// Plan coordinates of points given as `(n, 2)` or `(n, 3)` (z ignored).
pub(crate) fn plan_arg(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<[f64; 2]>> {
    if let Ok(m) = obj.cast::<PyMesh>() {
        return Ok(m
            .get()
            .inner
            .vertices()
            .iter()
            .map(|p| [p[0], p[1]])
            .collect());
    }
    if let Ok(p) = obj.cast::<PyPointSet>() {
        return Ok(p
            .get()
            .inner
            .coords()
            .iter()
            .map(|p| [p[0], p[1]])
            .collect());
    }
    let bad = || {
        invalid(format!(
            "{what} must be a (n, 3) or (n, 2) array of numbers"
        ))
    };
    if let Ok(arr) = obj.cast::<PyArray2<f64>>()
        && is_exact_ndarray(obj)
    {
        return extract_plan_f64(&arr.readonly(), what, bad);
    }
    let arr = read_array2::<f64>(obj, "float64").map_err(|_| bad())?;
    extract_plan_f64(&arr, what, bad)
}

pub(crate) fn vec3(obj: &Bound<PyAny>, what: &str) -> PyResult<[f64; 3]> {
    <[f64; 3]>::try_from(floats(obj, what)?)
        .map_err(|_| invalid(format!("{what} must have 3 values")))
}

/// `a` with numpy's writeable flag cleared: it is a view or copy of immutable
/// state, so a write would be rejected or lost.
pub(crate) fn frozen_array<'py, T: Element, D: Dimension>(
    a: Bound<'py, PyArray<T, D>>,
) -> Bound<'py, PyArray<T, D>> {
    a.readwrite().make_nonwriteable();
    a
}

pub(crate) fn frozen<'py>(a: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let kw = py_dict!(a.py(), "write" => false)?;
    a.call_method("setflags", (), Some(&kw))?;
    Ok(a)
}

pub(crate) fn view1<'py, T: Element>(
    data: &[T],
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    let view = ArrayView1::from_shape(data.len(), data).map_err(|e| invalid(e.to_string()))?;
    // SAFETY: `data` is a field of the frozen object `owner`. That object does
    // not reallocate the field, and the array holds `owner` for its lifetime.
    Ok(frozen_array(unsafe {
        PyArray1::borrow_from_array(&view, owner.clone())
    }))
}

pub(crate) fn view_rows<'py, T: Element, const N: usize>(
    rows: &[[T; N]],
    owner: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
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
    Ok(frozen_array(unsafe {
        PyArray2::borrow_from_array(&view, owner.clone())
    }))
}

pub(crate) fn array1<'py, T: Element>(py: Python<'py>, v: Vec<T>) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_vec(py, v)
}

pub(crate) fn array_n<'py, T: Element + Copy, const N: usize>(
    py: Python<'py>,
    rows: &[[T; N]],
) -> Bound<'py, PyArray2<T>> {
    debug_assert_eq!(size_of::<[T; N]>(), N * size_of::<T>());
    let total = rows.len() * N;
    // SAFETY: `PyArray2::new` allocates `rows.len() * N` contiguous `T`s,
    // immediately initialized via `copy_nonoverlapping` before returning.
    unsafe {
        let arr = PyArray2::<T>::new(py, [rows.len(), N], false);
        if total > 0 {
            std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<T>(), arr.data(), total);
        }
        arr
    }
}

pub(crate) fn array_n_from_iter<'py, T: Element + Copy, const N: usize>(
    py: Python<'py>,
    len: usize,
    iter: impl Iterator<Item = [T; N]>,
) -> Bound<'py, PyArray2<T>> {
    // SAFETY: `PyArray2::new` allocates `len * N` contiguous `T`s; every slot
    // is written before returning and the written count is asserted equal to `len`.
    unsafe {
        let arr = PyArray2::<T>::new(py, [len, N], false);
        let mut dst = arr.data();
        let mut written = 0usize;
        for row in iter {
            debug_assert!(written < len);
            for v in row {
                dst.write(v);
                dst = dst.add(1);
            }
            written += 1;
        }
        assert_eq!(written, len, "array_n_from_iter length mismatch");
        arr
    }
}

pub(crate) fn build_table_core(
    rows: usize,
    cols: impl IntoIterator<Item = (&'static str, Column)>,
) -> wireframes_core::Result<Table> {
    cols.into_iter()
        .try_fold(Table::new(rows), |t, (name, c)| t.with_column(name, c))
}

pub(crate) fn build_table(
    rows: usize,
    cols: impl IntoIterator<Item = (&'static str, Column)>,
) -> PyResult<Table> {
    build_table_core(rows, cols).map_err(to_py)
}

pub(crate) fn missing(name: &str, available: &[String]) -> PyErr {
    to_py(Error::MissingColumn {
        name: name.to_string(),
        available: available.to_vec(),
    })
}

/// `values` as a column, fast-pathing 1-D NumPy float64/int64/bool arrays in
/// Rust and falling back to `wireframes._containers._column`.
pub(crate) fn column_arg(values: &Bound<PyAny>, unit: Option<String>) -> PyResult<Column> {
    if let Ok(arr) = values.cast::<PyArray1<f64>>()
        && is_exact_ndarray(values)
    {
        let ro = arr.readonly();
        let data = match ro.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => ro.as_array().to_vec(),
        };
        let first_nan = data.iter().position(|x| x.is_nan());
        let col = Column::f64(data);
        let col = match first_nan {
            None => col,
            Some(first) => {
                let mut valid = vec![true; col.len()];
                valid[first] = false;
                if let ColumnData::Float64(ref v) = col.data {
                    for (ok, &x) in valid[first + 1..].iter_mut().zip(&v[first + 1..]) {
                        if x.is_nan() {
                            *ok = false;
                        }
                    }
                }
                col.with_valid(valid).map_err(to_py)?
            }
        };
        return Ok(col.with_unit(unit));
    }
    if let Ok(arr) = values.cast::<PyArray1<i64>>()
        && is_exact_ndarray(values)
    {
        let ro = arr.readonly();
        let data = match ro.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => ro.as_array().to_vec(),
        };
        return Ok(Column::i64(data).with_unit(unit));
    }
    if let Ok(arr) = values.cast::<PyArray1<bool>>()
        && is_exact_ndarray(values)
    {
        let ro = arr.readonly();
        let data = match ro.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => ro.as_array().to_vec(),
        };
        return Ok(Column::bool(data).with_unit(unit));
    }
    let parsed = values
        .py()
        .import("wireframes._containers")?
        .call_method1("_column", (values,))?;
    let (kind, data, valid): (String, Bound<PyAny>, Option<Bound<PyAny>>) = parsed.extract()?;
    let col = match kind.as_str() {
        "float64" => Column::f64(extract_vec(&data)?),
        "int64" => Column::i64(extract_vec(&data)?),
        "bool" => Column::bool(extract_vec(&data)?),
        _ => Column::utf8(data.extract::<Vec<String>>()?),
    };
    let col = match valid {
        Some(v) => col.with_valid(bools(&v, "valid")?).map_err(to_py)?,
        None => col,
    };
    Ok(col.with_unit(unit))
}

/// The values of `c` as a read-only numpy array: zero-copy view when unmasked
/// for float64/int64/bool, NaN-masked copy for masked float64, slice copy for
/// masked int64/bool, or object array (None null) for utf8.
pub(crate) fn column_py<'py>(owner: &Bound<'py, PyAny>, c: &Column) -> PyResult<Bound<'py, PyAny>> {
    let py = owner.py();
    Ok(match &c.data {
        ColumnData::Float64(v) => {
            if c.valid.is_none() {
                view1(v, owner)?.into_any()
            } else {
                frozen_array(array1(
                    py,
                    (0..v.len())
                        .map(|i| if c.is_valid(i) { v[i] } else { f64::NAN })
                        .collect(),
                ))
                .into_any()
            }
        }
        ColumnData::Int64(v) => {
            if c.valid.is_none() {
                view1(v, owner)?.into_any()
            } else {
                frozen_array(PyArray1::from_slice(py, v)).into_any()
            }
        }
        ColumnData::Bool(v) => {
            if c.valid.is_none() {
                view1(v, owner)?.into_any()
            } else {
                frozen_array(PyArray1::from_slice(py, v)).into_any()
            }
        }
        ColumnData::Utf8(v) => {
            let items: Vec<Option<&str>> = (0..v.len())
                .map(|i| c.is_valid(i).then_some(v[i].as_str()))
                .collect();
            let out = numpy(py)?.call_method1("empty", (v.len(), "object"))?;
            out.set_item(pyo3::types::PySlice::full(py), PyList::new(py, items)?)?;
            frozen(out)?
        }
    })
}

fn column_from<'py>(
    owner: &Bound<'py, PyAny>,
    table: &Table,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let c = table
        .column(name)
        .ok_or_else(|| missing(name, table.names()))?;
    column_py(owner, c)
}

/// A table given as a `Table`, a mapping of name to values, or None (no
/// columns), with `rows` rows.
pub(crate) fn table_arg(obj: Option<&Bound<PyAny>>, rows: usize, what: &str) -> PyResult<Table> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(Table::new(rows));
    };
    let table = match obj.cast::<PyTable>() {
        Ok(t) => t.get().inner.clone(),
        Err(_) => mapping_table(obj, Some(rows), what)?,
    };
    if table.rows() != rows {
        return Err(invalid(format!(
            "{what} has {} rows, expected {rows}",
            table.rows()
        )));
    }
    Ok(table)
}

fn mapping_table(obj: &Bound<PyAny>, rows: Option<usize>, what: &str) -> PyResult<Table> {
    let map = obj.cast::<PyMapping>().map_err(|_| {
        invalid(format!(
            "{what} must be a Table or a mapping of name to values"
        ))
    })?;
    let columns: Vec<(String, Column)> = map
        .items()?
        .iter()
        .map(|item| {
            let (name, values): (String, Bound<PyAny>) = item.extract()?;
            Ok((name, column_arg(&values, None)?))
        })
        .collect::<PyResult<_>>()?;
    let n = rows.unwrap_or_else(|| columns.first().map_or(0, |(_, c)| c.len()));
    columns.into_iter().try_fold(Table::new(n), |t, (name, c)| {
        if c.len() != n {
            return Err(invalid(format!(
                "{what}: column {name:?} has {} values, expected {n}",
                c.len()
            )));
        }
        t.with_column(&name, c).map_err(to_py)
    })
}

macro_rules! spatial_common {
    ($ty:ty, $coords:ident, $len:ident, $coords_doc:literal, $bounds_doc:literal) => {
        py_getters!($ty;
            #[doc = $bounds_doc]
            bounds -> Option<(Vec<f64>, Vec<f64>)> : |self| self.inner.bounds().map(|b| (b.min.to_vec(), b.max.to_vec()));
            /// Coordinate reference system label.
            crs -> Option<String> : |self| self.inner.crs.clone();
            /// Length unit label.
            length_unit -> Option<String> : |self| self.inner.length_unit.clone();
        );
        #[pymethods]
        impl $ty {
            #[doc = $coords_doc]
            #[getter]
            fn coords<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
                view_rows::<f64, 3>(this.get().inner.$coords(), this.as_any())
            }

            fn __len__(&self) -> usize {
                self.inner.$len()
            }
        }
    };
}

macro_rules! with_col_method {
    ($ty:ty, $method:ident, $summary:literal, $values_doc:literal, $example:literal) => {
        #[pymethods]
        impl $ty {
            #[doc = concat!($summary)]
            ///
            /// Parameters
            /// ----------
            /// name : str
            ///     Column name.
            /// values : array_like or sequence of str or None
            #[doc = concat!("    ", $values_doc)]
            /// unit : str, optional
            ///     Unit of the column.
            ///
            /// Examples
            /// --------
            #[doc = concat!($example)]
            #[pyo3(signature = (name, values, *, unit=None))]
            fn $method(
                &self,
                name: &str,
                values: &Bound<PyAny>,
                unit: Option<String>,
            ) -> PyResult<$ty> {
                let c = column_arg(values, unit)?;
                Ok(self.inner.clone().$method(name, c).map_err(to_py)?.into())
            }
        }
    };
}

macro_rules! filter_method {
    ($ty:ty, $method:ident, $summary:literal, $mask_doc:literal, $example:literal) => {
        #[pymethods]
        impl $ty {
            #[doc = concat!($summary)]
            ///
            /// Parameters
            /// ----------
            /// mask : array_like of bool
            #[doc = concat!("    ", $mask_doc)]
            ///
            /// Examples
            /// --------
            #[doc = concat!($example)]
            fn $method(&self, py: Python, mask: &Bound<PyAny>) -> PyResult<$ty> {
                let keep = bools(mask, "mask")?;
                detach_into!(py, self.inner.$method(&keep))
            }
        }
    };
}

impl_from!(
    Table => PyTable,
    Polylines => PyPolylines,
    PointSet => PyPointSet,
    UnstructuredGrid => PyUnstructuredGrid,
);

/// Columnar attribute table: float64, int64, bool and string columns, each
/// with a validity mask and an optional unit.
///
/// Parameters
/// ----------
/// data : mapping of str to array_like, optional
///     Column name to values. Floats become float64 (NaN is null), integers
///     int64, booleans bool, strings utf8; None marks a null.
///
/// Examples
/// --------
/// >>> t = wf.Table({"au": [0.5, None], "rock": ["ox", "fr"]})
/// >>> t.column_names, len(t), t["rock"].tolist()
/// (['au', 'rock'], 2, ['ox', 'fr'])
#[pyclass(name = "Table", module = "wireframes", frozen)]
pub(crate) struct PyTable {
    pub(crate) inner: Table,
}

impl PyTable {
    fn base_table(&self, rows: usize) -> Table {
        if self.inner.num_columns() == 0 && self.inner.rows() == 0 {
            Table::new(rows)
        } else {
            self.inner.clone()
        }
    }
}

py_getters!(PyTable;
    /// Number of rows.
    num_rows -> usize : |self| self.inner.rows();
    /// Column names in order.
    column_names -> Vec<String> : |self| self.inner.names().to_vec();
);

filter_method!(
    PyTable,
    filter,
    "A copy with the rows where `mask` is True.",
    "One value per row.",
    ">>> t = wf.Table({\"hole\": [\"A\", \"B\", \"C\"], \"au\": [1.0, None, 2.5]})\n>>> t.filter([True, False, True])[\"hole\"].tolist()\n['A', 'C']"
);

#[pymethods]
impl PyTable {
    #[new]
    #[pyo3(signature = (data=None))]
    fn new(data: Option<&Bound<PyAny>>) -> PyResult<PyTable> {
        match data.filter(|d| !d.is_none()) {
            None => Ok(Table::new(0).into()),
            Some(d) => Ok(mapping_table(d, None, "data")?.into()),
        }
    }

    /// Units of the columns that have one.
    #[getter]
    fn units<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (n, c) in self.inner.names().iter().zip(self.inner.columns()) {
            if let Some(u) = &c.unit {
                d.set_item(n, u)?;
            }
        }
        Ok(d)
    }

    /// The values of column `name`.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Column name.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     float64 with NaN for nulls, int64, bool, or object with None for
    ///     nulls; ``mask(name)`` tells which int64 and bool rows are null.
    ///
    /// Raises
    /// ------
    /// MissingColumn
    ///     When the table has no such column.
    ///
    /// Examples
    /// --------
    /// >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    /// >>> t.column("au").tolist()
    /// [1.0, nan, 2.5]
    fn column<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        column_from(this.as_any(), &this.get().inner, name)
    }

    fn __getitem__<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        column_from(this.as_any(), &this.get().inner, name)
    }

    fn __contains__(&self, name: &str) -> bool {
        self.inner.column(name).is_some()
    }

    /// Validity of column `name`: True where the row holds a value.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Column name.
    ///
    /// Examples
    /// --------
    /// >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    /// >>> t.mask("au").tolist()
    /// [True, False, True]
    fn mask<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let table = &this.get().inner;
        let c = table
            .column(name)
            .ok_or_else(|| missing(name, table.names()))?;
        match &c.valid {
            Some(valid) => view1(valid, this.as_any()),
            None => Ok(frozen_array(array1(this.py(), vec![true; c.len()]))),
        }
    }

    /// A copy with column `name` added, or replaced in place.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Column name.
    /// values : array_like or sequence of str or None
    ///     One value per row; None or NaN marks a null.
    /// unit : str, optional
    ///     Unit of the column.
    ///
    /// Examples
    /// --------
    /// >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    /// >>> t.with_column("cu", [0.1, 0.2, 0.3], unit="%").column_names
    /// ['hole', 'au', 'cu']
    #[pyo3(signature = (name, values, *, unit=None))]
    fn with_column(
        &self,
        name: &str,
        values: &Bound<PyAny>,
        unit: Option<String>,
    ) -> PyResult<PyTable> {
        let c = column_arg(values, unit)?;
        Ok(self
            .base_table(c.len())
            .with_column(name, c)
            .map_err(to_py)?
            .into())
    }

    /// A copy with every column of `data` added or replaced.
    ///
    /// Parameters
    /// ----------
    /// data : Table or mapping of str to array_like
    ///     Columns with one value per row.
    ///
    /// Examples
    /// --------
    /// >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    /// >>> t.with_columns({"cu": [0.1, 0.2, 0.3], "au": [1.0, 2.0, 3.0]})["au"].tolist()
    /// [1.0, 2.0, 3.0]
    fn with_columns(&self, data: &Bound<PyAny>) -> PyResult<PyTable> {
        let more = match data.cast::<PyTable>() {
            Ok(t) => t.get().inner.clone(),
            Err(_) => mapping_table(data, None, "data")?,
        };
        if self.inner.rows() > 0
            && more.num_columns() == 0
            && more.rows() != 0
            && more.rows() != self.inner.rows()
        {
            return Err(invalid(format!(
                "data has {} rows, expected {}",
                more.rows(),
                self.inner.rows()
            )));
        }
        Ok(append(self.base_table(more.rows()), &more)?.into())
    }

    /// A table with only the named columns in order, keeping masks, types and units.
    fn _select(&self, names: Vec<String>) -> PyResult<PyTable> {
        let mut out = Table::new(self.inner.rows());
        for name in &names {
            let c = self
                .inner
                .column(name)
                .ok_or_else(|| missing(name, self.inner.names()))?;
            out = out.with_column(name, c.clone()).map_err(to_py)?;
        }
        Ok(out.into())
    }

    /// A table built in one pass from columns and optional units.
    #[staticmethod]
    #[pyo3(signature = (rows, data, units=None))]
    fn _from_columns(
        rows: usize,
        data: &Bound<PyAny>,
        units: Option<&Bound<PyDict>>,
    ) -> PyResult<PyTable> {
        let map = data
            .cast::<PyMapping>()
            .map_err(|_| invalid("data must be a mapping of name to values"))?;
        let mut table = Table::new(rows);
        for item in map.items()? {
            let (name, values): (String, Bound<PyAny>) = item.extract()?;
            let unit = match units {
                Some(u) => u
                    .get_item(&name)?
                    .map(|v| v.extract::<String>())
                    .transpose()?,
                None => None,
            };
            let col = column_arg(&values, unit)?;
            if col.len() != rows {
                return Err(invalid(format!(
                    "data: column {name:?} has {} values, expected {rows}",
                    col.len()
                )));
            }
            table = table.with_column(&name, col).map_err(to_py)?;
        }
        Ok(table.into())
    }

    /// Column name to numpy values, as ``column`` gives them.
    ///
    /// Examples
    /// --------
    /// >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    /// >>> t.to_dict()["hole"].tolist()
    /// ['A', 'B', 'C']
    fn to_dict<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let table = &this.get().inner;
        let owner = this.as_any();
        let d = PyDict::new(this.py());
        for (name, c) in table.names().iter().zip(table.columns()) {
            d.set_item(name, column_py(owner, c)?)?;
        }
        Ok(d)
    }

    fn __len__(&self) -> usize {
        self.inner.rows()
    }

    fn __repr__(&self) -> String {
        let cols: Vec<String> = self
            .inner
            .names()
            .iter()
            .zip(self.inner.columns())
            .map(|(n, c)| format!("{n}: {}", c.type_name()))
            .collect();
        format!("Table({} rows; {})", self.inner.rows(), cols.join(", "))
    }
}

/// Triangle mesh: an open surface (topography, fault, pit shell) or a closed
/// solid (orebody, stope), with vertex and face attribute tables.
///
/// Parameters
/// ----------
/// vertices : array_like
///     ``(n, 3)`` finite coordinates.
/// triangles : array_like
///     ``(m, 3)`` vertex indices; a solid winds counter-clockwise seen from
///     outside.
/// vertex_attributes, face_attributes : Table or mapping, optional
///     One row per vertex and one per triangle.
/// crs : str, optional
///     Coordinate reference system label, checked for equality when two
///     geometries combine.
/// length_unit : str, optional
///     Length unit label, such as ``"m"`` or ``"ft"``.
///
/// Examples
/// --------
/// >>> corners = [[0, 0, 0], [6, 0, 0], [0, 6, 0], [0, 0, 6]]
/// >>> tet = wf.Mesh(corners, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
/// >>> tet.is_solid, tet.volume
/// (True, 36.0)
#[pyclass(name = "Mesh", module = "wireframes", frozen)]
pub(crate) struct PyMesh {
    pub(crate) inner: Mesh,
    solid: OnceLock<SolidIndex>,
    surface: OnceLock<SurfaceIndex>,
}

impl From<Mesh> for PyMesh {
    fn from(inner: Mesh) -> PyMesh {
        PyMesh {
            inner,
            solid: OnceLock::new(),
            surface: OnceLock::new(),
        }
    }
}

impl PyMesh {
    /// The cached point-in-solid index; InvalidMesh when the mesh is not a solid.
    pub(crate) fn solid_index(&self, py: Python) -> PyResult<&SolidIndex> {
        if let Some(index) = self.solid.get() {
            return Ok(index);
        }
        let index = py.detach(|| SolidIndex::new(&self.inner)).map_err(to_py)?;
        Ok(self.solid.get_or_init(|| index))
    }

    pub(crate) fn surface_index(&self, py: Python) -> &SurfaceIndex {
        if let Some(index) = self.surface.get() {
            return index;
        }
        let index = py.detach(|| SurfaceIndex::new(&self.inner));
        self.surface.get_or_init(|| index)
    }

    fn with(&self, f: impl FnOnce(Mesh) -> wireframes_core::Result<Mesh>) -> PyResult<PyMesh> {
        Ok(f(self.inner.clone()).map_err(to_py)?.into())
    }
}

fn i64_tris_from_ro(
    arr: &PyReadonlyArray2<i64>,
    bad: impl FnOnce() -> PyErr,
) -> PyResult<Vec<[u32; 3]>> {
    let shape = arr.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    if nrows == 0 {
        return Ok(vec![]);
    }
    if ncols != 3 {
        return Err(bad());
    }
    let mut out = Vec::with_capacity(nrows);
    let mut push_row = |f: usize, a: i64, b: i64, c: i64| -> PyResult<()> {
        if ((a | b | c) as u64) <= u32::MAX as u64 {
            out.push([a as u32, b as u32, c as u32]);
            Ok(())
        } else {
            let bad_v = [a, b, c]
                .into_iter()
                .find(|&v| u32::try_from(v).is_err())
                .expect("checked above");
            Err(invalid(format!(
                "triangles must index existing vertices: face {f} uses {bad_v}"
            )))
        }
    };
    if let Some(slice) = c_slice2(arr) {
        for (f, r) in slice.chunks_exact(3).enumerate() {
            push_row(f, r[0], r[1], r[2])?;
        }
    } else {
        for (f, r) in arr.as_array().rows().into_iter().enumerate() {
            push_row(f, r[0], r[1], r[2])?;
        }
    }
    Ok(out)
}

fn triangles_arg(obj: &Bound<PyAny>) -> PyResult<Vec<[u32; 3]>> {
    let bad = || invalid("triangles must be an (m, 3) array of vertex indices");
    if let Ok(arr) = obj.cast::<PyArray2<u32>>()
        && is_exact_ndarray(obj)
    {
        let ro = arr.readonly();
        let shape = ro.shape();
        let (nrows, ncols) = (shape[0], shape[1]);
        if nrows == 0 {
            return Ok(vec![]);
        }
        if ncols != 3 {
            return Err(bad());
        }
        if let Some(slice) = c_slice2(&ro) {
            let mut out = Vec::<[u32; 3]>::with_capacity(nrows);
            // SAFETY: `[u32; 3]` is 3 contiguous `u32`s; `slice` is C-contiguous with `nrows * 3` elements.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    slice.as_ptr(),
                    out.as_mut_ptr().cast::<u32>(),
                    nrows * 3,
                );
                out.set_len(nrows);
            }
            return Ok(out);
        }
        return Ok(ro
            .as_array()
            .rows()
            .into_iter()
            .map(|r| [r[0], r[1], r[2]])
            .collect());
    }
    if let Ok(arr) = obj.cast::<PyArray2<i64>>()
        && is_exact_ndarray(obj)
    {
        return i64_tris_from_ro(&arr.readonly(), bad);
    }
    if let Ok(arr) = obj.cast::<PyArray2<i32>>()
        && is_exact_ndarray(obj)
    {
        let ro = arr.readonly();
        let shape = ro.shape();
        let (nrows, ncols) = (shape[0], shape[1]);
        if nrows == 0 {
            return Ok(vec![]);
        }
        if ncols != 3 {
            return Err(bad());
        }
        let mut out = Vec::with_capacity(nrows);
        let mut push_row = |f: usize, a: i32, b: i32, c: i32| -> PyResult<()> {
            if (a | b | c) >= 0 {
                out.push([a as u32, b as u32, c as u32]);
                Ok(())
            } else {
                let bad_v = [a, b, c].into_iter().find(|&v| v < 0).expect("checked");
                Err(invalid(format!(
                    "triangles must index existing vertices: face {f} uses {bad_v}"
                )))
            }
        };
        if let Some(slice) = c_slice2(&ro) {
            for (f, r) in slice.chunks_exact(3).enumerate() {
                push_row(f, r[0], r[1], r[2])?;
            }
        } else {
            for (f, r) in ro.as_array().rows().into_iter().enumerate() {
                push_row(f, r[0], r[1], r[2])?;
            }
        }
        return Ok(out);
    }
    let dtype = numpy(obj.py())?
        .call_method1("asarray", (obj,))
        .and_then(|a| a.getattr("dtype"))
        .map_err(|_| bad())?;
    match dtype.getattr("kind")?.extract::<String>()?.as_str() {
        "i" | "u" => {
            let arr = read_array2::<i64>(obj, "int64").map_err(|_| bad())?;
            i64_tris_from_ro(&arr, bad)
        }
        "f" => {
            let arr = read_array2::<f64>(obj, "float64").map_err(|_| bad())?;
            let a = arr.as_array();
            if let Some(x) = a.iter().find(|x| x.fract() != 0.0) {
                return Err(invalid(format!(
                    "triangles must be whole vertex indices, but one is {x}"
                )));
            }
            if a.nrows() == 0 {
                return Ok(vec![]);
            }
            if a.ncols() != 3 {
                return Err(bad());
            }
            a.rows()
                .into_iter()
                .enumerate()
                .map(|(f, r)| {
                    let idx = |v: f64| {
                        let v = v as i64;
                        u32::try_from(v).map_err(|_| {
                            invalid(format!(
                                "triangles must index existing vertices: face {f} uses {v}"
                            ))
                        })
                    };
                    Ok([idx(r[0])?, idx(r[1])?, idx(r[2])?])
                })
                .collect()
        }
        _ => Err(invalid(format!(
            "triangles must be integer vertex indices, not dtype {}",
            dtype.str()?
        ))),
    }
}

fn on_arg(on: &str) -> PyResult<bool> {
    match on {
        "vertices" => Ok(true),
        "faces" => Ok(false),
        _ => Err(invalid(format!(
            "on must be \"vertices\" or \"faces\", not {on:?}"
        ))),
    }
}

fn append_core(table: Table, more: &Table) -> wireframes_core::Result<Table> {
    more.names()
        .iter()
        .zip(more.columns())
        .try_fold(table, |t, (n, c)| t.with_column(n, c.clone()))
}

fn append(table: Table, more: &Table) -> PyResult<Table> {
    append_core(table, more).map_err(to_py)
}

fn combined_names(first: &Table, second: &Table) -> Vec<String> {
    first
        .names()
        .iter()
        .chain(second.names())
        .cloned()
        .collect()
}

fn lookup_two<'py>(
    owner: &Bound<'py, PyAny>,
    name: &str,
    first: (&Table, &str, &str),
    second: (&Table, &str, &str),
) -> PyResult<Bound<'py, PyAny>> {
    match (first.0.column(name), second.0.column(name)) {
        (Some(_), Some(_)) => Err(invalid(format!(
            "{name:?} is both a {} and a {} column; use {} or {}",
            first.1, second.1, first.2, second.2
        ))),
        (Some(c), None) | (None, Some(c)) => column_py(owner, c),
        (None, None) => Err(missing(name, &combined_names(first.0, second.0))),
    }
}

fn triple_table_core<T: Copy, U>(
    rows: &[[T; 3]],
    names: [&'static str; 3],
    map: fn(T) -> U,
    col: fn(Vec<U>) -> Column,
) -> wireframes_core::Result<Table> {
    let n = rows.len();
    let (mut c0, mut c1, mut c2) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for r in rows {
        c0.push(map(r[0]));
        c1.push(map(r[1]));
        c2.push(map(r[2]));
    }
    build_table_core(
        n,
        [
            (names[0], col(c0)),
            (names[1], col(c1)),
            (names[2], col(c2)),
        ],
    )
}

fn coord_table_core(points: &[[f64; 3]]) -> wireframes_core::Result<Table> {
    triple_table_core(points, ["x", "y", "z"], |x| x, Column::f64)
}

spatial_common!(
    PyMesh,
    vertices,
    n_vertices,
    "``(n, 3)`` vertex coordinates.",
    "``(min, max)`` corners over every vertex, None without vertices."
);
py_getters!(PyMesh;
    /// One row per vertex.
    vertex_attributes -> PyTable : |self| self.inner.vertex_attributes().clone().into();
    /// One row per triangle.
    face_attributes -> PyTable : |self| self.inner.face_attributes().clone().into();
    /// Number of vertices.
    n_vertices -> usize : |self| self.inner.n_vertices();
    /// Number of triangles.
    n_faces -> usize : |self| self.inner.n_faces();
    /// Names of the vertex columns, then the face columns.
    column_names -> Vec<String> : |self| combined_names(self.inner.vertex_attributes(), self.inner.face_attributes());
);
py_getters!(PyMesh; <'py>;
    /// ``(m, 3)`` vertex indices of each triangle.
    triangles -> Bound<'py, PyArray2<i64>> : |self, py| {
        let tris = self.inner.triangles();
        frozen_array(array_n_from_iter(
            py,
            tris.len(),
            tris.iter().map(|t| [i64::from(t[0]), i64::from(t[1]), i64::from(t[2])]),
        ))
    };
);
with_col_method!(
    PyMesh,
    with_vertex_column,
    "A copy with vertex column `name` added or replaced.",
    "One value per vertex.",
    ">>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])\n>>> m.with_vertex_column(\"grade\", np.arange(8.0), unit=\"g/t\").column_names\n['grade']"
);
with_col_method!(
    PyMesh,
    with_face_column,
    "A copy with face column `name` added or replaced.",
    "One value per triangle.",
    ">>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])\n>>> m.with_face_column(\"domain\", np.ones(12, dtype=np.int64)).column_names\n['domain']"
);
filter_method!(
    PyMesh,
    filter_faces,
    "A copy with the triangles where `mask` is True, and only the vertices they use.",
    "One value per triangle.",
    ">>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])\n>>> m.filter_faces(m.face_normals[:, 2] > 0).n_faces\n2"
);

#[pymethods]
impl PyMesh {
    #[new]
    #[pyo3(signature = (vertices, triangles, *, vertex_attributes=None, face_attributes=None, crs=None, length_unit=None))]
    fn new(
        py: Python,
        vertices: &Bound<PyAny>,
        triangles: &Bound<PyAny>,
        vertex_attributes: Option<&Bound<PyAny>>,
        face_attributes: Option<&Bound<PyAny>>,
        crs: Option<String>,
        length_unit: Option<String>,
    ) -> PyResult<PyMesh> {
        let (v, t) = (
            rows3(vertices, "vertices", false)?,
            triangles_arg(triangles)?,
        );
        let vt = table_arg(vertex_attributes, v.len(), "vertex_attributes")?;
        let ft = table_arg(face_attributes, t.len(), "face_attributes")?;
        detach_into!(
            py,
            Mesh::new(v, t)
                .and_then(|m| m.with_attributes(vt, ft))
                .map(|m| m.with_crs(crs).with_length_unit(length_unit))
        )
    }

    fn __getitem__<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let inner = &this.get().inner;
        lookup_two(
            this.as_any(),
            name,
            (inner.vertex_attributes(), "vertex", "vertex_attributes"),
            (inner.face_attributes(), "face", "face_attributes"),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "Mesh({} vertices, {} triangles, columns {:?}, crs {}, length_unit {})",
            self.inner.n_vertices(),
            self.inner.n_faces(),
            self.column_names(),
            self.inner.crs.as_deref().unwrap_or("None"),
            self.inner.length_unit.as_deref().unwrap_or("None")
        )
    }

    /// A copy with new attribute tables; None keeps a table as it is.
    ///
    /// Parameters
    /// ----------
    /// vertex : Table or mapping of str to array_like, optional
    ///     One row per vertex.
    /// face : Table or mapping of str to array_like, optional
    ///     One row per triangle.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.with_attributes(face={"domain": np.ones(12)}).column_names
    /// ['domain']
    #[pyo3(signature = (*, vertex=None, face=None))]
    fn with_attributes(
        &self,
        vertex: Option<&Bound<PyAny>>,
        face: Option<&Bound<PyAny>>,
    ) -> PyResult<PyMesh> {
        let vt = match vertex {
            Some(v) => table_arg(Some(v), self.inner.n_vertices(), "vertex")?,
            None => self.inner.vertex_attributes().clone(),
        };
        let ft = match face {
            Some(f) => table_arg(Some(f), self.inner.n_faces(), "face")?,
            None => self.inner.face_attributes().clone(),
        };
        self.with(|m| m.with_attributes(vt, ft))
    }

    /// A copy with the vertices moved to `vertices`; triangles and attributes kept.
    ///
    /// Parameters
    /// ----------
    /// vertices : array_like
    ///     ``(n, 3)`` coordinates, as many as the mesh has.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.with_vertices(m.coords * 2).volume
    /// 64.0
    fn with_vertices(&self, py: Python, vertices: &Bound<PyAny>) -> PyResult<PyMesh> {
        let v = rows3(vertices, "vertices", false)?;
        detach_into!(py, self.inner.clone().with_vertices(v))
    }

    /// Vertices (``x``, ``y``, ``z`` and the vertex columns) or faces (``v0``,
    /// ``v1``, ``v2`` and the face columns) as a table.
    ///
    /// Parameters
    /// ----------
    /// on : {"vertices", "faces"}
    ///     Which rows.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.to_table().column_names, m.to_table(on="faces").num_rows
    /// (['x', 'y', 'z'], 12)
    #[pyo3(signature = (*, on="vertices"))]
    fn to_table(&self, py: Python, on: &str) -> PyResult<PyTable> {
        let on_verts = on_arg(on)?;
        let m = &self.inner;
        detach_into!(py, {
            let (base, attrs) = if on_verts {
                (coord_table_core(m.vertices())?, m.vertex_attributes())
            } else {
                (
                    triple_table_core(m.triangles(), ["v0", "v1", "v2"], i64::from, Column::i64)?,
                    m.face_attributes(),
                )
            };
            append_core(base, attrs)
        })
    }
}

/// 3D strings: open lines and closed rings grouped into features, with
/// feature and vertex attribute tables.
///
/// Parameters
/// ----------
/// parts : sequence of array_like
///     ``(k, 3)`` or ``(k, 2)`` (z = 0) vertices of each part; a ring does not
///     repeat its first vertex.
/// closed : bool or sequence of bool, default False
///     Whether each part is a ring.
/// features : sequence of int, optional
///     Feature index of each part, starting at 0 and increasing by at most 1;
///     None makes each part its own feature. Holes and multipart features are
///     several parts of one feature.
/// attributes : Table or mapping, optional
///     One row per feature.
/// vertex_attributes : Table or mapping, optional
///     One row per vertex.
/// crs, length_unit : str, optional
///     Labels.
///
/// Examples
/// --------
/// >>> crest = [[0, 0, 100], [4, 0, 100], [4, 3, 100], [0, 3, 100]]
/// >>> rings = wf.Polylines([crest], closed=True, attributes={"name": ["crest"]})
/// >>> rings["name"].tolist(), rings.area().tolist()
/// (['crest'], [12.0])
#[pyclass(name = "Polylines", module = "wireframes", frozen)]
pub(crate) struct PyPolylines {
    pub(crate) inner: Polylines,
}

impl PyPolylines {
    fn check_feature(&self, feature: Option<usize>) -> PyResult<()> {
        if let Some(f) = feature
            && f >= self.inner.len()
        {
            return Err(invalid(format!(
                "feature {f} does not exist; there are {}",
                self.inner.len()
            )));
        }
        Ok(())
    }
}

spatial_common!(
    PyPolylines,
    vertices,
    len,
    "``(n, 3)`` coordinates of every vertex, part after part.",
    "``(min, max)`` corners, None without vertices."
);
py_getters!(PyPolylines;
    /// One row per feature.
    attributes -> PyTable : |self| self.inner.attributes().clone().into();
    /// One row per vertex.
    vertex_attributes -> PyTable : |self| self.inner.vertex_attributes().clone().into();
    /// Names of the feature columns, then the vertex columns.
    column_names -> Vec<String> : |self| combined_names(self.inner.attributes(), self.inner.vertex_attributes());
);
py_getters!(PyPolylines; <'py>;
    /// Feature index of each part.
    feature -> Bound<'py, PyArray1<i64>> : |self, py| {
        let out: Vec<i64> = (0..self.inner.len())
            .flat_map(|f| self.inner.feature_parts(f).map(move |_| f as i64))
            .collect();
        frozen_array(array1(py, out))
    };
);
#[pymethods]
impl PyPolylines {
    /// Whether each part is a ring.
    #[getter]
    fn closed<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        view1(this.get().inner.closed(), this.as_any())
    }

    /// ``(k, 3)`` vertices of each part.
    #[getter]
    fn parts<'py>(this: Bound<'py, Self>) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let lines = &this.get().inner;
        let owner = this.as_any();
        (0..lines.n_parts())
            .map(|p| view_rows::<f64, 3>(lines.part(p), owner))
            .collect()
    }
}
with_col_method!(
    PyPolylines,
    with_column,
    "A copy with feature column `name` added or replaced.",
    "One value per feature; None or NaN marks a null.",
    ">>> holes = wf.datasets.drillholes(n=3)\n>>> holes.with_column(\"hole\", [\"DH1\", \"DH2\", \"DH3\"]).attributes[\"hole\"].tolist()\n['DH1', 'DH2', 'DH3']"
);
with_col_method!(
    PyPolylines,
    with_vertex_column,
    "A copy with vertex column `name` added or replaced.",
    "One value per vertex; None or NaN marks a null.",
    ">>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])\n>>> ring.with_vertex_column(\"id\", [1, 2, 3, 4]).column_names\n['id']"
);
filter_method!(
    PyPolylines,
    filter,
    "A copy with the features where `mask` is True.",
    "One value per feature.",
    ">>> holes = wf.datasets.drillholes(n=3)\n>>> len(holes.filter([True, False, True]))\n2"
);

#[pymethods]
impl PyPolylines {
    #[new]
    #[pyo3(
        signature = (parts, *, closed=None, features=None, attributes=None, vertex_attributes=None, crs=None, length_unit=None),
        text_signature = "(parts, *, closed=False, features=None, attributes=None, vertex_attributes=None, crs=None, length_unit=None)"
    )]
    fn new(
        parts: &Bound<PyAny>,
        closed: Option<&Bound<PyAny>>,
        features: Option<Vec<u32>>,
        attributes: Option<&Bound<PyAny>>,
        vertex_attributes: Option<&Bound<PyAny>>,
        crs: Option<String>,
        length_unit: Option<String>,
    ) -> PyResult<PyPolylines> {
        let parts: Vec<Vec<[f64; 3]>> = parts
            .try_iter()?
            .enumerate()
            .map(|(i, p)| rows3(&p?, &format!("part {i}"), true))
            .collect::<PyResult<_>>()?;
        let closed = match closed {
            None => vec![false; parts.len()],
            Some(c) => match c.extract::<bool>() {
                Ok(b) => vec![b; parts.len()],
                Err(_) => bools(c, "closed")?,
            },
        };
        let p = Polylines::from_parts(parts, closed, features).map_err(to_py)?;
        let at = table_arg(attributes, p.len(), "attributes")?;
        let vt = table_arg(vertex_attributes, p.n_vertices(), "vertex_attributes")?;
        Ok(p.with_attributes(at)
            .and_then(|p| p.with_vertex_attributes(vt))
            .map_err(to_py)?
            .with_crs(crs)
            .with_length_unit(length_unit)
            .into())
    }

    /// Build polylines directly from contiguous vertex and offset buffers.
    #[staticmethod]
    #[pyo3(signature = (coords, part_offsets, feature_offsets, closed, *, attributes=None, vertex_attributes=None, crs=None, length_unit=None))]
    #[allow(clippy::too_many_arguments)]
    fn _from_buffers(
        py: Python,
        coords: &Bound<PyAny>,
        part_offsets: &Bound<PyAny>,
        feature_offsets: &Bound<PyAny>,
        closed: &Bound<PyAny>,
        attributes: Option<&Bound<PyAny>>,
        vertex_attributes: Option<&Bound<PyAny>>,
        crs: Option<String>,
        length_unit: Option<String>,
    ) -> PyResult<PyPolylines> {
        let verts = rows3(coords, "coords", false)?;
        let parts = u32s(part_offsets, "part_offsets")?;
        let features = u32s(feature_offsets, "feature_offsets")?;
        let closed = bools(closed, "closed")?;
        let n_features = features.len().saturating_sub(1);
        let at = table_arg(attributes, n_features, "attributes")?;
        let vt = table_arg(vertex_attributes, verts.len(), "vertex_attributes")?;
        detach_into!(
            py,
            Polylines::new(verts, parts, features, closed, at)
                .and_then(|p| p.with_vertex_attributes(vt))
                .map(|p| p.with_crs(crs).with_length_unit(length_unit))
        )
    }

    /// The feature or vertex column `name`, as on Mesh and PointSet.
    fn __getitem__<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let inner = &this.get().inner;
        lookup_two(
            this.as_any(),
            name,
            (inner.attributes(), "feature", "attributes"),
            (inner.vertex_attributes(), "vertex", "vertex_attributes"),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "Polylines({} features, {} parts, {} vertices, columns {:?})",
            self.inner.len(),
            self.inner.n_parts(),
            self.inner.n_vertices(),
            self.column_names()
        )
    }

    /// 3D length of each feature, closing segments of rings included.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    /// >>> ring.length().tolist()
    /// [14.0]
    fn length<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        array1(py, py.detach(|| self.inner.length()))
    }

    /// Plan area of each feature, even-odd over its rings.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    /// >>> ring.area().tolist()
    /// [12.0]
    fn area<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        array1(py, py.detach(|| self.inner.area()))
    }

    /// Whether each point lies inside, in plan.
    ///
    /// Inside is even-odd over the rings of one feature; a point on a ring
    /// edge counts as inside. The test is exact.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 2)`` or ``(n, 3)`` points; z is ignored.
    /// feature : int, optional
    ///     Feature to test; None tests every feature.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    /// >>> ring.contains([[1, 1], [5, 5]]).tolist()
    /// [True, False]
    #[pyo3(signature = (points, *, feature=None))]
    fn contains<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
        feature: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let xy = plan_arg(points, "points")?;
        self.check_feature(feature)?;
        let p = &self.inner;
        let out = py.detach(|| {
            xy.iter()
                .map(|&q| {
                    feature.map_or_else(|| p.locate(q).is_some(), |f| p.feature_contains(f, q))
                })
                .collect()
        });
        Ok(array1(py, out))
    }

    /// The first feature whose rings hold each point in plan, -1 for none.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 2)`` or ``(n, 3)`` points; z is ignored.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    /// >>> ring.locate([[1, 1], [5, 5]]).tolist()
    /// [0, -1]
    fn locate<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xy = plan_arg(points, "points")?;
        let p = &self.inner;
        let out = py.detach(|| {
            xy.iter()
                .map(|&q| p.locate(q).map_or(-1, |f| f as i64))
                .collect()
        });
        Ok(array1(py, out))
    }

    /// Plan distance from each point to the nearest ring edge.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 2)`` or ``(n, 3)`` points; z is ignored.
    /// feature : int, optional
    ///     Feature to measure to; None measures to every feature.
    /// signed : bool
    ///     Negative inside.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     NaN when there is no ring.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    /// >>> ring.distance([[1, 1], [2, 5]], signed=True).tolist()
    /// [-1.0, 2.0]
    #[pyo3(signature = (points, *, feature=None, signed=false))]
    fn distance<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
        feature: Option<usize>,
        signed: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xy = plan_arg(points, "points")?;
        self.check_feature(feature)?;
        let p = &self.inner;
        let out = py.detach(|| {
            xy.iter()
                .map(|&q| p.distance(q, feature, signed).unwrap_or(f64::NAN))
                .collect()
        });
        Ok(array1(py, out))
    }

    /// Every vertex as a row: ``feature``, ``part``, ``vertex``, ``x``, ``y``,
    /// ``z``, ``closed``, the vertex columns and the feature columns.
    ///
    /// Examples
    /// --------
    /// >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    /// >>> ring.to_table().num_rows
    /// 4
    fn to_table(&self, py: Python) -> PyResult<PyTable> {
        let p = &self.inner;
        detach_into!(py, {
            let n = p.n_vertices();
            let (mut feature, mut part, mut vertex, mut closed, mut rows) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            for f in 0..p.len() {
                for q in p.feature_parts(f) {
                    for (k, _) in p.part_range(q).enumerate() {
                        feature.push(f as i64);
                        part.push(q as i64);
                        vertex.push(k as i64);
                        closed.push(p.closed()[q]);
                        rows.push(f as u32);
                    }
                }
            }
            let mut t = build_table_core(
                n,
                [
                    ("feature", Column::i64(feature)),
                    ("part", Column::i64(part)),
                    ("vertex", Column::i64(vertex)),
                ],
            )?;
            let (coords, closed_t, feat) = (
                coord_table_core(p.vertices())?,
                build_table_core(n, [("closed", Column::bool(closed))])?,
                p.attributes().take(&rows),
            );
            for extra in [&coords, &closed_t, p.vertex_attributes(), &feat] {
                t = append_core(t, extra)?;
            }
            Ok(t)
        })
    }
}

/// 3D point cloud with an attribute table: collars, pickups, LiDAR.
///
/// Parameters
/// ----------
/// coords : array_like
///     ``(n, 3)`` finite coordinates.
/// attributes : Table or mapping, optional
///     One row per point.
/// crs, length_unit : str, optional
///     Labels.
///
/// Examples
/// --------
/// >>> collars = wf.PointSet([[10, 20, 300], [15, 20, 298]], {"hole": ["DH1", "DH2"]})
/// >>> len(collars), collars["hole"].tolist(), collars.z.tolist()
/// (2, ['DH1', 'DH2'], [300.0, 298.0])
#[pyclass(name = "PointSet", module = "wireframes", frozen)]
pub(crate) struct PyPointSet {
    pub(crate) inner: PointSet,
}

spatial_common!(
    PyPointSet,
    coords,
    len,
    "``(n, 3)`` coordinates.",
    "``(min, max)`` corners, None without points."
);
py_getters!(PyPointSet;
    /// One row per point.
    attributes -> PyTable : |self| self.inner.attributes().clone().into();
    /// Names of the attribute columns.
    column_names -> Vec<String> : |self| self.inner.attributes().names().to_vec();
);
with_col_method!(
    PyPointSet,
    with_column,
    "A copy with column `name` added or replaced.",
    "One value per point; None or NaN marks a null.",
    ">>> p = wf.PointSet([[0, 0, 0], [1, 1, 1]], {\"au\": [1.5, 2.0]})\n>>> p.with_column(\"cu\", [0.1, 0.2], unit=\"%\").column_names\n['au', 'cu']"
);
filter_method!(
    PyPointSet,
    filter,
    "A copy with the points where `mask` is True.",
    "One value per point.",
    ">>> p = wf.PointSet([[0, 0, 0], [1, 1, 1]], {\"au\": [1.5, 2.0]})\n>>> len(p.filter([True, False]))\n1"
);

#[pymethods]
impl PyPointSet {
    #[new]
    #[pyo3(signature = (coords, attributes=None, *, crs=None, length_unit=None))]
    fn new(
        py: Python,
        coords: &Bound<PyAny>,
        attributes: Option<&Bound<PyAny>>,
        crs: Option<String>,
        length_unit: Option<String>,
    ) -> PyResult<PyPointSet> {
        let c = rows3(coords, "coords", false)?;
        let at = table_arg(attributes, c.len(), "attributes")?;
        detach_into!(
            py,
            PointSet::new(c)
                .and_then(|p| p.with_attributes(at))
                .map(|p| p.with_crs(crs).with_length_unit(length_unit))
        )
    }

    fn __getitem__<'py>(this: Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        column_from(this.as_any(), this.get().inner.attributes(), name)
    }

    fn __repr__(&self) -> String {
        format!(
            "PointSet({} points, columns {:?})",
            self.inner.len(),
            self.column_names()
        )
    }

    /// ``x``, ``y``, ``z`` and the attribute columns.
    ///
    /// Examples
    /// --------
    /// >>> p = wf.PointSet([[0, 0, 0], [1, 1, 1]], {"au": [1.5, 2.0]})
    /// >>> p.to_table().column_names
    /// ['x', 'y', 'z', 'au']
    fn to_table(&self, py: Python) -> PyResult<PyTable> {
        let p = &self.inner;
        detach_into!(
            py,
            append_core(coord_table_core(p.coords())?, p.attributes())
        )
    }
}

/// Volume and mixed cells read from ``.vtu`` or ``.vtk``, kept as data so
/// finite-element and reservoir meshes round-trip; not a modeling type.
#[pyclass(name = "UnstructuredGrid", module = "wireframes", frozen)]
pub(crate) struct PyUnstructuredGrid {
    pub(crate) inner: UnstructuredGrid,
}

py_getters!(PyUnstructuredGrid;
    /// One row per point.
    point_data -> PyTable : |self| self.inner.point_data.clone().into();
    /// One row per cell.
    cell_data -> PyTable : |self| self.inner.cell_data.clone().into();
    /// Number of cells.
    n_cells -> usize : |self| self.inner.n_cells();
);

#[pymethods]
impl PyUnstructuredGrid {
    /// ``(n, 3)`` point coordinates.
    #[getter]
    fn points<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        view_rows::<f64, 3>(&this.get().inner.points, this.as_any())
    }

    /// VTK cell type id of each cell.
    #[getter]
    fn cell_types<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        view1(&this.get().inner.cell_types, this.as_any())
    }

    /// ``n_cells + 1`` offsets into ``connectivity``.
    #[getter]
    fn offsets<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        view1(&this.get().inner.offsets, this.as_any())
    }

    /// Point ids of every cell, cell after cell.
    #[getter]
    fn connectivity<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        view1(&this.get().inner.connectivity, this.as_any())
    }

    /// Triangles of the surface cells (VTK types 5 to 9), with every point and
    /// the cell data of each triangle's cell.
    ///
    /// Examples
    /// --------
    /// >>> import pathlib, tempfile
    /// >>> folder = pathlib.Path(tempfile.mkdtemp())
    /// >>> vtk = "# vtk DataFile Version 2.0\ncells\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 4 double\n0 0 0 1 0 0 0 1 0 0 0 1\nCELLS 2 9\n4 0 1 2 3\n3 0 1 2\nCELL_TYPES 2\n10\n5\n"
    /// >>> _ = (folder / "cells.vtk").write_text(vtk)
    /// >>> grid = wf.read(folder / "cells.vtk").grid
    /// >>> grid.n_cells, grid.surface().n_faces
    /// (2, 1)
    fn surface(&self, py: Python) -> PyResult<PyMesh> {
        detach_into!(py, self.inner.surface())
    }

    fn __repr__(&self) -> String {
        format!(
            "UnstructuredGrid({} points, {} cells)",
            self.inner.points.len(),
            self.inner.n_cells()
        )
    }
}

/// Meshes appended in order: vertices, triangles (indices offset) and
/// attributes; no welding.
///
/// Parameters
/// ----------
/// meshes : sequence of Mesh
///     Meshes with equal or undeclared ``crs`` and ``length_unit``.
///
/// Returns
/// -------
/// Mesh
///     A column missing from one mesh is null in its rows.
///
/// Examples
/// --------
/// >>> a, b = wf.datasets.box([0, 0, 0], [2, 2, 2]), wf.datasets.box([1, 1, 1], [3, 3, 3])
/// >>> wf.concat([a, b]).n_faces
/// 24
#[pyfunction]
pub(crate) fn concat(py: Python, meshes: &Bound<PyAny>) -> PyResult<PyMesh> {
    let items: Vec<Bound<PyAny>> = meshes.try_iter()?.collect::<PyResult<_>>()?;
    let refs: Vec<&Bound<PyMesh>> = items
        .iter()
        .map(|m| m.cast::<PyMesh>())
        .collect::<Result<_, _>>()?;
    let inner: Vec<&Mesh> = refs.iter().map(|m| &m.get().inner).collect();
    detach_into!(py, Mesh::concat(&inner))
}

pub(crate) fn register(m: &Bound<PyModule>) -> PyResult<()> {
    register_items!(m; [PyTable, PyMesh, PyPolylines, PyPointSet, PyUnstructuredGrid]; [concat])
}
